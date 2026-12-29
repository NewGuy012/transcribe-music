"""End-to-end digital score conversion, PDF fallback OMR, enrichment, caching, and MusicXML export."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

import music21

from transcribe_music.enrich.chords import annotate_chords
from transcribe_music.enrich.fingering import apply_fingering_with_meta
from transcribe_music.export.musicxml import (
    export_musicxml,
    format_score_title,
    looks_like_raw_filename,
    render_score_with_musescore,
    write_mxl_from_musicxml,
)
from transcribe_music.ingest._io import copy_file_safe
from transcribe_music.ingest.digital import load_digital_score
from transcribe_music.models import (
    FRETTED_INSTRUMENTS,
    ChordWindowMode,
    Instrument,
    SourceType,
    TranscriptionConfig,
    TranscriptionResult,
)
from transcribe_music.score_utils import slice_score_measures
from transcribe_music.storage.catalog import CatalogStore, compute_job_hash, hash_file
from transcribe_music.theory import (
    GuitarTrackMeta,
    apply_score_transposition,
    get_guitar_track_meta,
    parse_key_spec,
    parse_tuning_spec,
    refine_key_and_pitch_spelling,
    resolve_fretted_meta,
    respell_score_pitches,
    set_guitar_track_meta,
)
from transcribe_music.transcribe.omr_pdf import run_pdf_omr
from transcribe_music.transcribe.part_selector import (
    check_and_fit_range,
    select_and_adapt_parts,
)


def _default_output_path(default_stem: str, instrument: Instrument, artifact_dir: Path) -> Path:
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in default_stem)
    return artifact_dir / f"{safe_stem}_{instrument.value}.musicxml"


def _resolve_export_title(
    score: music21.stream.Score,
    input_path: Path,
    override_title: str | None,
) -> str:
    if override_title:
        return override_title
    existing = score.metadata.title.strip() if score.metadata and score.metadata.title else ""
    if (
        existing
        and existing not in {input_path.name, input_path.stem}
        and not looks_like_raw_filename(existing)
    ):
        return existing
    return format_score_title(existing or input_path.stem)


def _apply_fretted_overrides(
    score: music21.stream.Score,
    cfg: TranscriptionConfig,
    override_open_strings: tuple[int, ...] | None,
) -> tuple[bool, int | None]:
    """Apply explicit tuning/capo overrides to part 0 and return (tab_invalidated, selected_capo)."""
    part0 = score.parts[0] if list(score.parts) else None
    if cfg.instrument not in FRETTED_INSTRUMENTS or part0 is None:
        return False, None
    existing_meta = get_guitar_track_meta(part0)
    resolved_meta = resolve_fretted_meta(part0, cfg.instrument)
    cur_open, cur_capo = resolved_meta.open_string_midi, resolved_meta.capo_fret
    tuning_changed = False
    capo_changed = False
    selected_capo: int | None = cur_capo if cur_capo > 0 else None
    if override_open_strings is not None:
        tuning_changed = existing_meta is None or override_open_strings != cur_open
        cur_open = override_open_strings
    if isinstance(cfg.capo, int):
        capo_changed = cfg.capo != cur_capo
        cur_capo = cfg.capo
        selected_capo = cur_capo
    if tuning_changed or capo_changed:
        set_guitar_track_meta(part0, GuitarTrackMeta(open_string_midi=cur_open, capo_fret=cur_capo))
    return (tuning_changed or capo_changed), selected_capo


def _produce_enrich_and_export(
    input_path: Path,
    source_type: SourceType,
    job_hash: str,
    cfg: TranscriptionConfig,
    work_dir: Path,
    export_path: Path,
    store: CatalogStore | None,
    t_start: float,
    *,
    parsed_target_key: music21.key.Key | None,
    override_open_strings: tuple[int, ...] | None,
) -> TranscriptionResult:
    if source_type == SourceType.PDF:
        raw_score, backend, load_warnings = run_pdf_omr(
            input_path,
            work_dir,
            instrument=cfg.instrument,
            dpi=cfg.pdf_dpi,
            omr_backend=cfg.omr_backend,
        )
        is_sounding = False
    else:
        loaded = load_digital_score(input_path, quantize_divisors=cfg.quantize_divisors)
        raw_score = loaded.score
        backend = loaded.backend
        load_warnings = loaded.warnings
        is_sounding = loaded.is_sounding_pitch_source

    warnings = [*load_warnings]
    if cfg.measures is not None:
        raw_score = slice_score_measures(raw_score, cfg.measures[0], cfg.measures[1])

    # Infer/refine key and sounding pitch spelling before transposition so --key uses the true tonic.
    refine_key_and_pitch_spelling(
        raw_score,
        backend=backend,
        is_sounding_pitch_source=is_sounding,
    )

    transposed_nonzero = apply_score_transposition(
        raw_score,
        cfg.transpose_semitones,
        parsed_target_key,
        warnings,
    )
    if is_sounding and cfg.transpose_semitones != 0:
        respell_score_pitches(raw_score)

    selected = select_and_adapt_parts(
        raw_score,
        instrument=cfg.instrument,
        part_selector=cfg.part,
        is_sounding_pitch_source=is_sounding,
    )
    score = selected.score
    warnings.extend(selected.warnings)

    tab_invalidated, selected_capo = _apply_fretted_overrides(score, cfg, override_open_strings)
    check_and_fit_range(score, cfg.instrument, fit_range=cfg.fit_range, warnings=warnings)

    if cfg.enrich_chords:
        try:
            annotate_chords(
                score,
                harmonic_reference_score=raw_score,
                window_beats=cfg.chord_window_beats
                if cfg.chord_window_mode == ChordWindowMode.FIXED
                else None,
                preserve_existing=cfg.preserve_existing_chords,
                instrument=cfg.instrument,
                include_slash_chords=cfg.include_slash_chords,
                roman_numerals=cfg.roman_numerals,
                window_mode=cfg.chord_window_mode,
                repeat_bar_chords=cfg.repeat_bar_chords,
            )
        except Exception as exc:  # noqa: BLE001 - non-fatal fallback
            warnings.append(f"Chord enrichment skipped safely: {exc}")

    if cfg.enrich_fingering:
        try:
            _, capo_from_solver = apply_fingering_with_meta(
                score,
                cfg.instrument,
                preserve_existing=cfg.preserve_existing_fingering,
                preserve_existing_tab=(
                    cfg.preserve_existing_tab and not transposed_nonzero and not tab_invalidated
                ),
                capo_override=cfg.capo,
            )
            if capo_from_solver is not None:
                selected_capo = capo_from_solver
        except Exception as exc:  # noqa: BLE001 - non-fatal fallback
            warnings.append(f"Fingering enrichment skipped safely: {exc}")

    resolved_title = _resolve_export_title(score, input_path, cfg.title)
    metrics, export_warnings = export_musicxml(
        score,
        output_path=export_path,
        instrument=cfg.instrument,
        title=resolved_title,
        composer=cfg.composer,
        guitar_staff=cfg.guitar_staff,
        repair_overflows=(source_type == SourceType.PDF),
    )
    warnings.extend(export_warnings)

    result = TranscriptionResult(
        job_hash=job_hash,
        source_type=source_type,
        source_ref=str(input_path),
        instrument=cfg.instrument,
        musicxml_path=export_path,
        cached=False,
        elapsed_sec=round(time.perf_counter() - t_start, 3),
        measure_count=metrics.measure_count,
        note_count=metrics.note_count,
        chord_count=metrics.chord_count,
        fingering_count=metrics.fingering_count,
        backend=backend,
        selected_part=selected.selected_part,
        selected_capo=selected_capo,
        warnings=warnings,
    )
    if store is not None:
        store.record_job(result=result, config=cfg)
    return result


def _deliver_output_and_render(
    src_xml: Path,
    final_out: Path,
    cfg: TranscriptionConfig,
    *,
    already_written: bool = False,
) -> Path | None:
    if not already_written:
        if final_out.suffix.lower() == ".mxl":
            write_mxl_from_musicxml(src_xml, final_out)
        else:
            copy_file_safe(src_xml, final_out)
    if cfg.render_format is not None:
        return render_score_with_musescore(
            final_out,
            cfg.render_format,
            final_out.with_suffix(f".{cfg.render_format.value}"),
        )
    return None


def convert_music(
    input_path: Path | str,
    instrument: Instrument | str,
    output_path: Path | None = None,
    config: TranscriptionConfig | None = None,
) -> TranscriptionResult:
    """Convert a digital symbolic score (primary) or PDF sheet scan (fallback) to MusicXML."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Input path is not a file: {path}")

    t_start = time.perf_counter()
    source_type = SourceType.PDF if path.suffix.lower() == ".pdf" else SourceType.DIGITAL
    inst = Instrument(instrument)
    cfg = config or TranscriptionConfig(instrument=inst)
    if cfg.instrument != inst:
        cfg = replace(cfg, instrument=inst)

    parsed_target_key = parse_key_spec(cfg.target_key) if cfg.target_key is not None else None
    override_open_strings = (
        parse_tuning_spec(cfg.tuning, cfg.instrument) if cfg.tuning is not None else None
    )

    job_hash = compute_job_hash(source_type, hash_file(path), cfg)

    store = CatalogStore(cfg.cache_dir) if cfg.use_cache else None
    if store is not None and (cached := store.get_cached_job(job_hash)) is not None:
        final_out = (
            Path(output_path)
            if output_path is not None
            else _default_output_path(path.stem, inst, store.artifact_dir(job_hash))
        )
        rendered = _deliver_output_and_render(cached.musicxml_path, final_out, cfg)
        return replace(
            cached,
            source_ref=str(path),
            musicxml_path=final_out,
            rendered_path=rendered,
            elapsed_sec=round(time.perf_counter() - t_start, 3),
        )

    if store is None and output_path is not None:
        final_out = Path(output_path)
        with tempfile.TemporaryDirectory(prefix="tm_work_") as tmp_dir:
            res = _produce_enrich_and_export(
                path,
                source_type,
                job_hash,
                cfg,
                Path(tmp_dir),
                final_out,
                None,
                t_start,
                parsed_target_key=parsed_target_key,
                override_open_strings=override_open_strings,
            )
            rendered = _deliver_output_and_render(final_out, final_out, cfg, already_written=True)
            return replace(res, rendered_path=rendered)

    artifact_dir = (
        store.artifact_dir(job_hash)
        if store is not None
        else (cfg.cache_dir / "artifacts" / job_hash)
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    canonical_out = _default_output_path(path.stem, inst, artifact_dir)
    result = _produce_enrich_and_export(
        path,
        source_type,
        job_hash,
        cfg,
        artifact_dir,
        canonical_out,
        store,
        t_start,
        parsed_target_key=parsed_target_key,
        override_open_strings=override_open_strings,
    )
    final_out = Path(output_path) if output_path is not None else canonical_out
    rendered = _deliver_output_and_render(canonical_out, final_out, cfg)
    return replace(result, musicxml_path=final_out, rendered_path=rendered)
