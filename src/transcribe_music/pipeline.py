"""End-to-end digital score conversion, PDF fallback OMR, enrichment, caching, and MusicXML export."""

from __future__ import annotations

import copy
import tempfile
import time
from collections.abc import Sequence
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
from transcribe_music.score_utils import (
    _DIATONIC_PCS,
    GuitarTrackMeta,
    StepName,
    diatonic_pcs_for_fifths,
    element_midis,
    get_guitar_track_meta,
    iter_playable_notes,
    opening_container,
    parse_key_spec,
    parse_tuning_spec,
    resolve_fretted_meta,
    resolve_initial_key,
    set_guitar_track_meta,
    slice_score_measures,
)
from transcribe_music.storage.catalog import CatalogStore, compute_job_hash, hash_file
from transcribe_music.transcribe.omr_pdf import run_pdf_omr
from transcribe_music.transcribe.part_selector import (
    check_and_fit_range,
    select_and_adapt_parts,
)


def _default_output_path(default_stem: str, instrument: Instrument, artifact_dir: Path) -> Path:
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in default_stem)
    return artifact_dir / f"{safe_stem}_{instrument.value}.musicxml"


_KEY_INFER_BACKENDS = frozenset({"pyguitarpro", "gpif", "ascii_tab", "midi"})
_SHARP_SPELLING: tuple[tuple[StepName, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)
_FLAT_SPELLING: tuple[tuple[StepName, int], ...] = (
    ("C", 0),
    ("D", -1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("G", -1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)
_C_MAJOR_PCS = frozenset({0, 2, 4, 5, 7, 9, 11})


def _spell_table_for_fifths(fifths: int) -> dict[int, tuple[StepName, int]]:
    ks = music21.key.KeySignature(max(-7, min(7, fifths)))
    alters = {ap.step: round(ap.alter) for ap in ks.alteredPitches}
    table: dict[int, tuple[StepName, int]] = {
        (base_pc + alters.get(step, 0)) % 12: (step, alters.get(step, 0))
        for step, base_pc in _DIATONIC_PCS.items()
    }
    chrom = _SHARP_SPELLING if fifths >= 0 else _FLAT_SPELLING
    for pc in range(12):
        table.setdefault(pc, chrom[pc])
    return table


def _respell_score_pitches(score: music21.stream.Score) -> None:
    """Respell sounding-pitch note spellings to match each measure's active key signature."""
    tables: dict[int, dict[int, tuple[StepName, int]]] = {}
    for part in score.parts:
        active_fifths = 0
        measures = list(part.getElementsByClass(music21.stream.Measure))
        containers: Sequence[music21.stream.Stream] = measures or [part]
        for container in containers:
            ks = container.getElementsByClass(music21.key.KeySignature).first()
            if ks is not None and ks.sharps is not None:
                active_fifths = int(ks.sharps)
            table = tables.get(active_fifths)
            if table is None:
                table = _spell_table_for_fifths(active_fifths)
                tables[active_fifths] = table
            for el in iter_playable_notes(container):
                for p in el.pitches:
                    midi = int(p.midi)
                    step, alt = table[midi % 12]
                    cur_alt = round(p.alter) if p.alter else 0
                    if p.step == step and cur_alt == alt:
                        continue
                    p.step = step
                    p.accidental = music21.pitch.Accidental(alt) if alt != 0 else None
                    p.octave = (midi - alt - _DIATONIC_PCS[step]) // 12 - 1


def _set_opening_key(score: music21.stream.Score, key_obj: music21.key.Key) -> None:
    for part in score.parts:
        container = opening_container(part)
        existing = list(container.getElementsByClass(music21.key.KeySignature))
        if existing:
            for ks in existing:
                off = ks.offset
                container.remove(ks)
                container.insert(off, copy.deepcopy(key_obj))
        else:
            container.insert(0.0, copy.deepcopy(key_obj))


def _refine_key_and_pitch_spelling(
    score: music21.stream.Score,
    reference_score: music21.stream.Score,
    *,
    backend: str | None,
    is_sounding_pitch_source: bool,
) -> None:
    """Refine untyped/MIDI mode, infer key for default-0 GP/MIDI/TAB, and respell pitches."""
    parts = list(score.parts)
    if not parts:
        return

    first_ks = next(
        (
            ks
            for part in parts
            if (ks := opening_container(part).getElementsByClass(music21.key.KeySignature).first())
            is not None
        ),
        None,
    )
    all_fifths = {
        int(ks.sharps)
        for part in parts
        for ks in part.recurse().getElementsByClass(music21.key.KeySignature)
        if ks.sharps is not None
    }
    can_infer_key = backend in _KEY_INFER_BACKENDS and all_fifths <= {0}
    needs_mode_refine = first_ks is not None and (
        not isinstance(first_ks, music21.key.Key) or backend == "midi"
    )

    if can_infer_key or needs_mode_refine:
        try:
            analyzed = reference_score.analyze("key")
        except (music21.exceptions21.Music21Exception, ValueError, TypeError, ArithmeticError):
            analyzed = None
        if isinstance(analyzed, music21.key.Key) and analyzed.sharps is not None:
            corr = float(getattr(analyzed, "correlationCoefficient", 0.0) or 0.0)
            ana_fifths = int(analyzed.sharps)
            if (
                needs_mode_refine
                and first_ks is not None
                and ana_fifths == first_ks.sharps
                and corr >= 0.70
                and not (isinstance(first_ks, music21.key.Key) and first_ks.mode == analyzed.mode)
            ):
                _set_opening_key(score, analyzed)
                if reference_score is not score:
                    _set_opening_key(reference_score, analyzed)
            elif can_infer_key and 0 < abs(ana_fifths) <= 6 and corr >= 0.78:
                total_notes = sum(
                    len(element_midis(el)) for p in parts for el in iter_playable_notes(p)
                )
                if total_notes >= 16:
                    try:
                        sounding_ref = reference_score.toSoundingPitch()
                    except (music21.exceptions21.Music21Exception, ValueError, TypeError):
                        sounding_ref = reference_score
                    pc_weights = [0.0] * 12
                    for el in iter_playable_notes(sounding_ref):
                        if el.duration.isGrace:
                            continue
                        w = min(2.0, max(0.125, float(el.duration.quarterLength)))
                        for m in element_midis(el):
                            pc_weights[m % 12] += w
                    k_pcs = diatonic_pcs_for_fifths(ana_fifths)
                    c_oop = sum(w for pc, w in enumerate(pc_weights) if pc not in _C_MAJOR_PCS)
                    k_oop = sum(w for pc, w in enumerate(pc_weights) if pc not in k_pcs)
                    if c_oop > 0.0 and k_oop <= 0.75 * c_oop:
                        _set_opening_key(score, analyzed)
                        if reference_score is not score:
                            _set_opening_key(reference_score, analyzed)

    if is_sounding_pitch_source:
        _respell_score_pitches(score)
        if reference_score is not score:
            _respell_score_pitches(reference_score)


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


def _apply_score_transposition(
    score: music21.stream.Score,
    transpose_semitones: int,
    target_key: str | None,
    warnings: list[str],
) -> bool:
    """Transpose `score` in place by semitones or to `target_key`, returning True if pitch changed."""
    if target_key is None:
        if transpose_semitones == 0:
            return False
        score.transpose(transpose_semitones, inPlace=True)
        return True

    dst_key = parse_key_spec(target_key)
    anchor = score.parts[0] if list(score.parts) else score
    first_ks = next(iter(anchor.recurse().getElementsByClass(music21.key.KeySignature)), None)
    src_key = resolve_initial_key(score, first_ks)

    if src_key.mode != dst_key.mode:
        src_label = f"{src_key.tonic.name.replace('-', 'b')} {src_key.mode}"
        dst_label = dst_key.tonic.name.replace("-", "b")
        warnings.append(
            f"Source key is {src_label}; transposing to tonic {dst_label} preserving original mode intervals."
        )

    d_oct = 4
    s_pitch = music21.pitch.Pitch(src_key.tonic.name, octave=4)
    d_pitch = music21.pitch.Pitch(dst_key.tonic.name, octave=d_oct)
    iv = music21.interval.Interval(s_pitch, d_pitch)
    while iv.semitones > 6:
        d_oct -= 1
        d_pitch.octave = d_oct
        iv = music21.interval.Interval(s_pitch, d_pitch)
    while iv.semitones < -6:
        d_oct += 1
        d_pitch.octave = d_oct
        iv = music21.interval.Interval(s_pitch, d_pitch)

    had_ks = bool(list(score.recurse().getElementsByClass(music21.key.KeySignature)))
    needs_respell = src_key.tonic.name != dst_key.tonic.name
    if iv.semitones != 0 or needs_respell:
        score.transpose(iv, inPlace=True)
    if not had_ks:
        inserted_key = music21.key.Key(dst_key.tonic, src_key.mode)
        for part in score.parts:
            opening_container(part).insert(0.0, copy.deepcopy(inserted_key))
    return iv.semitones != 0


def _produce_enrich_and_export(
    input_path: Path,
    source_type: SourceType,
    job_hash: str,
    cfg: TranscriptionConfig,
    work_dir: Path,
    export_path: Path,
    store: CatalogStore | None,
    t_start: float,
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

    transposed_nonzero = _apply_score_transposition(
        raw_score,
        cfg.transpose_semitones,
        cfg.target_key,
        warnings,
    )

    selected = select_and_adapt_parts(
        raw_score,
        instrument=cfg.instrument,
        part_selector=cfg.part,
        is_sounding_pitch_source=is_sounding,
    )
    score = selected.score
    warnings.extend(selected.warnings)

    part0 = score.parts[0] if list(score.parts) else None
    tuning_changed = False
    capo_changed = False
    selected_capo: int | None = None
    if cfg.instrument in FRETTED_INSTRUMENTS and part0 is not None:
        existing_meta = get_guitar_track_meta(part0)
        resolved_meta = resolve_fretted_meta(part0, cfg.instrument)
        cur_open, cur_capo = resolved_meta.open_string_midi, resolved_meta.capo_fret
        if cfg.tuning is not None:
            new_open = parse_tuning_spec(cfg.tuning, cfg.instrument)
            tuning_changed = existing_meta is None or new_open != cur_open
            cur_open = new_open
        if isinstance(cfg.capo, int):
            capo_changed = cfg.capo != cur_capo
            cur_capo = cfg.capo
            selected_capo = cur_capo
        elif cur_capo > 0:
            selected_capo = cur_capo
        if tuning_changed or capo_changed:
            set_guitar_track_meta(
                part0, GuitarTrackMeta(open_string_midi=cur_open, capo_fret=cur_capo)
            )

    check_and_fit_range(score, cfg.instrument, fit_range=cfg.fit_range, warnings=warnings)

    _refine_key_and_pitch_spelling(
        score,
        raw_score,
        backend=backend,
        is_sounding_pitch_source=is_sounding,
    )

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
                    cfg.preserve_existing_tab
                    and not transposed_nonzero
                    and not tuning_changed
                    and not capo_changed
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

    if cfg.target_key is not None:
        parse_key_spec(cfg.target_key)
    if cfg.tuning is not None:
        parse_tuning_spec(cfg.tuning, cfg.instrument)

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
            musicxml_path=final_out,
            rendered_path=rendered,
            elapsed_sec=round(time.perf_counter() - t_start, 3),
        )

    if store is None and output_path is not None:
        final_out = Path(output_path)
        with tempfile.TemporaryDirectory(prefix="tm_work_") as tmp_dir:
            res = _produce_enrich_and_export(
                path, source_type, job_hash, cfg, Path(tmp_dir), final_out, None, t_start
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
        path, source_type, job_hash, cfg, artifact_dir, canonical_out, store, t_start
    )
    final_out = Path(output_path) if output_path is not None else canonical_out
    rendered = _deliver_output_and_render(canonical_out, final_out, cfg)
    return replace(result, musicxml_path=final_out, rendered_path=rendered)
