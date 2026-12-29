"""Tests for SQLite catalog, PDF rasterization, MusicXML repair, and XML validation."""

from __future__ import annotations

import builtins
import copy
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import music21
import pytest
from conftest import make_notes, make_part_score, stub_musescore_render, write_pdf_file

from transcribe_music.cli import main
from transcribe_music.export.musicxml import (
    _postprocess_and_validate_xml,
    export_musicxml,
    format_score_title,
    render_score_with_musescore,
)
from transcribe_music.ingest.digital import load_digital_score
from transcribe_music.models import (
    ChordWindowMode,
    GuitarStaffMode,
    Instrument,
    RenderFormat,
    SourceType,
    TranscriptionConfig,
    TranscriptionResult,
)
from transcribe_music.score_utils import is_playable_chord
from transcribe_music.storage import open_sqlite
from transcribe_music.storage.catalog import CatalogStore, compute_job_hash
from transcribe_music.theory import (
    GuitarTrackMeta,
    format_tuning_label,
    get_guitar_track_meta,
    set_guitar_track_meta,
)
from transcribe_music.transcribe import omr_pdf as omr_mod
from transcribe_music.transcribe.omr_pdf import render_pdf_pages


def test_export_musicxml_baseline_and_sqlite_catalog(tmp_path: Path) -> None:
    score = make_part_score(*make_notes(["C4", "E4", "G4", "C5", "D5", "F5", "G5", "C6"]))
    out_xml = tmp_path / "out.musicxml"
    metrics, warnings = export_musicxml(score, out_xml, Instrument.VIOLIN, title="Test Scale")
    assert not warnings and (metrics.measure_count, metrics.note_count) == (2, 8)

    tree = ET.parse(out_xml)
    assert tree.getroot().tag == "score-partwise"
    assert all(n.find("duration") is not None for n in tree.findall(".//note"))
    assert not is_playable_chord(music21.chord.Chord())

    cfg = TranscriptionConfig(instrument=Instrument.VIOLIN, cache_dir=tmp_path / ".cache")
    store = CatalogStore(cfg.cache_dir)
    assert store.list_recent_jobs() == [] and not store.db_path.exists()

    job_hash = compute_job_hash(SourceType.DIGITAL, "synthetic", cfg)
    cached_artifact = store.artifact_dir(job_hash) / "out.musicxml"
    cached_artifact.write_bytes(out_xml.read_bytes())

    res = TranscriptionResult(
        job_hash=job_hash,
        source_type=SourceType.DIGITAL,
        source_ref="synthetic.musicxml",
        instrument=Instrument.VIOLIN,
        musicxml_path=cached_artifact,
        measure_count=metrics.measure_count,
        note_count=metrics.note_count,
        chord_count=metrics.chord_count,
        fingering_count=metrics.fingering_count,
        backend="musicxml",
        selected_part="1: Violin",
        elapsed_sec=0.05,
    )
    store.record_job(res, cfg)

    cached = store.get_cached_job(job_hash)
    assert cached is not None and cached.cached is True and cached.note_count == 8

    # Relocating the entire cache directory keeps relative artifact entries valid
    import shutil

    moved_cache = tmp_path / ".cache_moved"
    shutil.copytree(cfg.cache_dir, moved_cache)
    moved_cached = CatalogStore(moved_cache).get_cached_job(job_hash)
    assert (
        moved_cached is not None
        and moved_cached.musicxml_path.is_file()
        and moved_cached.musicxml_path.is_relative_to(moved_cache.resolve())
    )

    # Tampered outside path or corrupt warnings JSON must miss safely
    outside_xml = tmp_path / "outside.musicxml"
    outside_xml.write_bytes(out_xml.read_bytes())
    with open_sqlite(store.db_path) as con:
        con.execute(
            "UPDATE jobs SET musicxml_path = ? WHERE job_hash = ?", [str(outside_xml), job_hash]
        )
    assert store.get_cached_job(job_hash) is None

    with open_sqlite(store.db_path) as con:
        con.execute(
            "UPDATE jobs SET musicxml_path = ?, warnings_json = '{bad' WHERE job_hash = ?",
            [str(cached_artifact), job_hash],
        )
    assert store.get_cached_job(job_hash) is None

    assert store.clear_cache() == 1 and not store.artifacts_dir.exists()
    with pytest.raises(ValueError, match="Invalid job_hash"):
        store.artifact_dir("../escape")


def test_pdf_rasterization_and_missing_extra_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = write_pdf_file(tmp_path / "sheet.pdf")
    with pytest.raises(ValueError, match="between 150 and 600"):
        render_pdf_pages(pdf_path, tmp_path / "bad_dpi", dpi=50)
    pages = render_pdf_pages(pdf_path, tmp_path / "pages", dpi=150)
    assert len(pages) == 2 and all(p.exists() and p.suffix == ".png" for p in pages)
    import struct
    import zlib

    png_bytes = pages[0].read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    ihdr_len, ihdr_tag = struct.unpack_from(">I4s", png_bytes, 8)
    assert ihdr_tag == b"IHDR" and ihdr_len == 13
    w, h, bit_depth, color_type = struct.unpack_from(">IIBB", png_bytes, 16)
    assert (w, h, bit_depth, color_type) == (1275, 1651, 8, 2)
    idat_len, idat_tag = struct.unpack_from(">I4s", png_bytes, 8 + 12 + ihdr_len)
    assert idat_tag == b"IDAT"
    raw_scanlines = zlib.decompress(png_bytes[8 + 12 + ihdr_len + 8 :][:idat_len])
    assert len(raw_scanlines) == h * (1 + w * 3)

    with monkeypatch.context() as mp:
        mp.setattr(omr_mod, "_MAX_PDF_PAGES", 1)
        with pytest.raises(ValueError, match="page OMR safety limit"):
            render_pdf_pages(pdf_path, tmp_path / "pages_lim", dpi=150)
    with monkeypatch.context() as mp:
        mp.setattr(omr_mod, "MAX_MEMBER_BYTES", 10)
        with pytest.raises(ValueError, match="safety limit"):
            render_pdf_pages(pdf_path, tmp_path / "pages_sz", dpi=150)

    real_import = builtins.__import__

    def _block_pypdfium2(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> object:
        if name == "pypdfium2":
            raise ImportError("No module named 'pypdfium2'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_pypdfium2)
    with pytest.raises(RuntimeError, match="uv sync --extra pdf"):
        render_pdf_pages(pdf_path, tmp_path / "pages_err", dpi=150)


def test_export_repairs_durations_and_supports_multivoice(tmp_path: Path) -> None:
    score = music21.stream.Score()
    part = music21.stream.Part()
    m1 = music21.stream.Measure(number=1)
    m1.append(music21.meter.TimeSignature("4/4"))
    m1.insert(0.0, music21.harmony.ChordSymbol("D"))
    m1.insert(0.0, music21.note.Note("C#4", quarterLength=0.5).getGrace())
    m1.insert(0.0, music21.chord.Chord(["D4", "F#4"], quarterLength=2.0))
    m1.insert(2.0, music21.chord.Chord(["D4", "F#4"], quarterLength=0.3333))
    m1.insert(2.3333, music21.chord.Chord(["E4", "G4"], quarterLength=0.4167))
    m1.insert(2.7499, music21.note.Rest(quarterLength=1e-4))
    m1.insert(2.75, music21.note.Note("G4", quarterLength=0.5))
    m1.insert(3.25, music21.note.Note("A4", quarterLength=0.75))
    part.append(m1)
    score.insert(0, part)

    metrics, warnings = export_musicxml(score, tmp_path / "repaired.musicxml", Instrument.CELLO)
    assert not warnings
    assert metrics.measure_count == 1
    assert metrics.chord_count == 1
    assert len(ET.parse(tmp_path / "repaired.musicxml").findall(".//note/grace")) == 1

    flat_score = music21.stream.Score()
    flat_part = music21.stream.Part()
    flat_part.insert(8.0, music21.note.Note("D3", quarterLength=0.0))
    flat_part.insert(9.0, music21.note.Note("E3", quarterLength=0.001))
    flat_part.insert(10.0, music21.note.Note("F#3", quarterLength=20.0))
    flat_score.insert(0, flat_part)

    flat_xml = tmp_path / "repaired_flat.musicxml"
    flat_metrics, flat_warnings = export_musicxml(flat_score, flat_xml, Instrument.CELLO)
    assert not flat_warnings
    assert flat_metrics.measure_count >= 8
    flat_root = ET.parse(flat_xml).getroot()
    assert flat_root.findtext(".//measure[@number='1']/attributes/clef/sign") == "F"
    assert all(
        len(m.findall("./note/rest[@measure='yes']")) <= 1 for m in flat_root.findall(".//measure")
    )

    mv_score = music21.stream.Score()
    mv_part = music21.stream.Part()
    mv_m = music21.stream.Measure(number=1)
    mv_m.insert(0, music21.meter.TimeSignature("4/4"))
    v1 = music21.stream.Voice(id="1")
    v1.insert(0.0, music21.note.Note("E4", quarterLength=4.0))
    v2 = music21.stream.Voice(id="2")
    v2.insert(0.0, music21.note.Note("C4", quarterLength=2.0))
    v2.insert(2.0, music21.note.Note("G4", quarterLength=2.0))
    mv_m.insert(0, v1)
    mv_m.insert(0, v2)
    mv_m.insert(2.0, music21.harmony.ChordSymbol("G"))
    mv_part.append(mv_m)
    mv_score.insert(0, mv_part)

    mv_metrics, mv_warnings = export_musicxml(
        mv_score, tmp_path / "multivoice.musicxml", Instrument.PIANO
    )
    assert not mv_warnings
    assert mv_metrics.note_count == 3

    mv_rest_score = make_part_score(measured=False)
    mv_rest_m = music21.stream.Measure(number=1)
    mv_rest_m.insert(0, music21.meter.TimeSignature("4/4"))
    for vid in ("1", "2"):
        v = music21.stream.Voice(id=vid)
        v.insert(0.0, music21.note.Rest(quarterLength=4.0))
        mv_rest_m.insert(0, v)
    mv_rest_score.parts[0].append(mv_rest_m)
    mv_rest_metrics, _ = export_musicxml(
        mv_rest_score, tmp_path / "mv_rest.musicxml", Instrument.GUITAR
    )
    assert mv_rest_metrics.measure_count == 1 and mv_rest_metrics.note_count == 0


@pytest.mark.parametrize(
    ("body", "error_match"),
    [
        (
            '<note><rest measure="yes"/><duration>4</duration></note>'
            + '<note><rest measure="yes"/><duration>4</duration></note>',
            "duplicate whole-measure rests",
        ),
        (
            "<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note>"
            + "<note><pitch><step>D</step><octave>3</octave></pitch><duration>2</duration></note>",
            "overflows active 4/4 meter",
        ),
    ],
)
def test_xml_validator_rejects_malformed_measures(
    tmp_path: Path, body: str, error_match: str
) -> None:
    xml_path = tmp_path / "invalid.musicxml"
    xml_path.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Cello</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      {body}
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=error_match):
        _postprocess_and_validate_xml(xml_path)


def test_export_atomic_rollback_and_guitar_meta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "existing.musicxml"
    target.write_text("KEEP_INTACT", encoding="utf-8")
    monkeypatch.setattr(
        "transcribe_music.export.musicxml._postprocess_and_validate_xml",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("boom")),
    )
    s = music21.stream.Score([music21.stream.Part([music21.note.Note("C4", quarterLength=4.0)])])
    with pytest.raises(ValueError, match="boom"):
        export_musicxml(s, target, Instrument.VIOLIN)
    assert target.read_text(encoding="utf-8") == "KEEP_INTACT"

    part = music21.stream.Part()
    meta = GuitarTrackMeta(open_string_midi=(64, 59, 55, 50, 45, 38), capo_fret=2)
    set_guitar_track_meta(part, meta)
    assert get_guitar_track_meta(copy.deepcopy(part)) == meta
    assert format_tuning_label(meta.open_string_midi) == "D2-A2-D3-G3-B3-E4"

    guitar_cfgs = (
        TranscriptionConfig(instrument=Instrument.GUITAR),
        TranscriptionConfig(instrument=Instrument.GUITAR, guitar_staff=GuitarStaffMode.TAB),
        TranscriptionConfig(instrument=Instrument.GUITAR, preserve_existing_tab=False),
        TranscriptionConfig(instrument=Instrument.GUITAR, tuning="drop-d"),
        TranscriptionConfig(instrument=Instrument.GUITAR, capo="auto"),
        TranscriptionConfig(instrument=Instrument.GUITAR, capo=2),
    )
    assert len({compute_job_hash(SourceType.DIGITAL, "abc", cfg) for cfg in guitar_cfgs}) == 6

    piano_cfgs = (
        TranscriptionConfig(instrument=Instrument.PIANO),
        TranscriptionConfig(instrument=Instrument.PIANO, chord_window_beats=1.0),
        TranscriptionConfig(instrument=Instrument.PIANO, chord_window_mode=ChordWindowMode.FIXED),
        TranscriptionConfig(instrument=Instrument.PIANO, chord_window_mode=ChordWindowMode.BAR),
        TranscriptionConfig(instrument=Instrument.PIANO, include_slash_chords=False),
        TranscriptionConfig(instrument=Instrument.PIANO, roman_numerals=True),
        TranscriptionConfig(instrument=Instrument.PIANO, repeat_bar_chords=True),
        TranscriptionConfig(instrument=Instrument.PIANO, transpose_semitones=2),
        TranscriptionConfig(instrument=Instrument.PIANO, target_key="G"),
        TranscriptionConfig(instrument=Instrument.PIANO, measures=(1, 4)),
        TranscriptionConfig(instrument=Instrument.PIANO, fit_range=True),
    )
    assert len({compute_job_hash(SourceType.DIGITAL, "abc", cfg) for cfg in piano_cfgs}) == 11
    with pytest.raises(ValueError, match="chord_window_beats"):
        TranscriptionConfig(instrument=Instrument.PIANO, chord_window_beats=0.0)
    with pytest.raises(ValueError, match="target_key"):
        TranscriptionConfig(instrument=Instrument.PIANO, transpose_semitones=2, target_key="G")
    with pytest.raises(ValueError, match="fretted instruments"):
        TranscriptionConfig(instrument=Instrument.PIANO, tuning="drop-d")
    with pytest.raises(ValueError, match="capo"):
        TranscriptionConfig(instrument=Instrument.GUITAR, capo=True)  # type: ignore[arg-type]
    assert TranscriptionConfig(instrument=Instrument.CELLO, part=1).part == "1"  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="part"):
        TranscriptionConfig(instrument=Instrument.CELLO, part=True)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="title"):
        TranscriptionConfig(instrument=Instrument.CELLO, title=123)  # ty: ignore[invalid-argument-type]


def test_mxl_export_musescore_render_and_sqlite_migration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    score = make_part_score(*make_notes(["C4", "E4", "G4", "C5"]), measured=True)
    out_mxl = tmp_path / "exported [1].mxl"
    metrics, warnings = export_musicxml(score, out_mxl, Instrument.VIOLA, title="Viola MXL")
    assert not warnings and metrics.note_count == 4
    with zipfile.ZipFile(out_mxl) as zf:
        assert {"META-INF/container.xml", "score.musicxml"} <= set(zf.namelist())
    loaded = load_digital_score(out_mxl)
    assert loaded.format_name == "mxl" and len(list(loaded.score.recurse().notes)) == 4

    monkeypatch.setattr("transcribe_music.score_utils.find_musescore_executable", lambda: None)
    with pytest.raises(RuntimeError, match="MuseScore Studio CLI"):
        render_score_with_musescore(out_mxl, RenderFormat.PDF)

    stub_musescore_render(monkeypatch)
    assert render_score_with_musescore(out_mxl, RenderFormat.PDF).name == "exported [1].pdf"
    assert render_score_with_musescore(out_mxl, RenderFormat.PNG).name == "exported [1]-1.png"

    # Legacy SQLite table without selected_capo migrates smoothly on write
    legacy_cache = tmp_path / ".legacy_cache"
    legacy_cache.mkdir(parents=True)
    store = CatalogStore(legacy_cache)
    with open_sqlite(store.db_path) as con:
        con.execute(
            "CREATE TABLE jobs (job_hash TEXT PRIMARY KEY, source_type TEXT NOT NULL, source_ref TEXT NOT NULL,"
            " instrument TEXT NOT NULL, config_json TEXT NOT NULL, musicxml_path TEXT NOT NULL,"
            " measure_count INTEGER NOT NULL, note_count INTEGER NOT NULL, chord_count INTEGER NOT NULL,"
            " fingering_count INTEGER NOT NULL, backend TEXT, selected_part TEXT,"
            " elapsed_sec REAL NOT NULL, warnings_json TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
    cfg = TranscriptionConfig(instrument=Instrument.GUITAR, capo=2, cache_dir=legacy_cache)
    jh = compute_job_hash(SourceType.DIGITAL, "x", cfg)
    art = store.artifact_dir(jh) / "x.musicxml"
    art.write_text("<score-partwise/>", encoding="utf-8")
    store.record_job(
        TranscriptionResult(
            job_hash=jh,
            source_type=SourceType.DIGITAL,
            source_ref="x.musicxml",
            instrument=Instrument.GUITAR,
            musicxml_path=art,
            measure_count=1,
            note_count=1,
            chord_count=0,
            fingering_count=1,
            selected_capo=2,
        ),
        cfg,
    )
    cached = store.get_cached_job(jh)
    assert cached is not None and cached.selected_capo == 2


def test_title_casing_metadata_overrides_and_key_mode_refinement(tmp_path: Path) -> None:
    assert (
        format_score_title("schubert_moments_musicaux_op94_no3_d780")
        == "Schubert Moments Musicaux Op. 94 No. 3 D. 780"
    )
    assert (
        format_score_title("massenet_thais_meditation_violin_piano")
        == "Massenet Thais Meditation Violin Piano"
    )
    assert (
        format_score_title("bach_bwv1007_cello_suite_1_prelude")
        == "Bach BWV 1007 Cello Suite 1 Prelude"
    )
    assert format_score_title("bach_wtc1_prelude_01_c_major.mxl") == "Bach WTC 1 Prelude 01 C Major"

    # MIDI with F minor tagged as -4 major refines to minor; auto-title formats stem while --title stays verbatim
    s_fm = make_part_score(
        *[
            music21.chord.Chord(tones, quarterLength=2.0)
            for tones in (
                ["F3", "A-3", "C4", "F4"],
                ["B-3", "D-4", "F4"],
                ["C3", "E4", "G4", "B-4"],
                ["F3", "A-3", "C4", "F4"],
            )
        ],
    )
    s_fm.parts[0].insert(0, music21.key.Key("A-"))
    mid_in = tmp_path / "schubert_moments_musicaux_op94_no3_d780.mid"
    s_fm.write("midi", fp=str(mid_in))

    auto_out = tmp_path / "auto.musicxml"
    assert main(["convert", str(mid_in), "-i", "piano", "--no-cache", "-o", str(auto_out)]) == 0
    auto_root = ET.parse(auto_out).getroot()
    assert auto_root.findtext("work/work-title") == "Schubert Moments Musicaux Op. 94 No. 3 D. 780"
    assert auto_root.findtext(".//measure[@number='1']/attributes/key/fifths") == "-4"
    assert auto_root.findtext(".//measure[@number='1']/attributes/key/mode") == "minor"

    custom_out = tmp_path / "custom.musicxml"
    assert (
        main(
            [
                "convert",
                str(mid_in),
                "-i",
                "piano",
                "--title",
                "op94_no3_custom_slug",
                "--composer",
                "Franz Schubert",
                "--no-cache",
                "-o",
                str(custom_out),
            ]
        )
        == 0
    )
    custom_root = ET.parse(custom_out).getroot()
    assert custom_root.findtext("work/work-title") == "op94_no3_custom_slug"
    assert custom_root.findtext("movement-title") == "op94_no3_custom_slug"
    assert custom_root.findtext("identification/creator[@type='composer']") == "Franz Schubert"

    with pytest.raises(SystemExit):
        main(["convert", str(mid_in), "-i", "piano", "--dpi", "abc"])
    assert main(["convert", str(mid_in), "-i", "piano", "--tuning", "drop-d"]) == 1
