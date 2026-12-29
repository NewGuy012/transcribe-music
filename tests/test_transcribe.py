"""Tests for digital score ingestion, part selection, and OMR backend guards."""

from __future__ import annotations

import builtins
import copy
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import music21
import pytest
from conftest import (
    make_concerto_score,
    make_notes,
    make_part_score,
    stub_homr,
    write_ascii_tab_file,
    write_gp5_file,
    write_gpif_file,
    write_gpx_file,
    write_pdf_file,
)

from transcribe_music.export.musicxml import export_musicxml
from transcribe_music.ingest import _io as io_mod
from transcribe_music.ingest import digital as digital_mod
from transcribe_music.ingest.digital import inspect_digital_score, load_digital_score
from transcribe_music.models import (
    Instrument,
    OmrBackend,
    PartInfo,
    TranscriptionConfig,
)
from transcribe_music.pipeline import convert_music
from transcribe_music.score_utils import extract_tab_tags, slice_score_measures
from transcribe_music.theory import format_tuning_label, parse_key_spec, parse_tuning_spec
from transcribe_music.transcribe.omr_pdf import run_pdf_omr
from transcribe_music.transcribe.part_selector import (
    _score_part_for_instrument,
    _split_single_part_piano,
    check_and_fit_range,
    select_and_adapt_parts,
)


def test_digital_formats_bridges_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src_score = make_concerto_score()
    xml_path = tmp_path / "concerto.musicxml"
    mxl_path = tmp_path / "concerto_compressed.mxl"
    src_score.write("musicxml", fp=str(xml_path))
    src_score.write("mxl", fp=str(mxl_path))

    for path in (xml_path, mxl_path):
        loaded = load_digital_score(path)
        assert loaded.backend == "musicxml"
        assert loaded.is_sounding_pitch_source is False
        assert len(loaded.score.parts) == 3

    insp = inspect_digital_score(mxl_path)
    assert insp.title == "Haydn D Major Sample"
    assert [pt.name for pt in insp.parts] == [
        "Orchestra Strings",
        "Solo Violoncello",
        "Violoncello Tutti",
    ]

    krn_path = tmp_path / "bach.krn"
    krn_path.write_text("**kern\n*clefF4\n*M4/4\n4D\n4E\n4F#\n4G\n==\n*-\n", encoding="utf-8")
    assert load_digital_score(krn_path).backend == "music21_humdrum"

    abc_path = tmp_path / "tune.abc"
    abc_path.write_text("X:1\nT:Test\nM:4/4\nL:1/4\nK:D\nD E F G |]\n", encoding="utf-8")
    assert load_digital_score(abc_path).backend == "music21_abc"

    mei_path = tmp_path / "violin.mei"
    mei_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<mei xmlns="http://www.music-encoding.org/ns/mei"><music><body><mdiv><score>'
        '<scoreDef><staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2" meter.count="4" meter.unit="4"/></staffGrp></scoreDef>'
        '<section><measure n="1"><staff n="1"><layer n="1">'
        '<note pname="g" oct="3" dur="4"/><note pname="a" oct="3" dur="4"/>'
        '<note pname="b" oct="3" dur="4"/><note pname="d" oct="4" dur="4"/>'
        "</layer></staff></measure></section></score></mdiv></body></music></mei>",
        encoding="utf-8",
    )
    loaded_mei = load_digital_score(mei_path)
    assert loaded_mei.backend == "music21_mei"
    assert len(list(loaded_mei.score.recurse().notes)) == 4

    v_score = make_part_score(
        *make_notes(("G3", "A3", "B3", "D4")),
        instrument=music21.instrument.Violin(),
        measured=True,
    )

    capx_path = tmp_path / "study.capx"
    with zipfile.ZipFile(capx_path, "w") as zf:
        zf.writestr(
            "score.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
<score xmlns="http://www.capella.de/schema/capx/1.0">
  <info><title>Capella Study</title></info>
  <systems><system><staves><staff layout="1"><voices><voice><noteObjects>
    <clefSign clef="G2"/>
    <chord><duration base="1/4"/><heads><head pitch="G4"/></heads></chord>
  </noteObjects></voice></voices></staff></staves></system></systems>
</score>""",
        )
    assert load_digital_score(capx_path).backend == "capella_xml"

    for stub_name, msg in (
        ("sheet.pdf", "got PDF"),
        ("unknown.xyz", "Unsupported digital score format"),
    ):
        stub = tmp_path / stub_name
        stub.write_bytes(b"stub")
        with pytest.raises(ValueError, match=msg):
            load_digital_score(stub)

    sym_mxl = tmp_path / "sym.mxl"
    with zipfile.ZipFile(sym_mxl, "w") as zf:
        zi = zipfile.ZipInfo("evil.xml")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        load_digital_score(sym_mxl)

    bomb_mxl = tmp_path / "bomb.mxl"
    with zipfile.ZipFile(bomb_mxl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("score.xml", "<!-- " + ("a" * 4000) + " --><score-partwise/>")

    trav_mxl = tmp_path / "trav.mxl"
    with zipfile.ZipFile(trav_mxl, "w") as zf:
        zf.writestr("../../evil.xml", "<score-partwise/>")
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        load_digital_score(trav_mxl)

    xxe_payload = (
        '<!DOCTYPE score-partwise [<!ENTITY boom "x">]><score-partwise>&boom;</score-partwise>'
    )
    xxe_xml = tmp_path / "xxe.musicxml"
    xxe_xml.write_text(xxe_payload, encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe XML entity"):
        load_digital_score(xxe_xml)
    xxe_mxl = tmp_path / "xxe.mxl"
    with zipfile.ZipFile(xxe_mxl, "w") as zf:
        zf.writestr("score.xml", xxe_payload)
    with pytest.raises(ValueError, match="Unsafe XML entity"):
        load_digital_score(xxe_mxl)
    nonzip_xxe_mxl = tmp_path / "nonzip_xxe.mxl"
    nonzip_xxe_mxl.write_text(xxe_payload, encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe XML entity"):
        load_digital_score(nonzip_xxe_mxl)

    with monkeypatch.context() as mp:
        mp.setattr(digital_mod, "MAX_MEMBER_BYTES", 500)
        with pytest.raises(ValueError, match="safety limit"):
            load_digital_score(xml_path)
    with monkeypatch.context() as mp:
        mp.setattr(io_mod, "MAX_MEMBER_BYTES", 500)
        with pytest.raises(ValueError, match="uncompressed limit"):
            load_digital_score(bomb_mxl)

    gpx_path = tmp_path / "modern.gpx"
    gpx_path.write_bytes(b"stub")
    monkeypatch.setattr("transcribe_music.score_utils.find_musescore_executable", lambda: None)
    with pytest.raises(RuntimeError, match="Guitar Pro 6/7/8"):
        load_digital_score(gpx_path)

    monkeypatch.setattr(
        "transcribe_music.score_utils.find_musescore_executable", lambda: "/usr/bin/mscore"
    )
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **_kw: (
            v_score.write("musicxml", fp=cmd[-1]),
            SimpleNamespace(returncode=0, stderr="", stdout=""),
        )[1],
    )
    loaded_gpx = load_digital_score(gpx_path)
    assert loaded_gpx.backend == "musescore"
    assert loaded_gpx.format_name == "gpx"

    ly_path = tmp_path / "etude.ly"
    ly_path.write_text('\\version "2.24.0"\n{ c4 d4 e4 f4 }\n', encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="LilyPond"):
        load_digital_score(ly_path)

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ly" if name == "ly" else None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0, stdout=xml_path.read_text(encoding="utf-8"), stderr=""
        ),
    )
    assert load_digital_score(ly_path).backend == "python_ly"

    def _timeout_run(*_a: object, **_kw: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["ly"], timeout=120)

    monkeypatch.setattr("subprocess.run", _timeout_run)
    with pytest.raises(RuntimeError, match="timed out"):
        load_digital_score(ly_path)

    real_import = builtins.__import__

    def _block_extras(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> object:
        if name.startswith("guitarpro"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, globals, locals, fromlist, level)

    gp5_stub = tmp_path / "missing_extra.gp5"
    gp5_stub.write_bytes(b"stub")
    monkeypatch.setattr(builtins, "__import__", _block_extras)
    with pytest.raises(RuntimeError, match="uv sync --extra gp"):
        load_digital_score(gp5_stub)


def test_part_selection_piano_midi_split_and_guitar_adaptation(tmp_path: Path) -> None:
    concerto = make_concerto_score()
    tutti_sel = select_and_adapt_parts(concerto, Instrument.CELLO, part_selector="tutti")
    assert "Violoncello Tutti" in tutti_sel.selected_part
    with pytest.raises(ValueError, match="Available parts"):
        select_and_adapt_parts(concerto, Instrument.CELLO, part_selector="nonexistent")

    raw_midi = make_part_score(
        *make_notes(("C3", "E4", "G3", "C5")), instrument=music21.instrument.Piano()
    )
    mid_path = tmp_path / "piano_single.mid"
    raw_midi.write("midi", fp=str(mid_path))

    pno_sel = select_and_adapt_parts(
        load_digital_score(mid_path).score, Instrument.PIANO, is_sounding_pitch_source=True
    )
    assert [n.pitch.nameWithOctave for n in pno_sel.score.parts[0].recurse().notes] == ["E4", "C5"]
    assert [n.pitch.nameWithOctave for n in pno_sel.score.parts[1].recurse().notes] == ["C3", "G3"]

    gtr_score = music21.stream.Score()
    for pid, pname, inst, pitches in (
        ("Rhythm", "Rhythm Guitar", music21.instrument.AcousticGuitar(), ("E2", "B2", "E3", "E2")),
        ("Lead", "Lead Guitar", music21.instrument.ElectricGuitar(), ("E4", "G4", "A4", "B4")),
    ):
        part = music21.stream.Part(id=pid)
        part.partName = pname
        part.insert(0, inst)
        for n in make_notes(pitches):
            part.append(n)
        part.makeMeasures(inPlace=True)
        gtr_score.insert(0, part)

    assert (
        "Lead Guitar"
        in select_and_adapt_parts(
            gtr_score, Instrument.GUITAR, is_sounding_pitch_source=True
        ).selected_part
    )
    assert (
        "Rhythm Guitar"
        in select_and_adapt_parts(
            gtr_score, Instrument.GUITAR, part_selector="rhythm", is_sounding_pitch_source=True
        ).selected_part
    )

    # Cello MIDI auto-clef switching: Bass -> Tenor -> Bass hysteresis on sounding pitch; MusicXML untouched
    cel_s = make_part_score(
        *make_notes(("C2", "G2", "C3", "E3", "G3", "B3", "D4", "A4", "D3", "E3", "F#3", "G3")),
        instrument=music21.instrument.Violoncello(),
        measured=True,
    )
    cel_mid_path = tmp_path / "cello_clefs.mid"
    cel_s.write("midi", fp=str(cel_mid_path))
    cel_loaded = load_digital_score(cel_mid_path)
    cel_sel = select_and_adapt_parts(
        cel_loaded.score,
        Instrument.CELLO,
        is_sounding_pitch_source=cel_loaded.is_sounding_pitch_source,
    )
    assert [
        (m.number, type(c).__name__)
        for m in cel_sel.score.parts[0].getElementsByClass(music21.stream.Measure)
        for c in m.getElementsByClass(music21.clef.Clef)
    ] == [(1, "BassClef"), (2, "TenorClef"), (3, "BassClef")]

    authored_s = make_part_score(
        *make_notes(("A4", "B4", "C5", "D5")), clef=music21.clef.TrebleClef(), measured=True
    )
    authored_sel = select_and_adapt_parts(
        authored_s, Instrument.CELLO, is_sounding_pitch_source=False
    )
    assert [
        type(c).__name__
        for c in authored_sel.score.parts[0].recurse().getElementsByClass(music21.clef.Clef)
    ] == ["TrebleClef"]

    # Bass and Viola part auto-selection (skipping Bassoon/Flute distractors)
    band_s = music21.stream.Score()
    for pid, pname, inst, notes in (
        ("Bsn", "Bassoon", music21.instrument.Bassoon(), ("C2", "G2")),
        ("Bass", "Electric Bass", music21.instrument.ElectricBass(), ("E1", "A1")),
        ("Vla", "Solo Viola", music21.instrument.Viola(), ("C3", "G3")),
    ):
        pt = music21.stream.Part(id=pid)
        pt.partName = pname
        pt.insert(0, inst)
        for n in make_notes(notes, ql=2.0):
            pt.append(n)
        pt.makeMeasures(inPlace=True)
        band_s.insert(0, pt)
    assert (
        "Electric Bass"
        in select_and_adapt_parts(
            band_s, Instrument.BASS, is_sounding_pitch_source=True
        ).selected_part
    )
    assert (
        "Solo Viola"
        in select_and_adapt_parts(
            band_s, Instrument.VIOLA, is_sounding_pitch_source=True
        ).selected_part
    )

    # Word-boundary & false-positive checks prevent cross-instrument mismatches
    for p_name, inst_target in (
        ("Rhythm Guitar", Instrument.PIANO),
        ("Violoncello", Instrument.VIOLIN),
        ("Vla.", Instrument.VIOLIN),
        ("Electric Bass", Instrument.GUITAR),
        ("Alto Saxophone", Instrument.VIOLA),
    ):
        _, exact = _score_part_for_instrument(
            PartInfo(1, "P1", p_name, p_name, None, None, 1, 8, 48, 67),
            inst_target,
            is_sounding_pitch_source=False,
        )
        assert not exact

    # Single-part piano split preserves pickup duration, grace notes, enharmonic spellings, and per-note ties
    p_grace = music21.stream.Part()
    m_pu = music21.stream.Measure(number=0)
    m_pu.insert(0.0, music21.meter.TimeSignature("4/4"))
    m_pu.append(music21.note.Note("G-4", quarterLength=1.0))
    m_gr = music21.stream.Measure(number=1)
    m_gr.insert(0.0, music21.note.Note("B4", quarterLength=0.5).getGrace())
    tied_ch = music21.chord.Chord(["D-4", "F4"], quarterLength=4.0)
    tied_ch.notes[0].tie = music21.tie.Tie("start")
    m_gr.insert(0.0, tied_ch)
    p_grace.append([m_pu, m_gr])
    rh_split, _ = _split_single_part_piano(p_grace)
    rh_bars = list(rh_split.getElementsByClass(music21.stream.Measure))
    assert float(rh_bars[0].duration.quarterLength) == 1.0
    assert rh_bars[0].getElementsByClass(music21.note.Note)[0].pitch.name == "G-"
    assert [n.duration.isGrace for n in rh_bars[1].notes] == [True, False]
    split_ch = rh_bars[1].getElementsByClass(music21.chord.Chord)[0]
    assert [n.pitch.name for n in split_ch.notes] == ["D-", "F"]
    assert [n.tie.type if n.tie else None for n in split_ch.notes] == ["start", None]


def test_tuning_key_measure_slice_and_range_fit() -> None:
    assert (
        format_tuning_label(parse_tuning_spec("drop-d", Instrument.GUITAR)) == "D2-A2-D3-G3-B3-E4"
    )
    assert format_tuning_label(parse_tuning_spec("eb", Instrument.GUITAR)).startswith("Eb2-")
    assert format_tuning_label(parse_tuning_spec("5-string", Instrument.BASS)) == "B0-E1-A1-D2-G2"
    assert parse_tuning_spec("D2 A2 D3 G3 A3 D4", Instrument.GUITAR) == (62, 57, 55, 50, 45, 38)
    assert (parse_key_spec("F#m").tonic.name, parse_key_spec("F#m").mode) == ("F#", "minor")
    assert (parse_key_spec("Bb").tonic.name, parse_key_spec("Bb").mode) == ("B-", "major")
    with pytest.raises(ValueError, match="accidentals"):
        parse_key_spec("E#")

    # Slicing measures handles unnumbered (number=0) measures and per-voice dangling ties
    s_unnum = music21.stream.Score()
    p_unnum = music21.stream.Part()
    for pitch in ("C4", "D4", "E4"):
        m_u = music21.stream.Measure()
        v1 = music21.stream.Voice(id="1")
        n1 = music21.note.Note(pitch, quarterLength=4.0)
        n1.tie = music21.tie.Tie("start")
        v1.append(n1)
        v2 = music21.stream.Voice(id="2")
        n2 = music21.note.Note(pitch, quarterLength=4.0)
        n2.tie = music21.tie.Tie("stop")
        v2.append(n2)
        m_u.insert(0, v1)
        m_u.insert(0, v2)
        p_unnum.append(m_u)
    s_unnum.insert(0, p_unnum)
    sliced_unnum = slice_score_measures(s_unnum, 1, 2)
    unnum_bars = list(sliced_unnum.parts[0].getElementsByClass(music21.stream.Measure))
    assert len(unnum_bars) == 2
    assert unnum_bars[0].getElementsByClass(music21.stream.Voice)[1].notes[0].tie is None
    assert unnum_bars[1].getElementsByClass(music21.stream.Voice)[0].notes[0].tie is None

    # Per-note chord ties are also mended at slice boundaries
    s_ch_tie = music21.stream.Score()
    p_ch_tie = music21.stream.Part()
    cm1 = music21.stream.Measure(number=1)
    ch1 = music21.chord.Chord(["C4", "E4"])
    ch1.notes[0].tie = music21.tie.Tie("stop")
    ch1.notes[1].tie = music21.tie.Tie("start")
    cm1.append(ch1)
    cm2 = music21.stream.Measure(number=2)
    ch2 = music21.chord.Chord(["C4", "E4"])
    ch2.notes[0].tie = music21.tie.Tie("start")
    ch2.notes[1].tie = music21.tie.Tie("stop")
    cm2.append(ch2)
    p_ch_tie.append([cm1, cm2])
    s_ch_tie.insert(0, p_ch_tie)
    ch_bars = list(
        slice_score_measures(s_ch_tie, 1, 2).parts[0].getElementsByClass(music21.stream.Measure)
    )
    c0 = ch_bars[0].getElementsByClass(music21.chord.Chord)[0]
    c1 = ch_bars[1].getElementsByClass(music21.chord.Chord)[0]
    assert c0.notes[0].tie is None
    assert c0.notes[1].tie is not None and c0.notes[1].tie.type == "start"
    assert c1.notes[0].tie is None
    assert c1.notes[1].tie is not None and c1.notes[1].tie.type == "stop"

    # Slicing measures carries forward active attributes (including from pickup measure 0)
    s_src = make_concerto_score()
    s_sliced = slice_score_measures(s_src, 2, 2)
    solo_m = list(s_sliced.parts[1].getElementsByClass(music21.stream.Measure))
    assert [m.number for m in solo_m] == [2]
    solo_ts = solo_m[0].getElementsByClass(music21.meter.TimeSignature).first()
    solo_ks = solo_m[0].getElementsByClass(music21.key.KeySignature).first()
    assert solo_ts is not None and solo_ts.ratioString == "4/4"
    assert solo_ks is not None and solo_ks.sharps == 2
    assert isinstance(
        solo_m[0].getElementsByClass(music21.clef.Clef).first(), music21.clef.TenorClef
    )

    s_pickup = music21.stream.Score()
    p_pk = music21.stream.Part()
    m0 = music21.stream.Measure(number=0)
    m0.insert(0, music21.meter.TimeSignature("3/4"))
    m0.insert(0, music21.key.KeySignature(1))
    m0.append(music21.note.Note("D4", quarterLength=1.0))
    m1 = music21.stream.Measure(number=1)
    m1.append(music21.note.Note("G4", quarterLength=3.0))
    p_pk.append([m0, m1])
    s_pickup.insert(0, p_pk)
    pk_sliced = slice_score_measures(s_pickup, 1, 1)
    pk_bars = list(pk_sliced.parts[0].getElementsByClass(music21.stream.Measure))
    assert [m.number for m in pk_bars] == [1]
    pk_ks = pk_bars[0].getElementsByClass(music21.key.KeySignature).first()
    assert pk_ks is not None and pk_ks.sharps == 1

    # Range check warns on out-of-range notes and --fit-range shifts octaves preserving flat spelling
    low_vln = make_part_score(*make_notes(("G2", "A-2", "B-2", "D-3")), measured=True)
    warn_only: list[str] = []
    check_and_fit_range(
        copy.deepcopy(low_vln), Instrument.VIOLIN, fit_range=False, warnings=warn_only
    )
    assert any("4 note(s) outside Violin playable range" in w for w in warn_only)

    warn_fit: list[str] = []
    check_and_fit_range(low_vln, Instrument.VIOLIN, fit_range=True, warnings=warn_fit)
    assert any("Shifted Violin part +12 semitones" in w for w in warn_fit)
    assert [n.pitch.nameWithOctave for n in low_vln.parts[0].recurse().notes] == [
        "G3",
        "A-3",
        "B-3",
        "D-4",
    ]

    # Fretted 8vb octave shift also preserves flat spellings (Db, Gb)
    flat_gtr = make_part_score(*make_notes(("G-2", "D-3")), measured=True)
    gtr_sel = select_and_adapt_parts(flat_gtr, Instrument.GUITAR, is_sounding_pitch_source=True)
    assert [n.pitch.nameWithOctave for n in gtr_sel.score.parts[0].recurse().notes] == [
        "G-3",
        "D-4",
    ]


def test_gp5_gpif_and_ascii_tab_parsers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gp5_chord_path = write_gp5_file(
        tmp_path / "chord_order.gp5",
        chord_beats=(((1, 0), (2, 1), (3, 0), (4, 2), (5, 3)), ((6, 0),), ((6, 2),), ((6, 3),)),
        with_drums=True,
        tuning=(64, 59, 55, 50, 45, 38),
        capo=2,
        with_effects=True,
    )
    insp_gp5 = inspect_digital_score(gp5_chord_path)
    assert insp_gp5.parts[0].tuning == "D2-A2-D3-G3-B3-E4"
    assert insp_gp5.parts[0].capo == 2

    loaded_gp5 = load_digital_score(gp5_chord_path)
    assert len(loaded_gp5.score.parts) == 1
    assert any("Skipped 1 percussion track" in w for w in loaded_gp5.warnings)
    first_chord = next(loaded_gp5.score.parts[0].recurse().getElementsByClass(music21.chord.Chord))
    assert extract_tab_tags(first_chord) == ([5, 4, 3, 2, 1], [3, 2, 0, 1, 0])

    gp5_xml = tmp_path / "gp5_effects.musicxml"
    export_musicxml(loaded_gp5.score, gp5_xml, Instrument.GUITAR)
    xml_txt = gp5_xml.read_text(encoding="utf-8")
    for tag in (
        "<pull-off",
        "<glissando",
        "<bend-alter>2</bend-alter>",
        "<harmonic",
        "P.M.",
        "<repeat",
    ):
        assert tag in xml_txt

    monkeypatch.setattr("transcribe_music.score_utils.find_musescore_executable", lambda: None)
    gp_path = write_gpif_file(tmp_path / "modern.gp")
    loaded_gp = load_digital_score(gp_path)
    assert loaded_gp.backend == "gpif" and len(loaded_gp.score.parts) == 1
    assert any("Skipped 1 percussion track" in w for w in loaded_gp.warnings)
    gp_xml = tmp_path / "gpif_out.musicxml"
    export_musicxml(loaded_gp.score, gp_xml, Instrument.GUITAR)
    gp_txt = gp_xml.read_text(encoding="utf-8")
    assert "<hammer-on" in gp_txt and "<bend-alter>2</bend-alter>" in gp_txt

    # Expat DTD/entity rejection holds for UTF-16 and >4 KiB comment-padded payloads
    for name, doctype, encoding in (
        ("evil.gp", "<!DOCTYPE foo>", "utf-8"),
        ("evil_utf16.gp", "<!DOCTYPE foo>", "utf-16"),
        ("evil_pad.gp", f"<!-- {'x' * 5000} --><!DOCTYPE foo>", "utf-8"),
    ):
        with pytest.raises(ValueError, match="Unsafe XML DTD"):
            load_digital_score(write_gpif_file(tmp_path / name, doctype=doctype, encoding=encoding))

    bad_gp = tmp_path / "legacy_container.gp"
    bad_gp.write_bytes(b"not a zip")
    with pytest.raises(RuntimeError, match="MuseScore"):
        load_digital_score(bad_gp)

    for compressed in (True, False):
        gpx_path = write_gpx_file(tmp_path / f"gp6_{compressed}.gpx", compressed=compressed)
        insp_gpx = inspect_digital_score(gpx_path)
        assert (insp_gpx.format_name, insp_gpx.parts[0].capo) == ("gpx", 2)
        assert insp_gpx.parts[0].tuning == "E2-A2-D3-G3-B3-E4"
        loaded_gpx = load_digital_score(gpx_path)
        assert loaded_gpx.backend == "gpif"
    gpx_xml = tmp_path / "gp6.musicxml"
    export_musicxml(loaded_gpx.score, gpx_xml, Instrument.GUITAR)
    gpx_root = ET.parse(gpx_xml).getroot()
    assert gpx_root.findtext(".//staff-details/capo") == "2"
    assert [s.text for s in gpx_root.findall(".//technical/string")] == ["5", "5", "1"]
    assert [f.text for f in gpx_root.findall(".//technical/fret")] == ["0", "2", "7"]
    assert "<hammer-on" in gpx_xml.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="Unsafe XML DTD"):
        load_digital_score(write_gpx_file(tmp_path / "evil.gpx", doctype="<!DOCTYPE foo>"))

    oversized_gpx = tmp_path / "bomb.gpx"
    oversized_gpx.write_bytes(b"BCFZ\xff\xff\xff\x7f")
    with pytest.raises(ValueError, match="safety limit"):
        load_digital_score(oversized_gpx)

    tab_path = write_ascii_tab_file(tmp_path / "riff.tab")
    loaded_tab = load_digital_score(tab_path)
    assert loaded_tab.backend == "ascii_tab"
    tab_xml = tmp_path / "tab_out.musicxml"
    tab_metrics, tab_warns = export_musicxml(loaded_tab.score, tab_xml, Instrument.GUITAR)
    assert not tab_warns and tab_metrics.note_count == 10
    tab_txt = tab_xml.read_text(encoding="utf-8")
    assert (
        "<hammer-on" in tab_txt
        and "<glissando" in tab_txt
        and "<bend-alter>2</bend-alter>" in tab_txt
    )

    clamped_tab = write_ascii_tab_file(
        tmp_path / "clamped.tab",
        "Time: 4/3\nCapo: 99\ne|--0--|\nB|-----|\nG|-----|\nD|-----|\n",
    )
    assert inspect_digital_score(clamped_tab).parts[0].capo == 24

    not_tab = tmp_path / "readme.txt"
    not_tab.write_text("Just lyrics.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid ASCII guitar tab"):
        load_digital_score(not_tab)


def test_pdf_omr_audiveris_and_guitar_tab_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = write_pdf_file(tmp_path / "two_page.pdf", labels=("Page 1",))

    monkeypatch.setattr(
        "transcribe_music.transcribe.omr_pdf._find_audiveris_executable", lambda: None
    )
    with pytest.raises(RuntimeError, match="Audiveris"):
        run_pdf_omr(
            pdf_path, tmp_path / "w_err", Instrument.CELLO, omr_backend=OmrBackend.AUDIVERIS
        )

    def _fake_audiveris_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        out_dir = Path(cmd[cmd.index("-output") + 1]) / pdf_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        s = music21.stream.Score()
        p = music21.stream.Part()
        m1 = music21.stream.Measure(number=1)
        m1.insert(0, music21.clef.BassClef())
        for pch in ("D3", "F#3", "A3", "D4"):
            m1.append(music21.note.Note(pch, quarterLength=1.0))
        m2 = music21.stream.Measure(number=2)
        m2.insert(0, music21.clef.TenorClef())
        for pch in ("F#4", "G4", "A4", "D4"):
            m2.append(music21.note.Note(pch, quarterLength=1.0))
        p.append(m1)
        p.append(m2)
        s.insert(0, p)
        s.write("mxl", fp=str(out_dir / f"{pdf_path.stem}.mxl"))
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(
        "transcribe_music.transcribe.omr_pdf._find_audiveris_executable",
        lambda: "/usr/local/bin/audiveris",
    )
    monkeypatch.setattr("subprocess.run", _fake_audiveris_run)
    aud_score, aud_backend, aud_warnings = run_pdf_omr(
        pdf_path, tmp_path / "w_aud", Instrument.CELLO
    )
    assert aud_backend == "audiveris" and not aud_warnings
    assert any(
        isinstance(c, music21.clef.TenorClef)
        for c in aud_score.parts[0].recurse().getElementsByClass(music21.clef.Clef)
    )

    def _fake_dual_homr(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        img = next(Path(arg) for arg in cmd if arg.endswith(".png"))
        s = music21.stream.Score()
        p_not = music21.stream.Part(id="Notation")
        p_not.insert(0, music21.clef.Treble8vbClef())
        p_not.append(music21.note.Note("E3", quarterLength=4.0))
        p_not.makeMeasures(inPlace=True)
        p_tab = music21.stream.Part(id="Tab")
        p_tab.insert(0, music21.clef.TabClef())
        p_tab.append(music21.note.Note("C4", quarterLength=4.0))
        p_tab.makeMeasures(inPlace=True)
        s.insert(0, p_not)
        s.insert(0, p_tab)
        s.write("musicxml", fp=str(img.with_suffix(".musicxml")))
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    stub_homr(monkeypatch, _fake_dual_homr)

    omr_score, _, omr_warns = run_pdf_omr(pdf_path, tmp_path / "w_dual", Instrument.GUITAR, dpi=150)
    assert len(omr_score.parts) == 1
    assert any("Filtered out OMR-recognized TAB staff" in w for w in omr_warns)

    def _fake_tab_only_homr(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        img = next(Path(arg) for arg in cmd if arg.endswith(".png"))
        p_tab = music21.stream.Part(id="TabOnly")
        p_tab.insert(0, music21.clef.TabClef())
        p_tab.append(music21.note.Note("E4", quarterLength=4.0))
        p_tab.makeMeasures(inPlace=True)
        music21.stream.Score([p_tab]).write("musicxml", fp=str(img.with_suffix(".musicxml")))
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr("subprocess.run", _fake_tab_only_homr)
    _, _, tab_only_warns = run_pdf_omr(pdf_path, tmp_path / "w_tabonly", Instrument.GUITAR, dpi=150)
    assert any("TAB or unrecognized staves" in w for w in tab_only_warns)

    # _build_homr_command does not pin host Python version for uvx homr
    from transcribe_music.transcribe.omr_pdf import _build_homr_command, stitch_musicxml_pages

    with monkeypatch.context() as mp:
        mp.setattr("shutil.which", lambda name: "/usr/local/bin/uvx" if name == "uvx" else None)
        uvx_cmd = _build_homr_command([tmp_path / "p1.png"])
        assert "--python" not in uvx_cmd and "homr[cpu]==1.0.0" in uvx_cmd

    # stitch_musicxml_pages strips unchanged courtesy key/time sigs and pads late-appearing parts
    p1_xml = tmp_path / "st_p1.musicxml"
    p2_xml = tmp_path / "st_p2.musicxml"
    make_part_score(
        *make_notes(("C4", "D4", "E4", "F4")),
        clef=music21.clef.TrebleClef(),
        time_sig="4/4",
        key_fifths=1,
        measured=True,
    ).write("musicxml", fp=str(p1_xml))
    s_p2 = music21.stream.Score()
    for pitches in (("G4", "A4", "B4", "C5"), ("C3", "D3", "E3", "F3")):
        pt = music21.stream.Part()
        pt.insert(0, music21.clef.TrebleClef())
        pt.insert(0, music21.meter.TimeSignature("4/4"))
        pt.insert(0, music21.key.KeySignature(1))
        for n in make_notes(pitches):
            pt.append(n)
        pt.makeMeasures(inPlace=True)
        s_p2.insert(0, pt)
    s_p2.write("musicxml", fp=str(p2_xml))
    stitched = stitch_musicxml_pages([p1_xml, p2_xml], Instrument.PIANO)
    assert len(stitched.parts) == 2
    p0_m2 = list(stitched.parts[0].getElementsByClass(music21.stream.Measure))[1]
    assert not list(p0_m2.getElementsByClass(music21.key.KeySignature))
    assert not list(p0_m2.getElementsByClass(music21.meter.TimeSignature))
    p1_bars = list(stitched.parts[1].getElementsByClass(music21.stream.Measure))
    assert len(p1_bars) == 2 and len(list(p1_bars[0].notes)) == 0


def test_pdf_omr_overfull_measure_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 8-beat merged OMR bar in 4/4 (plus bar-crossing tied note) recovers under repair_overflows=True
    s_over = music21.stream.Score()
    p_over = music21.stream.Part()
    m1 = music21.stream.Measure(number=1)
    m1.insert(0.0, music21.meter.TimeSignature("4/4"))
    for pitch in ("D3", "E3", "F#3", "G3"):
        m1.append(music21.note.Note(pitch, quarterLength=1.0))
    m2 = music21.stream.Measure(number=2)
    for pitch in ("A3", "B3", "C#4"):
        m2.append(music21.note.Note(pitch, quarterLength=1.0))
    m2.append(music21.note.Note("D4", quarterLength=2.0))  # crosses beat 4 -> 5 boundary
    m2.append(music21.note.Note("A3", quarterLength=3.0))
    p_over.append(m1)
    p_over.append(m2)
    s_over.insert(0, p_over)

    with pytest.raises(ValueError, match="overflows active 4/4 meter"):
        export_musicxml(copy.deepcopy(s_over), tmp_path / "strict_fail.musicxml", Instrument.CELLO)

    repaired_xml = tmp_path / "repaired_omr.musicxml"
    metrics, warns = export_musicxml(
        copy.deepcopy(s_over),
        repaired_xml,
        Instrument.CELLO,
        repair_overflows=True,
    )
    assert metrics.measure_count == 3
    assert any("Repaired overfull measure(s) 2" in w for w in warns)
    ties = ET.parse(repaired_xml).findall(".//note/tie")
    assert {t.get("type") for t in ties} == {"start", "stop"}

    # Late grace note past bar_ql in an overfull measure is clamped safely within the last split bar
    from fractions import Fraction

    from transcribe_music.export.repair import _split_overfull_measure

    m_gr = music21.stream.Measure(number=1)
    m_gr.insert(0.0, music21.meter.TimeSignature("4/4"))
    m_gr.insert(0.0, music21.note.Note("C4", quarterLength=5.0))
    m_gr.insert(9.5, music21.note.Note("D4", quarterLength=0.5).getGrace())
    split_bars = _split_overfull_measure(m_gr, Fraction(4, 1), Fraction(5, 1))
    grace_notes = [n for n in split_bars[-1].recurse().notes if n.duration.isGrace]
    assert len(grace_notes) == 1 and float(grace_notes[0].offset) <= 4.0

    # Pipeline enables repair_overflows ONLY for PDF OMR sources, never digital scores
    m2_notes = "".join(
        f"<note><pitch><step>{s}</step><octave>{o}</octave></pitch><duration>1</duration><type>quarter</type></note>"
        for s, o in (("E", 3), ("F", 3), ("G", 3), ("A", 3), ("B", 3), ("C", 4), ("D", 4), ("E", 4))
    )
    overfull_xml_text = (
        '<?xml version="1.0" encoding="utf-8"?><score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Violoncello</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
        "<time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>F</sign><line>4</line></clef>"
        "</attributes><note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><type>whole</type></note>"
        f'</measure><measure number="2">{m2_notes}</measure></part></score-partwise>'
    )
    digital_overfull = tmp_path / "digital_overfull.musicxml"
    digital_overfull.write_text(overfull_xml_text, encoding="utf-8")
    with pytest.raises(ValueError, match="overflows active 4/4 meter"):
        convert_music(
            digital_overfull,
            Instrument.CELLO,
            output_path=tmp_path / "digital_fail.musicxml",
            config=TranscriptionConfig(instrument=Instrument.CELLO, use_cache=False),
        )

    pdf_path = write_pdf_file(tmp_path / "haydn_omr.pdf", labels=("Page 1",))

    def _fake_overfull_homr(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        img = next(Path(arg) for arg in cmd if arg.endswith(".png"))
        img.with_suffix(".musicxml").write_text(overfull_xml_text, encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    stub_homr(monkeypatch, _fake_overfull_homr)

    pdf_res = convert_music(
        pdf_path,
        Instrument.CELLO,
        output_path=tmp_path / "from_pdf.musicxml",
        config=TranscriptionConfig(instrument=Instrument.CELLO, use_cache=False, pdf_dpi=150),
    )
    assert pdf_res.measure_count == 3
    assert any("Repaired overfull measure(s) 2" in w for w in pdf_res.warnings)


def test_piano_grand_staff_partstaff_export_per_pitch_ties_and_key_inference(
    tmp_path: Path,
) -> None:
    # 2-track piano MIDI exports as a single <part> with <staves>2</staves> preserving RH + LH
    s_pno = music21.stream.Score()
    rh = music21.stream.Part(id="RH")
    rh.partName = "Piano RH"
    rh.insert(0, music21.instrument.Piano())
    for p in ("A-4", "B-4", "C5", "F4"):
        rh.append(music21.note.Note(p, quarterLength=1.0))
    rh.makeMeasures(inPlace=True)
    lh = music21.stream.Part(id="LH")
    lh.partName = "Piano LH"
    lh.insert(0, music21.instrument.Piano())
    for p in ("F2", "C3", "D-3", "C3"):
        lh.append(music21.note.Note(p, quarterLength=1.0))
    lh.makeMeasures(inPlace=True)
    rh.getElementsByClass(music21.stream.Measure)[0].insert(0, music21.key.Key("A-"))
    s_pno.insert(0, rh)
    s_pno.insert(0, lh)
    pno_mid = tmp_path / "two_track_piano.mid"
    s_pno.write("midi", fp=str(pno_mid))

    pno_xml = tmp_path / "grand_staff.musicxml"
    res = convert_music(
        pno_mid,
        Instrument.PIANO,
        output_path=pno_xml,
        config=TranscriptionConfig(instrument=Instrument.PIANO, use_cache=False),
    )
    root = ET.parse(pno_xml).getroot()
    parts = root.findall("part")
    assert len(parts) == 1
    assert parts[0].findtext("./measure[1]/attributes/staves") == "2"
    assert res.note_count == 8
    assert sum(1 for n in parts[0].findall(".//note") if n.findtext("staff") == "1") == 4
    assert sum(1 for n in parts[0].findall(".//note") if n.findtext("staff") == "2") == 4
    pno_alters = {
        (n.findtext("pitch/step"), n.findtext("pitch/alter"))
        for n in parts[0].findall(".//note")
        if n.find("rest") is None
    }
    assert ("A", "-1") in pno_alters and ("G", "1") not in pno_alters

    # Single-track piano split also uses PartStaff and exports as a single 2-staff <part>
    s_split = make_part_score(*make_notes(("C3", "E4", "G3", "C5")), measured=True)
    split_sel = select_and_adapt_parts(s_split, Instrument.PIANO)
    assert all(isinstance(p, music21.stream.PartStaff) for p in split_sel.score.parts)
    split_xml = tmp_path / "split_grand.musicxml"
    export_musicxml(split_sel.score, split_xml, Instrument.PIANO)
    assert len(ET.parse(split_xml).findall("part")) == 1

    # Per-pitch GP tie matching skips mismatched pitches and keeps valid matching pitches tied
    from fractions import Fraction

    from transcribe_music.ingest.guitarpro import (
        _build_gp_score,
        _GpBeatEvent,
        _GpMeasureData,
        _GpNoteSpec,
        _GpTrackData,
    )

    gp_sc, _ = _build_gp_score(
        title="Tie Test",
        composer=None,
        tempo_bpm=None,
        skipped_percussion=0,
        source_name="tie_test.gp5",
        tracks=[
            _GpTrackData(
                part_id="P1",
                name="Guitar",
                gm_program=25,
                open_strings=(64, 59, 55, 50, 45, 40),
                capo_fret=0,
                is_guitar=True,
                measures=(
                    _GpMeasureData(
                        number=1,
                        ts=(4, 4),
                        fifths=0,
                        repeat_start=False,
                        repeat_close=None,
                        voices=(
                            (
                                0,
                                (
                                    _GpBeatEvent(
                                        ql=Fraction(1, 1),
                                        notes=(_GpNoteSpec(60, 2, 1, False),),
                                    ),
                                    _GpBeatEvent(
                                        ql=Fraction(1, 1),
                                        notes=(_GpNoteSpec(59, 2, 0, True),),  # mismatched!
                                    ),
                                    _GpBeatEvent(
                                        ql=Fraction(1, 1),
                                        notes=(
                                            _GpNoteSpec(60, 2, 1, False),
                                            _GpNoteSpec(64, 1, 0, False),
                                        ),
                                    ),
                                    _GpBeatEvent(
                                        ql=Fraction(1, 1),
                                        notes=(
                                            _GpNoteSpec(60, 2, 1, True),  # matching
                                            _GpNoteSpec(65, 1, 1, True),  # mismatched!
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        ],
    )
    gp_notes = list(gp_sc.parts[0].recurse().notes)
    assert gp_notes[0].tie is None and gp_notes[1].tie is None
    assert [n.tie.type if n.tie else None for n in gp_notes[2].notes] == ["start", None]
    assert [n.tie.type if n.tie else None for n in gp_notes[3].notes] == ["stop", None]

    # Key inference & pitch respelling on keyless E-major GP5 (stays 0 on C major)
    e_maj_chords = (
        ((6, 0), (5, 2), (4, 2), (3, 1), (2, 0), (1, 0)),  # E
        ((5, 0), (4, 2), (3, 2), (2, 2), (1, 0)),  # A
        ((5, 2), (4, 1), (3, 2), (2, 0), (1, 2)),  # B7
        ((6, 0), (5, 2), (4, 2), (3, 1), (2, 0), (1, 0)),  # E
    )
    emaj_gp5 = write_gp5_file(tmp_path / "emaj_keyless.gp5", chord_beats=e_maj_chords)
    emaj_xml = tmp_path / "emaj_out.musicxml"
    convert_music(
        emaj_gp5,
        Instrument.GUITAR,
        output_path=emaj_xml,
        config=TranscriptionConfig(instrument=Instrument.GUITAR, use_cache=False),
    )
    emaj_root = ET.parse(emaj_xml).getroot()
    assert int(emaj_root.findtext(".//measure[1]/attributes/key/fifths") or "0") == 4
    alters = {
        (n.findtext("pitch/step"), n.findtext("pitch/alter"))
        for n in emaj_root.findall(".//note")
        if n.find("rest") is None
    }
    assert ("G", "1") in alters and ("A", "-1") not in alters

    # --key on keyless E-major GP5 infers E major first, so --key G shifts +3 (not -5)
    emaj_to_g_xml = tmp_path / "emaj_to_g.musicxml"
    convert_music(
        emaj_gp5,
        Instrument.GUITAR,
        output_path=emaj_to_g_xml,
        config=TranscriptionConfig(instrument=Instrument.GUITAR, target_key="G", use_cache=False),
    )
    emaj_g_root = ET.parse(emaj_to_g_xml).getroot()
    assert int(emaj_g_root.findtext(".//measure[1]/attributes/key/fifths") or "0") == 1
    m1_notes = [n for n in emaj_g_root.findall(".//measure[1]/note") if n.find("rest") is None]
    first_chord = [m1_notes[0]]
    for n in m1_notes[1:]:
        if n.find("chord") is None:
            break
        first_chord.append(n)
    first_chord_pcs = {
        music21.pitch.Pitch(
            f"{n.findtext('pitch/step')}{'-' if n.findtext('pitch/alter') == '-1' else ('#' if n.findtext('pitch/alter') == '1' else '')}{n.findtext('pitch/octave')}"
        ).pitchClass
        for n in first_chord
    }
    assert first_chord_pcs == {7, 11, 2}  # G major triad (E major +3 semitones)

    # True C-major GP5 must remain at fifths=0
    c_maj_chords = (
        ((5, 3), (4, 2), (3, 0), (2, 1), (1, 0)),  # C
        ((6, 1), (5, 3), (4, 3), (3, 2), (2, 1)),  # F
        ((6, 3), (5, 2), (4, 0), (3, 0), (1, 1)),  # G7
        ((5, 3), (4, 2), (3, 0), (2, 1), (1, 0)),  # C
    )
    c_maj_gp5 = write_gp5_file(tmp_path / "cmaj_keyless.gp5", chord_beats=c_maj_chords)
    cmaj_xml = tmp_path / "cmaj_out.musicxml"
    convert_music(
        c_maj_gp5,
        Instrument.GUITAR,
        output_path=cmaj_xml,
        config=TranscriptionConfig(instrument=Instrument.GUITAR, use_cache=False),
    )
    assert int(ET.parse(cmaj_xml).findtext(".//measure[1]/attributes/key/fifths") or "0") == 0
