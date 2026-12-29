"""End-to-end integration tests across digital formats, PDF fallback, CLI, and SQLite cache."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

import music21
import pytest
from conftest import (
    make_concerto_score,
    make_notes,
    make_part_score,
    stub_homr,
    stub_musescore_render,
    write_ascii_tab_file,
    write_gp5_file,
    write_gpif_file,
    write_pdf_file,
)

from transcribe_music import (
    ChordWindowMode,
    GuitarStaffMode,
    Instrument,
    RenderFormat,
    TranscriptionConfig,
    convert_music,
    inspect_score,
)
from transcribe_music.cli import main
from transcribe_music.storage.catalog import CatalogStore


def test_end_to_end_mxl_concerto_cache_and_pdf_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mxl_path = tmp_path / "haydn_sample.mxl"
    make_concerto_score().write("mxl", fp=str(mxl_path))
    assert len(inspect_score(mxl_path).parts) == 3

    out_xml = tmp_path / "haydn_cello.musicxml"
    cfg = TranscriptionConfig(instrument=Instrument.CELLO, cache_dir=tmp_path / ".cache")
    res1 = convert_music(mxl_path, Instrument.CELLO, output_path=out_xml, config=cfg)
    assert res1.cached is False
    assert res1.backend == "musicxml"
    assert res1.selected_part == "2: Solo Violoncello"
    assert (res1.note_count, res1.chord_count, res1.fingering_count) == (4, 2, 4)

    root = ET.parse(out_xml).getroot()
    assert [c.findtext("sign") for c in root.findall(".//attributes/clef")] == ["F", "C"]
    assert [h.findtext("root/root-step") for h in root.findall(".//harmony")] == ["D", "A"]

    out_xml.unlink()
    mxl_copy = tmp_path / "haydn_sample_copy.mxl"
    mxl_copy.write_bytes(mxl_path.read_bytes())
    out_xml_2 = tmp_path / "haydn_cello_cached.musicxml"
    res2 = convert_music(mxl_copy, Instrument.CELLO, output_path=out_xml_2, config=cfg)
    assert res2.cached is True and res2.job_hash == res1.job_hash and out_xml_2.exists()
    assert res2.source_ref == str(mxl_copy)

    pdf_path = write_pdf_file(tmp_path / "guitar_piece.pdf")

    def _fake_homr(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        for idx, img in enumerate(Path(arg) for arg in cmd if arg.endswith(".png")):
            pitches = ("C4", "E4", "G4", "C5") if idx == 0 else ("G3", "B3", "D4", "G4")
            make_part_score(
                *make_notes(pitches), clef=music21.clef.Treble8vbClef(), measured=True
            ).write("musicxml", fp=str(img.with_suffix(".musicxml")))
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    stub_homr(monkeypatch, _fake_homr)

    pdf_out = tmp_path / "guitar_pdf.musicxml"
    res_pdf = convert_music(
        pdf_path,
        Instrument.GUITAR,
        output_path=pdf_out,
        config=TranscriptionConfig(instrument=Instrument.GUITAR, use_cache=False, pdf_dpi=150),
    )
    assert res_pdf.backend == "homr" and res_pdf.note_count == 8
    assert len(ET.parse(pdf_out).findall(".//technical/fret")) == 8


def test_end_to_end_guitar_staff_modes_and_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gp5_path = write_gp5_file(
        tmp_path / "dropd.gp5",
        notes=((6, 0), (6, 3), (6, 5), (6, 7)),
        tuning=(64, 59, 55, 50, 45, 38),
        capo=2,
    )
    cache_dir = tmp_path / ".gtr_cache"

    res_not = convert_music(
        gp5_path,
        Instrument.GUITAR,
        output_path=tmp_path / "dropd_not.musicxml",
        config=TranscriptionConfig(
            instrument=Instrument.GUITAR, guitar_staff=GuitarStaffMode.NOTATION, cache_dir=cache_dir
        ),
    )
    res_tab = convert_music(
        gp5_path,
        Instrument.GUITAR,
        output_path=tmp_path / "dropd_tab.musicxml",
        config=TranscriptionConfig(
            instrument=Instrument.GUITAR, guitar_staff=GuitarStaffMode.TAB, cache_dir=cache_dir
        ),
    )
    res_both = convert_music(
        gp5_path,
        Instrument.GUITAR,
        output_path=tmp_path / "dropd_both.musicxml",
        config=TranscriptionConfig(
            instrument=Instrument.GUITAR, guitar_staff=GuitarStaffMode.BOTH, cache_dir=cache_dir
        ),
    )

    assert len({res_not.job_hash, res_tab.job_hash, res_both.job_hash}) == 3
    assert res_not.note_count == res_tab.note_count == res_both.note_count == 4
    assert res_not.fingering_count == res_both.fingering_count == 4

    root_not = ET.parse(res_not.musicxml_path).getroot()
    assert [s.text for s in root_not.findall(".//technical/string")] == ["6", "6", "6", "6"]
    assert [f.text for f in root_not.findall(".//technical/fret")] == ["0", "3", "5", "7"]
    assert root_not.find(".//attributes/staff-details/staff-lines") is None
    assert root_not.findtext(".//staff-details/capo") == "2"
    assert root_not.findtext(".//staff-details/staff-tuning[@line='1']/tuning-step") == "D"

    root_tab = ET.parse(res_tab.musicxml_path).getroot()
    assert root_tab.findtext(".//attributes/clef/sign") == "TAB"
    assert root_tab.find(".//attributes/transpose") is None
    assert root_tab.findtext(".//measure[@number='1']/note[1]/pitch/octave") == "2"

    root_both = ET.parse(res_both.musicxml_path).getroot()
    assert root_both.findtext(".//attributes/staves") == "2"
    assert root_both.findtext(".//staff-details[@number='2']/capo") == "2"
    staff1_notes = [n for n in root_both.findall(".//note") if n.findtext("staff") == "1"]
    staff2_notes = [n for n in root_both.findall(".//note") if n.findtext("staff") == "2"]
    assert len(staff1_notes) == len(staff2_notes) == 4
    assert all(n.find("notations/technical/fingering") is not None for n in staff1_notes)
    assert all(n.find("notations/technical/string") is None for n in staff1_notes)
    assert all(n.findtext("voice") == "1" for n in staff1_notes)
    assert all(n.find("notations/technical/string") is not None for n in staff2_notes)
    assert all(n.find("notations/technical/fingering") is None for n in staff2_notes)
    assert all(n.findtext("voice") == "5" for n in staff2_notes)

    monkeypatch.setattr("transcribe_music.score_utils.find_musescore_executable", lambda: None)
    gp_path = write_gpif_file(tmp_path / "lead.gp")
    tab_path = write_ascii_tab_file(tmp_path / "riff.tab")

    assert main(["inspect", str(gp_path)]) == 0
    assert "D2-A2-D3-G3-B3-E4" in capsys.readouterr().out

    nocache_out = tmp_path / "nocache.musicxml"
    assert (
        main(
            [
                "convert",
                str(tab_path),
                "-i",
                "guitar",
                "--guitar-staff",
                "both",
                "--recompute-tab",
                "--no-cache",
                "--cache-dir",
                str(cache_dir),
                "-o",
                str(nocache_out),
            ]
        )
        == 0
    )
    assert ET.parse(nocache_out).findtext(".//attributes/staves") == "2"

    assert main(["cache", "list", "--cache-dir", str(cache_dir)]) == 0
    assert "guitar" in capsys.readouterr().out
    assert len(CatalogStore(cache_dir).list_recent_jobs()) == 3

    assert main(["cache", "clear", "--cache-dir", str(cache_dir)]) == 0
    assert "Cleared 3 job records" in capsys.readouterr().out


def test_end_to_end_viola_bass_mxl_transpose_and_pipeline_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Bass Guitar 4-line TAB + Bass 8vb BOTH staff + .mxl export + mocked PDF render
    bass_mid = tmp_path / "bass_line.mid"
    make_part_score(
        *make_notes(("E1", "G1", "A1", "B1", "D2", "E2", "G2", "E1")),
        instrument=music21.instrument.ElectricBass(),
        measured=True,
    ).write("midi", fp=str(bass_mid))

    stub_musescore_render(monkeypatch)
    bass_mxl = tmp_path / "bass_both.mxl"
    res_bass = convert_music(
        bass_mid,
        Instrument.BASS,
        output_path=bass_mxl,
        config=TranscriptionConfig(
            instrument=Instrument.BASS,
            guitar_staff=GuitarStaffMode.BOTH,
            chord_window_mode=ChordWindowMode.BAR,
            render_format=RenderFormat.PDF,
            cache_dir=tmp_path / ".cache_new",
        ),
    )
    assert res_bass.musicxml_path == bass_mxl and bass_mxl.is_file()
    assert res_bass.rendered_path == tmp_path / "bass_both.pdf" and res_bass.rendered_path.is_file()

    with zipfile.ZipFile(bass_mxl) as zf:
        bass_root = ET.fromstring(zf.read("score.musicxml"))
    assert bass_root.findtext(".//attributes/staves") == "2"
    assert bass_root.findtext(".//attributes/clef[@number='1']/sign") == "F"
    assert bass_root.findtext(".//attributes/clef[@number='1']/clef-octave-change") == "-1"
    assert bass_root.findtext(".//attributes/staff-details[@number='2']/staff-lines") == "4"
    assert (
        next(
            n.findtext("notations/technical/string")
            for n in bass_root.findall(".//note")
            if n.findtext("staff") == "2"
        )
        == "4"
    )

    # Viola + --measures + --key transposition from C major to G major
    src_xml = tmp_path / "viola_src.musicxml"
    make_part_score(
        *make_notes(("C3", "D3", "E3", "F3", "G3", "A3", "B3", "C4")),
        key_fifths=0,
        time_sig="4/4",
        clef=music21.clef.AltoClef(),
        measured=True,
    ).write("musicxml", fp=str(src_xml))
    vla_out = tmp_path / "viola_m2_g.musicxml"
    res_vla = convert_music(
        src_xml,
        Instrument.VIOLA,
        output_path=vla_out,
        config=TranscriptionConfig(
            instrument=Instrument.VIOLA, measures=(2, 2), target_key="G", use_cache=False
        ),
    )
    assert res_vla.measure_count == 1 and res_vla.note_count == 4
    vla_root = ET.parse(vla_out).getroot()
    assert (
        vla_root.findtext(".//measure[1]/attributes/clef/sign"),
        vla_root.findtext(".//measure[1]/attributes/clef/line"),
    ) == ("C", "3")
    assert vla_root.findtext(".//measure[1]/attributes/key/fifths") == "1"
    assert [n.findtext("pitch/step") for n in vla_root.findall(".//note")] == ["D", "E", "F", "G"]

    # Mid-piece clef handling in Guitar TAB (removed) vs BOTH (scoped to staff 1)
    midclef_xml = tmp_path / "midclef.musicxml"
    p_mc = music21.stream.Part()
    m1, m2 = music21.stream.Measure(number=1), music21.stream.Measure(number=2)
    m1.insert(0, music21.clef.Treble8vbClef())
    m1.insert(0, music21.meter.TimeSignature("4/4"))
    m1.append(music21.note.Note("E3", quarterLength=4.0))
    m2.insert(0, music21.clef.BassClef())
    m2.append(music21.note.Note("E3", quarterLength=4.0))
    p_mc.append([m1, m2])
    music21.stream.Score([p_mc]).write("musicxml", fp=str(midclef_xml))

    tab_mc = tmp_path / "midclef_tab.musicxml"
    convert_music(
        midclef_xml,
        Instrument.GUITAR,
        output_path=tab_mc,
        config=TranscriptionConfig(
            instrument=Instrument.GUITAR, guitar_staff=GuitarStaffMode.TAB, use_cache=False
        ),
    )
    assert not ET.parse(tab_mc).findall(".//measure[@number='2']/attributes/clef")
    both_mc = tmp_path / "midclef_both.musicxml"
    convert_music(
        midclef_xml,
        Instrument.GUITAR,
        output_path=both_mc,
        config=TranscriptionConfig(
            instrument=Instrument.GUITAR, guitar_staff=GuitarStaffMode.BOTH, use_cache=False
        ),
    )
    clef_el = ET.parse(both_mc).find(".//measure[@number='2']/attributes/clef")
    assert clef_el is not None and clef_el.attrib.get("number") == "1"

    # Guitar --tuning drop-d + --capo auto + --transpose 2 on GP5 recomputes TAB cleanly
    gp5_in = write_gp5_file(tmp_path / "capo_study.gp5", notes=((5, 0), (5, 2), (4, 0), (3, 0)))
    gtr_out = tmp_path / "gtr_recomp.musicxml"
    res_gtr = convert_music(
        gp5_in,
        Instrument.GUITAR,
        output_path=gtr_out,
        config=TranscriptionConfig(
            instrument=Instrument.GUITAR,
            tuning="drop-d",
            capo="auto",
            transpose_semitones=2,
            use_cache=False,
        ),
    )
    assert res_gtr.selected_capo is not None
    assert ET.parse(gtr_out).findtext(".//staff-details/staff-tuning[@line='1']/tuning-step") == "D"

    # Enharmonic --key Db on C# major score respells signature and pitches to flats
    cs_xml = tmp_path / "csharp.musicxml"
    p_cs = make_part_score(
        *make_notes(("C#4", "E#4", "G#4", "C#5")),
        key_fifths=7,
        time_sig="4/4",
        clef=music21.clef.TrebleClef(),
        measured=True,
    )
    p_cs.write("musicxml", fp=str(cs_xml))
    db_out = tmp_path / "db_respell.musicxml"
    convert_music(
        cs_xml,
        Instrument.VIOLIN,
        output_path=db_out,
        config=TranscriptionConfig(instrument=Instrument.VIOLIN, target_key="Db", use_cache=False),
    )
    db_root = ET.parse(db_out).getroot()
    assert db_root.findtext(".//measure[1]/attributes/key/fifths") == "-5"
    assert [n.findtext("pitch/step") for n in db_root.findall(".//note")] == ["D", "F", "A", "D"]


def test_cli_v030_flags_json_and_staff_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gp5_in = write_gp5_file(tmp_path / "bass_or_gtr.gp5", notes=((6, 2), (6, 4), (5, 2), (4, 2)))
    assert main(["inspect", str(gp5_in), "--json"]) == 0
    insp_payload = json.loads(capsys.readouterr().out)
    assert insp_payload["format_name"] == "gp5" and len(insp_payload["parts"]) == 1

    stub_musescore_render(monkeypatch)
    out_mxl = tmp_path / "cli_v03.mxl"
    assert (
        main(
            [
                "convert",
                str(gp5_in),
                "-i",
                "guitar",
                "--staff-mode",
                "both",
                "--tuning",
                "drop-d",
                "--capo",
                "auto",
                "--chord-window",
                "bar",
                "--repeat-bar-chords",
                "--measures",
                "1",
                "--key",
                "D",
                "--fit-range",
                "--render",
                "pdf",
                "--json",
                "--no-cache",
                "-o",
                str(out_mxl),
            ]
        )
        == 0
    )
    conv_payload = json.loads(capsys.readouterr().out)
    assert conv_payload["musicxml_path"] == str(out_mxl)
    assert conv_payload["rendered_path"] == str(out_mxl.with_suffix(".pdf"))
    assert conv_payload["selected_capo"] is not None
    assert Path(conv_payload["rendered_path"]).is_file()

    auto_xml = tmp_path / "cli_auto.musicxml"
    assert (
        main(
            [
                "convert",
                str(gp5_in),
                "-i",
                "guitar",
                "--chord-window",
                "auto",
                "--repeat-bar-chords",
                "--no-cache",
                "-o",
                str(auto_xml),
            ]
        )
        == 0
    )
    assert ET.parse(auto_xml).getroot().tag == "score-partwise"

    with pytest.raises(SystemExit):
        main(["convert", str(gp5_in), "-i", "guitar", "--measures", "5-2"])
    with pytest.raises(SystemExit):
        main(["convert", str(gp5_in), "-i", "guitar", "--chord-window", "invalid"])
