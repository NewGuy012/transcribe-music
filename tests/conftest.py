"""Shared synthetic score builders and monkeypatch helpers for tests."""

from __future__ import annotations

import struct
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import music21
import pytest


def make_part_score(
    *elements: music21.base.Music21Object,
    title: str | None = None,
    clef: music21.clef.Clef | None = None,
    time_sig: str | None = None,
    key_fifths: int | None = None,
    instrument: music21.instrument.Instrument | None = None,
    measured: bool = False,
) -> music21.stream.Score:
    """Build a single-part Score from music21 elements with optional metadata/notation."""
    score = music21.stream.Score()
    if title is not None:
        score.metadata = music21.metadata.Metadata(title=title)
    part = music21.stream.Part()
    for obj in (
        instrument,
        clef,
        music21.meter.TimeSignature(time_sig) if time_sig is not None else None,
        music21.key.KeySignature(key_fifths) if key_fifths is not None else None,
    ):
        if obj is not None:
            part.insert(0, obj)
    for el in elements:
        part.append(el)
    if measured:
        part.makeMeasures(inPlace=True)
    score.insert(0, part)
    return score


def make_notes(pitches: Sequence[str], ql: float = 1.0) -> list[music21.note.Note]:
    return [music21.note.Note(p, quarterLength=ql) for p in pitches]


def make_simple_cello_score(title: str = "Cello Fixture") -> music21.stream.Score:
    s = make_part_score(
        *make_notes(("D3", "F#3", "A3", "D4")),
        title=title,
        clef=music21.clef.BassClef(),
        time_sig="4/4",
        key_fifths=2,
        instrument=music21.instrument.Violoncello(),
        measured=True,
    )
    s.parts[0].id = "SoloCello"
    s.parts[0].partName = "Solo Violoncello"
    return s


def make_concerto_score() -> music21.stream.Score:
    """Create a 3-part score: Orchestra Strings, Solo Cello (Bass->Tenor), and Tutti Cello."""
    score = music21.stream.Score()
    score.metadata = music21.metadata.Metadata(title="Haydn D Major Sample")

    orch = music21.stream.Part(id="Strings")
    orch.partName = "Orchestra Strings"
    orch.insert(0, music21.instrument.StringInstrument())
    m1_o = music21.stream.Measure(number=1)
    m1_o.insert(0, music21.meter.TimeSignature("4/4"))
    m1_o.insert(0, music21.key.KeySignature(2))
    m1_o.insert(0, music21.chord.Chord(["D4", "F#4", "A4"], quarterLength=4.0))
    m2_o = music21.stream.Measure(number=2)
    m2_o.insert(0, music21.chord.Chord(["A3", "C#4", "E4", "G4"], quarterLength=4.0))
    orch.append([m1_o, m2_o])

    cello = music21.stream.Part(id="SoloCello")
    cello.partName = "Solo Violoncello"
    cello.insert(0, music21.instrument.Violoncello())
    m1_c = music21.stream.Measure(number=1)
    m1_c.insert(0, music21.clef.BassClef())
    m1_c.insert(0, music21.meter.TimeSignature("4/4"))
    m1_c.insert(0, music21.key.KeySignature(2))
    m1_c.insert(0, music21.note.Rest(quarterLength=4.0))
    m2_c = music21.stream.Measure(number=2)
    m2_c.insert(0, music21.clef.TenorClef())
    for n in make_notes(("A3", "C#4", "E4", "A4")):
        m2_c.append(n)
    cello.append([m1_c, m2_c])

    tutti = music21.stream.Part(id="TuttiCello")
    tutti.partName = "Violoncello Tutti"
    tutti.insert(0, music21.instrument.Violoncello())
    for n in make_notes(("D2", "D2", "A2", "D2", "D2", "D2", "A2", "D2")):
        tutti.append(n)
    tutti.makeMeasures(inPlace=True)

    for p in (orch, cello, tutti):
        score.insert(0, p)
    return score


def make_progression_score() -> music21.stream.Score:
    """Build C - Am - F - G 2-staff score for chord & piano tests."""
    s = music21.stream.Score()
    rh, lh = music21.stream.Part(id="RH"), music21.stream.Part(id="LH")
    for rh_notes, lh_bass in (
        (("C4", "E4", "G4", "E4"), "C3"),
        (("A4", "C5", "E5", "C5"), "A2"),
        (("F4", "A4", "C5", "A4"), "F2"),
        (("G4", "B4", "D5", "B4"), "G2"),
    ):
        for n in make_notes(rh_notes):
            rh.append(n)
        lh.append(music21.note.Note(lh_bass, quarterLength=4.0))
    rh.makeMeasures(inPlace=True)
    lh.makeMeasures(inPlace=True)
    s.insert(0, rh)
    s.insert(0, lh)
    return s


def stub_musescore_render(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub MuseScore CLI to write synthetic PDF/PNG/SVG outputs."""
    monkeypatch.setattr(
        "transcribe_music.score_utils.find_musescore_executable", lambda: "/usr/bin/mscore"
    )

    def _fake(cmd: list[str], **_kw: object) -> SimpleNamespace:
        target = Path(cmd[cmd.index("-o") + 1])
        if target.suffix == ".png":
            target.with_name(f"{target.stem}-1.png").write_bytes(b"PNG")
        else:
            target.write_bytes(b"%PDF-1.4")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr("subprocess.run", _fake)


def stub_homr(monkeypatch: pytest.MonkeyPatch, run_fn: Callable[..., SimpleNamespace]) -> None:
    """Force homr OMR backend with a fake subprocess.run callback."""
    monkeypatch.setattr(
        "transcribe_music.transcribe.omr_pdf._find_audiveris_executable", lambda: None
    )
    monkeypatch.setattr(
        "shutil.which", lambda name: "/usr/local/bin/homr" if name == "homr" else None
    )
    monkeypatch.setattr("subprocess.run", run_fn)


def write_mxl_bytes(score: music21.stream.Score, tmp_path: Path) -> bytes:
    out = tmp_path / "_fixture.mxl"
    score.write("mxl", fp=str(out))
    return out.read_bytes()


def write_pdf_file(path: Path, labels: tuple[str, ...] = ("Page 1", "Page 2")) -> Path:
    """Write a minimal valid multi-page PDF without external PDF libraries."""
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(labels)))
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(labels)} >>\nendobj\n".encode(),
    ]
    for idx, label in enumerate(labels):
        pid, cid = 3 + 2 * idx, 4 + 2 * idx
        stream = f"BT /F1 12 Tf 72 720 Td ({label}) Tj ET".encode("latin-1")
        objs.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {cid} 0 R >>\nendobj\n".encode()
        )
        objs.append(
            f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream\nendobj\n"
        )
    buf, offsets = bytearray(b"%PDF-1.4\n"), [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(buf))
    return path


def write_gp5_file(
    path: Path,
    *,
    notes: tuple[tuple[int, int], ...] = ((6, 0), (5, 0), (4, 0), (1, 0)),
    chord_beats: tuple[tuple[tuple[int, int], ...], ...] = (),
    with_drums: bool = False,
    tuning: tuple[int, ...] | None = None,
    capo: int = 0,
    with_effects: bool = False,
) -> Path:
    guitarpro = pytest.importorskip("guitarpro")
    gm = pytest.importorskip("guitarpro.models")

    song = gm.Song(title="GP5 Study", artist="Test Composer", tempo=108)
    gtr = song.tracks[0]
    gtr.name, gtr.channel.instrument, gtr.offset = "Nylon Guitar", 24, capo
    if tuning is not None:
        gtr.strings = [gm.GuitarString(i + 1, val) for i, val in enumerate(tuning)]
    if with_drums:
        drums = gm.Track(song, number=2, name="Drums", isPercussionTrack=True)
        drums.channel.channel = 9
        drums.measures.append(gm.Measure(drums, song.measureHeaders[0]))
        song.tracks.append(drums)
    if with_effects:
        song.measureHeaders[0].isRepeatOpen = True
        song.measureHeaders[0].repeatClose = 2

    v0 = gtr.measures[0].voices[0]
    for b_idx, group in enumerate(list(chord_beats) if chord_beats else [(nf,) for nf in notes]):
        beat = gm.Beat(v0, duration=gm.Duration(value=4), status=gm.BeatStatus.normal)
        for string_num, fret in group:
            note = gm.Note(beat, value=fret, string=string_num, type=gm.NoteType.normal)
            if with_effects and b_idx == 0:
                note.effect.hammer, note.effect.palmMute = True, True
            elif with_effects and b_idx == 1:
                note.effect.slides, note.effect.harmonic = (
                    [gm.SlideType.shiftSlideTo],
                    gm.NaturalHarmonic(),
                )
            elif with_effects and b_idx == 2:
                note.effect.bend = gm.BendEffect(
                    type=gm.BendType.bend,
                    value=100,
                    points=[gm.BendPoint(0, 0), gm.BendPoint(6, 4), gm.BendPoint(12, 4)],
                )
            beat.notes.append(note)
        v0.beats.append(beat)
    guitarpro.write(song, str(path))
    return path


def _gpif_envelope(
    title: str,
    artist: str,
    tempo: int,
    tracks_xml: str,
    body_xml: str,
    *,
    doctype: str = "",
    encoding: str = "utf-8",
) -> bytes:
    return (
        f'<?xml version="1.0" encoding="{encoding}"?>{doctype}<GPIF>'
        f"<Score><Title>{title}</Title><Artist>{artist}</Artist></Score>"
        f"<MasterTrack><Automations><Automation><Type>Tempo</Type><Value>{tempo} 2</Value></Automation></Automations></MasterTrack>"
        f"<Tracks>{tracks_xml}</Tracks>{body_xml}</GPIF>"
    ).encode(encoding)


def write_gpif_file(
    path: Path,
    *,
    tuning_low_to_high: str = "38 45 50 55 59 64",
    capo: int = 2,
    doctype: str = "",
    encoding: str = "utf-8",
) -> Path:
    """Create a synthetic GP7/8 `.gp` archive with `Content/score.gpif`."""
    tracks = (
        '<Track id="0"><Name>Lead Guitar</Name>'
        "<GeneralMidi><Program>27</Program><PrimaryChannel>0</PrimaryChannel></GeneralMidi>"
        f'<Staves><Staff><Properties><Property name="Tuning"><Pitches>{tuning_low_to_high}</Pitches></Property>'
        f'<Property name="CapoFret"><Fret>{capo}</Fret></Property></Properties></Staff></Staves></Track>'
        '<Track id="1"><Name>Drumkit</Name><InstrumentSet><Type>drumKit</Type></InstrumentSet>'
        "<GeneralMidi><Program>0</Program><PrimaryChannel>9</PrimaryChannel></GeneralMidi></Track>"
    )
    body = (
        "<MasterBars><MasterBar><Time>4/4</Time><Key><AccidentalCount>1</AccidentalCount></Key>"
        '<Repeat start="true" end="true" count="2"/><Bars>0 1</Bars></MasterBar></MasterBars>'
        '<Bars><Bar id="0"><Voices>0 -1</Voices></Bar><Bar id="1"><Voices>1 -1</Voices></Bar></Bars>'
        '<Voices><Voice id="0"><Beats>0 1 2</Beats></Voice><Voice id="1"><Beats>3</Beats></Voice></Voices>'
        '<Beats><Beat id="0"><Rhythm ref="0"/><Notes>0 1</Notes></Beat>'
        '<Beat id="1"><Rhythm ref="0"/><Notes>2</Notes></Beat>'
        '<Beat id="2"><Rhythm ref="1"/><Notes>3</Notes></Beat>'
        '<Beat id="3"><Rhythm ref="2"/><Notes></Notes></Beat></Beats>'
        '<Notes><Note id="0"><Properties><Property name="String"><String>0</String></Property>'
        '<Property name="Fret"><Fret>0</Fret></Property><Property name="PalmMuted"><Enable/></Property></Properties></Note>'
        '<Note id="1"><Properties><Property name="String"><String>5</String></Property>'
        '<Property name="Fret"><Fret>3</Fret></Property><Property name="HopOOrigin"><Enable/></Property></Properties></Note>'
        '<Note id="2"><Properties><Property name="String"><String>5</String></Property>'
        '<Property name="Fret"><Fret>5</Fret></Property><Property name="Bended"><Enable/></Property>'
        '<Property name="BendDestinationValue"><Float>100</Float></Property></Properties></Note>'
        '<Note id="3"><Properties><Property name="String"><String>4</String></Property>'
        '<Property name="Fret"><Fret>12</Fret></Property><Property name="Harmonic"><Enable/></Property></Properties></Note></Notes>'
        '<Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm>'
        '<Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm>'
        '<Rhythm id="2"><NoteValue>Whole</NoteValue></Rhythm></Rhythms>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "Content/score.gpif",
            _gpif_envelope(
                "GPIF Study", "GPIF Artist", 112, tracks, body, doctype=doctype, encoding=encoding
            ),
        )
    return path


def _encode_bcfz(bcfs: bytes) -> bytes:
    """Encode BCFS bytes into a valid GP6 BCFZ bitstream exercising literals and LZ copies."""
    bits: list[int] = []
    pos, total = 0, len(bcfs)
    while pos < total:
        if pos > 0 and bcfs[pos] == 0 and bcfs[pos - 1] == 0:
            end = pos
            while end < total and bcfs[end] == 0 and (end - pos) < 127:
                end += 1
            if end - pos >= 3:
                bits.append(1)
                bits.extend((7 >> s) & 1 for s in range(3, -1, -1))
                bits.extend((1 >> i) & 1 for i in range(7))
                bits.extend(((end - pos) >> i) & 1 for i in range(7))
                pos = end
                continue
        chunk = bcfs[pos : pos + 3]
        bits.append(0)
        bits.extend((len(chunk) >> i) & 1 for i in range(2))
        for b in chunk:
            bits.extend((b >> s) & 1 for s in range(7, -1, -1))
        pos += len(chunk)

    payload = bytearray(b"BCFZ" + struct.pack("<I", total))
    for i in range(0, len(bits), 8):
        byte_bits = bits[i : i + 8]
        val = 0
        for bit in byte_bits:
            val = (val << 1) | bit
        payload.append(val << (8 - len(byte_bits)))
    return bytes(payload)


def write_gpx_file(path: Path, *, compressed: bool = True, doctype: str = "") -> Path:
    """Create a synthetic GP6 `.gpx` (BCFZ/BCFS) file."""
    tracks = (
        '<Track id="0"><Name>Steel Guitar</Name>'
        "<GeneralMidi><Program>25</Program><PrimaryChannel>0</PrimaryChannel></GeneralMidi>"
        '<Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>'
        '<Property name="CapoFret"><Fret>2</Fret></Property></Properties></Track>'
    )
    body = (
        "<MasterBars><MasterBar><Time>4/4</Time><Key><AccidentalCount>0</AccidentalCount></Key><Bars>0</Bars></MasterBar></MasterBars>"
        '<Bars><Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar></Bars>'
        '<Voices><Voice id="0"><Beats>0 1 2</Beats></Voice></Voices>'
        '<Beats><Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>'
        '<Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>'
        '<Beat id="2"><Rhythm ref="1"/><Notes>2</Notes></Beat></Beats>'
        '<Notes><Note id="0"><Properties><Property name="String"><String>1</String></Property>'
        '<Property name="Fret"><Fret>0</Fret></Property><Property name="HopoOrigin"><Enable/></Property></Properties></Note>'
        '<Note id="1"><Properties><Property name="String"><String>1</String></Property>'
        '<Property name="Fret"><Fret>2</Fret></Property><Property name="HopoDestination"><Enable/></Property></Properties></Note>'
        '<Note id="2"><Properties><Property name="String"><String>5</String></Property>'
        '<Property name="Fret"><Fret>7</Fret></Property><Property name="HarmonicType"><HType>Natural</HType></Property></Properties></Note></Notes>'
        '<Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm><Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm></Rhythms>'
    )
    gpif_xml = _gpif_envelope("GP6 Study", "GP6 Artist", 100, tracks, body, doctype=doctype)
    sec = 4096
    blocks = [gpif_xml[i : i + sec].ljust(sec, b"\x00") for i in range(0, len(gpif_xml), sec)]
    sec1 = bytearray(sec)
    struct.pack_into("<I", sec1, 0, 2)
    sec1[4:14] = b"score.gpif"
    struct.pack_into("<I", sec1, 0x8C, len(gpif_xml))
    for idx in range(len(blocks)):
        struct.pack_into("<I", sec1, 0x94 + idx * 4, 2 + idx)
    bcfs = b"BCFS" + bytes(sec) + bytes(sec1) + b"".join(blocks)
    path.write_bytes(_encode_bcfz(bcfs) if compressed else bcfs)
    return path


def write_ascii_tab_file(path: Path, content: str | None = None) -> Path:
    default_tab = (
        "Title: Riff Study\nArtist: Tab Author\nTime: 4/4\nCapo: 2\n\n"
        "e|---0---3h5---7\\5---12b--|\nB|---1--------------------|\n"
        "G|---0--------------------|\nD|---2--------------------|\n"
        "A|---3--------------------|\nE|------------------------|\n"
    )
    path.write_text(content if content is not None else default_tab, encoding="utf-8")
    return path
