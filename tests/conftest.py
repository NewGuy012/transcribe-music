"""Shared synthetic score builders and helpers for tests."""

from __future__ import annotations

import struct
import zipfile
from collections.abc import Sequence
from pathlib import Path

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
    if instrument is not None:
        part.insert(0, instrument)
    if clef is not None:
        part.insert(0, clef)
    if time_sig is not None:
        part.insert(0, music21.meter.TimeSignature(time_sig))
    if key_fifths is not None:
        part.insert(0, music21.key.KeySignature(key_fifths))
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
    """Create a multi-part score with Orchestra Strings and Solo Cello (Bass->Tenor clef)."""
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
    orch.append(m1_o)
    orch.append(m2_o)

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
    for p in ("A3", "C#4", "E4", "A4"):
        m2_c.append(music21.note.Note(p, quarterLength=1.0))
    cello.append(m1_c)
    cello.append(m2_c)

    tutti = music21.stream.Part(id="TuttiCello")
    tutti.partName = "Violoncello Tutti"
    tutti.insert(0, music21.instrument.Violoncello())
    for p in ("D2", "D2", "A2", "D2", "D2", "D2", "A2", "D2"):
        tutti.append(music21.note.Note(p, quarterLength=1.0))
    tutti.makeMeasures(inPlace=True)

    score.insert(0, orch)
    score.insert(0, cello)
    score.insert(0, tutti)
    return score


def make_progression_score() -> music21.stream.Score:
    """Build C - Am - F - G 2-staff score for chord & piano tests."""
    s = music21.stream.Score()
    rh = music21.stream.Part(id="RH")
    lh = music21.stream.Part(id="LH")
    for rh_notes, lh_bass in (
        (["C4", "E4", "G4", "E4"], "C3"),
        (["A4", "C5", "E5", "C5"], "A2"),
        (["F4", "A4", "C5", "A4"], "F2"),
        (["G4", "B4", "D5", "B4"], "G2"),
    ):
        for p in rh_notes:
            rh.append(music21.note.Note(p, quarterLength=1.0))
        lh.append(music21.note.Note(lh_bass, quarterLength=4.0))
    rh.makeMeasures(inPlace=True)
    lh.makeMeasures(inPlace=True)
    s.insert(0, rh)
    s.insert(0, lh)
    return s


def write_mxl_bytes(score: music21.stream.Score, tmp_path: Path) -> bytes:
    out = tmp_path / "_fixture.mxl"
    score.write("mxl", fp=str(out))
    return out.read_bytes()


def write_pdf_file(path: Path, labels: tuple[str, ...] = ("Page 1", "Page 2")) -> Path:
    """Write a minimal valid multi-page PDF without requiring external PDF libraries."""
    page_ids = [3 + 2 * i for i in range(len(labels))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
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
            f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream\nendobj\n"
        )
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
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
    gtr_track = song.tracks[0]
    gtr_track.name = "Nylon Guitar"
    gtr_track.channel.instrument = 24
    gtr_track.offset = capo
    if tuning is not None:
        gtr_track.strings = [gm.GuitarString(i + 1, val) for i, val in enumerate(tuning)]
    if with_drums:
        drum_track = gm.Track(song, number=2, name="Drums", isPercussionTrack=True)
        drum_track.channel.channel = 9
        drum_track.measures.append(gm.Measure(drum_track, song.measureHeaders[0]))
        song.tracks.append(drum_track)

    if with_effects:
        song.measureHeaders[0].isRepeatOpen = True
        song.measureHeaders[0].repeatClose = 2

    v0 = gtr_track.measures[0].voices[0]
    beat_groups = list(chord_beats) if chord_beats else [(nf,) for nf in notes]
    for b_idx, group in enumerate(beat_groups):
        beat = gm.Beat(v0, duration=gm.Duration(value=4), status=gm.BeatStatus.normal)
        for string_num, fret in group:
            note = gm.Note(beat, value=fret, string=string_num, type=gm.NoteType.normal)
            if with_effects:
                if b_idx == 0:
                    note.effect.hammer = True
                    note.effect.palmMute = True
                elif b_idx == 1:
                    note.effect.slides = [gm.SlideType.shiftSlideTo]
                    note.effect.harmonic = gm.NaturalHarmonic()
                elif b_idx == 2:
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
    *,
    title: str,
    artist: str,
    tempo: int,
    tracks_xml: str,
    body_xml: str,
    doctype: str = "",
    encoding: str = "utf-8",
) -> str:
    return (
        f'<?xml version="1.0" encoding="{encoding}"?>{doctype}<GPIF>'
        f"<Score><Title>{title}</Title><Artist>{artist}</Artist></Score>"
        f"<MasterTrack><Automations><Automation><Type>Tempo</Type><Value>{tempo} 2</Value></Automation></Automations></MasterTrack>"
        f"<Tracks>{tracks_xml}</Tracks>{body_xml}</GPIF>"
    )


def write_gpif_file(
    path: Path,
    *,
    title: str = "GPIF Study",
    artist: str = "GPIF Artist",
    tuning_low_to_high: str = "38 45 50 55 59 64",
    capo: int = 2,
    doctype: str = "",
    encoding: str = "utf-8",
) -> Path:
    """Create a synthetic Guitar Pro 7/8 `.gp` archive with `Content/score.gpif`."""
    tracks_xml = (
        '<Track id="0"><Name>Lead Guitar</Name>'
        "<GeneralMidi><Program>27</Program><PrimaryChannel>0</PrimaryChannel></GeneralMidi>"
        f'<Staves><Staff><Properties><Property name="Tuning"><Pitches>{tuning_low_to_high}</Pitches></Property>'
        f'<Property name="CapoFret"><Fret>{capo}</Fret></Property></Properties></Staff></Staves></Track>'
        '<Track id="1"><Name>Drumkit</Name><InstrumentSet><Type>drumKit</Type></InstrumentSet>'
        "<GeneralMidi><Program>0</Program><PrimaryChannel>9</PrimaryChannel></GeneralMidi></Track>"
    )
    body_xml = (
        '<MasterBars><MasterBar><Time>4/4</Time><Key><AccidentalCount>1</AccidentalCount></Key>'
        '<Repeat start="true" end="true" count="2"/><Bars>0 1</Bars></MasterBar></MasterBars>'
        '<Bars><Bar id="0"><Voices>0 -1</Voices></Bar><Bar id="1"><Voices>1 -1</Voices></Bar></Bars>'
        '<Voices><Voice id="0"><Beats>0 1 2</Beats></Voice><Voice id="1"><Beats>3</Beats></Voice></Voices>'
        '<Beats><Beat id="0"><Rhythm ref="0"/><Notes>0 1</Notes></Beat>'
        '<Beat id="1"><Rhythm ref="0"/><Notes>2</Notes></Beat>'
        '<Beat id="2"><Rhythm ref="1"/><Notes>3</Notes></Beat>'
        '<Beat id="3"><Rhythm ref="2"/><Notes></Notes></Beat></Beats>'
        "<Notes>"
        '<Note id="0"><Properties><Property name="String"><String>0</String></Property>'
        '<Property name="Fret"><Fret>0</Fret></Property><Property name="PalmMuted"><Enable/></Property></Properties></Note>'
        '<Note id="1"><Properties><Property name="String"><String>5</String></Property>'
        '<Property name="Fret"><Fret>3</Fret></Property><Property name="HopOOrigin"><Enable/></Property></Properties></Note>'
        '<Note id="2"><Properties><Property name="String"><String>5</String></Property>'
        '<Property name="Fret"><Fret>5</Fret></Property><Property name="Bended"><Enable/></Property>'
        '<Property name="BendDestinationValue"><Float>100</Float></Property></Properties></Note>'
        '<Note id="3"><Properties><Property name="String"><String>4</String></Property>'
        '<Property name="Fret"><Fret>12</Fret></Property><Property name="Harmonic"><Enable/></Property></Properties></Note>'
        "</Notes>"
        '<Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm>'
        '<Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm>'
        '<Rhythm id="2"><NoteValue>Whole</NoteValue></Rhythm></Rhythms>'
    )
    gpif_bytes = _gpif_envelope(
        title=title,
        artist=artist,
        tempo=112,
        tracks_xml=tracks_xml,
        body_xml=body_xml,
        doctype=doctype,
        encoding=encoding,
    ).encode(encoding)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Content/score.gpif", gpif_bytes)
    return path


def _encode_bcfz_literal_and_lz(bcfs: bytes) -> bytes:
    """Encode a BCFS payload into a valid GP6 BCFZ bitstream exercising both literals and LZ copies."""
    bits: list[int] = []

    def _push_bits(val: int, count: int) -> None:
        for shift in range(count - 1, -1, -1):
            bits.append((val >> shift) & 1)

    def _push_bits_rev(val: int, count: int) -> None:
        for idx in range(count):
            bits.append((val >> idx) & 1)

    pos = 0
    total = len(bcfs)
    while pos < total:
        # Use a back-reference for zero runs to exercise the LZ decoder branch.
        if pos > 0 and bcfs[pos] == 0 and bcfs[pos - 1] == 0:
            run_end = pos
            while run_end < total and bcfs[run_end] == 0 and (run_end - pos) < 127:
                run_end += 1
            run_len = run_end - pos
            if run_len >= 3:
                bits.append(1)
                _push_bits(7, 4)
                _push_bits_rev(1, 7)
                _push_bits_rev(run_len, 7)
                pos = run_end
                continue
        chunk = bcfs[pos : pos + 3]
        bits.append(0)
        _push_bits_rev(len(chunk), 2)
        for byte_val in chunk:
            _push_bits(byte_val, 8)
        pos += len(chunk)

    payload = bytearray(b"BCFZ" + struct.pack("<I", total))
    cur = 0
    for idx, bit in enumerate(bits):
        cur = (cur << 1) | bit
        if (idx + 1) % 8 == 0:
            payload.append(cur)
            cur = 0
    if len(bits) % 8:
        payload.append(cur << (8 - (len(bits) % 8)))
    return bytes(payload)


def write_gpx_file(
    path: Path,
    *,
    title: str = "GP6 Study",
    artist: str = "GP6 Artist",
    tuning_low_to_high: str = "40 45 50 55 59 64",
    capo: int = 2,
    compressed: bool = True,
    doctype: str = "",
) -> Path:
    """Create a synthetic Guitar Pro 6 `.gpx` (BCFZ/BCFS) file with GP6 `<Track><Properties>`."""
    tracks_xml = (
        '<Track id="0"><Name>Steel Guitar</Name>'
        "<GeneralMidi><Program>25</Program><PrimaryChannel>0</PrimaryChannel></GeneralMidi>"
        f'<Properties><Property name="Tuning"><Pitches>{tuning_low_to_high}</Pitches></Property>'
        f'<Property name="CapoFret"><Fret>{capo}</Fret></Property></Properties></Track>'
    )
    body_xml = (
        '<MasterBars><MasterBar><Time>4/4</Time><Key><AccidentalCount>0</AccidentalCount></Key>'
        "<Bars>0</Bars></MasterBar></MasterBars>"
        '<Bars><Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar></Bars>'
        '<Voices><Voice id="0"><Beats>0 1 2</Beats></Voice></Voices>'
        '<Beats><Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>'
        '<Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>'
        '<Beat id="2"><Rhythm ref="1"/><Notes>2</Notes></Beat></Beats>'
        "<Notes>"
        '<Note id="0"><Properties><Property name="String"><String>1</String></Property>'
        '<Property name="Fret"><Fret>0</Fret></Property><Property name="HopoOrigin"><Enable/></Property></Properties></Note>'
        '<Note id="1"><Properties><Property name="String"><String>1</String></Property>'
        '<Property name="Fret"><Fret>2</Fret></Property><Property name="HopoDestination"><Enable/></Property></Properties></Note>'
        '<Note id="2"><Properties><Property name="String"><String>5</String></Property>'
        '<Property name="Fret"><Fret>7</Fret></Property>'
        '<Property name="HarmonicType"><HType>Natural</HType></Property></Properties></Note>'
        "</Notes>"
        '<Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm>'
        '<Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm></Rhythms>'
    )
    gpif_xml = _gpif_envelope(
        title=title, artist=artist, tempo=100, tracks_xml=tracks_xml, body_xml=body_xml, doctype=doctype
    ).encode()

    sector = 4096
    data_blocks = [gpif_xml[i : i + sector].ljust(sector, b"\x00") for i in range(0, len(gpif_xml), sector)]
    sec0 = bytearray(sector)
    sec1 = bytearray(sector)
    struct.pack_into("<I", sec1, 0, 2)
    sec1[4 : 4 + len(b"score.gpif")] = b"score.gpif"
    struct.pack_into("<I", sec1, 0x8C, len(gpif_xml))
    for idx in range(len(data_blocks)):
        struct.pack_into("<I", sec1, 0x94 + idx * 4, 2 + idx)

    bcfs = b"BCFS" + bytes(sec0) + bytes(sec1) + b"".join(data_blocks)
    path.write_bytes(_encode_bcfz_literal_and_lz(bcfs) if compressed else bcfs)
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
