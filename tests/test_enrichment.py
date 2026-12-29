"""Tests for symbolic chord recognition, preservation flags, and all instrument fingering solvers."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import music21
from conftest import make_notes, make_part_score, make_progression_score

from transcribe_music.cli import main
from transcribe_music.enrich.chords import annotate_chords
from transcribe_music.enrich.fingering import apply_fingering_with_meta
from transcribe_music.export.musicxml import export_musicxml
from transcribe_music.models import ChordWindowMode, GuitarStaffMode, Instrument
from transcribe_music.score_utils import build_fretted_element, extract_tab_tags
from transcribe_music.theory import GuitarTrackMeta, set_guitar_track_meta


def test_chord_recognition_viterbi_and_ensemble_reference(tmp_path: Path) -> None:
    score = make_progression_score()
    annotate_chords(score, window_beats=4.0)

    out_xml = tmp_path / "chords.musicxml"
    metrics, warnings = export_musicxml(score, out_xml, Instrument.PIANO)
    assert not warnings
    assert metrics.chord_count == 4
    root = ET.parse(out_xml).getroot()
    assert [h.findtext("root/root-step") for h in root.findall(".//harmony")] == [
        "C",
        "A",
        "F",
        "G",
    ]
    assert [h.findtext("kind") for h in root.findall(".//harmony")] == [
        "major",
        "minor",
        "major",
        "major",
    ]

    full_score = make_progression_score()
    solo = music21.stream.Part(id="Cello")
    for _ in range(2):
        solo.append(music21.note.Rest(quarterLength=4.0))
    solo.append(music21.note.Note("F3", quarterLength=4.0))
    solo.append(music21.note.Note("G3", quarterLength=4.0))
    solo.makeMeasures(inPlace=True)
    full_score.insert(0, solo)

    solo_only = music21.stream.Score([solo])
    annotate_chords(solo_only, harmonic_reference_score=full_score, window_beats=4.0)
    solo_xml = tmp_path / "solo_chords.musicxml"
    solo_metrics, solo_warnings = export_musicxml(solo_only, solo_xml, Instrument.CELLO)
    assert not solo_warnings
    assert solo_metrics.chord_count == 4
    solo_root = ET.parse(solo_xml).getroot()
    assert [h.findtext("root/root-step") for h in solo_root.findall(".//harmony")] == [
        "C",
        "A",
        "F",
        "G",
    ]
    assert not solo_root.findall(".//harmony/offset")

    custom_m = music21.stream.Measure(number=1)
    custom_m.insert(0.0, music21.harmony.ChordSymbol("Dmaj7"))
    custom_m.insert(0.0, music21.note.Note("D3", quarterLength=4.0))
    custom = music21.stream.Score([music21.stream.Part([custom_m])])
    annotate_chords(custom, preserve_existing=True)
    assert [s.figure for s in custom.recurse().getElementsByClass(music21.harmony.ChordSymbol)] == [
        "Dmaj7"
    ]


def _cli_convert(in_path: Path, out_path: Path, *extra: str) -> ET.Element:
    assert (
        main(["convert", str(in_path), "-i", "piano", "--no-cache", "-o", str(out_path), *extra])
        == 0
    )
    return ET.parse(out_path).getroot()


def test_chords_key_enharmonics_slash_inversions_window_and_roman_numerals(tmp_path: Path) -> None:
    s_flat = make_part_score(
        music21.chord.Chord(["C3", "E-3", "G3", "C4"], quarterLength=2.0),
        music21.chord.Chord(["D-3", "F3", "A-3", "D-4"], quarterLength=2.0),
        key_fifths=-3,
        measured=True,
    )
    flat_in = tmp_path / "flat_in.musicxml"
    s_flat.write("musicxml", fp=str(flat_in))

    flat_root = _cli_convert(
        flat_in, tmp_path / "flat_out.musicxml", "--chord-window", "2.0", "--roman-numerals"
    )
    assert [
        (h.findtext("root/root-step"), h.findtext("root/root-alter"))
        for h in flat_root.findall(".//harmony")
    ] == [("C", None), ("D", "-1")]
    assert len(flat_root.findall(".//direction/direction-type/words")) == 2

    # Sharp key (+4 sharps, E major) spells C# minor rather than Db
    s_sharp = make_part_score(
        music21.chord.Chord(["C#3", "E3", "G#3", "C#4"], quarterLength=4.0),
        key_fifths=4,
        measured=True,
    )
    annotate_chords(s_sharp, window_beats=4.0)
    assert [
        cs.figure for cs in s_sharp.recurse().getElementsByClass(music21.harmony.ChordSymbol)
    ] == ["C#m"]

    # Slash-chord inversions: C -> Dm7/C -> G7/B -> C, plus --no-slash-chords omitting <bass>
    s_inv = make_part_score(
        *[
            music21.chord.Chord(tones, quarterLength=4.0)
            for tones in (
                ["C3", "E4", "G4", "C5"],
                ["C3", "D4", "F4", "A4"],
                ["B2", "D4", "F4", "G4"],
                ["C3", "E4", "G4", "C5"],
            )
        ],
        measured=True,
    )
    inv_in = tmp_path / "inv_in.musicxml"
    s_inv.write("musicxml", fp=str(inv_in))

    inv_root = _cli_convert(inv_in, tmp_path / "inv_slash.musicxml", "--chord-window", "4.0")
    assert [
        (h.findtext("root/root-step"), h.findtext("kind"), h.findtext("bass/bass-step"))
        for h in inv_root.findall(".//harmony")
    ] == [
        ("C", "major", None),
        ("D", "minor-seventh", "C"),
        ("G", "dominant", "B"),
        ("C", "major", None),
    ]

    inv_noslash_root = _cli_convert(
        inv_in, tmp_path / "inv_noslash.musicxml", "--chord-window", "4.0", "--no-slash-chords"
    )
    assert not inv_noslash_root.findall(".//harmony/bass")

    # Custom chord_window_beats (1.0 vs 4.0) produces finer vs coarser harmony timeline
    s_beat, s_bar = copy.deepcopy(s_flat), copy.deepcopy(s_flat)
    annotate_chords(s_beat, window_beats=1.0)
    annotate_chords(s_bar, window_beats=4.0)
    assert len(list(s_beat.recurse().getElementsByClass(music21.harmony.ChordSymbol))) == 2
    assert len(list(s_bar.recurse().getElementsByClass(music21.harmony.ChordSymbol))) == 1

    # Mid-piece minor modulation preserves mode for Roman numeral labeling
    s_mod = make_part_score(measured=False)
    m_c = music21.stream.Measure(number=1)
    m_c.insert(0.0, music21.key.Key("C", "major"))
    m_c.insert(0.0, music21.meter.TimeSignature("4/4"))
    m_c.append(music21.chord.Chord(["C3", "E4", "G4"], quarterLength=4.0))
    m_gm = music21.stream.Measure(number=2)
    m_gm.insert(0.0, music21.key.Key("G", "minor"))
    m_gm.append(music21.chord.Chord(["G2", "B-3", "D4"], quarterLength=4.0))
    s_mod.parts[0].append([m_c, m_gm])
    annotate_chords(s_mod, window_beats=4.0, roman_numerals=True)
    assert [
        [e.content for e in m.getElementsByClass(music21.expressions.TextExpression)]
        for m in s_mod.parts[0].getElementsByClass(music21.stream.Measure)
    ] == [["I"], ["i"]]


def test_meter_aligned_chord_windows_and_extended_qualities(tmp_path: Path) -> None:
    # Pickup 1-beat G4 in 4/4, then bar 2 C major (4 beats), bar 3 Am (4 beats) -> pickup must not drift
    s_pickup = music21.stream.Score()
    p_pickup = music21.stream.Part()
    m0 = music21.stream.Measure(number=0)
    m0.insert(0.0, music21.meter.TimeSignature("4/4"))
    m0.append(music21.note.Note("G4", quarterLength=1.0))
    m1 = music21.stream.Measure(number=1)
    m1.append(music21.chord.Chord(["C3", "E4", "G4"], quarterLength=4.0))
    m2 = music21.stream.Measure(number=2)
    m2.append(music21.chord.Chord(["A2", "C4", "E4"], quarterLength=4.0))
    p_pickup.append([m0, m1, m2])
    s_pickup.insert(0, p_pickup)

    s_fixed = copy.deepcopy(s_pickup)
    annotate_chords(s_fixed, window_beats=2.0, window_mode=ChordWindowMode.FIXED)
    bar_chords = [
        (m.number, [h.figure for h in m.getElementsByClass(music21.harmony.ChordSymbol)])
        for m in s_fixed.parts[0].getElementsByClass(music21.stream.Measure)
    ]
    assert bar_chords[1] == (1, ["C"]) and bar_chords[2] == (2, ["Am"])

    # 3/4 waltz: bar 1 C, bar 2 F, bar 3 G7 -> ChordWindowMode.BAR aligns cleanly per 3-beat measure
    s_waltz = make_part_score(
        music21.chord.Chord(["C3", "E4", "G4"], quarterLength=3.0),
        music21.chord.Chord(["F3", "A4", "C5"], quarterLength=3.0),
        music21.chord.Chord(["G2", "B3", "D4", "F4"], quarterLength=3.0),
        time_sig="3/4",
        measured=True,
    )
    annotate_chords(s_waltz, window_mode=ChordWindowMode.BAR)
    assert [
        (m.number, [h.figure for h in m.getElementsByClass(music21.harmony.ChordSymbol)])
        for m in s_waltz.parts[0].getElementsByClass(music21.stream.Measure)
    ] == [(1, ["C"]), (2, ["F"]), (3, ["G7"])]

    # HALF_BAR & BEAT modes split 3/4 cleanly into 2+1 and 1+1+1 without crossing barlines
    s_half = make_part_score(
        music21.chord.Chord(["C3", "E4", "G4"], quarterLength=2.0),
        music21.chord.Chord(["G3", "B3", "D4"], quarterLength=1.0),
        music21.chord.Chord(["C3", "E4", "G4"], quarterLength=3.0),
        time_sig="3/4",
        measured=True,
    )
    annotate_chords(s_half, window_mode=ChordWindowMode.HALF_BAR)
    m1_syms = (
        s_half.parts[0]
        .getElementsByClass(music21.stream.Measure)[0]
        .getElementsByClass(music21.harmony.ChordSymbol)
    )
    assert [(round(float(h.offset), 2), h.figure) for h in m1_syms] == [(0.0, "C"), (2.0, "G")]

    s_beat_mode = make_part_score(
        music21.chord.Chord(["C3", "E4", "G4"], quarterLength=1.0),
        music21.chord.Chord(["F3", "A4", "C5"], quarterLength=1.0),
        music21.chord.Chord(["G2", "B3", "D4"], quarterLength=1.0),
        time_sig="3/4",
        measured=True,
    )
    annotate_chords(s_beat_mode, window_mode=ChordWindowMode.BEAT)
    assert [
        h.figure
        for h in s_beat_mode.parts[0].recurse().getElementsByClass(music21.harmony.ChordSymbol)
    ] == ["C", "F", "G"]

    # Extended qualities: Bdim7, Bø7 (half-diminished), Caug, and plain Bdim triad
    s_ext = make_part_score(
        music21.chord.Chord(["B2", "D4", "F4", "A-4"], quarterLength=4.0),
        music21.chord.Chord(["B2", "D4", "F4", "A4"], quarterLength=4.0),
        music21.chord.Chord(["C3", "E4", "G#4"], quarterLength=4.0),
        music21.chord.Chord(["B2", "D4", "F4"], quarterLength=4.0),
        measured=True,
    )
    annotate_chords(s_ext, window_mode=ChordWindowMode.BAR)
    ext_xml = tmp_path / "extended_chords.musicxml"
    metrics, warns = export_musicxml(s_ext, ext_xml, Instrument.PIANO)
    assert not warns and metrics.chord_count == 4
    kinds = [h.findtext("kind") for h in ET.parse(ext_xml).findall(".//harmony")]
    assert kinds == ["diminished-seventh", "half-diminished", "augmented", "diminished"]


def test_piano_fingering_notes_and_chords(tmp_path: Path) -> None:
    score = make_progression_score()
    rh_m5 = music21.stream.Measure(number=5)
    rh_m5.append(music21.chord.Chord(["C4", "E4", "G4"], quarterLength=4.0))
    score.parts[0].append(rh_m5)
    lh_m5 = music21.stream.Measure(number=5)
    lh_m5.append(music21.chord.Chord(["C3", "G3"], quarterLength=4.0))
    score.parts[1].append(lh_m5)

    apply_fingering_with_meta(score, Instrument.PIANO)
    out_xml = tmp_path / "piano.musicxml"
    metrics, warnings = export_musicxml(score, out_xml, Instrument.PIANO)
    assert not warnings
    fingers = [f.text for f in ET.parse(out_xml).findall(".//technical/fingering")]
    assert len(fingers) == metrics.note_count
    assert all(f in {"1", "2", "3", "4", "5"} for f in fingers)

    # Left-hand ascending scale decreases 5->1, and bass-to-chord ostinato uses 5 on bass / 3-1 above
    def _run_lh(elements: list[music21.note.NotRest]) -> list[list[int]]:
        s_lh = music21.stream.Score()
        rh = music21.stream.Part(id="RH")
        rh.append(music21.note.Note("C5", quarterLength=4.0))
        rh.makeMeasures(inPlace=True)
        lh = music21.stream.Part(id="LH")
        for el in elements:
            lh.append(el)
        lh.makeMeasures(inPlace=True)
        s_lh.insert(0, rh)
        s_lh.insert(0, lh)
        apply_fingering_with_meta(s_lh, Instrument.PIANO)
        return [
            [
                int(a.fingerNumber)
                for a in el.articulations
                if isinstance(a, music21.articulations.Fingering)
            ]
            for el in s_lh.parts[1].recurse().notes
        ]

    assert _run_lh(
        [music21.note.Note(p, quarterLength=1.0) for p in ("C3", "D3", "E3", "F3", "G3")]
    ) == [
        [5],
        [4],
        [3],
        [2],
        [1],
    ]
    assert _run_lh(
        [music21.note.Note(p, quarterLength=1.0) for p in ("G3", "F3", "E3", "D3", "C3")]
    ) == [
        [1],
        [2],
        [3],
        [4],
        [5],
    ]
    ostinato_fings = _run_lh(
        [
            music21.note.Note("F3", quarterLength=0.5),
            music21.chord.Chord(["C4", "F4"], quarterLength=0.5),
            music21.note.Note("F3", quarterLength=0.5),
            music21.chord.Chord(["C4", "F4"], quarterLength=0.5),
        ]
    )
    assert ostinato_fings[0] == [5]
    assert ostinato_fings[1][0] > ostinato_fings[1][1] and ostinato_fings[1][1] == 1


def test_guitar_fingering_tab_locked_tuning_and_chords(tmp_path: Path) -> None:
    s = music21.stream.Score()
    p = music21.stream.Part()
    p.insert(0, music21.clef.Treble8vbClef())
    p.atSoundingPitch = True
    for pitch in ("E3", "F3", "G3", "A3"):
        p.append(music21.note.Note(pitch, quarterLength=1.0))
    p.append(music21.chord.Chord(["C4", "E4", "G4"], quarterLength=4.0))
    p.makeMeasures(inPlace=True)
    s.insert(0, p)

    apply_fingering_with_meta(s, Instrument.GUITAR)
    out_xml = tmp_path / "guitar.musicxml"
    metrics, warnings = export_musicxml(s, out_xml, Instrument.GUITAR)
    assert not warnings
    assert metrics.fingering_count == 7

    notes_xml = [n for n in ET.parse(out_xml).findall(".//note") if n.find("rest") is None]
    assert notes_xml[0].findtext("notations/technical/string") == "6"
    assert notes_xml[0].findtext("notations/technical/fret") == "0"
    assert len({n.findtext("notations/technical/string") for n in notes_xml[-3:]}) == 3

    # Sounding-pitch Part without clef must not shift down -12
    raw_s = make_part_score(music21.note.Note("E2", quarterLength=4.0))
    apply_fingering_with_meta(raw_s, Instrument.GUITAR)
    assert extract_tab_tags(next(raw_s.recurse().notes)) == ([6], [0])

    # Out-of-range chord (G6 > E6+24) still assigns distinct strings instead of colliding on string 1
    oov_s = make_part_score(music21.chord.Chord(["B3", "E4", "G6"], quarterLength=4.0))
    apply_fingering_with_meta(oov_s, Instrument.GUITAR)
    oov_strings = extract_tab_tags(next(oov_s.recurse().notes))[0]
    assert len(oov_strings) == 3 and len(set(oov_strings)) == 3

    n_pres = music21.note.Note("E3", quarterLength=4.0)
    n_pres.articulations.append(music21.articulations.Fingering("4"))
    s_pres = make_part_score(n_pres, measured=True)
    apply_fingering_with_meta(s_pres, Instrument.GUITAR, preserve_existing=True)
    assert [a.fingerNumber for a in next(s_pres.recurse().notes).articulations] == ["4"]

    # Locked TAB preserves authored positions while recompute moves to open/2nd fret
    locked_notes = []
    for written_pitch, fret in (("A3", 5), ("B3", 7)):
        n = music21.note.Note(written_pitch, quarterLength=2.0)
        n.articulations.extend(
            [music21.articulations.StringIndication(6), music21.articulations.FretIndication(fret)]
        )
        locked_notes.append(n)
    s_locked = make_part_score(*locked_notes, clef=music21.clef.Treble8vbClef(), measured=True)
    s_locked.parts[0].atSoundingPitch = False

    s_recomputed = copy.deepcopy(s_locked)
    apply_fingering_with_meta(s_locked, Instrument.GUITAR, preserve_existing_tab=True)
    assert [extract_tab_tags(n) for n in s_locked.parts[0].recurse().notes] == [
        ([6], [5]),
        ([6], [7]),
    ]

    apply_fingering_with_meta(s_recomputed, Instrument.GUITAR, preserve_existing_tab=False)
    assert [extract_tab_tags(n)[0][0] for n in s_recomputed.parts[0].recurse().notes] == [5, 5]

    # Drop-D + 24th fret E6 (= written E7)
    s_drop = make_part_score(
        *make_notes(("D3", "E7"), ql=2.0), clef=music21.clef.Treble8vbClef(), measured=True
    )
    s_drop.parts[0].atSoundingPitch = False
    set_guitar_track_meta(
        s_drop.parts[0], GuitarTrackMeta(open_string_midi=(64, 59, 55, 50, 45, 38))
    )
    apply_fingering_with_meta(s_drop, Instrument.GUITAR, preserve_existing_tab=False)
    assert [extract_tab_tags(n) for n in s_drop.parts[0].recurse().notes] == [
        ([6], [0]),
        ([1], [24]),
    ]

    # Power/sus/add9 chords + standard triads
    s_gc = make_part_score(
        music21.chord.Chord(["E2", "B2", "E3"], quarterLength=4.0),
        music21.chord.Chord(["D3", "A3", "D4", "G4"], quarterLength=4.0),
        music21.chord.Chord(["C3", "E3", "G3", "D4"], quarterLength=4.0),
        measured=True,
    )
    annotate_chords(s_gc, window_beats=4.0, instrument=Instrument.GUITAR)
    assert [cs.figure for cs in s_gc.recurse().getElementsByClass(music21.harmony.ChordSymbol)] == [
        "E5",
        "Dsus4",
        "Cadd9",
    ]
    gc_xml = tmp_path / "guitar_chords.musicxml"
    _, gc_warnings = export_musicxml(s_gc, gc_xml, Instrument.GUITAR)
    assert not gc_warnings
    gc_harmonies = ET.parse(gc_xml).findall(".//harmony")
    assert gc_harmonies[0].findtext("kind") == "power"
    kind0 = gc_harmonies[0].find("kind")
    assert kind0 is not None and kind0.attrib.get("text") == "5"

    # Multi-voice measure with mid-bar harmony should not clone harmony cursor forwards to staff 2
    s_mv = music21.stream.Score()
    p_mv = music21.stream.Part()
    m_mv = music21.stream.Measure(number=1)
    m_mv.insert(0.0, music21.meter.TimeSignature("4/4"))
    m_mv.insert(0.0, music21.harmony.ChordSymbol("Am"))
    m_mv.insert(2.0, music21.harmony.ChordSymbol("E7"))
    v1 = music21.stream.Voice(id="1")
    v1.insert(0.0, music21.note.Note("C5", quarterLength=4.0))
    v2 = music21.stream.Voice(id="2")
    v2.insert(0.0, music21.note.Note("A3", quarterLength=4.0))
    m_mv.insert(0.0, v1)
    m_mv.insert(0.0, v2)
    p_mv.append(m_mv)
    s_mv.insert(0, p_mv)
    mv_xml = tmp_path / "mv_both.musicxml"
    _, mv_warnings = export_musicxml(
        s_mv, mv_xml, Instrument.GUITAR, guitar_staff=GuitarStaffMode.BOTH
    )
    assert not mv_warnings
    assert len(ET.parse(mv_xml).findall(".//measure[@number='1']/forward")) == 1

    # Unison double-stop on distinct strings + natural harmonic chord + multi-voice fingering placement
    s_engr = music21.stream.Score()
    p_engr = music21.stream.Part()
    p_engr.insert(0, music21.clef.Treble8vbClef())
    p_engr.atSoundingPitch = False
    m_engr = music21.stream.Measure(number=1)
    m_engr.insert(0.0, music21.meter.TimeSignature("4/4"))
    ev1 = music21.stream.Voice(id="1")
    unison_chord = build_fretted_element(
        [(64 + 12, 1, 0), (64 + 12, 2, 5)], music21.duration.Duration(2.0)
    )
    harm_chord = build_fretted_element(
        [(62 + 12, 4, 12), (67 + 12, 3, 12), (71 + 12, 2, 12)],
        music21.duration.Duration(2.0),
    )
    harm_chord.articulations.append(music21.articulations.Harmonic())
    ev1.insert(0.0, unison_chord)
    ev1.insert(2.0, harm_chord)
    ev2 = music21.stream.Voice(id="2")
    ev2.insert(0.0, music21.note.Note("E3", quarterLength=4.0))
    m_engr.insert(0.0, ev1)
    m_engr.insert(0.0, ev2)
    p_engr.append(m_engr)
    s_engr.insert(0, p_engr)

    apply_fingering_with_meta(s_engr, Instrument.GUITAR, preserve_existing_tab=True)
    engr_xml = tmp_path / "guitar_engraving.musicxml"
    _, engr_warnings = export_musicxml(
        s_engr, engr_xml, Instrument.GUITAR, guitar_staff=GuitarStaffMode.BOTH
    )
    assert not engr_warnings
    engr_root = ET.parse(engr_xml).getroot()
    s2_unison = [
        (n.findtext("notations/technical/string"), n.findtext("notations/technical/fret"))
        for n in engr_root.findall(".//measure[@number='1']/note")
        if n.findtext("staff") == "2" and n.findtext("voice") == "5"
    ][:2]
    assert s2_unison == [("2", "5"), ("1", "0")]

    s1_notes = [
        n for n in engr_root.findall(".//measure[@number='1']/note") if n.findtext("staff") == "1"
    ]
    v1_fings = [
        f.get("placement")
        for n in s1_notes
        if n.findtext("voice") == "1"
        for f in n.findall("./notations/technical/fingering")
    ]
    v2_fings = [
        f.get("placement")
        for n in s1_notes
        if n.findtext("voice") == "2"
        for f in n.findall("./notations/technical/fingering")
    ]
    # Unison (2 notes) gets fingerings above; 3-note harmonic omits barre <fingering> clutter; voice 2 gets below
    assert v1_fings == ["above", "above"]
    assert v2_fings == ["below"]
    s2_harm_frets = [
        n.findtext("notations/technical/fret")
        for n in engr_root.findall(".//measure[@number='1']/note")
        if n.findtext("staff") == "2" and n.findtext("voice") == "5"
    ][2:]
    assert s2_harm_frets == ["12", "12", "12"]

    # Staff 2 spanners (slur, hammer-on, glissando) get shifted number attrs to avoid colliding with Staff 1
    s_sp = music21.stream.Score()
    p_sp = music21.stream.Part()
    m_sp = music21.stream.Measure(number=1)
    m_sp.insert(0.0, music21.meter.TimeSignature("4/4"))
    sp1 = music21.note.Note("E4", quarterLength=1.0)
    sp2 = music21.note.Note("G4", quarterLength=1.0)
    sp3 = music21.note.Note("A4", quarterLength=2.0)
    m_sp.append([sp1, sp2, sp3])
    p_sp.append(m_sp)
    p_sp.insert(0, music21.articulations.HammerOn(sp1, sp2))
    p_sp.insert(0, music21.spanner.Glissando(sp2, sp3, lineType="solid"))
    p_sp.insert(0, music21.spanner.Slur([sp1, sp3]))
    s_sp.insert(0, p_sp)
    sp_xml = tmp_path / "both_spanners.musicxml"
    export_musicxml(s_sp, sp_xml, Instrument.GUITAR, guitar_staff=GuitarStaffMode.BOTH)
    sp_root = ET.parse(sp_xml).getroot()
    for xpath in (
        ".//notations/slur",
        ".//notations/glissando",
        ".//notations/technical/hammer-on",
    ):
        s1_nums = {
            el.get("number")
            for n in sp_root.findall(".//note")
            if n.findtext("staff") == "1"
            for el in n.findall(xpath)
        }
        s2_nums = {
            el.get("number")
            for n in sp_root.findall(".//note")
            if n.findtext("staff") == "2"
            for el in n.findall(xpath)
        }
        assert s1_nums and s2_nums and s1_nums.isdisjoint(s2_nums)


def test_violin_and_cello_fingering_including_thumb_position(tmp_path: Path) -> None:
    s_vln = make_part_score(
        *make_notes(("G3", "A3", "B3", "C4", "D4", "E4")),
        music21.chord.Chord(["G3", "D4"], quarterLength=2.0),
        measured=True,
    )
    apply_fingering_with_meta(s_vln, Instrument.VIOLIN)
    m_vln, w_vln = export_musicxml(s_vln, tmp_path / "violin.musicxml", Instrument.VIOLIN)
    assert not w_vln and m_vln.fingering_count == 8

    s_cel = make_part_score(
        *make_notes(("C2", "D2", "E2", "F2", "D4", "E4", "F#4", "A4")),
        measured=True,
    )
    apply_fingering_with_meta(s_cel, Instrument.CELLO)
    cel_xml = tmp_path / "cello.musicxml"
    m_cel, w_cel = export_musicxml(s_cel, cel_xml, Instrument.CELLO)
    assert not w_cel and m_cel.fingering_count == 8
    root_cel = ET.parse(cel_xml).getroot()
    assert all(
        f.text in {"0", "1", "2", "3", "4", "T"} for f in root_cel.findall(".//technical/fingering")
    )
    assert all(st.text in {"1", "2", "3", "4"} for st in root_cel.findall(".//technical/string"))


def test_viola_bass_and_auto_capo_fingering() -> None:
    # Viola uses Alto C3-G3-D4-A4 open strings
    s_vla = make_part_score(
        *make_notes(("C3", "D3", "E3", "F3", "G3", "A3", "D4", "A4")),
        clef=music21.clef.AltoClef(),
        measured=True,
    )
    apply_fingering_with_meta(s_vla, Instrument.VIOLA)
    vla_tags = [extract_tab_tags(n)[0] for n in s_vla.parts[0].recurse().notes]
    assert vla_tags[0] == [4] and vla_tags[-1] == [1]

    # Bass 4-string uses E1-A1-D2-G2 sounding strings (written 8vb E2-A2-D3-G3)
    s_bass = make_part_score(
        *make_notes(("E2", "A2", "D3", "G3", "A3")),
        clef=music21.clef.Bass8vbClef(),
        measured=True,
    )
    s_bass.parts[0].atSoundingPitch = False
    apply_fingering_with_meta(s_bass, Instrument.BASS)
    assert [extract_tab_tags(n) for n in s_bass.parts[0].recurse().notes] == [
        ([4], [0]),
        ([3], [0]),
        ([2], [0]),
        ([1], [0]),
        ([1], [2]),
    ]

    # Auto-capo selects capo=0 on open C/G chords and capo > 0 on high barre-heavy Bb/Eb piece
    s_open = make_part_score(
        music21.chord.Chord(["C3", "E3", "G3", "C4", "E4"], quarterLength=2.0),
        music21.chord.Chord(["E2", "B2", "E3", "G#3", "B3", "E4"], quarterLength=2.0),
        measured=True,
    )
    _, capo_open = apply_fingering_with_meta(
        s_open, Instrument.GUITAR, preserve_existing_tab=False, capo_override="auto"
    )
    assert capo_open == 0

    s_barre = make_part_score(
        music21.chord.Chord(["B-2", "F3", "B-3", "D4", "F4"], quarterLength=2.0),
        music21.chord.Chord(["E-3", "B-3", "E-4", "G4"], quarterLength=2.0),
        music21.chord.Chord(["F3", "C4", "F4", "A4"], quarterLength=2.0),
        music21.chord.Chord(["B-2", "F3", "B-3", "D4", "F4"], quarterLength=2.0),
        measured=True,
    )
    _, capo_barre = apply_fingering_with_meta(
        s_barre, Instrument.GUITAR, preserve_existing_tab=False, capo_override="auto"
    )
    assert capo_barre is not None and capo_barre > 0
    meta = s_barre.parts[0].editorial.get("guitar_meta")
    assert isinstance(meta, dict) and meta["capo_fret"] == capo_barre


def test_adaptive_auto_chords_strict_rules_spelling_and_repeat_emission() -> None:
    # Travis-picking Am over A-E alternating bass stays single Am, D7 with 9th/13th stays D7,
    # genuine C -> G7 splits, and 3/4 Em -> Am -> B7 splits into meter-aligned beats.
    s_auto = music21.stream.Score()
    p_auto = music21.stream.Part()
    m1 = music21.stream.Measure(number=1)
    m1.insert(0.0, music21.meter.TimeSignature("4/4"))
    for off, pitches in (
        (0.0, ["A2", "C4", "E4"]),
        (1.0, ["E4"]),
        (2.0, ["E2", "C4", "A4"]),
        (3.0, ["E4"]),
    ):
        m1.insert(off, music21.chord.Chord(pitches, quarterLength=1.0))
    m2 = music21.stream.Measure(number=2)
    for off, pitches in (
        (0.0, ["D3", "C4", "F#4"]),
        (1.0, ["E4"]),
        (2.0, ["A2", "F#4", "B4"]),
        (3.0, ["E4"]),
    ):
        m2.insert(off, music21.chord.Chord(pitches, quarterLength=1.0))
    m3 = music21.stream.Measure(number=3)
    m3.insert(0.0, music21.chord.Chord(["C3", "E4", "G4"], quarterLength=2.0))
    m3.insert(2.0, music21.chord.Chord(["G2", "B3", "D4", "F4"], quarterLength=2.0))
    m4 = music21.stream.Measure(number=4)
    m4.insert(0.0, music21.meter.TimeSignature("3/4"))
    m4.insert(0.0, music21.chord.Chord(["E3", "G4", "B4"], quarterLength=1.0))
    m4.insert(1.0, music21.chord.Chord(["A2", "C4", "E4"], quarterLength=1.0))
    m4.insert(2.0, music21.chord.Chord(["B2", "D#4", "F#4", "A4"], quarterLength=1.0))
    p_auto.append([m1, m2, m3, m4])
    s_auto.insert(0, p_auto)
    annotate_chords(s_auto, instrument=Instrument.GUITAR)
    assert [
        [h.figure for h in m.getElementsByClass(music21.harmony.ChordSymbol)]
        for m in s_auto.parts[0].getElementsByClass(music21.stream.Measure)
    ] == [["Am"], ["D7"], ["C", "G7"], ["Em", "Am", "B7"]]

    # Strict required tones: {A, F#, B} must not emit B7; {E, G, C#, Bb} emits Edim7;
    # grace notes do not pollute chord chroma; beat-4.5 anticipation does not hijack bass.
    s_strict = music21.stream.Score()
    p_strict = music21.stream.Part()
    ms1 = music21.stream.Measure(number=1)
    ms1.insert(0.0, music21.meter.TimeSignature("4/4"))
    ms1.insert(0.0, music21.chord.Chord(["A3", "F#4", "B4"], quarterLength=4.0))
    ms2 = music21.stream.Measure(number=2)
    ms2.insert(0.0, music21.chord.Chord(["E3", "G3", "C#4", "B-4"], quarterLength=4.0))
    ms3 = music21.stream.Measure(number=3)
    ms3.insert(0.0, music21.chord.Chord(["B-3", "D-4", "G4"], quarterLength=0.5).getGrace())
    ms3.insert(0.0, music21.chord.Chord(["E3", "G#3", "B3"], quarterLength=3.5))
    ant = music21.note.Note("A2", quarterLength=0.5)
    ant.tie = music21.tie.Tie("start")
    ms3.insert(3.5, ant)
    p_strict.append([ms1, ms2, ms3])
    s_strict.insert(0, p_strict)
    annotate_chords(s_strict, window_mode=ChordWindowMode.BAR, instrument=Instrument.GUITAR)
    figs = [
        h.figure
        for h in s_strict.parts[0].recurse().getElementsByClass(music21.harmony.ChordSymbol)
    ]
    assert figs[0] != "B7"
    assert "dim7" in figs[1]
    assert figs[2] == "E"

    # Chord-internal bass spelling (E/G#, B/D#) and local F-minor modulation inside D major (Bbm)
    s_spell = music21.stream.Score()
    p_spell = music21.stream.Part()
    m_e = music21.stream.Measure(number=1)
    m_e.insert(0.0, music21.meter.TimeSignature("4/4"))
    m_e.insert(0.0, music21.key.KeySignature(2))
    m_e.insert(0.0, music21.chord.Chord(["G#2", "B3", "E4"], quarterLength=4.0))
    m_b = music21.stream.Measure(number=2)
    m_b.insert(0.0, music21.chord.Chord(["D#3", "F#4", "B4"], quarterLength=4.0))
    p_spell.append([m_e, m_b])
    for idx, ch in enumerate(
        (
            ["F2", "A-3", "C4"],
            ["B-2", "D-4", "F4"],
            ["C3", "E4", "G4", "B-4"],
            ["F2", "A-3", "C4"],
            ["B-2", "D-4", "F4"],
        ),
        start=3,
    ):
        mm = music21.stream.Measure(number=idx)
        mm.insert(0.0, music21.chord.Chord(ch, quarterLength=4.0))
        p_spell.append(mm)
    s_spell.insert(0, p_spell)
    annotate_chords(s_spell, window_mode=ChordWindowMode.BAR)
    spell_figs = [
        [h.figure for h in m.getElementsByClass(music21.harmony.ChordSymbol)]
        for m in s_spell.parts[0].getElementsByClass(music21.stream.Measure)
    ]
    assert spell_figs[0] == ["E/G#"]
    assert spell_figs[1] == ["B/D#"]
    assert spell_figs[3] == ["B-m"]

    # Repeat-start and post-rest re-emission, plus repeat_bar_chords=True, and multi-staff cleanup
    s_rep = music21.stream.Score()
    ps1 = music21.stream.PartStaff(id="P1-Staff1")
    ps2 = music21.stream.PartStaff(id="P1-Staff2")
    for idx in range(1, 5):
        m = music21.stream.Measure(number=idx)
        if idx == 1:
            m.insert(0.0, music21.meter.TimeSignature("4/4"))
            m.append(music21.chord.Chord(["C3", "E4", "G4"], quarterLength=4.0))
        elif idx == 2:
            m.append(music21.chord.Chord(["C3", "E4", "G4"], quarterLength=4.0))
        elif idx == 3:
            m.append(music21.note.Rest(quarterLength=4.0))
        else:
            m.leftBarline = music21.bar.Repeat(direction="start")
            m.append(music21.chord.Chord(["C3", "E4", "G4"], quarterLength=4.0))
        ps1.append(m)
        m2_s = music21.stream.Measure(number=idx)
        if idx == 1:
            m2_s.insert(0.0, music21.meter.TimeSignature("4/4"))
            m2_s.insert(0.0, music21.harmony.ChordSymbol("F#dim"))
        m2_s.append(music21.note.Rest(quarterLength=4.0))
        ps2.append(m2_s)
    s_rep.insert(0, ps1)
    s_rep.insert(0, ps2)
    s_rep_all = copy.deepcopy(s_rep)
    annotate_chords(s_rep, window_mode=ChordWindowMode.BAR)
    assert not list(s_rep.parts[1].recurse().getElementsByClass(music21.harmony.ChordSymbol))
    assert [
        [h.figure for h in m.getElementsByClass(music21.harmony.ChordSymbol)]
        for m in s_rep.parts[0].getElementsByClass(music21.stream.Measure)
    ] == [["C"], [], [], ["C"]]

    annotate_chords(s_rep_all, window_mode=ChordWindowMode.BAR, repeat_bar_chords=True)
    assert [
        [h.figure for h in m.getElementsByClass(music21.harmony.ChordSymbol)]
        for m in s_rep_all.parts[0].getElementsByClass(music21.stream.Measure)
    ] == [["C"], ["C"], [], ["C"]]
