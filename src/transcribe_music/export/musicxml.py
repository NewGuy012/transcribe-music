"""Guaranteed-baseline MusicXML exporter, score normalizer, and XML validator."""

from __future__ import annotations

import copy
import glob
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TypeGuard

import music21

from transcribe_music.ingest._io import atomic_write_path
from transcribe_music.models import (
    FRETTED_INSTRUMENTS,
    INSTRUMENT_SPECS,
    GuitarStaffMode,
    Instrument,
    RenderFormat,
)
from transcribe_music.score_utils import (
    align_grand_staff_measures,
    coerce_to_score,
    ensure_part_staff,
    fill_stream_rest_gaps,
    is_playable_note,
    make_clef,
    mark_tie,
    replace_or_insert_initial_clef,
    run_musescore,
    to_frac,
    try_int,
)
from transcribe_music.theory import GuitarTrackMeta, resolve_fretted_meta


@dataclass(frozen=True)
class ExportMetrics:
    """Structural counts extracted from a validated MusicXML score."""

    measure_count: int
    note_count: int
    chord_count: int
    fingering_count: int


_INSTRUMENT_FACTORIES = {
    Instrument.PIANO: music21.instrument.Piano,
    Instrument.GUITAR: music21.instrument.AcousticGuitar,
    Instrument.BASS: music21.instrument.ElectricBass,
    Instrument.VIOLIN: music21.instrument.Violin,
    Instrument.VIOLA: music21.instrument.Viola,
    Instrument.CELLO: music21.instrument.Violoncello,
}
_UNEXPORTABLE_DURATION_TYPES = frozenset({"inexpressible", "zero", "2048th", "duplex-maxima"})


def _is_unexportable_element(el: object) -> bool:
    return (
        _is_playable_or_rest(el)
        and not el.duration.isGrace
        and el.duration.type in _UNEXPORTABLE_DURATION_TYPES
    )


def _is_playable_or_rest(
    el: object,
) -> TypeGuard[music21.note.Note | music21.chord.Chord | music21.note.Rest]:
    return isinstance(el, music21.note.Rest) or is_playable_note(el)


def _snap_clean_quarter_length(
    value: float,
    *,
    allow_zero: bool = False,
    min_ql: Fraction = Fraction(1, 8),
) -> Fraction:
    """Snap an arbitrary float duration/offset to the closest standard binary/triplet Fraction."""
    if value <= 0.0:
        return Fraction(0, 1) if allow_zero else min_ql
    candidates = [
        (abs(value - num / div), div, Fraction(num, div))
        for div in (4, 3, 8, 6)
        if (num := round(value * div)) > 0 or allow_zero
    ]
    if not candidates:
        return Fraction(0, 1) if allow_zero else min_ql
    candidates.sort(key=lambda item: (round(item[0], 6), item[1]))
    snapped = candidates[0][2]
    return snapped if (allow_zero or snapped > 0) else min_ql


def _repair_stream_elements(st: music21.stream.Stream, bar_ql: Fraction | None) -> None:
    """Repair unexportable durations and float-rounded offsets/gaps in a Measure, Voice, or Part."""
    items = [el for el in list(st) if _is_playable_or_rest(el) and not el.duration.isGrace]
    repaired_ids: set[int] = set()

    for el in items:
        ql_float = float(el.duration.quarterLength)
        if isinstance(el, music21.note.Rest) and ql_float < 1 / 32:
            st.remove(el)
            continue

        off_frac = to_frac(el.offset, 10000)
        if off_frac.denominator > 24:
            new_off = _snap_clean_quarter_length(float(el.offset), allow_zero=True)
            st.setElementOffset(el, new_off)
            repaired_ids.add(id(el))

        ql_frac = to_frac(el.duration.quarterLength, 10000)
        if _is_unexportable_element(el) or ql_frac.denominator > 24:
            new_ql = _snap_clean_quarter_length(ql_float, allow_zero=False)
            if bar_ql is not None:
                cur_off = to_frac(el.offset)
                new_ql = min(new_ql, bar_ql - cur_off if cur_off < bar_ql else bar_ql)
                if new_ql <= 0:
                    new_ql = Fraction(1, 8)
            el.duration = music21.duration.Duration(new_ql)
            repaired_ids.add(id(el))

    if bar_ql is None or not repaired_ids:
        return

    for r in list(st.getElementsByClass(music21.note.Rest)):
        if not r.duration.isGrace:
            st.remove(r)

    notes_only = sorted(
        [el for el in st if is_playable_note(el) and not el.duration.isGrace],
        key=lambda e: (float(e.offset), id(e)),
    )
    for idx, n in enumerate(notes_only):
        if id(n) not in repaired_ids:
            continue
        n_off = to_frac(n.offset)
        if n_off >= bar_ql:
            continue
        next_off = to_frac(notes_only[idx + 1].offset) if idx + 1 < len(notes_only) else bar_ql
        if next_off > n_off:
            max_dur = min(bar_ql, next_off) - n_off
            if to_frac(n.duration.quarterLength) > max_dur > 0:
                n.duration = music21.duration.Duration(max_dur)

    fill_stream_rest_gaps(st, bar_ql, notes_only=notes_only)


def _repair_unexportable_durations(part: music21.stream.Part) -> None:
    """Repair any unexportable Note/Chord/Rest durations so MusicXML export never fails."""
    if not any(_is_unexportable_element(el) for el in part.recurse().notesAndRests):
        return

    measures = list(part.getElementsByClass(music21.stream.Measure))
    if not measures:
        _repair_stream_elements(part, bar_ql=None)
        return

    for m in measures:
        if not any(_is_unexportable_element(el) for el in m.recurse().notesAndRests):
            continue
        bar_ql = (
            Fraction(m.barDuration.quarterLength).limit_denominator(24)
            if m.barDuration is not None
            else Fraction(4, 1)
        )
        voices = list(m.getElementsByClass(music21.stream.Voice))
        for st in voices or [m]:
            _repair_stream_elements(st, bar_ql=bar_ql)


def _measure_stream_overflows(st: music21.stream.Stream, bar_ql: Fraction) -> tuple[bool, Fraction]:
    items = sorted(
        [el for el in list(st) if _is_playable_or_rest(el) and not el.duration.isGrace],
        key=lambda e: (float(e.offset), id(e)),
    )
    if not items:
        return False, Fraction(0, 1)
    max_end = Fraction(0, 1)
    seq_cursor = Fraction(0, 1)
    has_overlap = False
    for el in items:
        off = to_frac(el.offset)
        dur = max(Fraction(0, 1), to_frac(el.duration.quarterLength))
        if off < seq_cursor - Fraction(1, 32):
            has_overlap = True
        seq_cursor = max(seq_cursor, off) + dur
        max_end = max(max_end, off + dur)
    tol = Fraction(1, 32)
    return (max_end > bar_ql + tol or (has_overlap and seq_cursor > bar_ql + tol)), max_end


def _clone_tie_segment(
    el: music21.note.Note | music21.chord.Chord,
    dur: Fraction,
) -> music21.note.Note | music21.chord.Chord:
    if isinstance(el, music21.note.Note):
        return music21.note.Note(copy.deepcopy(el.pitch), quarterLength=dur)
    return music21.chord.Chord([copy.deepcopy(p) for p in el.pitches], quarterLength=dur)


def _insert_stream_non_overlapping(
    target: music21.stream.Stream,
    off: Fraction,
    seg: music21.note.Note | music21.chord.Chord,
    placed: list[tuple[Fraction, music21.note.Note | music21.chord.Chord]],
) -> None:
    if placed:
        prev_off, prev_el = placed[-1]
        prev_end = prev_off + to_frac(prev_el.duration.quarterLength)
        if off < prev_end:
            if off > prev_off:
                prev_el.duration = music21.duration.Duration(off - prev_off)
            else:
                return
    target.insert(off, seg)
    placed.append((off, seg))


def _split_overfull_measure(
    m: music21.stream.Measure,
    bar_ql: Fraction,
    max_end: Fraction,
) -> list[music21.stream.Measure]:
    """Split or trim an overfull Measure across bar_ql boundaries."""
    small_tail = max_end <= bar_ql + Fraction(1, 8)
    n_bars = 1 if small_tail else max(1, math.ceil(max_end / bar_ql))
    new_bars = [music21.stream.Measure(number=m.number) for _ in range(n_bars)]

    for el in list(
        m.getElementsByClass(
            (
                music21.clef.Clef,
                music21.meter.TimeSignature,
                music21.key.KeySignature,
                music21.tempo.MetronomeMark,
                music21.expressions.RehearsalMark,
            )
        )
    ):
        off = min(to_frac(el.offset), max(Fraction(0, 1), bar_ql - Fraction(1, 8)))
        m.remove(el)
        new_bars[0].insert(off, el)

    if m.leftBarline is not None:
        new_bars[0].leftBarline = copy.deepcopy(m.leftBarline)
    if m.rightBarline is not None:
        new_bars[-1].rightBarline = copy.deepcopy(m.rightBarline)

    for el in list(
        m.getElementsByClass(
            (
                music21.harmony.ChordSymbol,
                music21.expressions.TextExpression,
                music21.dynamics.Dynamic,
            )
        )
    ):
        off = max(Fraction(0, 1), to_frac(el.offset))
        b_idx = min(n_bars - 1, int(off // bar_ql))
        m.remove(el)
        new_bars[b_idx].insert(off - b_idx * bar_ql, el)

    voices = list(m.getElementsByClass(music21.stream.Voice))
    sources: Sequence[tuple[int | str | None, music21.stream.Stream]] = (
        [(v.id, v) for v in voices] if voices else [(None, m)]
    )

    for voice_id, st in sources:
        if voice_id is None:
            targets: list[music21.stream.Stream] = list(new_bars)
        else:
            targets = []
            for nb in new_bars:
                v_new = music21.stream.Voice(id=voice_id)
                nb.insert(0.0, v_new)
                targets.append(v_new)

        raw_items = sorted(
            [el for el in list(st) if _is_playable_or_rest(el)],
            key=lambda e: (float(e.offset), id(e)),
        )
        placed_per_bar: list[list[tuple[Fraction, music21.note.Note | music21.chord.Chord]]] = [
            [] for _ in range(n_bars)
        ]
        total_limit = n_bars * bar_ql

        for el in raw_items:
            off = max(Fraction(0, 1), to_frac(el.offset))
            st.remove(el)
            if el.duration.isGrace:
                b_idx = min(n_bars - 1, int(off // bar_ql))
                targets[b_idx].insert(off - b_idx * bar_ql, el)
                continue
            if isinstance(el, music21.note.Rest):
                continue
            if off >= total_limit:
                continue

            dur = max(Fraction(1, 16), to_frac(el.duration.quarterLength))
            end = min(off + dur, total_limit)
            if small_tail and end > bar_ql:
                end = bar_ql
            if end <= off:
                continue

            cur = off
            orig_tie_type = el.tie.type if el.tie is not None else None
            if orig_tie_type == "continue":
                el.tie = music21.tie.Tie("stop")
            elif orig_tie_type == "start":
                el.tie = None
            prev_seg: music21.note.Note | music21.chord.Chord | None = None
            first_seg = True
            while cur < end:
                b_idx = min(n_bars - 1, int(cur // bar_ql))
                bar_end = (b_idx + 1) * bar_ql
                seg_end = min(end, bar_end)
                seg_dur = seg_end - cur
                local_off = cur - b_idx * bar_ql
                if first_seg:
                    el.duration = music21.duration.Duration(seg_dur)
                    seg: music21.note.Note | music21.chord.Chord = el
                    first_seg = False
                else:
                    seg = _clone_tie_segment(el, seg_dur)
                if prev_seg is not None:
                    mark_tie(prev_seg, seg)
                _insert_stream_non_overlapping(
                    targets[b_idx], local_off, seg, placed_per_bar[b_idx]
                )
                prev_seg = seg
                cur = seg_end
            if prev_seg is not None and orig_tie_type in ("start", "continue"):
                prev_seg.tie = music21.tie.Tie(
                    "continue"
                    if prev_seg.tie is not None and prev_seg.tie.type == "stop"
                    else "start"
                )

        for tgt in targets:
            fill_stream_rest_gaps(tgt, bar_ql)

    return new_bars


def _repair_overfull_measures(part: music21.stream.Part, warnings: list[str]) -> None:
    """Split or trim OMR measures that overflow their active time signature."""
    measures = list(part.getElementsByClass(music21.stream.Measure))
    if not measures:
        return

    active_bar_ql = Fraction(4, 1)
    rebuilt: list[music21.stream.Measure] = []
    repaired_nums: list[str] = []

    for m in measures:
        ts = m.getElementsByClass(music21.meter.TimeSignature).first()
        if ts is not None:
            active_bar_ql = Fraction(ts.barDuration.quarterLength).limit_denominator(24)
        bar_ql = active_bar_ql

        voices = list(m.getElementsByClass(music21.stream.Voice))
        checks = [_measure_stream_overflows(st, bar_ql) for st in (voices or [m])]
        if any(flag for flag, _ in checks):
            max_end = max(end for _, end in checks)
            repaired_nums.append(str(m.number))
            rebuilt.extend(_split_overfull_measure(m, bar_ql, max_end))
        else:
            rebuilt.append(m)

    if not repaired_nums:
        return

    for m in measures:
        part.remove(m)
    for m_num, m in enumerate(rebuilt, start=1):
        m.number = m_num
        part.append(m)

    warnings.append(
        f"Repaired overfull measure(s) {', '.join(repaired_nums)} by re-barring to active time signature."
    )


_SCORE_EXT_RE = re.compile(
    r"\.(?:musicxml|mxl|xml|mid|midi|gp|gp3|gp4|gp5|gpx|krn|mei|abc|tab|txt|pdf|mscz|mscx|ly|cap|capx)$",
    re.IGNORECASE,
)
_CATALOG_PREFIXES: dict[str, str] = {
    "op": "Op.",
    "no": "No.",
    "d": "D.",
    "k": "K.",
    "kv": "KV",
    "bwv": "BWV",
    "hwv": "HWV",
    "rv": "RV",
    "hob": "Hob.",
    "mwv": "MWV",
    "woo": "WoO",
    "wtc": "WTC",
}
_STANDALONE_CATALOG_KEYS = frozenset(_CATALOG_PREFIXES) - {"d", "k", "hob"}
_CATALOG_PREFIX_RE = re.compile(
    r"^(op|no|bwv|hwv|mwv|woo|hob|wtc|kv|rv|d|k)([0-9]+[a-z]?)$",
    re.IGNORECASE,
)
_TITLE_MINOR_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "de",
        "des",
        "du",
        "en",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "van",
        "von",
    }
)


def looks_like_raw_filename(text: str) -> bool:
    """Return True if a metadata title looks like an unformatted filename or slug."""
    s = text.strip()
    if not s:
        return False
    if _SCORE_EXT_RE.search(s):
        return True
    if "_" in s and " " not in s:
        return True
    return "-" in s and " " not in s and s == s.lower()


def format_score_title(raw: str) -> str:
    """Format a filename stem or raw slug into clean musical Title Case."""
    cleaned = _SCORE_EXT_RE.sub("", raw.strip())
    tokens = [tok for tok in re.split(r"[\s_-]+", cleaned) if tok]
    if not tokens:
        return raw.strip()

    formatted: list[str] = []
    last_idx = len(tokens) - 1
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if m := _CATALOG_PREFIX_RE.match(low):
            prefix = _CATALOG_PREFIXES[m.group(1)]
            formatted.append(f"{prefix} {m.group(2)}")
        elif low in _STANDALONE_CATALOG_KEYS:
            formatted.append(_CATALOG_PREFIXES[low])
        elif 0 < idx < last_idx and low in _TITLE_MINOR_WORDS:
            formatted.append(low)
        else:
            formatted.append(
                tok[0].upper() + tok[1:].lower() if tok.isalpha() else tok.capitalize()
            )
    return " ".join(formatted)


def normalize_score_structure(
    score: music21.stream.Score,
    instrument: Instrument,
    title: str | None = None,
    *,
    composer: str | None = None,
    repair_overflows: bool = False,
    warnings: list[str] | None = None,
) -> music21.stream.Score:
    """Ensure parts have valid instrument metadata, clefs, time signatures, and complete measures."""
    spec = INSTRUMENT_SPECS[instrument]

    meta = score.metadata
    if meta is None:
        meta = music21.metadata.Metadata()
        score.metadata = meta
    if title and title.strip():
        clean_title = title.strip()
        meta.title = clean_title
        meta.movementName = clean_title
    if composer and composer.strip():
        meta.composer = composer.strip()

    if not list(score.parts):
        score, _ = coerce_to_score(score, default_title=meta.title or title, ensure_part=True)
    parts = list(score.parts)

    for idx, part in enumerate(parts):
        for existing_inst in list(part.recurse().getElementsByClass(music21.instrument.Instrument)):
            part.remove(existing_inst, recurse=True)
        m21_inst = _INSTRUMENT_FACTORIES[instrument]()
        if spec.transpose_semitones:
            m21_inst.transposition = music21.interval.Interval(spec.transpose_semitones)
            part.atSoundingPitch = False
        part.insert(0, m21_inst)

        measures = list(part.getElementsByClass(music21.stream.Measure))
        if not measures:
            if not part.getElementsByClass(music21.meter.TimeSignature):
                part.insert(0, music21.meter.TimeSignature("4/4"))
            if not part.getElementsByClass(music21.clef.Clef):
                part.insert(0, make_clef(spec.clef_mode, idx))
            _repair_unexportable_durations(part)
            part.makeMeasures(inPlace=True)
            part.makeNotation(inPlace=True)
            part.makeRests(fillGaps=True, inPlace=True)
            measures = list(part.getElementsByClass(music21.stream.Measure))

        if measures:
            first_m = measures[0]
            first_clef = first_m.getElementsByClass(music21.clef.Clef).first()
            force_clef = (
                instrument == Instrument.GUITAR
                and not isinstance(first_clef, music21.clef.Treble8vbClef)
            ) or (
                instrument == Instrument.BASS
                and not isinstance(first_clef, music21.clef.Bass8vbClef)
            )
            replace_or_insert_initial_clef(
                part, make_clef(spec.clef_mode, idx), force_replace=force_clef
            )

            if not first_m.getElementsByClass(music21.meter.TimeSignature):
                ts = part.recurse().getElementsByClass(music21.meter.TimeSignature).first()
                first_m.insert(
                    0, copy.deepcopy(ts) if ts is not None else music21.meter.TimeSignature("4/4")
                )
            if not first_m.getElementsByClass(music21.key.KeySignature):
                ks = part.recurse().getElementsByClass(music21.key.KeySignature).first()
                if ks is not None:
                    first_m.insert(0, copy.deepcopy(ks))

        _repair_unexportable_durations(part)
        if repair_overflows:
            _repair_overfull_measures(part, warnings if warnings is not None else [])

    if instrument == Instrument.PIANO and len(parts) == 2:
        rh = ensure_part_staff(parts[0], "P1-Staff1", part_name="Piano")
        lh = ensure_part_staff(parts[1], "P1-Staff2", part_name="Piano")
        if rh is not parts[0] or lh is not parts[1]:
            for old_p in parts:
                score.remove(old_p)
            score.insert(0, rh)
            score.insert(0, lh)
        align_grand_staff_measures(rh, lh)
        for sg in list(score.getElementsByClass(music21.layout.StaffGroup)):
            if getattr(sg, "symbol", None) == "brace":
                score.remove(sg)
        score.insert(
            0, music21.layout.StaffGroup([rh, lh], name="Piano", symbol="brace", barTogether=True)
        )

    return score


def _strip_non_note_articulations(score: music21.stream.Score) -> None:
    """Fallback cleanup if an exotic articulation/technical tag prevents XML export."""
    for n in score.recurse().notes:
        n.articulations = []
        for expr in list(n.expressions):
            if not isinstance(expr, music21.expressions.TextExpression):
                n.expressions.remove(expr)
    for h in list(score.recurse().getElementsByClass(music21.harmony.ChordSymbol)):
        if h.activeSite is not None:
            h.activeSite.remove(h)


def _redistribute_chord_technical_tags(root: ET.Element) -> bool:
    """Fix music21 Chord serialization by pairing <string>/<fret> 1-to-1 across chord notes."""
    changed = False
    for measure in root.findall(".//measure"):
        notes = measure.findall("note")
        i = 0
        while i < len(notes):
            group = [notes[i]]
            j = i + 1
            while j < len(notes) and notes[j].find("chord") is not None:
                group.append(notes[j])
                j += 1

            if len(group) > 1:
                head_tech = group[0].find("notations/technical")
                if head_tech is not None:
                    strings = head_tech.findall("string")
                    frets = head_tech.findall("fret")
                    if len(strings) == len(group) or len(frets) == len(group):
                        for idx in range(1, len(group)):
                            target_notations = group[idx].find("notations")
                            if target_notations is None:
                                target_notations = ET.SubElement(group[idx], "notations")
                            target_tech = target_notations.find("technical")
                            if target_tech is None:
                                target_tech = ET.SubElement(target_notations, "technical")
                            if idx < len(strings):
                                head_tech.remove(strings[idx])
                                target_tech.append(strings[idx])
                                changed = True
                            if idx < len(frets):
                                head_tech.remove(frets[idx])
                                target_tech.append(frets[idx])
                                changed = True
            i = j
    return changed


def _normalize_power_chord_harmonies(root: ET.Element) -> bool:
    """Convert music21's `<kind>none</kind>` + `<degree>5</degree>` into standard `<kind text='5'>power</kind>`."""
    changed = False
    for harmony in root.findall(".//harmony"):
        kind_el = harmony.find("kind")
        degrees = harmony.findall("degree")
        if kind_el is None or kind_el.text != "none" or len(degrees) != 1:
            continue
        deg = degrees[0]
        if (
            deg.findtext("degree-value") == "5"
            and (deg.findtext("degree-alter") or "0") == "0"
            and deg.findtext("degree-type") == "add"
        ):
            kind_el.text = "power"
            kind_el.set("text", "5")
            harmony.remove(deg)
            changed = True
    return changed


_ATTR_TAG_ORDER: dict[str, int] = {
    tag: idx
    for idx, tag in enumerate(
        (
            "divisions",
            "key",
            "time",
            "staves",
            "part-symbol",
            "instruments",
            "clef",
            "staff-details",
            "transpose",
            "directive",
            "measure-style",
        )
    )
}
_NOTE_TAG_ORDER: dict[str, int] = {
    tag: idx
    for idx, tag in enumerate(
        (
            "grace",
            "chord",
            "pitch",
            "duration",
            "tie",
            "instrument",
            "voice",
            "type",
            "dot",
            "accidental",
            "time-modification",
            "stem",
            "notehead",
            "notehead-text",
            "staff",
            "beam",
            "notations",
            "lyric",
        )
    )
} | {"unpitched": 2, "rest": 2}


def _sort_children_by_order(parent: ET.Element, order_map: dict[str, int]) -> None:
    children = list(parent)
    children.sort(key=lambda el: order_map.get(el.tag, 99))
    parent[:] = children


def _build_staff_details_element(
    meta: GuitarTrackMeta,
    *,
    staff_number: int | None = None,
    include_staff_lines: bool = True,
) -> ET.Element:
    attrib = {"number": str(staff_number)} if staff_number is not None else {}
    details = ET.Element("staff-details", attrib)
    if include_staff_lines:
        ET.SubElement(details, "staff-lines").text = str(len(meta.open_string_midi))
    for line_idx, midi_val in enumerate(reversed(meta.open_string_midi), start=1):
        pitch = music21.pitch.Pitch(midi=midi_val)
        tuning_el = ET.SubElement(details, "staff-tuning", {"line": str(line_idx)})
        ET.SubElement(tuning_el, "tuning-step").text = pitch.step
        alter_int = round(pitch.alter) if pitch.alter else 0
        if alter_int != 0:
            ET.SubElement(tuning_el, "tuning-alter").text = str(alter_int)
        ET.SubElement(tuning_el, "tuning-octave").text = str(int(pitch.octave or 0))
    if meta.capo_fret > 0:
        ET.SubElement(details, "capo").text = str(meta.capo_fret)
    return details


def _shift_note_octave(note_el: ET.Element, delta: int) -> None:
    oct_el = note_el.find("./pitch/octave")
    if oct_el is not None and (oct_val := try_int(oct_el.text)) is not None:
        oct_el.text = str(oct_val + delta)


def _set_note_subelement(note_el: ET.Element, tag: str, value: int, *, sort: bool = True) -> None:
    sub = note_el.find(tag)
    if sub is None:
        sub = ET.Element(tag)
        note_el.append(sub)
    sub.text = str(value)
    if sort:
        _sort_children_by_order(note_el, _NOTE_TAG_ORDER)


def _add_clef_el(
    attrs: ET.Element,
    sign: str,
    line: int,
    *,
    octave_change: int | None = None,
    number: int | None = None,
) -> None:
    attrib = {"number": str(number)} if number is not None else {}
    clef = ET.SubElement(attrs, "clef", attrib)
    ET.SubElement(clef, "sign").text = sign
    ET.SubElement(clef, "line").text = str(line)
    if octave_change is not None:
        ET.SubElement(clef, "clef-octave-change").text = str(octave_change)


def _apply_multivoice_fingering_placement(root: ET.Element) -> bool:
    """Set placement='above' on Voice 1 fingerings and 'below' on Voice 2+ on multi-voice Staff 1."""
    changed = False
    for measure in root.findall(".//measure"):
        staff1_notes = [n for n in measure.findall("note") if (n.findtext("staff") or "1") == "1"]
        voices = {v for n in staff1_notes if (v := n.findtext("voice"))}
        if len(voices) < 2:
            continue
        for note_el in staff1_notes:
            v_num = try_int(note_el.findtext("voice"))
            if v_num is None:
                continue
            placement = "above" if v_num == 1 else "below"
            for fing_el in note_el.findall("./notations/technical/fingering"):
                if fing_el.get("placement") != placement:
                    fing_el.set("placement", placement)
                    changed = True
    return changed


def _timeline_delta(child: ET.Element) -> int | None:
    if child.tag == "note":
        if child.find("grace") is not None or child.find("chord") is not None:
            return None
        return try_int(child.findtext("duration"))
    if child.tag == "forward":
        return try_int(child.findtext("duration"))
    if child.tag == "backup":
        dur = try_int(child.findtext("duration"))
        return -dur if dur is not None else None
    return None


def _strip_technical_tags(note_el: ET.Element, *tag_names: str) -> None:
    tech = note_el.find("notations/technical")
    if tech is None:
        return
    for tag in tag_names:
        for child in list(tech.findall(tag)):
            tech.remove(child)
    if not list(tech):
        notations = note_el.find("notations")
        if notations is not None:
            notations.remove(tech)
            if not list(notations):
                note_el.remove(notations)


def _apply_guitar_staff_layout(
    root: ET.Element,
    guitar_staff: GuitarStaffMode,
    guitar_meta: GuitarTrackMeta,
    *,
    instrument: Instrument = Instrument.GUITAR,
) -> bool:
    parts = root.findall("part")
    if not parts:
        return False
    part = parts[0]
    measures = part.findall("measure")
    if not measures:
        return False

    default_open = INSTRUMENT_SPECS[instrument].open_string_midi
    is_nonstandard = guitar_meta.open_string_midi != default_open or guitar_meta.capo_fret > 0
    if guitar_staff == GuitarStaffMode.NOTATION and not is_nonstandard:
        return False

    first_attrs = measures[0].find("attributes")
    if first_attrs is None:
        first_attrs = ET.Element("attributes")
        measures[0].insert(0, first_attrs)

    if guitar_staff == GuitarStaffMode.NOTATION:
        if not first_attrs.findall("staff-details"):
            first_attrs.append(_build_staff_details_element(guitar_meta, include_staff_lines=False))
            _sort_children_by_order(first_attrs, _ATTR_TAG_ORDER)
        return True

    transposes = list(first_attrs.findall("transpose"))
    had_8vb_transpose = any(try_int(tr.findtext("octave-change")) == -1 for tr in transposes)
    for sd_el in list(first_attrs.findall("staff-details")):
        first_attrs.remove(sd_el)

    if guitar_staff == GuitarStaffMode.TAB:
        for clef_el in list(first_attrs.findall("clef")):
            first_attrs.remove(clef_el)
        _add_clef_el(first_attrs, "TAB", 5)
        for tr_el in transposes:
            first_attrs.remove(tr_el)
        first_attrs.append(_build_staff_details_element(guitar_meta))
        _sort_children_by_order(first_attrs, _ATTR_TAG_ORDER)
        for later_m in measures[1:]:
            for attrs in later_m.findall("attributes"):
                for clef_el in list(attrs.findall("clef")):
                    if clef_el.findtext("sign") != "TAB":
                        attrs.remove(clef_el)
        if had_8vb_transpose:
            for note_el in part.findall(".//note"):
                _shift_note_octave(note_el, -1)
        return True

    # GuitarStaffMode.BOTH: Staff 1 Notation (written 8vb) + Staff 2 TAB (sounding)
    staves_el = first_attrs.find("staves")
    if staves_el is None:
        staves_el = ET.SubElement(first_attrs, "staves")
    staves_el.text = "2"

    clefs = first_attrs.findall("clef")
    if clefs:
        clefs[0].set("number", "1")
    elif instrument == Instrument.BASS:
        _add_clef_el(first_attrs, "F", 4, octave_change=-1, number=1)
    else:
        _add_clef_el(first_attrs, "G", 2, octave_change=-1, number=1)
    _add_clef_el(first_attrs, "TAB", 5, number=2)

    for tr_el in transposes:
        tr_el.set("number", "1")
    first_attrs.append(_build_staff_details_element(guitar_meta, staff_number=2))
    _sort_children_by_order(first_attrs, _ATTR_TAG_ORDER)
    for later_m in measures[1:]:
        for clef_el in later_m.findall("./attributes/clef"):
            if "number" not in clef_el.attrib:
                clef_el.set("number", "1")

    voice_shift = max(
        4,
        max(
            (
                v
                for m in measures
                for ch in m
                if ch.tag == "note" and (v := try_int(ch.findtext("voice"))) is not None
            ),
            default=0,
        ),
    )

    for measure in measures:
        orig_children = list(measure)
        timeline_elems: list[ET.Element] = []
        prefix_elems: list[ET.Element] = []
        prefix_delta = 0
        seen_note = False
        staff1_cursor = 0
        for child in orig_children:
            if child.tag not in {"note", "forward", "backup"}:
                continue
            delta = _timeline_delta(child)
            if not seen_note:
                if child.tag == "note":
                    seen_note = True
                    if prefix_delta != 0:
                        timeline_elems.extend(prefix_elems)
                    timeline_elems.append(child)
                else:
                    prefix_elems.append(child)
                    if delta is not None:
                        prefix_delta += delta
            else:
                timeline_elems.append(child)
            if delta is not None:
                staff1_cursor += delta

        if not timeline_elems:
            continue

        cloned_staff2: list[ET.Element] = []
        for elem in timeline_elems:
            clone = copy.deepcopy(elem)
            if elem.tag == "note":
                orig_voice = try_int(elem.findtext("voice"))
                if orig_voice is None:
                    orig_voice = 1
                    _set_note_subelement(elem, "voice", orig_voice, sort=False)
                _strip_technical_tags(elem, "string", "fret")
                _set_note_subelement(elem, "staff", 1)

                if had_8vb_transpose:
                    _shift_note_octave(clone, -1)
                _set_note_subelement(clone, "voice", orig_voice + voice_shift, sort=False)
                for drop_tag in ("stem", "beam", "accidental", "notehead", "lyric"):
                    for d_el in list(clone.findall(drop_tag)):
                        clone.remove(d_el)
                _strip_technical_tags(clone, "fingering")
                _set_note_subelement(clone, "staff", 2)
            cloned_staff2.append(clone)

        insert_pos = len(orig_children)
        right_bar = measure.find("barline[@location='right']")
        if right_bar is not None:
            insert_pos = list(measure).index(right_bar)

        extras: list[ET.Element] = []
        if staff1_cursor > 0:
            backup_el = ET.Element("backup")
            ET.SubElement(backup_el, "duration").text = str(staff1_cursor)
            extras.append(backup_el)
        extras.extend(cloned_staff2)
        for offset_i, new_el in enumerate(extras):
            measure.insert(insert_pos + offset_i, new_el)

    return True


def _validate_part_measures(parts: list[ET.Element]) -> None:
    """Ensure no measure contains duplicate whole-bar rests per staff or overflows its time signature."""
    for part in parts:
        divisions: int | None = None
        beats: int | None = None
        beat_type: int | None = None
        senza_misura = False

        for measure in part.findall("measure"):
            m_num = measure.attrib.get("number", "?")
            rests_by_staff_voice: dict[tuple[str, str], int] = {}
            for note_el in measure.findall("./note"):
                rest_el = note_el.find("rest")
                if rest_el is not None and rest_el.attrib.get("measure") == "yes":
                    staff_id = note_el.findtext("staff") or "1"
                    voice_id = note_el.findtext("voice") or "1"
                    key = (staff_id, voice_id)
                    rests_by_staff_voice[key] = rests_by_staff_voice.get(key, 0) + 1
            if any(cnt > 1 for cnt in rests_by_staff_voice.values()):
                raise ValueError(f"Measure {m_num} contains duplicate whole-measure rests")

            for attrs in measure.findall("attributes"):
                if (div_val := try_int(attrs.findtext("divisions"))) is not None:
                    divisions = div_val
                time_el = attrs.find("time")
                if time_el is not None:
                    if time_el.find("senza-misura") is not None:
                        senza_misura = True
                    else:
                        senza_misura = False
                        b_val = try_int(time_el.findtext("beats"))
                        bt_val = try_int(time_el.findtext("beat-type"))
                        if b_val and bt_val and b_val > 0 and bt_val > 0:
                            beats, beat_type = b_val, bt_val

            if senza_misura or divisions is None or beats is None or beat_type is None:
                continue
            if measure.attrib.get("implicit") == "yes":
                continue

            expected_divs = Fraction(divisions * beats * 4, beat_type)
            cursor = 0
            max_cursor = 0
            for child in measure:
                if (delta := _timeline_delta(child)) is not None:
                    cursor += delta
                    max_cursor = max(max_cursor, cursor)

            if max_cursor > expected_divs + 1:
                raise ValueError(
                    f"Measure {m_num} overflows active {beats}/{beat_type} meter "
                    f"({max_cursor} > {expected_divs} divisions)"
                )


def _postprocess_and_validate_xml(
    xml_path: Path,
    *,
    instrument: Instrument = Instrument.GUITAR,
    guitar_staff: GuitarStaffMode = GuitarStaffMode.NOTATION,
    guitar_meta: GuitarTrackMeta | None = None,
) -> ExportMetrics:
    """Redistribute chord technical tags, apply guitar staff layout, validate, and count."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag not in ("score-partwise", "score-timewise"):
        raise ValueError(f"Invalid MusicXML root element: {root.tag}")

    changed = _redistribute_chord_technical_tags(root)
    changed = _normalize_power_chord_harmonies(root) or changed
    if guitar_meta is not None:
        changed = (
            _apply_guitar_staff_layout(root, guitar_staff, guitar_meta, instrument=instrument)
            or changed
        )
    changed = _apply_multivoice_fingering_placement(root) or changed
    if changed:
        ET.indent(tree, space="  ")
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)

    xml_measures = root.findall(".//measure")
    if not xml_measures:
        raise ValueError("Exported MusicXML contains zero <measure> elements")

    xml_notes = root.findall(".//note")
    for note_el in xml_notes:
        if note_el.find("grace") is None and note_el.find("duration") is None:
            raise ValueError("Exported MusicXML contains a <note> missing <duration>")

    parts = root.findall("part")
    if parts:
        _validate_part_measures(parts)

    has_linked_tab_staff = len(parts) == 1 and any(
        c.findtext("sign") == "TAB"
        for c in parts[0].findall("./measure[1]/attributes/clef[@number='2']")
    )
    measure_count = len(parts[0].findall("measure")) if parts else len(xml_measures)
    note_count = sum(
        1
        for n in xml_notes
        if n.find("rest") is None and not (has_linked_tab_staff and n.findtext("staff") == "2")
    )
    return ExportMetrics(
        measure_count=measure_count,
        note_count=note_count,
        chord_count=len(root.findall(".//harmony")),
        fingering_count=len(root.findall(".//technical/fingering")),
    )


def _write_mxl_zip(xml_path: Path, dest_zip: Path) -> None:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<container>\n"
        "  <rootfiles>\n"
        '    <rootfile full-path="score.musicxml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("score.musicxml", xml_path.read_bytes())


def write_mxl_from_musicxml(xml_path: Path, mxl_path: Path) -> Path:
    """Package an uncompressed .musicxml file into a compressed .mxl archive atomically."""
    mxl_path = Path(mxl_path)
    with atomic_write_path(mxl_path) as tmp_mxl:
        _write_mxl_zip(Path(xml_path), tmp_mxl)
    return mxl_path


def render_score_with_musescore(
    score_path: Path | str,
    render_format: RenderFormat | str,
    output_path: Path | None = None,
) -> Path:
    """Render an exported .musicxml/.mxl score via MuseScore Studio CLI (pdf/png/svg/mp3/wav)."""
    src = Path(score_path)
    if not src.is_file():
        raise FileNotFoundError(f"Score file not found for rendering: {src}")
    fmt = RenderFormat(render_format)
    target = Path(output_path) if output_path is not None else src.with_suffix(f".{fmt.value}")
    target.parent.mkdir(parents=True, exist_ok=True)
    run_musescore(
        src,
        target,
        missing_msg=(
            f"Rendering to {fmt.value.upper()} requires MuseScore Studio CLI ('mscore'), "
            "which was not found. Install MuseScore 4 or omit --render."
        ),
        fail_context=f"rendering {src.name} to {fmt.value}",
    )

    if target.is_file():
        return target
    if fmt in {RenderFormat.PNG, RenderFormat.SVG}:
        pages = sorted(target.parent.glob(f"{glob.escape(target.stem)}-*{target.suffix}"))
        if pages:
            return pages[0]
    raise RuntimeError(f"MuseScore completed without producing expected {target.name} output.")


def export_musicxml(
    score: music21.stream.Score,
    output_path: Path,
    instrument: Instrument,
    title: str | None = None,
    *,
    composer: str | None = None,
    guitar_staff: GuitarStaffMode = GuitarStaffMode.NOTATION,
    repair_overflows: bool = False,
) -> tuple[ExportMetrics, list[str]]:
    """Normalize, serialize, and validate a MusicXML (.musicxml or .mxl) score atomically."""
    warnings: list[str] = []
    output_path = Path(output_path)

    guitar_meta: GuitarTrackMeta | None = (
        resolve_fretted_meta(score.parts[0] if list(score.parts) else None, instrument)
        if instrument in FRETTED_INSTRUMENTS
        else None
    )

    normalized = normalize_score_structure(
        score,
        instrument=instrument,
        title=title,
        composer=composer,
        repair_overflows=repair_overflows,
        warnings=warnings,
    )
    is_mxl = output_path.suffix.lower() == ".mxl"
    with atomic_write_path(output_path) as tmp_path:
        xml_stage = tmp_path.with_suffix(".xml.stage") if is_mxl else tmp_path
        try:
            try:
                normalized.write("musicxml", fp=str(xml_stage))
            except (music21.exceptions21.Music21Exception, OSError, ValueError, TypeError) as exc:
                warnings.append(f"Enrichment tag fallback triggered during MusicXML write: {exc}")
                _strip_non_note_articulations(normalized)
                normalized.write("musicxml", fp=str(xml_stage))

            metrics = _postprocess_and_validate_xml(
                xml_stage,
                instrument=instrument,
                guitar_staff=guitar_staff,
                guitar_meta=guitar_meta,
            )
            if is_mxl:
                _write_mxl_zip(xml_stage, tmp_path)
        finally:
            if is_mxl:
                xml_stage.unlink(missing_ok=True)
    return metrics, warnings
