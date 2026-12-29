"""music21 duration repair, OMR overfull measure re-barring, and score structure normalization."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TypeGuard

import music21

from transcribe_music.models import INSTRUMENT_SPECS, Instrument
from transcribe_music.score_utils import (
    coerce_to_score,
    ensure_piano_grand_staff,
    fill_stream_rest_gaps,
    is_playable_note,
    make_clef,
    mark_tie,
    replace_or_insert_initial_clef,
    to_frac,
)

_INSTRUMENT_FACTORIES = {
    Instrument.PIANO: music21.instrument.Piano,
    Instrument.GUITAR: music21.instrument.AcousticGuitar,
    Instrument.BASS: music21.instrument.ElectricBass,
    Instrument.VIOLIN: music21.instrument.Violin,
    Instrument.VIOLA: music21.instrument.Viola,
    Instrument.CELLO: music21.instrument.Violoncello,
}
_UNEXPORTABLE_DURATION_TYPES = frozenset({"inexpressible", "zero", "2048th", "duplex-maxima"})


def _is_playable_or_rest(
    el: object,
) -> TypeGuard[music21.note.Note | music21.chord.Chord | music21.note.Rest]:
    return isinstance(el, music21.note.Rest) or is_playable_note(el)


def _is_unexportable_element(el: object) -> bool:
    return (
        _is_playable_or_rest(el)
        and not el.duration.isGrace
        and el.duration.type in _UNEXPORTABLE_DURATION_TYPES
    )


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
                targets[b_idx].insert(min(bar_ql, off - b_idx * bar_ql), el)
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
        ensure_piano_grand_staff(score, parts[0], parts[1], replace_existing_parts=True)

    return score


def strip_non_note_articulations(score: music21.stream.Score) -> None:
    """Fallback cleanup if an exotic articulation/technical tag prevents XML export."""
    for n in score.recurse().notes:
        n.articulations = []
        for expr in list(n.expressions):
            if not isinstance(expr, music21.expressions.TextExpression):
                n.expressions.remove(expr)
    for h in list(score.recurse().getElementsByClass(music21.harmony.ChordSymbol)):
        if h.activeSite is not None:
            h.activeSite.remove(h)
