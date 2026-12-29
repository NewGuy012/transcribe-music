"""Pure symbolic Viterbi HMM chord recognizer with adaptive meter-aware segmentation."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from operator import itemgetter

import music21

from transcribe_music.models import ChordWindowMode, Instrument
from transcribe_music.score_utils import (
    element_midis,
    is_playable_note,
    iter_playable_notes,
)
from transcribe_music.theory import DIATONIC_PCS as _DIATONIC_PCS
from transcribe_music.theory import (
    diatonic_pcs_for_fifths,
    resolve_initial_key,
)

_SHARP_ROOT_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_ROOT_NAMES = ("C", "D-", "D", "E-", "E", "F", "G-", "G", "A-", "A", "B-", "B")
_NEUTRAL_ROOT_NAMES = ("C", "C#", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B")
_STEP_ORDER = ("C", "D", "E", "F", "G", "A", "B")
_INTERVAL_TO_STEP_OFFSET: dict[int, int] = {
    0: 0,
    2: 1,
    3: 2,
    4: 2,
    5: 3,
    6: 4,
    7: 4,
    8: 4,
    9: 6,  # diminished 7th interval in dim7 chords (e.g. E -> Db)
    10: 6,
    11: 6,
}

_BASE_QUALITIES: list[tuple[str, tuple[int, ...], float]] = [
    ("", (0, 4, 7), 1.0),
    ("m", (0, 3, 7), 1.0),
    ("7", (0, 4, 7, 10), 0.97),
    ("maj7", (0, 4, 7, 11), 0.92),
    ("m7", (0, 3, 7, 10), 0.96),
    ("dim", (0, 3, 6), 0.85),
    ("dim7", (0, 3, 6, 9), 0.94),
    ("ø7", (0, 3, 6, 10), 0.94),
    ("aug", (0, 4, 8), 0.82),
]
_GUITAR_QUALITIES: list[tuple[str, tuple[int, ...], float]] = [
    ("5", (0, 7), 0.88),
    ("sus4", (0, 5, 7), 0.85),
    ("sus2", (0, 2, 7), 0.85),
    ("add9", (0, 4, 7, 2), 0.91),
]
# suffix -> (required_ivs, forbidden_ivs, forb_thresh, miss_req_penalty, forb_penalty)
_SUFFIX_RULES: dict[str, tuple[tuple[int, ...], tuple[int, ...], float, float, float]] = {
    "": ((4,), (), 1.0, 0.22, 0.0),
    "m": ((3,), (), 1.0, 0.22, 0.0),
    "7": ((4, 10), (), 1.0, 0.38, 0.0),
    "maj7": ((4, 11), (), 1.0, 0.38, 0.0),
    "m7": ((3, 10), (), 1.0, 0.38, 0.0),
    "dim": ((3, 6), (), 1.0, 0.38, 0.0),
    "dim7": ((3, 6, 9), (), 1.0, 0.38, 0.0),
    "ø7": ((3, 6, 10), (), 1.0, 0.38, 0.0),
    "aug": ((4, 8), (7,), 0.20, 0.38, 0.25),
    "5": ((7,), (3, 4), 0.15, 0.38, 0.25),
    "sus4": ((5, 7), (3, 4), 0.20, 0.38, 0.25),
    "sus2": ((2, 7), (3, 4), 0.20, 0.38, 0.25),
    "add9": ((4, 2), (), 1.0, 0.38, 0.0),
}
_TRIAD_SUFFIXES = frozenset({"", "m"})

_BASS_REGISTER_CUTOFF_MIDI = 53  # Below F3: boosts bass/Travis-picking fundamentals
_BASS_REGISTER_WEIGHT = 1.25
_MAX_PEDAL_WEIGHT_QL = 2.0
_ANTICIPATION_WEIGHT = 0.25
_DOM_EXT_PENALTY_SCALE = 0.20
_MISSING_ROOT_PENALTY = 0.40
_UNEXPLAINED_TONE_PENALTY = 0.45
_DIATONIC_NONCHORD_SCALE = 0.49  # 0.49 * 0.45 ~= 0.22 diatonic vs 0.45 chromatic
_UNPLAYED_CHROMATIC_PENALTY = 0.06
_SINGLE_PC_STAY_BONUS = 0.25
# Krumhansl-Schmuckler major/minor profiles for lightweight rolling local-key polarity
_KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def _norm_profile(vals: tuple[float, ...]) -> tuple[float, ...]:
    mean = sum(vals) / 12.0
    centered = [v - mean for v in vals]
    denom = math.hypot(*centered)
    return tuple(v / denom for v in centered)


_KS_MAJOR_N = _norm_profile(_KS_MAJOR)
_KS_MINOR_N = _norm_profile(_KS_MINOR)
_MAJOR_FIFTHS = (0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5)
_MINOR_FIFTHS = (-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2)


@dataclass(frozen=True)
class _ChordTemplate:
    suffix: str
    root_pc: int
    chord_pcs: frozenset[int]
    dom_ext_pcs: frozenset[int]
    vector: tuple[float, ...]
    req_pcs: tuple[int, ...] = ()
    forb_pcs: tuple[int, ...] = ()
    forb_thresh: float = 1.0
    miss_req_penalty: float = 0.0
    forb_penalty: float = 0.0


@dataclass(frozen=True)
class _NoteEvent:
    onset: float
    end: float
    midis: tuple[int, ...]
    tied_out: bool


@dataclass(frozen=True)
class _WindowFeatures:
    chroma: list[float]
    raw_pc_weights: list[float]
    energy: float
    distinct_pcs: int
    solo_pc: int | None
    opening_bass_pc: int | None
    opening_bass_dur: float
    overall_bass_pc: int | None
    overall_bass_dur: float


@dataclass(frozen=True)
class _BarSpec:
    start: float
    end: float
    full_bar: float
    beat_ql: float
    beat_count: int


def _build_templates(qualities: list[tuple[str, tuple[int, ...], float]]) -> list[_ChordTemplate]:
    templates: list[_ChordTemplate] = []
    for root_pc in range(12):
        for suffix, intervals, prior_weight in qualities:
            vec = [0.0] * 12
            for idx, interval in enumerate(intervals):
                pc = (root_pc + interval) % 12
                vec[pc] = 1.0 if idx == 0 else (0.85 if idx == 1 else 0.7)
            scale = prior_weight / (math.hypot(*vec) + 1e-8)
            chord_pcs = frozenset((root_pc + iv) % 12 for iv in intervals)
            dom_ext_pcs = (
                frozenset({(root_pc + 2) % 12, (root_pc + 9) % 12})
                if suffix == "7"
                else frozenset()
            )
            req_ivs, forb_ivs, forb_thresh, miss_pen, forb_pen = _SUFFIX_RULES[suffix]
            templates.append(
                _ChordTemplate(
                    suffix=suffix,
                    root_pc=root_pc,
                    chord_pcs=chord_pcs,
                    dom_ext_pcs=dom_ext_pcs,
                    vector=tuple(v * scale for v in vec),
                    req_pcs=tuple((root_pc + iv) % 12 for iv in req_ivs),
                    forb_pcs=tuple((root_pc + iv) % 12 for iv in forb_ivs),
                    forb_thresh=forb_thresh,
                    miss_req_penalty=miss_pen,
                    forb_penalty=forb_pen,
                )
            )
    return templates


_BASE_TEMPLATES = _build_templates(_BASE_QUALITIES)
_GUITAR_TEMPLATES = _build_templates(_BASE_QUALITIES + _GUITAR_QUALITIES)


def _root_name(pc: int, sharps: int) -> str:
    if sharps < 0:
        return _FLAT_ROOT_NAMES[pc % 12]
    if sharps > 0:
        return _SHARP_ROOT_NAMES[pc % 12]
    return _NEUTRAL_ROOT_NAMES[pc % 12]


def _spell_chord_bass(root_str: str, root_pc: int, bass_pc: int, sharps: int) -> str:
    """Spell a chord-tone bass strictly from the chord's root spelling and diatonic interval."""
    iv = (bass_pc - root_pc) % 12
    step_off = _INTERVAL_TO_STEP_OFFSET.get(iv)
    if step_off is None or not root_str:
        return _root_name(bass_pc, sharps)
    root_step = root_str[0]
    if root_step not in _DIATONIC_PCS:
        return _root_name(bass_pc, sharps)
    bass_step = _STEP_ORDER[(_STEP_ORDER.index(root_step) + step_off) % 7]
    alter = (bass_pc - _DIATONIC_PCS[bass_step] + 6) % 12 - 6
    if abs(alter) > 1:
        return _root_name(bass_pc, sharps)
    acc = "#" * alter if alter > 0 else "-" * (-alter)
    return f"{bass_step}{acc}"


def _resolve_key_context(
    ref_score: music21.stream.Score,
    *,
    need_roman_key: bool,
) -> tuple[list[tuple[float, int, music21.key.Key | None]], int, music21.key.Key | None]:
    """Extract sorted KeySignature timeline (with optional Key mode) and fallback Key."""
    anchor: music21.stream.Stream = ref_score.parts[0] if ref_score.parts else ref_score
    ks_events: list[tuple[float, music21.key.KeySignature]] = []
    for ks in anchor.recurse().getElementsByClass(music21.key.KeySignature):
        try:
            off = float(ks.getOffsetInHierarchy(anchor))
        except (music21.exceptions21.Music21Exception, ValueError, TypeError):
            off = 0.0
        ks_events.append((off, ks))
    ks_events.sort(key=lambda item: item[0])

    first_ks = ks_events[0][1] if ks_events else None
    resolved_key = (
        resolve_initial_key(ref_score, first_ks) if (not ks_events or need_roman_key) else None
    )
    if not ks_events:
        sharps = (
            int(resolved_key.sharps)
            if resolved_key is not None and resolved_key.sharps is not None
            else 0
        )
        return [], sharps, resolved_key
    sig_timeline = [
        (
            off,
            int(ks.sharps) if ks.sharps is not None else 0,
            ks if isinstance(ks, music21.key.Key) else None,
        )
        for off, ks in ks_events
    ]
    return sig_timeline, sig_timeline[0][1], resolved_key if need_roman_key else None


def _key_context_at_offset(
    sig_timeline: list[tuple[float, int, music21.key.Key | None]],
    fallback_sharps: int,
    fallback_key: music21.key.Key | None,
    beat_offset: float,
) -> tuple[int, music21.key.Key | None]:
    if not sig_timeline:
        return fallback_sharps, fallback_key
    idx = max(0, bisect_right(sig_timeline, beat_offset + 1e-6, key=itemgetter(0)) - 1)
    _, sharps, explicit_key = sig_timeline[idx]
    if explicit_key is not None:
        return sharps, explicit_key
    if sharps != sig_timeline[0][1]:
        return sharps, music21.key.KeySignature(sharps).asKey()
    return sharps, fallback_key


def _estimate_local_sharps(
    pc_weights: list[float],
    written_sharps: int,
) -> int:
    """Detect a strong opposite-polarity local modulation (e.g. F minor inside D major)."""
    total = sum(pc_weights)
    if total <= 1e-6:
        return written_sharps
    mean = total / 12.0
    centered = [w - mean for w in pc_weights]
    denom = math.hypot(*centered)
    if denom <= 1e-6:
        return written_sharps

    best_corr = -2.0
    best_fifths = written_sharps
    for tonic in range(12):
        maj_c = sum(centered[(tonic + i) % 12] * _KS_MAJOR_N[i] for i in range(12)) / denom
        if maj_c > best_corr:
            best_corr = maj_c
            best_fifths = _MAJOR_FIFTHS[tonic]
        min_c = sum(centered[(tonic + i) % 12] * _KS_MINOR_N[i] for i in range(12)) / denom
        if min_c > best_corr:
            best_corr = min_c
            best_fifths = _MINOR_FIFTHS[tonic]

    if best_fifths == 0 or (written_sharps != 0 and (best_fifths > 0) == (written_sharps > 0)):
        return written_sharps

    min_corr = 0.78 if written_sharps == 0 else 0.80
    written_pcs = diatonic_pcs_for_fifths(written_sharps)
    local_pcs = diatonic_pcs_for_fifths(best_fifths)
    written_oop = sum(w for pc, w in enumerate(pc_weights) if pc not in written_pcs)
    local_oop = sum(w for pc, w in enumerate(pc_weights) if pc not in local_pcs)
    if written_oop <= 0.0:
        return written_sharps
    if (best_corr >= min_corr and local_oop <= 0.70 * written_oop) or (
        best_corr >= 0.68 and local_oop <= 0.50 * written_oop
    ):
        return best_fifths
    return written_sharps


def _chunk_span(start: float, end: float, step: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    cur = start
    while cur < end - 1e-6:
        nxt = min(end, cur + step)
        if nxt - cur > 1e-6:
            out.append((cur, nxt))
        cur = nxt
    return out


def _collect_bar_specs(
    anchor_part: music21.stream.Part,
    fallback_ref_part: music21.stream.Part | None,
    total_beats: float,
) -> list[_BarSpec]:
    measures = list(anchor_part.getElementsByClass(music21.stream.Measure))
    if not measures and fallback_ref_part is not None:
        measures = list(fallback_ref_part.getElementsByClass(music21.stream.Measure))
    if not measures:
        return []

    specs: list[_BarSpec] = []
    active_ts = music21.meter.TimeSignature("4/4")
    n_measures = len(measures)
    for idx, m in enumerate(measures):
        if (ts := m.getElementsByClass(music21.meter.TimeSignature).first()) is not None:
            active_ts = ts
        m_start = float(m.offset)
        m_end = (
            min(total_beats, float(measures[idx + 1].offset))
            if idx + 1 < n_measures
            else max(total_beats, m_start + float(m.duration.quarterLength))
        )
        if m_end <= m_start + 1e-6:
            continue
        full_bar = max(0.5, float(active_ts.barDuration.quarterLength))
        beat_ql = max(0.25, float(active_ts.beatDuration.quarterLength))
        beat_count = max(1, int(getattr(active_ts, "beatCount", round(full_bar / beat_ql))))
        specs.append(
            _BarSpec(
                start=m_start,
                end=m_end,
                full_bar=full_bar,
                beat_ql=beat_ql,
                beat_count=beat_count,
            )
        )
    if specs and specs[0].start > 1e-6:
        specs.insert(0, _BarSpec(0.0, specs[0].start, specs[0].start, max(0.25, specs[0].start), 1))
    if specs and specs[-1].end < total_beats - 1e-6:
        tail = total_beats - specs[-1].end
        specs.append(_BarSpec(specs[-1].end, total_beats, tail, max(0.25, tail), 1))
    return specs


def _build_chord_windows(
    bar_specs: list[_BarSpec],
    total_beats: float,
    window_beats: float,
    window_mode: ChordWindowMode,
) -> list[tuple[float, float]]:
    """Build barline-aligned [start, end) beat windows respecting active time signatures & pickups."""
    if not bar_specs:
        step = {
            ChordWindowMode.AUTO: 4.0,
            ChordWindowMode.BAR: 4.0,
            ChordWindowMode.HALF_BAR: 2.0,
            ChordWindowMode.BEAT: 1.0,
        }.get(window_mode, window_beats)
        return _chunk_span(0.0, total_beats, step) or [(0.0, total_beats)]

    windows: list[tuple[float, float]] = []
    for spec in bar_specs:
        dur = spec.end - spec.start
        if window_mode in (ChordWindowMode.BAR, ChordWindowMode.AUTO):
            windows.append((spec.start, spec.end))
        elif window_mode == ChordWindowMode.HALF_BAR:
            if dur <= spec.beat_ql + 1e-6 or dur < 0.75 * spec.full_bar:
                windows.append((spec.start, spec.end))
            elif spec.beat_count % 2 == 0:
                mid = spec.start + 0.5 * dur
                windows.extend([(spec.start, mid), (mid, spec.end)])
            else:
                first_beats = (spec.beat_count + 1) // 2
                split_pt = min(spec.end, spec.start + first_beats * spec.beat_ql)
                if split_pt < spec.end - 1e-6:
                    windows.extend([(spec.start, split_pt), (split_pt, spec.end)])
                else:
                    windows.append((spec.start, spec.end))
        elif window_mode == ChordWindowMode.BEAT:
            windows.extend(_chunk_span(spec.start, spec.end, spec.beat_ql))
        else:
            windows.extend(_chunk_span(spec.start, spec.end, window_beats))
    return windows or [(0.0, total_beats)]


def _extract_note_events(
    score: music21.stream.Score,
) -> tuple[list[_NoteEvent], list[float], list[float]]:
    """Extract sorted sounding-pitch playable note events, skipping grace notes."""
    try:
        sounding_score = score.toSoundingPitch()
    except (music21.exceptions21.Music21Exception, ValueError, TypeError):
        sounding_score = score

    events: list[_NoteEvent] = []
    for el in iter_playable_notes(sounding_score.flatten()):
        if el.duration.isGrace:
            continue
        dur = float(el.duration.quarterLength)
        if dur <= 1e-6:
            continue
        midis = tuple(element_midis(el))
        if not midis:
            continue
        onset = float(el.offset)
        tied_out = el.tie is not None and el.tie.type in {"start", "continue"}
        events.append(_NoteEvent(onset=onset, end=onset + dur, midis=midis, tied_out=tied_out))
    events.sort(key=lambda e: e.onset)
    onsets = [ev.onset for ev in events]
    ends_prefix: list[float] = []
    running_max = 0.0
    for ev in events:
        running_max = max(running_max, ev.end)
        ends_prefix.append(running_max)
    return events, onsets, ends_prefix


def _compute_features_for_window(
    events: list[_NoteEvent],
    onsets: list[float],
    ends_prefix: list[float],
    w_start: float,
    w_end: float,
) -> _WindowFeatures:
    """Accumulate clamped, pedal-capped chroma, linear PC weights, and opening/overall bass."""
    win_dur = max(0.0, w_end - w_start)
    mid_pt = w_start + 0.5 * win_dur
    raw_chroma = [0.0] * 12
    open_low_midi: int | None = None
    open_low_dur = 0.0
    all_low_midi: int | None = None
    all_low_dur = 0.0
    fallback_low_midi: int | None = None
    fallback_low_dur = 0.0

    # Binary search upper bound: events starting before w_end
    hi = bisect_right(onsets, w_end - 1e-6)
    for i in range(hi - 1, -1, -1):
        if ends_prefix[i] <= w_start + 1e-6:
            break
        ev = events[i]
        if ev.end <= w_start + 1e-6:
            continue
        overlap = min(ev.end, w_end) - max(ev.onset, w_start)
        if overlap <= 1e-6:
            continue
        is_anticipation = (
            win_dur >= 2.0 and ev.onset >= w_end - 0.5 - 1e-6 and (ev.tied_out or win_dur >= 3.0)
        )
        eff_weight = min(overlap, _MAX_PEDAL_WEIGHT_QL) * (
            _ANTICIPATION_WEIGHT if is_anticipation else 1.0
        )
        open_overlap = (
            min(ev.end, mid_pt) - max(ev.onset, w_start)
            if (not is_anticipation and ev.onset < mid_pt - 1e-6)
            else 0.0
        )
        for midi_val in ev.midis:
            bass_boost = _BASS_REGISTER_WEIGHT if midi_val < _BASS_REGISTER_CUTOFF_MIDI else 1.0
            raw_chroma[midi_val % 12] += eff_weight * bass_boost
            if not is_anticipation:
                if open_overlap > 1e-6:
                    if open_low_midi is None or midi_val < open_low_midi:
                        open_low_midi = midi_val
                        open_low_dur = open_overlap
                    elif midi_val == open_low_midi:
                        open_low_dur += open_overlap
                if all_low_midi is None or midi_val < all_low_midi:
                    all_low_midi = midi_val
                    all_low_dur = overlap
                elif midi_val == all_low_midi:
                    all_low_dur += overlap
            elif fallback_low_midi is None or midi_val < fallback_low_midi:
                fallback_low_midi = midi_val
                fallback_low_dur = overlap
            elif midi_val == fallback_low_midi:
                fallback_low_dur += overlap

    raw_sum = sum(raw_chroma)
    raw_pc_weights = [v / raw_sum for v in raw_chroma] if raw_sum > 1e-8 else [0.0] * 12
    weighted = [math.sqrt(v) if v > 0.0 else 0.0 for v in raw_chroma]
    norm = math.hypot(*weighted)
    chroma = [v / norm for v in weighted] if norm > 1e-8 else [0.0] * 12
    present_pcs = [pc for pc, v in enumerate(raw_chroma) if v > 1e-6]
    if all_low_midi is None:
        all_low_midi, all_low_dur = fallback_low_midi, fallback_low_dur
    return _WindowFeatures(
        chroma=chroma,
        raw_pc_weights=raw_pc_weights,
        energy=norm,
        distinct_pcs=len(present_pcs),
        solo_pc=present_pcs[0] if len(present_pcs) == 1 else None,
        opening_bass_pc=open_low_midi % 12 if open_low_midi is not None else None,
        opening_bass_dur=open_low_dur,
        overall_bass_pc=all_low_midi % 12 if all_low_midi is not None else None,
        overall_bass_dur=all_low_dur,
    )


def _compute_features_by_window(
    events: list[_NoteEvent],
    onsets: list[float],
    ends_prefix: list[float],
    windows: list[tuple[float, float]],
) -> list[_WindowFeatures]:
    return [_compute_features_for_window(events, onsets, ends_prefix, ws, we) for ws, we in windows]


def _is_complete_dom(feat: _WindowFeatures, tmpl: _ChordTemplate) -> bool:
    return (
        tmpl.suffix == "7"
        and feat.chroma[tmpl.root_pc] >= 1e-3
        and all(feat.chroma[pc] >= 1e-3 for pc in tmpl.req_pcs)
    )


def _coverage(feat: _WindowFeatures, tmpl: _ChordTemplate) -> float:
    pcs = tmpl.chord_pcs | tmpl.dom_ext_pcs if _is_complete_dom(feat, tmpl) else tmpl.chord_pcs
    return sum(feat.raw_pc_weights[pc] for pc in pcs)


def _score_window_template(
    feat: _WindowFeatures,
    tmpl: _ChordTemplate,
    key_pcs: frozenset[int] | None,
) -> float:
    chroma = feat.chroma
    sim = sum(c * tv for c, tv in zip(chroma, tmpl.vector, strict=True))

    bass = feat.opening_bass_pc if feat.opening_bass_pc is not None else feat.overall_bass_pc
    if bass == tmpl.root_pc:
        sim += 0.16
    elif bass is not None and bass in tmpl.chord_pcs:
        sim += 0.08
    elif bass is not None:
        sim -= 0.04

    if chroma[tmpl.root_pc] < 1e-3:
        sim -= _MISSING_ROOT_PENALTY

    if tmpl.miss_req_penalty and not (feat.distinct_pcs == 1 and tmpl.suffix in _TRIAD_SUFFIXES):
        if any(chroma[pc] < 1e-3 for pc in tmpl.req_pcs):
            sim -= tmpl.miss_req_penalty

    if tmpl.forb_penalty and any(chroma[pc] >= tmpl.forb_thresh for pc in tmpl.forb_pcs):
        sim -= tmpl.forb_penalty

    complete_dom = _is_complete_dom(feat, tmpl)
    unexplained = 0.0
    for pc, w in enumerate(feat.raw_pc_weights):
        if w <= 0.0 or pc in tmpl.chord_pcs:
            continue
        if complete_dom and pc in tmpl.dom_ext_pcs:
            unexplained += w * _DOM_EXT_PENALTY_SCALE
        elif key_pcs is not None and pc not in key_pcs:
            unexplained += w
        else:
            unexplained += w * _DIATONIC_NONCHORD_SCALE
    sim -= _UNEXPLAINED_TONE_PENALTY * unexplained

    if key_pcs is not None:
        sim -= _UNPLAYED_CHROMATIC_PENALTY * sum(
            1 for pc in tmpl.chord_pcs if chroma[pc] < 1e-3 and pc not in key_pcs
        )

    return sim


def _viterbi_chords(
    features: list[_WindowFeatures],
    key_pcs_per_window: list[frozenset[int]],
    switch_penalty: float = 0.14,
    templates: list[_ChordTemplate] = _BASE_TEMPLATES,
) -> list[_ChordTemplate | None]:
    """Decode smoothest chord template sequence via Viterbi over strict template & bass scores."""
    n_win = len(features)
    n_states = len(templates)
    if n_win == 0:
        return []

    sims = [
        [_score_window_template(features[t], tmpl, key_pcs_per_window[t]) for tmpl in templates]
        for t in range(n_win)
    ]

    same_root_switch_penalty = min(switch_penalty, 0.04)
    dp = list(sims[0])
    back: list[list[int]] = []
    for t in range(1, n_win):
        prev_best_idx = max(range(n_states), key=dp.__getitem__)
        switch_val = dp[prev_best_idx] - switch_penalty
        cur_sims = sims[t]
        solo_pc = features[t].solo_pc
        best_by_root: dict[int, tuple[float, int]] = {}
        for ps in range(n_states):
            r = templates[ps].root_pc
            if r not in best_by_root or dp[ps] > best_by_root[r][0]:
                best_by_root[r] = (dp[ps], ps)
        cur_dp: list[float] = []
        cur_back: list[int] = []
        for s in range(n_states):
            cur_root = templates[s].root_pc
            stay_val = dp[s] + (
                _SINGLE_PC_STAY_BONUS
                if solo_pc is not None and solo_pc in templates[s].chord_pcs
                else 0.0
            )
            best_val, best_prev = (
                (stay_val, s) if stay_val >= switch_val else (switch_val, prev_best_idx)
            )
            sr_val, sr_prev = best_by_root[cur_root]
            if sr_prev != s and sr_val - same_root_switch_penalty > best_val:
                best_val = sr_val - same_root_switch_penalty
                best_prev = sr_prev
            cur_dp.append(best_val + cur_sims[s])
            cur_back.append(best_prev)
        dp = cur_dp
        back.append(cur_back)

    best_states = [0] * n_win
    best_states[-1] = max(range(n_states), key=dp.__getitem__)
    for t in range(n_win - 1, 0, -1):
        best_states[t - 1] = back[t - 1][best_states[t]]

    return [None if features[t].energy < 1e-6 else templates[best_states[t]] for t in range(n_win)]


def _candidate_bar_splits(spec: _BarSpec) -> list[list[tuple[float, float]]]:
    dur = spec.end - spec.start
    if dur <= spec.beat_ql + 1e-6 or dur < 0.75 * spec.full_bar:
        return []
    if spec.beat_count % 2 == 0:
        mid = spec.start + 0.5 * dur
        return [[(spec.start, mid), (mid, spec.end)]]
    if spec.beat_count == 3:
        cands: list[list[tuple[float, float]]] = []
        p1 = spec.start + spec.beat_ql
        p2 = spec.start + 2.0 * spec.beat_ql
        if p2 < spec.end - 1e-6:
            cands.append([(spec.start, p2), (p2, spec.end)])
            cands.append([(spec.start, p1), (p1, p2), (p2, spec.end)])
        return cands
    first_beats = (spec.beat_count + 1) // 2
    split_pt = spec.start + first_beats * spec.beat_ql
    return [[(spec.start, split_pt), (split_pt, spec.end)]] if split_pt < spec.end - 1e-6 else []


def _resolve_adaptive_windows(
    bar_specs: list[_BarSpec],
    bar_feats: list[_WindowFeatures],
    events: list[_NoteEvent],
    onsets: list[float],
    ends_prefix: list[float],
    bar_key_pcs: list[frozenset[int]],
    bar_templates: list[_ChordTemplate | None],
    templates: list[_ChordTemplate],
) -> list[tuple[float, float]]:
    """Split a bar only when meter-aligned sub-windows pass coverage, score, and bass guards."""
    out: list[tuple[float, float]] = []
    for idx, spec in enumerate(bar_specs):
        bar_tmpl = bar_templates[idx]
        bar_feat = bar_feats[idx]
        cands = _candidate_bar_splits(spec)
        if bar_tmpl is None or bar_feat.energy < 1e-6 or not cands:
            out.append((spec.start, spec.end))
            continue

        key_pcs = bar_key_pcs[idx]
        bar_cov = _coverage(bar_feat, bar_tmpl)
        bar_score = _score_window_template(bar_feat, bar_tmpl, key_pcs)
        bar_dur = max(1e-6, spec.end - spec.start)

        best_parts: list[tuple[float, float]] | None = None
        best_metric = -1.0
        for parts in cands:
            sub_feats = _compute_features_by_window(events, onsets, ends_prefix, parts)
            if any(sf.energy < 1e-6 for sf in sub_feats):
                continue
            sub_tmpls = [
                max(templates, key=lambda tm: _score_window_template(sf, tm, key_pcs))
                for sf in sub_feats
            ]
            if len({(tm.root_pc, tm.suffix) for tm in sub_tmpls}) < 2:
                continue

            if len(parts) == 2:
                c0, f0, f1 = sub_tmpls[0], sub_feats[0], sub_feats[1]
                ext0 = c0.chord_pcs | c0.dom_ext_pcs if _is_complete_dom(f0, c0) else c0.chord_pcs
                cov_second = sum(f1.raw_pc_weights[pc] for pc in ext0)
                bass1 = f1.opening_bass_pc if f1.opening_bass_pc is not None else f1.overall_bass_pc
                if cov_second >= 0.85 and (bass1 is None or bass1 in c0.chord_pcs):
                    continue

            split_cov = sum(
                ((we - ws) / bar_dur) * _coverage(sf, tm)
                for (ws, we), sf, tm in zip(parts, sub_feats, sub_tmpls, strict=True)
            )
            split_score = sum(
                ((we - ws) / bar_dur) * _score_window_template(sf, tm, key_pcs)
                for (ws, we), sf, tm in zip(parts, sub_feats, sub_tmpls, strict=True)
            )
            cov_gain = split_cov - bar_cov
            score_gain = split_score - bar_score
            min_cov_gain = 0.10 if len(parts) == 2 else 0.15
            if cov_gain < min_cov_gain or score_gain < 0.05:
                continue
            # Tiny 2-way tie-breaker avoids unnecessary 3-way splits when a 2-way split suffices
            metric = score_gain + 0.5 * cov_gain + (0.01 if len(parts) == 2 else 0.0)
            if metric > best_metric:
                best_metric = metric
                best_parts = parts

        out.extend(best_parts if best_parts is not None else [(spec.start, spec.end)])
    return out


def _format_window_label(
    tmpl: _ChordTemplate | None,
    feat: _WindowFeatures,
    window_beats: float,
    sharps: int,
    *,
    include_slash_chords: bool,
) -> str | None:
    if tmpl is None:
        return None
    root_str = _root_name(tmpl.root_pc, sharps)
    base_symbol = f"{root_str}{tmpl.suffix}"
    bass_pc = feat.opening_bass_pc if feat.opening_bass_pc is not None else feat.overall_bass_pc
    bass_dur = feat.opening_bass_dur if feat.opening_bass_pc is not None else feat.overall_bass_dur
    if (
        include_slash_chords
        and bass_pc is not None
        and bass_pc != tmpl.root_pc
        and (
            (bass_pc in tmpl.chord_pcs and bass_dur >= 0.25 * window_beats)
            or bass_dur >= 0.5 * window_beats
        )
    ):
        bass_str = _spell_chord_bass(root_str, tmpl.root_pc, bass_pc, sharps)
        return f"{base_symbol}/{bass_str}"
    return base_symbol


def _measure_resets_chord(
    measure: music21.stream.Measure,
    volta_start_ids: set[int],
    prev_measure_had_notes: bool,
    repeat_bar_chords: bool,
) -> bool:
    if repeat_bar_chords or not prev_measure_had_notes or id(measure) in volta_start_ids:
        return True
    if any(
        isinstance(b, music21.bar.Repeat) and b.direction == "start"
        for b in (measure.leftBarline, *measure.getElementsByClass(music21.bar.Repeat))
        if b is not None
    ):
        return True
    return bool(measure.getElementsByClass(music21.expressions.RehearsalMark))


def _rolling_local_sharps(
    windows: list[tuple[float, float]],
    features: list[_WindowFeatures],
    written_sharps: list[int],
    half_span_beats: float = 8.0,
) -> list[int]:
    out: list[int] = []
    for idx, (ws, we) in enumerate(windows):
        center = 0.5 * (ws + we)
        acc = [0.0] * 12
        for j, (js, je) in enumerate(windows):
            if je < center - half_span_beats or js > center + half_span_beats:
                continue
            w_dur = max(0.0, je - js)
            for pc in range(12):
                acc[pc] += features[j].raw_pc_weights[pc] * w_dur
        out.append(_estimate_local_sharps(acc, written_sharps[idx]))
    return out


def annotate_chords(
    score: music21.stream.Score,
    harmonic_reference_score: music21.stream.Score | None = None,
    window_beats: float | None = None,
    preserve_existing: bool = False,
    instrument: Instrument | None = None,
    include_slash_chords: bool = True,
    roman_numerals: bool = False,
    window_mode: ChordWindowMode | None = None,
    repeat_bar_chords: bool = False,
) -> music21.stream.Score:
    """Annotate score with smoothed <harmony> ChordSymbol objects and optional Roman numerals."""
    resolved_mode = (
        ChordWindowMode(window_mode)
        if window_mode is not None
        else (ChordWindowMode.FIXED if window_beats is not None else ChordWindowMode.AUTO)
    )
    resolved_beats = 2.0 if window_beats is None else float(window_beats)
    if not math.isfinite(resolved_beats) or resolved_beats <= 0.0:
        raise ValueError(f"window_beats must be a positive finite number, got {resolved_beats}")
    if not score.parts:
        return score

    target_part = score.parts[0]
    existing_chords = list(score.recurse().getElementsByClass(music21.harmony.ChordSymbol))
    if preserve_existing and existing_chords:
        return score

    for existing in existing_chords:
        if existing.activeSite is not None:
            existing.activeSite.remove(existing)
    for existing_expr in list(
        score.recurse().getElementsByClass(music21.expressions.TextExpression)
    ):
        if existing_expr.editorial.get("roman_numeral") and existing_expr.activeSite is not None:
            existing_expr.activeSite.remove(existing_expr)

    total_beats = float(target_part.highestTime)
    if total_beats <= 0:
        return score

    ref_score = harmonic_reference_score if harmonic_reference_score is not None else score
    sig_timeline, fallback_sharps, roman_key = _resolve_key_context(
        ref_score, need_roman_key=roman_numerals
    )
    fallback_ref_part = ref_score.parts[0] if ref_score.parts else None
    bar_specs = _collect_bar_specs(target_part, fallback_ref_part, total_beats)
    events, onsets, ends_prefix = _extract_note_events(ref_score)
    templates = _GUITAR_TEMPLATES if instrument == Instrument.GUITAR else _BASE_TEMPLATES

    windows = _build_chord_windows(bar_specs, total_beats, resolved_beats, resolved_mode)
    if resolved_mode == ChordWindowMode.AUTO and bar_specs:
        bar_sharps = [
            _key_context_at_offset(sig_timeline, fallback_sharps, roman_key, b.start)[0]
            for b in bar_specs
        ]
        bar_feats = _compute_features_by_window(events, onsets, ends_prefix, windows)
        bar_local_sharps = _rolling_local_sharps(windows, bar_feats, bar_sharps)
        bar_key_pcs = [diatonic_pcs_for_fifths(s) for s in bar_local_sharps]
        bar_decoded = _viterbi_chords(bar_feats, bar_key_pcs, templates=templates)
        windows = _resolve_adaptive_windows(
            bar_specs, bar_feats, events, onsets, ends_prefix, bar_key_pcs, bar_decoded, templates
        )

    features = _compute_features_by_window(events, onsets, ends_prefix, windows)
    key_contexts = [
        _key_context_at_offset(sig_timeline, fallback_sharps, roman_key, ws) for ws, _ in windows
    ]
    local_sharps = _rolling_local_sharps(windows, features, [s for s, _ in key_contexts])
    key_pcs_per_window = [diatonic_pcs_for_fifths(s) for s in local_sharps]
    decoded = _viterbi_chords(features, key_pcs_per_window, templates=templates)

    measures = list(target_part.getElementsByClass(music21.stream.Measure))
    measure_has_notes = {
        id(m): any(is_playable_note(el) for el in m.recurse().notes) for m in measures
    }
    volta_start_ids = {
        id(first_el)
        for rb in target_part.recurse().getElementsByClass(music21.spanner.RepeatBracket)
        if (first_el := rb.getFirst()) is not None
    }

    last_symbol: str | None = None
    last_measure_id: int | None = None
    prev_measure_had_notes = True
    placed_rest_measures: set[int] = set()
    m_idx = 0
    n_measures = len(measures)
    for w_idx, tmpl in enumerate(decoded):
        beat_offset, w_end = windows[w_idx]
        win_dur = max(0.25, w_end - beat_offset)
        _, active_rn_key = key_contexts[w_idx]
        label = _format_window_label(
            tmpl,
            features[w_idx],
            win_dur,
            local_sharps[w_idx],
            include_slash_chords=include_slash_chords,
        )
        if label is None:
            continue

        target: music21.stream.Stream = target_part
        insert_off = beat_offset
        should_insert = True
        if measures:
            while (
                m_idx < n_measures
                and float(measures[m_idx].offset)
                + float(measures[m_idx].duration.quarterLength)
                - 1e-6
                <= beat_offset
            ):
                prev_measure_had_notes = measure_has_notes[id(measures[m_idx])]
                m_idx += 1
            if m_idx < n_measures and float(measures[m_idx].offset) - 1e-6 <= beat_offset:
                m = measures[m_idx]
                target = m
                if id(m) != last_measure_id:
                    if _measure_resets_chord(
                        m, volta_start_ids, prev_measure_had_notes, repeat_bar_chords
                    ):
                        last_symbol = None
                    last_measure_id = id(m)
                if not measure_has_notes[id(m)]:
                    should_insert = id(m) not in placed_rest_measures
                    placed_rest_measures.add(id(m))
                    insert_off = 0.0
                else:
                    insert_off = max(0.0, beat_offset - float(m.offset))

        if label == last_symbol:
            continue
        try:
            cs = music21.harmony.ChordSymbol(label)
            cs.writeAsChord = False
        except (music21.exceptions21.Music21Exception, ValueError):
            continue

        rn_expr: music21.expressions.TextExpression | None = None
        if roman_numerals and active_rn_key is not None:
            try:
                rn = music21.roman.romanNumeralFromChord(cs, active_rn_key)
                rn_expr = music21.expressions.TextExpression(rn.figure)
                rn_expr.placement = "below"
                rn_expr.editorial["roman_numeral"] = True
            except (music21.exceptions21.Music21Exception, ValueError, TypeError):
                rn_expr = None

        if should_insert:
            target.insert(insert_off, cs)
            if rn_expr is not None:
                target.insert(insert_off, rn_expr)
        last_symbol = label

    return score
