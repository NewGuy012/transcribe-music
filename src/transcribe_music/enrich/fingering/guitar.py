"""Biomechanical fretted-instrument Viterbi fingering + TAB (string/fret) and auto-capo solver."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, product
from typing import Literal

import music21

from transcribe_music.enrich.fingering.viterbi import (
    apply_string_articulations,
    pick_unique_string_candidates,
    solve_viterbi_with_cost,
)
from transcribe_music.models import FRETTED_INSTRUMENTS, INSTRUMENT_SPECS, Instrument
from transcribe_music.score_utils import (
    GuitarTrackMeta,
    element_midis,
    extract_tab_tags,
    get_guitar_track_meta,
    prepare_playable_notes,
    set_guitar_track_meta,
)

_MAX_FRET = 24
_AUTO_CAPO_MAX = 7


@dataclass(frozen=True)
class _GuitarPose:
    """Playable single-note or multi-note chord voicing on guitar strings."""

    notes_pose: tuple[tuple[int, int, int], ...]  # ((string_1_to_N, fret_0_to_24, finger_0_to_4), ...)
    anchor_fret: float
    span: int


def _single_note_candidates(
    sounding_midi: int,
    effective_open_midi: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Return all valid (string 1..N, fret 0..24) placements for one sounding MIDI pitch."""
    out: list[tuple[int, int]] = []
    for s_idx, open_midi in enumerate(effective_open_midi, start=1):
        fret = sounding_midi - open_midi
        if 0 <= fret <= _MAX_FRET:
            out.append((s_idx, fret))
    return out


def _poses_for_placement(s_num: int, fret: int) -> list[_GuitarPose]:
    if fret == 0:
        return [_GuitarPose(notes_pose=((s_num, 0, 0),), anchor_fret=1.0, span=0)]
    return [
        _GuitarPose(
            notes_pose=((s_num, fret, finger),),
            anchor_fret=max(1.0, float(fret - (finger - 1))),
            span=0,
        )
        for finger in (1, 2, 3, 4)
    ]


def _pose_from_note_tuples(tuples: list[tuple[int, int, int]]) -> _GuitarPose:
    frets = [f for _, f, _ in tuples if f > 0]
    return _GuitarPose(
        notes_pose=tuple(tuples),
        anchor_fret=float(min(frets)) if frets else 1.0,
        span=(max(frets) - min(frets)) if frets else 0,
    )


def _single_note_poses(
    sounding_midi: int,
    effective_open_midi: tuple[int, ...],
) -> list[_GuitarPose]:
    poses = [
        pose
        for s_num, fret in _single_note_candidates(sounding_midi, effective_open_midi)
        for pose in _poses_for_placement(s_num, fret)
    ]
    if not poses:
        clamped = min(
            max(sounding_midi, min(effective_open_midi)),
            max(effective_open_midi) + _MAX_FRET,
        )
        return _single_note_poses(clamped, effective_open_midi)
    return poses


def _assign_chord_fingers(combo: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> _GuitarPose:
    fretted = [(idx, s, f) for idx, (s, f) in enumerate(combo) if f > 0]
    if not fretted:
        poses = tuple((s, 0, 0) for s, _ in combo)
        return _GuitarPose(notes_pose=poses, anchor_fret=1.0, span=0)

    fret_vals = [f for _, _, f in fretted]
    min_f, max_f = min(fret_vals), max(fret_vals)
    span = max_f - min_f

    ordered_fretted = sorted(fretted, key=lambda item: (item[2], -item[1]))
    fingers_by_idx: dict[int, int] = {}
    barre_fret = min_f if sum(1 for f in fret_vals if f == min_f) >= 2 else None
    next_finger = 2 if barre_fret is not None else 1
    for orig_idx, _, f in ordered_fretted:
        if barre_fret is not None and f == barre_fret:
            fingers_by_idx[orig_idx] = 1
        else:
            offset_f = f - min_f + 1
            assigned = max(next_finger, min(4, offset_f))
            fingers_by_idx[orig_idx] = min(4, assigned)
            next_finger = min(4, fingers_by_idx[orig_idx] + 1)

    poses = tuple(
        (s, f, 0 if f == 0 else fingers_by_idx[idx]) for idx, (s, f) in enumerate(combo)
    )
    return _GuitarPose(notes_pose=poses, anchor_fret=float(min_f), span=span)


def _chord_poses(
    sounding_midis: list[int],
    effective_open_midi: tuple[int, ...],
) -> list[_GuitarPose]:
    """Generate playable guitar chord voicings (distinct strings, <= 4 fret span)."""
    per_note_opts = [_single_note_candidates(m, effective_open_midi) for m in sounding_midis]
    if any(not opts for opts in per_note_opts):
        return [
            _pose_from_note_tuples(
                [_single_note_poses(m, effective_open_midi)[0].notes_pose[0] for m in sounding_midis]
            )
        ]

    valid: list[_GuitarPose] = []
    for combo in islice(product(*per_note_opts), 4096):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        frets = [f for _, f in combo if f > 0]
        if frets and max(frets) - min(frets) > 4:
            continue
        valid.append(_assign_chord_fingers(combo))
        if len(valid) >= 24:
            break

    if not valid:
        picked = pick_unique_string_candidates(per_note_opts, lambda c: c[0])
        return [_pose_from_note_tuples([(s, f, 0 if f == 0 else 1) for s, f in picked])]

    valid.sort(key=lambda p: (p.span, p.anchor_fret))
    return valid[:12]


def _extract_locked_tab_poses(
    el: music21.note.Note | music21.chord.Chord,
    n_strings: int,
) -> list[_GuitarPose] | None:
    s_tags, f_tags = extract_tab_tags(el)
    expected_n = 1 if isinstance(el, music21.note.Note) else len(el.notes)
    if len(s_tags) != expected_n or len(f_tags) != expected_n:
        return None
    pairs = list(zip(s_tags, f_tags, strict=True))
    if not all(1 <= s <= n_strings and 0 <= f <= _MAX_FRET for s, f in pairs):
        return None

    if isinstance(el, music21.note.Note):
        return _poses_for_placement(*pairs[0])
    return [_assign_chord_fingers(pairs)]


def annotate_fretted_fingering(
    score: music21.stream.Score,
    instrument: Instrument = Instrument.GUITAR,
    *,
    preserve_existing_tab: bool = True,
    capo_override: int | Literal["auto"] | None = None,
) -> tuple[music21.stream.Score, int | None]:
    """Assign optimal fretted TAB (<string>, <fret>), left-hand <fingering>, and optional auto-capo."""
    if instrument not in FRETTED_INSTRUMENTS:
        raise ValueError(f"Unsupported fretted instrument: {instrument}")
    if not score.parts:
        return score, None
    part = score.parts[0]
    elements = prepare_playable_notes(part)
    if not elements:
        return score, None

    spec = INSTRUMENT_SPECS[instrument]
    meta = get_guitar_track_meta(part)
    open_strings = meta.open_string_midi if meta is not None else spec.open_string_midi
    authored_capo = meta.capo_fret if meta is not None else 0

    first_clef = part.recurse().getElementsByClass(music21.clef.Clef).first()
    is_written_8vb = part.atSoundingPitch is False or isinstance(
        first_clef, (music21.clef.Treble8vbClef, music21.clef.Bass8vbClef)
    )
    if is_written_8vb:
        transpose = spec.transpose_semitones
    elif part.atSoundingPitch is True or (
        instrument == Instrument.GUITAR and isinstance(first_clef, music21.clef.BassClef)
    ):
        transpose = 0
    else:
        pitches = [m for el in elements for m in element_midis(el)]
        written_floor = min(open_strings) + authored_capo + 12
        transpose = 0 if pitches and min(pitches) < written_floor else spec.transpose_semitones

    sounding_events = [[m + transpose for m in element_midis(el)] for el in elements]
    min_sounding = min((m for ev in sounding_events for m in ev), default=min(open_strings))

    def _unary(_step: int, pose: _GuitarPose) -> float:
        cost = 0.0
        for s_num, fret, finger in pose.notes_pose:
            cost += 0.35 * fret + (0.45 if finger == 4 else 0.0)
            if fret == 0:
                cost -= 0.4
            if 2 <= s_num <= max(2, len(open_strings) - 1):
                cost -= 0.1
        return cost + 0.5 * pose.span

    def _transition(_step: int, prev: _GuitarPose, cur: _GuitarPose) -> float:
        shift = abs(cur.anchor_fret - prev.anchor_fret)
        prev_avg_s = sum(p[0] for p in prev.notes_pose) / len(prev.notes_pose)
        cur_avg_s = sum(p[0] for p in cur.notes_pose) / len(cur.notes_pose)
        string_jump = abs(cur_avg_s - prev_avg_s)

        same_finger_penalty = 0.0
        if len(prev.notes_pose) == 1 and len(cur.notes_pose) == 1:
            ps, pf, pfin = prev.notes_pose[0]
            cs, cf, cfin = cur.notes_pose[0]
            if pfin != 0 and pfin == cfin and (ps != cs or pf != cf):
                same_finger_penalty = 0.9

        return 1.6 * shift + 0.25 * string_jump + same_finger_penalty

    def _solve_for_capo(capo_fret: int, *, allow_locked: bool) -> tuple[list[_GuitarPose], float]:
        effective_open = tuple(m + capo_fret for m in open_strings)
        states_per_step: list[list[_GuitarPose]] = []
        for el, sounding_midis in zip(elements, sounding_events, strict=True):
            locked = (
                _extract_locked_tab_poses(el, len(effective_open))
                if allow_locked
                else None
            )
            if locked is not None:
                states_per_step.append(locked)
            elif isinstance(el, music21.note.Note):
                states_per_step.append(_single_note_poses(sounding_midis[0], effective_open))
            else:
                states_per_step.append(_chord_poses(sounding_midis, effective_open))
        return solve_viterbi_with_cost(states_per_step, _unary, _transition)

    if capo_override == "auto":
        lowest_open = min(open_strings)
        candidates = [0, *(c for c in range(1, _AUTO_CAPO_MAX + 1) if min_sounding >= lowest_open + c)]
        best_capo = 0
        best_poses: list[_GuitarPose] = []
        best_score = float("inf")
        n_els = len(elements)
        for cand_capo in candidates:
            poses, raw_cost = _solve_for_capo(cand_capo, allow_locked=False)
            # Mild ergonomic penalty favors open/capo-0 unless a capo genuinely reduces left-hand effort
            adj_cost = raw_cost + (0.04 * n_els + 0.25) * cand_capo
            if adj_cost < best_score - 1e-6:
                best_score = adj_cost
                best_capo = cand_capo
                best_poses = poses
        chosen_capo = best_capo
        reported_capo: int | None = best_capo
        set_guitar_track_meta(
            part, GuitarTrackMeta(open_string_midi=open_strings, capo_fret=chosen_capo)
        )
    elif capo_override is not None:
        chosen_capo = int(capo_override)
        reported_capo = chosen_capo
        allow_locked = preserve_existing_tab and chosen_capo == authored_capo
        best_poses, _ = _solve_for_capo(chosen_capo, allow_locked=allow_locked)
        set_guitar_track_meta(
            part, GuitarTrackMeta(open_string_midi=open_strings, capo_fret=chosen_capo)
        )
    else:
        chosen_capo = authored_capo
        reported_capo = chosen_capo if chosen_capo > 0 else None
        best_poses, _ = _solve_for_capo(chosen_capo, allow_locked=preserve_existing_tab)

    drop_types = (
        music21.articulations.Fingering,
        music21.articulations.StringIndication,
        music21.articulations.FretIndication,
    )
    for el in elements:
        el.articulations = [a for a in el.articulations if not isinstance(a, drop_types)]

    apply_string_articulations(elements, best_poses, include_fret=True)
    for el in elements:
        if any(isinstance(a, music21.articulations.Harmonic) for a in el.articulations):
            el.articulations = [
                a for a in el.articulations if not isinstance(a, music21.articulations.Fingering)
            ]
    return score, reported_capo


def annotate_guitar_fingering(
    score: music21.stream.Score,
    *,
    preserve_existing_tab: bool = True,
) -> music21.stream.Score:
    """Assign optimal guitar TAB (<string>, <fret>) and left-hand <fingering>."""
    return annotate_fretted_fingering(
        score,
        Instrument.GUITAR,
        preserve_existing_tab=preserve_existing_tab,
    )[0]
