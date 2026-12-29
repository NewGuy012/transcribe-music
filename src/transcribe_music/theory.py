"""Shared music theory, key/KS analysis, pitch spelling, tuning specs, and fretted pitch helpers."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import music21

from transcribe_music.models import FRETTED_INSTRUMENTS, INSTRUMENT_SPECS, Instrument
from transcribe_music.score_utils import (
    element_midis,
    iter_playable_notes,
    opening_container,
    to_sounding_score,
)

StepName = Literal["C", "D", "E", "F", "G", "A", "B"]
STEP_ORDER: tuple[StepName, ...] = ("C", "D", "E", "F", "G", "A", "B")
DIATONIC_PCS: dict[StepName, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

_SHARP_ROOT_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_ROOT_NAMES = ("C", "D-", "D", "E-", "E", "F", "G-", "G", "A-", "A", "B-", "B")
_NEUTRAL_ROOT_NAMES = ("C", "C#", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B")
_SHARP_SPELLING: tuple[tuple[StepName, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)
_FLAT_SPELLING: tuple[tuple[StepName, int], ...] = (
    ("C", 0),
    ("D", -1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("G", -1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)
_C_MAJOR_PCS = frozenset({0, 2, 4, 5, 7, 9, 11})
_KEY_INFER_BACKENDS = frozenset({"pyguitarpro", "gpif", "ascii_tab", "midi"})
_KEY_SCALE_CACHE: dict[int, frozenset[int]] = {}

# Krumhansl-Schmuckler major/minor profiles for lightweight key inference and rolling polarity.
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

_TUNING_PRESETS: dict[Instrument, dict[str, tuple[int, ...]]] = {
    Instrument.GUITAR: {
        "standard": (64, 59, 55, 50, 45, 40),
        "drop-d": (64, 59, 55, 50, 45, 38),
        "double-drop-d": (62, 59, 55, 50, 45, 38),
        "dadgad": (62, 57, 55, 50, 45, 38),
        "open-g": (62, 59, 55, 50, 43, 38),
        "open-d": (62, 57, 54, 50, 45, 38),
        "open-e": (64, 59, 56, 52, 47, 40),
        "eb": (63, 58, 54, 49, 44, 39),
        "d-standard": (62, 57, 53, 48, 43, 38),
    },
    Instrument.BASS: {
        "standard": (43, 38, 33, 28),
        "drop-d": (43, 38, 33, 26),
        "eb": (42, 37, 32, 27),
        "d-standard": (41, 36, 31, 26),
        "5-string": (43, 38, 33, 28, 23),
    },
}
_TUNING_ALIASES: dict[str, str] = {
    "dropd": "drop-d",
    "e-flat": "eb",
    "half-step-down": "eb",
    "5string": "5-string",
    "b-standard": "5-string",
}
_TUNING_TOKEN_RE = re.compile(r"^([A-Ga-g])([#b-]?)(-?\d+)$")
_KEY_SPEC_RE = re.compile(r"^([A-Ga-g])([#b-]?)(?:\s*(minor|min|major|maj)|(m))?$", re.IGNORECASE)


def root_name(pc: int, sharps: int) -> str:
    """Spell pitch class 0..11 using sharp, flat, or neutral key-signature conventions."""
    if sharps < 0:
        return _FLAT_ROOT_NAMES[pc % 12]
    if sharps > 0:
        return _SHARP_ROOT_NAMES[pc % 12]
    return _NEUTRAL_ROOT_NAMES[pc % 12]


def diatonic_pcs_for_fifths(fifths: int) -> frozenset[int]:
    """Return the 7 diatonic pitch classes for a key signature fifths count (-7..7)."""
    clamped = max(-7, min(7, fifths))
    if (cached := _KEY_SCALE_CACHE.get(clamped)) is not None:
        return cached
    ks = music21.key.KeySignature(clamped)
    alters = {ap.step: round(ap.alter) for ap in ks.alteredPitches}
    pcs = frozenset((base_pc + alters.get(step, 0)) % 12 for step, base_pc in DIATONIC_PCS.items())
    _KEY_SCALE_CACHE[clamped] = pcs
    return pcs


def spell_table_for_fifths(fifths: int) -> dict[int, tuple[StepName, int]]:
    """Build a pitch-class -> (step, alter) spelling table matching a key signature."""
    ks = music21.key.KeySignature(max(-7, min(7, fifths)))
    alters = {ap.step: round(ap.alter) for ap in ks.alteredPitches}
    table: dict[int, tuple[StepName, int]] = {
        (base_pc + alters.get(step, 0)) % 12: (step, alters.get(step, 0))
        for step, base_pc in DIATONIC_PCS.items()
    }
    chrom = _SHARP_SPELLING if fifths >= 0 else _FLAT_SPELLING
    for pc in range(12):
        table.setdefault(pc, chrom[pc])
    return table


def estimate_ks_key(pc_weights: Sequence[float]) -> tuple[int, str, int, float] | None:
    """Return (tonic_pc, mode, fifths, correlation) for the best Krumhansl-Schmuckler fit."""
    total = sum(pc_weights)
    if total <= 1e-6:
        return None
    mean = total / 12.0
    centered = [w - mean for w in pc_weights]
    denom = math.hypot(*centered)
    if denom <= 1e-6:
        return None

    best_corr = -2.0
    best: tuple[int, str, int] = (0, "major", 0)
    for tonic in range(12):
        maj_c = sum(centered[(tonic + i) % 12] * _KS_MAJOR_N[i] for i in range(12)) / denom
        if maj_c > best_corr:
            best_corr = maj_c
            best = (tonic, "major", _MAJOR_FIFTHS[tonic])
        min_c = sum(centered[(tonic + i) % 12] * _KS_MINOR_N[i] for i in range(12)) / denom
        if min_c > best_corr:
            best_corr = min_c
            best = (tonic, "minor", _MINOR_FIFTHS[tonic])
    return best[0], best[1], best[2], best_corr


def midi_label(midi: int) -> str:
    """Format a MIDI note number with standard 'b' flats (e.g. 'Eb2')."""
    return music21.pitch.Pitch(midi=midi).nameWithOctave.replace("-", "b")


def format_tuning_label(open_string_midi: tuple[int, ...]) -> str:
    """Format open string MIDI values (string 1..N) low-to-high, e.g. 'E2-A2-D3-G3-B3-E4'."""
    return "-".join(midi_label(m) for m in reversed(open_string_midi))


@dataclass(frozen=True)
class GuitarTrackMeta:
    """Fretted-instrument tuning and capo metadata attached to a Part."""

    open_string_midi: tuple[int, ...]  # Ordered string 1 (highest) -> string N (lowest)
    capo_fret: int = 0


def set_guitar_track_meta(part: music21.stream.Part, meta: GuitarTrackMeta) -> None:
    """Persist tuning and capo metadata in a Part's editorial dictionary."""
    part.editorial["guitar_meta"] = {
        "open_string_midi": tuple(int(m) for m in meta.open_string_midi),
        "capo_fret": max(0, int(meta.capo_fret)),
    }


def get_guitar_track_meta(part: music21.stream.Part) -> GuitarTrackMeta | None:
    """Retrieve tuning and capo metadata from a Part's editorial dictionary if valid."""
    raw = part.editorial.get("guitar_meta")
    if not isinstance(raw, dict):
        return None
    strings = raw.get("open_string_midi")
    if not isinstance(strings, (tuple, list)) or not strings:
        return None
    capo = int(raw.get("capo_fret", 0) or 0)
    return GuitarTrackMeta(
        open_string_midi=tuple(int(m) for m in strings),
        capo_fret=max(0, capo),
    )


def resolve_fretted_meta(
    part: music21.stream.Part | None,
    instrument: Instrument,
) -> GuitarTrackMeta:
    """Return attached fretted tuning/capo metadata or instrument defaults."""
    meta = get_guitar_track_meta(part) if part is not None else None
    return meta or GuitarTrackMeta(open_string_midi=INSTRUMENT_SPECS[instrument].open_string_midi)


def playable_midi_bounds(
    instrument: Instrument,
    meta: GuitarTrackMeta | None = None,
) -> tuple[int, int]:
    """Return sounding (midi_min, midi_max) bounds accounting for custom tuning/capo."""
    spec = INSTRUMENT_SPECS[instrument]
    if instrument in FRETTED_INSTRUMENTS and meta is not None:
        return (
            min(meta.open_string_midi) + meta.capo_fret,
            max(meta.open_string_midi) + meta.capo_fret + 24,
        )
    return spec.midi_min, spec.midi_max


def fretted_sounding_shift(
    part: music21.stream.Part,
    instrument: Instrument,
    *,
    pitches: Sequence[int] | None = None,
) -> int:
    """Return semitones to add to convert `part`'s pitches to sounding pitch (0 or -12)."""
    spec = INSTRUMENT_SPECS[instrument]
    if instrument not in FRETTED_INSTRUMENTS or spec.transpose_semitones == 0:
        return 0
    first_clef = part.recurse().getElementsByClass(music21.clef.Clef).first()
    inst = part.recurse().getElementsByClass(music21.instrument.Instrument).first()
    existing_tr = getattr(inst, "transposition", None) if inst is not None else None
    if (
        part.atSoundingPitch is False
        or (existing_tr is not None and getattr(existing_tr, "semitones", 0) != 0)
        or isinstance(first_clef, (music21.clef.Treble8vbClef, music21.clef.Bass8vbClef))
    ):
        return spec.transpose_semitones
    if part.atSoundingPitch is True or (
        instrument == Instrument.GUITAR and isinstance(first_clef, music21.clef.BassClef)
    ):
        return 0
    vals = (
        pitches
        if pitches is not None
        else [m for el in iter_playable_notes(part) for m in element_midis(el)]
    )
    if not vals:
        return spec.transpose_semitones
    meta = resolve_fretted_meta(part, instrument)
    written_floor = min(meta.open_string_midi) + meta.capo_fret - spec.transpose_semitones
    return 0 if min(vals) < written_floor else spec.transpose_semitones


def parse_tuning_spec(spec: str, instrument: Instrument) -> tuple[int, ...]:
    """Parse a tuning preset ('drop-d', 'dadgad') or low-to-high pitches into string 1..N MIDI."""
    if instrument not in FRETTED_INSTRUMENTS:
        raise ValueError(
            f"Custom tuning is only supported for fretted instruments, got {instrument.value}"
        )
    raw = spec.strip()
    if not raw:
        raise ValueError("Tuning specification cannot be empty.")

    preset_key = raw.lower().replace("_", "-").replace(" ", "-")
    preset_key = _TUNING_ALIASES.get(preset_key, preset_key)
    presets = _TUNING_PRESETS[instrument]
    if preset_key in presets:
        return presets[preset_key]

    tokens = [tok for tok in re.split(r"(?<=\d)-|[\s,]+", raw) if tok]
    if not (4 <= len(tokens) <= 8):
        raise ValueError(
            f"Unrecognized tuning {spec!r}. Expected a preset ({', '.join(sorted(presets))}) "
            "or 4..8 low-to-high pitches with octaves (e.g. 'D2-A2-D3-G3-B3-E4')."
        )

    midis: list[int] = []
    for tok in tokens:
        m = _TUNING_TOKEN_RE.match(tok)
        if not m:
            raise ValueError(
                f"Invalid pitch token {tok!r} in tuning {spec!r}. Expected pitch with octave (e.g. 'D2')."
            )
        step = m.group(1).upper()
        acc = "-" if m.group(2).lower() == "b" else m.group(2)
        octave = int(m.group(3))
        midi = int(music21.pitch.Pitch(f"{step}{acc}{octave}").midi)
        if not (0 <= midi <= 127):
            raise ValueError(f"Tuning pitch {tok!r} is outside valid MIDI range 0..127.")
        midis.append(midi)
    return tuple(reversed(midis))


def parse_key_spec(key_str: str) -> music21.key.Key:
    """Parse a user key specification like 'G', 'Bb', 'F#m', or 'A minor' into a music21 Key."""
    raw = key_str.strip()
    m = _KEY_SPEC_RE.match(raw)
    if not m:
        raise ValueError(
            f"Unrecognized musical key {key_str!r}. Examples: 'C', 'G', 'Bb', 'F#m', 'A minor'."
        )
    step = m.group(1).upper()
    acc = "-" if m.group(2).lower() == "b" else m.group(2)
    mode_raw = m.group(3) or m.group(4)
    if m.group(4) == "M" and m.group(3) is None:
        mode = "major"
    elif mode_raw and mode_raw.lower() in {"m", "min", "minor"}:
        mode = "minor"
    else:
        mode = "major"
    key_obj = music21.key.Key(f"{step}{acc}", mode)
    if key_obj.sharps is None or abs(int(key_obj.sharps)) > 7:
        raise ValueError(
            f"Unsupported key {key_str!r}: only standard key signatures (-7..7 accidentals) are supported."
        )
    return key_obj


def resolve_initial_key(
    score: music21.stream.Score,
    first_ks: music21.key.KeySignature | None,
) -> music21.key.Key:
    """Resolve an explicit or analyzed music21 Key consistent with `first_ks`."""
    if isinstance(first_ks, music21.key.Key):
        return first_ks
    try:
        analyzed = score.analyze("key")
        if isinstance(analyzed, music21.key.Key) and (
            first_ks is None
            or (
                analyzed.sharps is not None
                and first_ks.sharps is not None
                and int(analyzed.sharps) == int(first_ks.sharps)
            )
        ):
            return analyzed
    except (music21.exceptions21.Music21Exception, ValueError, TypeError):
        pass
    return first_ks.asKey() if first_ks is not None else music21.key.Key("C")


def respell_score_pitches(score: music21.stream.Score) -> None:
    """Respell sounding-pitch note spellings to match each measure's active key signature."""
    tables: dict[int, dict[int, tuple[StepName, int]]] = {}
    for part in score.parts:
        active_fifths = 0
        measures = list(part.getElementsByClass(music21.stream.Measure))
        containers: Sequence[music21.stream.Stream] = measures or [part]
        for container in containers:
            ks = container.getElementsByClass(music21.key.KeySignature).first()
            if ks is not None and ks.sharps is not None:
                active_fifths = int(ks.sharps)
            table = tables.get(active_fifths)
            if table is None:
                table = spell_table_for_fifths(active_fifths)
                tables[active_fifths] = table
            for el in iter_playable_notes(container):
                for p in el.pitches:
                    midi = int(p.midi)
                    step, alt = table[midi % 12]
                    cur_alt = round(p.alter) if p.alter else 0
                    if p.step == step and cur_alt == alt:
                        continue
                    p.step = step
                    p.accidental = music21.pitch.Accidental(alt) if alt != 0 else None
                    p.octave = (midi - alt - DIATONIC_PCS[step]) // 12 - 1


def set_opening_key(score: music21.stream.Score, key_obj: music21.key.Key) -> None:
    """Insert or replace the opening key signature across every part in `score`."""
    for part in score.parts:
        container = opening_container(part)
        existing = list(container.getElementsByClass(music21.key.KeySignature))
        if existing:
            for ks in existing:
                off = ks.offset
                container.remove(ks)
                container.insert(off, copy.deepcopy(key_obj))
        else:
            container.insert(0.0, copy.deepcopy(key_obj))


def _weighted_pc_histogram(score: music21.stream.Score) -> tuple[list[float], int]:
    sounding_ref = to_sounding_score(score)
    pc_weights = [0.0] * 12
    total_notes = 0
    for el in iter_playable_notes(sounding_ref):
        midis = element_midis(el)
        total_notes += len(midis)
        if el.duration.isGrace:
            continue
        w = min(2.0, max(0.125, float(el.duration.quarterLength)))
        for m in midis:
            pc_weights[m % 12] += w
    return pc_weights, total_notes


def refine_key_and_pitch_spelling(
    score: music21.stream.Score,
    reference_score: music21.stream.Score | None = None,
    *,
    backend: str | None,
    is_sounding_pitch_source: bool,
) -> None:
    """Refine untyped/MIDI mode, infer key for default-0 GP/MIDI/TAB, and respell pitches."""
    ref = reference_score if reference_score is not None else score
    parts = list(score.parts)
    if not parts:
        return

    first_ks = next(
        (
            ks
            for part in parts
            if (ks := opening_container(part).getElementsByClass(music21.key.KeySignature).first())
            is not None
        ),
        None,
    )
    all_fifths = {
        int(ks.sharps)
        for part in parts
        for ks in part.recurse().getElementsByClass(music21.key.KeySignature)
        if ks.sharps is not None
    }
    can_infer_key = backend in _KEY_INFER_BACKENDS and all_fifths <= {0}
    needs_mode_refine = first_ks is not None and (
        not isinstance(first_ks, music21.key.Key) or backend == "midi"
    )

    if can_infer_key or needs_mode_refine:
        pc_weights, total_notes = _weighted_pc_histogram(ref)
        ks_fit = estimate_ks_key(pc_weights)
        if ks_fit is not None:
            tonic_pc, mode, ana_fifths, corr = ks_fit
            analyzed = music21.key.Key(root_name(tonic_pc, ana_fifths), mode)
            if (
                needs_mode_refine
                and first_ks is not None
                and ana_fifths == first_ks.sharps
                and corr >= 0.70
                and not (isinstance(first_ks, music21.key.Key) and first_ks.mode == mode)
            ):
                set_opening_key(score, analyzed)
                if ref is not score:
                    set_opening_key(ref, analyzed)
            elif can_infer_key and 0 < abs(ana_fifths) <= 6 and corr >= 0.78 and total_notes >= 16:
                k_pcs = diatonic_pcs_for_fifths(ana_fifths)
                c_oop = sum(w for pc, w in enumerate(pc_weights) if pc not in _C_MAJOR_PCS)
                k_oop = sum(w for pc, w in enumerate(pc_weights) if pc not in k_pcs)
                if c_oop > 0.0 and k_oop <= 0.75 * c_oop:
                    set_opening_key(score, analyzed)
                    if ref is not score:
                        set_opening_key(ref, analyzed)

    if is_sounding_pitch_source:
        respell_score_pitches(score)
        if ref is not score:
            respell_score_pitches(ref)


def apply_score_transposition(
    score: music21.stream.Score,
    transpose_semitones: int,
    target_key: music21.key.Key | str | None,
    warnings: list[str],
) -> bool:
    """Transpose `score` in place by semitones or to `target_key`, returning True if pitch changed."""
    if target_key is None:
        if transpose_semitones == 0:
            return False
        score.transpose(transpose_semitones, inPlace=True)
        return True

    dst_key = target_key if isinstance(target_key, music21.key.Key) else parse_key_spec(target_key)
    anchor = score.parts[0] if list(score.parts) else score
    first_ks = next(iter(anchor.recurse().getElementsByClass(music21.key.KeySignature)), None)
    src_key = resolve_initial_key(score, first_ks)

    if src_key.mode != dst_key.mode:
        src_label = f"{src_key.tonic.name.replace('-', 'b')} {src_key.mode}"
        dst_label = dst_key.tonic.name.replace("-", "b")
        warnings.append(
            f"Source key is {src_label}; transposing to tonic {dst_label} preserving original mode intervals."
        )

    d_oct = 4
    s_pitch = music21.pitch.Pitch(src_key.tonic.name, octave=4)
    d_pitch = music21.pitch.Pitch(dst_key.tonic.name, octave=d_oct)
    iv = music21.interval.Interval(s_pitch, d_pitch)
    while iv.semitones > 6:
        d_oct -= 1
        d_pitch.octave = d_oct
        iv = music21.interval.Interval(s_pitch, d_pitch)
    while iv.semitones < -6:
        d_oct += 1
        d_pitch.octave = d_oct
        iv = music21.interval.Interval(s_pitch, d_pitch)

    had_ks = bool(list(score.recurse().getElementsByClass(music21.key.KeySignature)))
    needs_respell = src_key.tonic.name != dst_key.tonic.name
    if iv.semitones != 0 or needs_respell:
        score.transpose(iv, inPlace=True)
    if not had_ks:
        inserted_key = music21.key.Key(dst_key.tonic, src_key.mode)
        for part in score.parts:
            opening_container(part).insert(0.0, copy.deepcopy(inserted_key))
    return iv.semitones != 0
