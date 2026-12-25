"""Shared music21 stream, tuning/key/slicing, MuseScore, and playable-note utilities."""

from __future__ import annotations

import copy
import math
import os
import re
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import music21

from transcribe_music.models import FRETTED_INSTRUMENTS, INSTRUMENT_SPECS, Instrument

StepName = Literal["C", "D", "E", "F", "G", "A", "B"]
_DIATONIC_PCS: dict[StepName, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_KEY_SCALE_CACHE: dict[int, frozenset[int]] = {}


def diatonic_pcs_for_fifths(fifths: int) -> frozenset[int]:
    """Return the 7 diatonic pitch classes for a key signature fifths count (-7..7)."""
    clamped = max(-7, min(7, fifths))
    if (cached := _KEY_SCALE_CACHE.get(clamped)) is not None:
        return cached
    ks = music21.key.KeySignature(clamped)
    alters = {ap.step: round(ap.alter) for ap in ks.alteredPitches}
    pcs = frozenset((base_pc + alters.get(step, 0)) % 12 for step, base_pc in _DIATONIC_PCS.items())
    _KEY_SCALE_CACHE[clamped] = pcs
    return pcs


def try_int(text: str | None) -> int | None:
    """Parse an integer string cleanly without failing on malformed signs."""
    if not text:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def find_executable(names: Sequence[str], candidates: Sequence[Path]) -> str | None:
    """Locate an executable on PATH or among standard fallback installation paths."""
    for name in names:
        if found := shutil.which(name):
            return found
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def find_musescore_executable() -> str | None:
    """Locate MuseScore Studio CLI executable on PATH or standard macOS/Linux/Windows locations."""
    return find_executable(
        ("mscore", "mscore4", "musescore", "musescore4", "musescore-portable"),
        (
            Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore"),
            Path("/Applications/MuseScore 3.app/Contents/MacOS/mscore"),
            Path.home() / "Applications" / "MuseScore 4.app" / "Contents" / "MacOS" / "mscore",
        ),
    )


def run_subprocess(
    cmd: Sequence[str],
    *,
    timeout: float,
    timeout_msg: str,
    cwd: Path | str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an external CLI tool capturing text output and raising RuntimeError on timeout."""
    try:
        return subprocess.run(
            list(cmd),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd is not None else None,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(timeout_msg) from exc


def run_musescore(
    src: Path,
    dst: Path,
    *,
    missing_msg: str,
    fail_context: str,
    timeout: float = 120.0,
) -> None:
    """Invoke MuseScore Studio CLI to convert or render `src` into `dst`."""
    mscore_bin = find_musescore_executable()
    if mscore_bin is None:
        raise RuntimeError(missing_msg)
    proc = run_subprocess(
        [mscore_bin, str(src.resolve()), "-o", str(dst.resolve())],
        timeout=timeout,
        timeout_msg=f"MuseScore timed out while {fail_context}.",
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
        raise RuntimeError(f"MuseScore failed {fail_context}: {detail}")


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


def _fix_slice_boundary_ties(kept: list[music21.stream.Measure]) -> None:
    """Clear or mend dangling ties on the opening/closing notes of a sliced measure range."""
    for st in list(kept[0].getElementsByClass(music21.stream.Voice)) or [kept[0]]:
        seen_start_pcs: set[tuple[int, ...]] = set()
        for el in iter_playable_notes(st):
            sig = tuple(element_midis(el))
            if el.tie is not None:
                if el.tie.type == "stop" and sig not in seen_start_pcs:
                    el.tie = None
                elif el.tie.type == "continue" and sig not in seen_start_pcs:
                    el.tie = music21.tie.Tie("start")
            if el.tie is not None and el.tie.type in {"start", "continue"}:
                seen_start_pcs.add(sig)
    for st in list(kept[-1].getElementsByClass(music21.stream.Voice)) or [kept[-1]]:
        open_pcs: set[tuple[int, ...]] = set()
        for el in reversed(list(iter_playable_notes(st))):
            sig = tuple(element_midis(el))
            if el.tie is not None:
                if el.tie.type == "start" and sig not in open_pcs:
                    el.tie = None
                elif el.tie.type == "continue" and sig not in open_pcs:
                    el.tie = music21.tie.Tie("stop")
            if el.tie is not None and el.tie.type in {"stop", "continue"}:
                open_pcs.add(sig)


def slice_score_measures(
    score: music21.stream.Score,
    start: int,
    end: int,
) -> music21.stream.Score:
    """Slice a Score to measures [start..end] while carrying forward active opening attributes."""
    if start < 1 or end < start:
        raise ValueError(f"Measure range must satisfy 1 <= start <= end, got {(start, end)}")

    sliced = copy.deepcopy(score)
    parts = list(sliced.parts)
    if not parts:
        raise ValueError("Cannot slice measures on a score with zero parts.")

    total_kept = 0
    max_measure_found = 0
    attr_classes: tuple[type[music21.base.Music21Object], ...] = (
        music21.clef.Clef,
        music21.meter.TimeSignature,
        music21.key.KeySignature,
        music21.tempo.MetronomeMark,
    )

    for part in parts:
        if not list(part.getElementsByClass(music21.stream.Measure)):
            part.makeMeasures(inPlace=True)
        measures = list(part.getElementsByClass(music21.stream.Measure))
        if not measures:
            continue

        has_explicit_numbers = any(m.number is not None and m.number > 0 for m in measures)
        active: dict[type[music21.base.Music21Object], music21.base.Music21Object] = {}
        kept: list[music21.stream.Measure] = []
        for idx, m in enumerate(measures, start=1):
            m_num = (
                m.number
                if (has_explicit_numbers and m.number is not None and m.number >= 0)
                else idx
            )
            max_measure_found = max(max_measure_found, m_num)
            if m_num < start:
                for cls in attr_classes:
                    found = list(m.getElementsByClass(cls))
                    if found:
                        active[cls] = found[-1]
            elif start <= m_num <= end:
                kept.append(m)

        if not kept:
            for m in measures:
                part.remove(m)
            for sp in list(part.getElementsByClass(music21.spanner.Spanner)):
                part.remove(sp)
            continue
        total_kept += len(kept)

        first_m = kept[0]
        for cls, attr_obj in active.items():
            has_opening = any(float(el.offset) == 0.0 for el in first_m.getElementsByClass(cls))
            if not has_opening:
                first_m.insert(0.0, copy.deepcopy(attr_obj))

        _fix_slice_boundary_ties(kept)

        for m in measures:
            part.remove(m)
        for m in kept:
            part.append(m)

        kept_ids = {id(el) for m in kept for el in m.recurse()}
        for sp in list(part.getElementsByClass(music21.spanner.Spanner)):
            if not all(id(c) in kept_ids for c in sp.getSpannedElements()):
                part.remove(sp)

    if total_kept == 0:
        raise ValueError(
            f"Measure range {start}-{end} matched no measures (score ends at measure {max_measure_found})."
        )
    return sliced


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


def midi_label(midi: int) -> str:
    """Format a MIDI note number with standard 'b' flats (e.g. 'Eb2')."""
    return music21.pitch.Pitch(midi=midi).nameWithOctave.replace("-", "b")


def format_tuning_label(open_string_midi: tuple[int, ...]) -> str:
    """Format open string MIDI values (string 1..N) low-to-high, e.g. 'E2-A2-D3-G3-B3-E4'."""
    return "-".join(midi_label(m) for m in reversed(open_string_midi))


def opening_container(part: music21.stream.Part) -> music21.stream.Stream:
    """Return Measure 1 of a measured Part, or the Part itself when unmeasured."""
    return part.getElementsByClass(music21.stream.Measure).first() or part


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


def build_fretted_element(
    note_specs: list[tuple[int, int | None, int | None]],
    duration: music21.duration.Duration,
) -> music21.note.Note | music21.chord.Chord:
    """Build a Note or Chord sorted ascending by MIDI pitch with aligned String/Fret tags."""
    deduped: dict[tuple[int, int | None], tuple[int | None, int | None]] = {}
    for midi_val, s_num, fret in note_specs:
        key = (midi_val, s_num)
        if key not in deduped:
            deduped[key] = (s_num, fret)
    ordered = sorted(deduped.items(), key=lambda item: (item[0][0], -(item[0][1] or 0)))

    pitches = [item[0][0] for item in ordered]
    if len(pitches) == 1:
        el: music21.note.Note | music21.chord.Chord = music21.note.Note(
            pitches[0], duration=duration
        )
    else:
        el = music21.chord.Chord(pitches, duration=duration)

    tabs = [item[1] for item in ordered]
    if all(s is not None and f is not None and s >= 1 and f >= 0 for s, f in tabs):
        for s_num, fret in tabs:
            assert s_num is not None and fret is not None
            el.articulations.append(music21.articulations.StringIndication(s_num))
            el.articulations.append(music21.articulations.FretIndication(fret))
    return el


def mark_tie(
    prev_el: music21.note.Note | music21.chord.Chord,
    cur_el: music21.note.Note | music21.chord.Chord,
) -> None:
    """Link two consecutive Note/Chord elements with MusicXML tie start/continue/stop."""
    if prev_el.tie is None:
        prev_el.tie = music21.tie.Tie("start")
    elif prev_el.tie.type == "stop":
        prev_el.tie = music21.tie.Tie("continue")
    cur_el.tie = music21.tie.Tie("stop")


def attach_guitar_techniques(
    part: music21.stream.Part,
    target_stream: music21.stream.Stream,
    prev_el: music21.note.Note | music21.chord.Chord | None,
    cur_el: music21.note.Note | music21.chord.Chord,
    offset_ql: Fraction,
    *,
    hammer_from_prev: bool = False,
    pull_from_prev: bool = False,
    slide_from_prev: bool = False,
    bend_semitones: float = 0.0,
    harmonic: bool = False,
    palm_mute: bool = False,
    prev_palm_mute: bool = False,
) -> None:
    """Attach supported guitar expressive articulations/spanners to a Note or Chord."""
    if prev_el is not None:
        if hammer_from_prev:
            part.insert(0, music21.articulations.HammerOn(prev_el, cur_el))
        elif pull_from_prev:
            part.insert(0, music21.articulations.PullOff(prev_el, cur_el))
        if slide_from_prev:
            part.insert(0, music21.spanner.Glissando(prev_el, cur_el, lineType="solid"))
    if bend_semitones > 0.0:
        bend = music21.articulations.FretBend()
        bend.bendAlter = music21.interval.Interval(round(bend_semitones, 2))
        cur_el.articulations.append(bend)
    if harmonic:
        cur_el.articulations.append(music21.articulations.Harmonic())
    if palm_mute and not prev_palm_mute:
        target_stream.insert(offset_ql, music21.expressions.TextExpression("P.M."))


def is_playable_chord(el: object) -> bool:
    """Return True for non-empty performed Chord objects, excluding ChordSymbols."""
    return (
        isinstance(el, music21.chord.Chord)
        and not isinstance(el, music21.harmony.ChordSymbol)
        and bool(el.pitches)
    )


def is_playable_note(el: object) -> bool:
    """Return True for performed Note or non-empty Chord objects."""
    return isinstance(el, music21.note.Note) or is_playable_chord(el)


def to_frac(value: float | Fraction, max_den: int = 24) -> Fraction:
    """Convert float/Fraction to a bounded Fraction (default denominator <= 24)."""
    return (
        value.limit_denominator(max_den)
        if isinstance(value, Fraction)
        else Fraction(float(value)).limit_denominator(max_den)
    )


def extract_tab_tags(el: music21.note.Note | music21.chord.Chord) -> tuple[list[int], list[int]]:
    """Return (string_numbers, fret_numbers) attached to a Note or Chord."""
    strings = [
        int(a.number)
        for a in el.articulations
        if isinstance(a, music21.articulations.StringIndication) and a.number is not None
    ]
    frets = [
        int(a.number)
        for a in el.articulations
        if isinstance(a, music21.articulations.FretIndication) and a.number is not None
    ]
    return strings, frets


def iter_playable_notes(
    stream: music21.stream.Stream,
) -> Iterator[music21.note.Note | music21.chord.Chord]:
    """Yield performed Notes and Chords (excluding ChordSymbols) from a stream."""
    for el in stream.recurse().notes:
        if is_playable_note(el):
            yield el


def element_midis(el: music21.note.Note | music21.chord.Chord) -> list[int]:
    """Return integer MIDI pitches for a Note or playable Chord."""
    return [int(p.midi) for p in el.pitches]


def prepare_playable_notes(
    part: music21.stream.Stream,
    *articulation_types: type[music21.articulations.Articulation],
) -> list[music21.note.Note | music21.chord.Chord]:
    """Return offset-sorted playable notes after clearing target technical articulations."""
    items = sorted(iter_playable_notes(part), key=lambda el: float(el.getOffsetInHierarchy(part)))
    if articulation_types:
        for el in items:
            el.articulations = [
                a for a in el.articulations if not isinstance(a, articulation_types)
            ]
    return items


def coerce_to_score(
    parsed: music21.stream.Stream,
    default_title: str | None = None,
    *,
    ensure_part: bool = False,
) -> tuple[music21.stream.Score, list[str]]:
    """Normalize a music21 Stream (Score, Part, Opus, or flat stream) into a Score."""
    warnings: list[str] = []
    if isinstance(parsed, music21.stream.Opus):
        scores = list(parsed.scores)
        if not scores:
            raise ValueError("Opus file contains zero scores.")
        if len(scores) > 1:
            warnings.append(
                f"Input Opus contains {len(scores)} movements/tunes; loaded the first score only."
            )
        score = scores[0]
    elif isinstance(parsed, music21.stream.Part):
        score = music21.stream.Score()
        score.insert(0, parsed)
    elif isinstance(parsed, music21.stream.Score) and list(parsed.parts):
        score = parsed
    else:
        loose = [
            el
            for el in list(parsed)
            if not isinstance(el, (music21.metadata.Metadata, music21.layout.LayoutBase))
        ]
        if isinstance(parsed, music21.stream.Score) and not loose and not ensure_part:
            score = parsed
        else:
            score = music21.stream.Score()
            if parsed.metadata is not None:
                score.metadata = copy.deepcopy(parsed.metadata)
            part = music21.stream.Part()
            for el in loose:
                part.append(el)
            score.insert(0, part)

    meta = score.metadata
    if meta is None:
        meta = music21.metadata.Metadata()
        score.metadata = meta
    resolved_title = (meta.title or meta.movementName or "").strip()
    if resolved_title and resolved_title != "Music21 Fragment":
        meta.title = resolved_title
    elif default_title:
        meta.title = default_title
    return score, warnings


def ensure_part_staff(
    part: music21.stream.Part,
    staff_id: str,
    *,
    part_name: str = "Piano",
) -> music21.stream.PartStaff:
    """Return `part` as a PartStaff so 2-staff piano exports as one <part> with <staves>2</staves>."""
    if isinstance(part, music21.stream.PartStaff):
        if not part.id:
            part.id = staff_id
        if not (part.partName or "").strip():
            part.partName = part_name
        return part
    ps = music21.stream.PartStaff(id=staff_id)
    ps.partName = part_name
    ps.partAbbreviation = part.partAbbreviation
    ps.atSoundingPitch = part.atSoundingPitch
    ps.editorial.update(part.editorial)
    items = [(el.offset, el) for el in list(part)]
    for _, el in items:
        part.remove(el)
    for off, el in items:
        ps.insert(off, el)
    return ps


def align_grand_staff_measures(
    rh: music21.stream.PartStaff,
    lh: music21.stream.PartStaff,
) -> None:
    """Pad the shorter piano staff with whole-measure rests so multi-staff export stays aligned."""
    rh_ms = list(rh.getElementsByClass(music21.stream.Measure))
    lh_ms = list(lh.getElementsByClass(music21.stream.Measure))
    if not rh_ms or not lh_ms or len(rh_ms) == len(lh_ms):
        return
    longer_ms, shorter = (rh_ms, lh) if len(rh_ms) > len(lh_ms) else (lh_ms, rh)
    shorter_len = len(lh_ms) if len(rh_ms) > len(lh_ms) else len(rh_ms)
    active_ts = music21.meter.TimeSignature("4/4")
    for m in longer_ms[:shorter_len]:
        if (ts := m.getElementsByClass(music21.meter.TimeSignature).first()) is not None:
            active_ts = ts
    for m in longer_ms[shorter_len:]:
        ts = m.getElementsByClass(music21.meter.TimeSignature).first()
        if ts is not None:
            active_ts = ts
        bar_ql = Fraction(active_ts.barDuration.quarterLength).limit_denominator(24)
        pad_m = music21.stream.Measure(number=m.number)
        if ts is not None:
            pad_m.insert(0, copy.deepcopy(ts))
        pad_m.insert(0, music21.note.Rest(quarterLength=bar_ql))
        shorter.append(pad_m)


def make_clef(spec_clef: str, staff_idx: int = 0) -> music21.clef.Clef:
    """Create the initial music21 Clef matching an InstrumentSpec clef_mode."""
    if spec_clef == "grand":
        return music21.clef.TrebleClef() if staff_idx == 0 else music21.clef.BassClef()
    if spec_clef == "treble_8vb":
        return music21.clef.Treble8vbClef()
    if spec_clef == "alto":
        return music21.clef.AltoClef()
    if spec_clef == "bass":
        return music21.clef.BassClef()
    if spec_clef == "bass_8vb":
        return music21.clef.Bass8vbClef()
    return music21.clef.TrebleClef()


def replace_or_insert_initial_clef(
    part: music21.stream.Part,
    new_clef: music21.clef.Clef,
    *,
    force_replace: bool,
) -> None:
    """Insert or replace the opening clef of a Part (in Measure 1 when measured)."""
    target = opening_container(part)
    existing = list(target.getElementsByClass(music21.clef.Clef))
    if not existing:
        if target is not part:
            for c in list(part.getElementsByClass(music21.clef.Clef)):
                part.remove(c)
        target.insert(0, new_clef)
        return
    if force_replace:
        for c in existing:
            target.remove(c)
        target.insert(0, new_clef)


def is_power_of_two(n: int) -> bool:
    """Return True when `n` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def split_tuplet_interval(onset: Fraction, end: Fraction) -> list[tuple[Fraction, Fraction]]:
    """Keep tuplet spans beat-local by splitting non-binary endpoints at integer beats."""
    if onset >= end:
        return []
    if is_power_of_two(onset.denominator) and is_power_of_two(end.denominator):
        return [(onset, end)]

    segments: list[tuple[Fraction, Fraction]] = []
    cur = onset
    if not is_power_of_two(cur.denominator):
        first_beat_end = Fraction(math.floor(cur) + 1, 1)
        if end <= first_beat_end:
            return [(cur, end)]
        segments.append((cur, first_beat_end))
        cur = first_beat_end

    if not is_power_of_two(end.denominator):
        last_beat_start = Fraction(math.floor(end), 1)
        if cur < last_beat_start:
            segments.append((cur, last_beat_start))
            cur = last_beat_start
    if cur < end:
        segments.append((cur, end))
    return segments


def fill_stream_rest_gaps(
    st: music21.stream.Stream,
    bar_ql: Fraction,
    notes_only: list[music21.note.Note | music21.chord.Chord] | None = None,
) -> None:
    """Fill uncovered beat intervals in a single-voice Measure/Voice with non-overlapping Rests."""
    if notes_only is None:
        notes_only = sorted(
            [el for el in list(st) if is_playable_note(el) and not el.duration.isGrace],
            key=lambda e: (float(e.offset), id(e)),
        )
    if not notes_only:
        st.insert(Fraction(0, 1), music21.note.Rest(quarterLength=bar_ql))
        return

    cursor = Fraction(0, 1)
    for el in notes_only:
        off = to_frac(el.offset)
        end = off + to_frac(el.duration.quarterLength)
        if off > cursor:
            for seg_start, seg_end in split_tuplet_interval(cursor, min(off, bar_ql)):
                st.insert(seg_start, music21.note.Rest(quarterLength=seg_end - seg_start))
        cursor = max(cursor, min(end, bar_ql))
    if cursor < bar_ql:
        for seg_start, seg_end in split_tuplet_interval(cursor, bar_ql):
            st.insert(seg_start, music21.note.Rest(quarterLength=seg_end - seg_start))
