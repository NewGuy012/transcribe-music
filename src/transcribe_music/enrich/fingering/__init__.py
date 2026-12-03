"""Instrument-specific fingering solvers."""

from __future__ import annotations

from typing import Literal

import music21

from transcribe_music.enrich.fingering.guitar import annotate_fretted_fingering
from transcribe_music.enrich.fingering.piano import annotate_piano_fingering
from transcribe_music.enrich.fingering.strings import annotate_bowed_string_fingering
from transcribe_music.models import BOWED_STRING_INSTRUMENTS, FRETTED_INSTRUMENTS, Instrument
from transcribe_music.score_utils import iter_playable_notes


def _has_existing_fingering(score: music21.stream.Score) -> bool:
    for part in score.parts:
        for n in iter_playable_notes(part):
            if any(isinstance(a, music21.articulations.Fingering) for a in n.articulations):
                return True
    return False


def apply_fingering_with_meta(
    score: music21.stream.Score,
    instrument: Instrument,
    *,
    preserve_existing: bool = False,
    preserve_existing_tab: bool = True,
    capo_override: int | Literal["auto"] | None = None,
) -> tuple[music21.stream.Score, int | None]:
    """Dispatch ergonomic fingering enrichment and return optional selected capo."""
    if preserve_existing and _has_existing_fingering(score):
        return score, None
    if instrument == Instrument.PIANO:
        return annotate_piano_fingering(score), None
    if instrument in FRETTED_INSTRUMENTS:
        return annotate_fretted_fingering(
            score,
            instrument,
            preserve_existing_tab=preserve_existing_tab,
            capo_override=capo_override,
        )
    if instrument in BOWED_STRING_INSTRUMENTS:
        return annotate_bowed_string_fingering(score, instrument), None
    return score, None


def apply_fingering(
    score: music21.stream.Score,
    instrument: Instrument,
    *,
    preserve_existing: bool = False,
    preserve_existing_tab: bool = True,
    capo_override: int | Literal["auto"] | None = None,
) -> music21.stream.Score:
    """Dispatch deterministic ergonomic fingering enrichment by target instrument."""
    return apply_fingering_with_meta(
        score,
        instrument,
        preserve_existing=preserve_existing,
        preserve_existing_tab=preserve_existing_tab,
        capo_override=capo_override,
    )[0]
