"""Core domain models, instrument specifications, and inspection metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

try:
    PACKAGE_VERSION = version("transcribe-music")
except PackageNotFoundError:
    PACKAGE_VERSION = "0.3.0"


class Instrument(StrEnum):
    """Supported target instruments for score adaptation and fingering generation."""

    PIANO = "piano"
    GUITAR = "guitar"
    BASS = "bass"
    VIOLIN = "violin"
    VIOLA = "viola"
    CELLO = "cello"


FRETTED_INSTRUMENTS = frozenset({Instrument.GUITAR, Instrument.BASS})
BOWED_STRING_INSTRUMENTS = frozenset({Instrument.VIOLIN, Instrument.VIOLA, Instrument.CELLO})


class SourceType(StrEnum):
    """Supported score ingestion source types."""

    DIGITAL = "digital"
    PDF = "pdf"


class OmrBackend(StrEnum):
    """Supported Optical Music Recognition backends for PDF fallback."""

    AUTO = "auto"
    AUDIVERIS = "audiveris"
    HOMR = "homr"


class GuitarStaffMode(StrEnum):
    """Supported MusicXML staff layouts when exporting fretted-instrument scores."""

    NOTATION = "notation"
    TAB = "tab"
    BOTH = "both"


class ChordWindowMode(StrEnum):
    """Chord recognition segmentation strategies."""

    AUTO = "auto"
    FIXED = "fixed"
    BAR = "bar"
    HALF_BAR = "half-bar"
    BEAT = "beat"


class RenderFormat(StrEnum):
    """Optional output formats rendered via MuseScore Studio CLI."""

    PDF = "pdf"
    PNG = "png"
    SVG = "svg"
    MP3 = "mp3"
    WAV = "wav"


@dataclass(frozen=True)
class InstrumentSpec:
    """Acoustic, notation, and biomechanical metadata for an instrument."""

    display_name: str
    midi_min: int
    midi_max: int
    clef_mode: Literal["grand", "treble", "treble_8vb", "alto", "bass", "bass_8vb"]
    transpose_semitones: int
    gm_programs: tuple[int, ...]
    open_string_midi: tuple[int, ...]  # Ordered string 1 (highest) -> string N (lowest)
    keywords: tuple[str, ...] = ()
    false_positive_keywords: tuple[str, ...] = ()


INSTRUMENT_SPECS: dict[Instrument, InstrumentSpec] = {
    Instrument.PIANO: InstrumentSpec(
        display_name="Piano",
        midi_min=21,  # A0
        midi_max=108,  # C8
        clef_mode="grand",
        transpose_semitones=0,
        gm_programs=tuple(range(8)),
        open_string_midi=(),
        keywords=("piano", "klavier", "pno", "keyboard", "rh", "lh", "right hand", "left hand"),
    ),
    Instrument.GUITAR: InstrumentSpec(
        display_name="Guitar",
        midi_min=40,  # E2 sounding (E3 written)
        midi_max=88,  # E6 sounding (E7 written)
        clef_mode="treble_8vb",
        transpose_semitones=-12,
        gm_programs=tuple(range(24, 32)),
        open_string_midi=(64, 59, 55, 50, 45, 40),  # E4, B3, G3, D3, A2, E2
        keywords=("guitar", "chitarra", "gitarre", "guitare", "gtr", "nylon", "steel"),
    ),
    Instrument.BASS: InstrumentSpec(
        display_name="Bass Guitar",
        midi_min=28,  # E1 sounding (E2 written)
        midi_max=67,  # G4 sounding (G5 written)
        clef_mode="bass_8vb",
        transpose_semitones=-12,
        gm_programs=tuple(range(32, 40)),
        open_string_midi=(43, 38, 33, 28),  # G2, D2, A1, E1
        keywords=(
            "bass guitar",
            "electric bass",
            "acoustic bass",
            "fretless bass",
            "slap bass",
            "e-bass",
            "contrabass",
            "double bass",
            "basso",
            "basse",
            "bajo",
            "bass",
        ),
        false_positive_keywords=("bassoon", "clarinet", "trombone", "tuba", "drum", "sax"),
    ),
    Instrument.VIOLIN: InstrumentSpec(
        display_name="Violin",
        midi_min=55,  # G3
        midi_max=105,  # A7
        clef_mode="treble",
        transpose_semitones=0,
        gm_programs=(40,),
        open_string_midi=(76, 69, 62, 55),  # E5, A4, D4, G3
        keywords=("violin", "violino", "violine", "violon", "vln", "vl"),
    ),
    Instrument.VIOLA: InstrumentSpec(
        display_name="Viola",
        midi_min=48,  # C3
        midi_max=93,  # A6
        clef_mode="alto",
        transpose_semitones=0,
        gm_programs=(41,),
        open_string_midi=(69, 62, 55, 48),  # A4, D4, G3, C3
        keywords=("viola", "bratsche", "alto", "vla"),
        false_positive_keywords=(
            "sax",
            "clarinet",
            "flute",
            "voice",
            "vocal",
            "choir",
            "trombone",
            "horn",
            "recorder",
            "oboe",
        ),
    ),
    Instrument.CELLO: InstrumentSpec(
        display_name="Cello",
        midi_min=36,  # C2
        midi_max=84,  # C6
        clef_mode="bass",
        transpose_semitones=0,
        gm_programs=(42,),
        open_string_midi=(57, 50, 43, 36),  # A3, D3, G2, C2
        keywords=("cello", "violoncello", "violoncelle", "vc"),
    ),
}


@dataclass(frozen=True)
class PartInfo:
    """Summary metadata for a single part/track inside a digital score."""

    index: int
    part_id: str
    name: str
    instrument_name: str | None = None
    midi_program: int | None = None
    clef: str | None = None
    measure_count: int = 0
    note_count: int = 0
    pitch_min: int | None = None
    pitch_max: int | None = None
    tuning: str | None = None
    capo: int | None = None


@dataclass(frozen=True)
class ScoreInspection:
    """Structured overview of all parts detected inside a digital music file."""

    source_path: Path
    format_name: str
    title: str | None = None
    parts: list[PartInfo] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", Path(self.source_path))


@dataclass(frozen=True)
class TranscriptionConfig:
    """Runtime configuration for score ingestion, part selection, enrichment, and caching."""

    instrument: Instrument
    part: str | None = None
    title: str | None = None
    composer: str | None = None
    use_cache: bool = True
    enrich_chords: bool = True
    chord_window_beats: float = 2.0
    include_slash_chords: bool = True
    roman_numerals: bool = False
    repeat_bar_chords: bool = False
    enrich_fingering: bool = True
    preserve_existing_chords: bool = False
    preserve_existing_fingering: bool = False
    preserve_existing_tab: bool = True
    guitar_staff: GuitarStaffMode = GuitarStaffMode.NOTATION
    quantize_divisors: tuple[int, ...] = (4, 3)
    cache_dir: Path = Path(".transcribe_cache")
    pdf_dpi: int = 300
    omr_backend: OmrBackend = OmrBackend.AUTO
    chord_window_mode: ChordWindowMode = ChordWindowMode.AUTO
    transpose_semitones: int = 0
    target_key: str | None = None
    measures: tuple[int, int] | None = None
    fit_range: bool = False
    tuning: str | None = None
    capo: int | Literal["auto"] | None = None
    render_format: RenderFormat | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "instrument", Instrument(self.instrument))
        object.__setattr__(self, "chord_window_beats", float(self.chord_window_beats))
        object.__setattr__(self, "chord_window_mode", ChordWindowMode(self.chord_window_mode))
        object.__setattr__(self, "include_slash_chords", bool(self.include_slash_chords))
        object.__setattr__(self, "roman_numerals", bool(self.roman_numerals))
        object.__setattr__(self, "repeat_bar_chords", bool(self.repeat_bar_chords))
        object.__setattr__(self, "guitar_staff", GuitarStaffMode(self.guitar_staff))
        object.__setattr__(self, "omr_backend", OmrBackend(self.omr_backend))
        object.__setattr__(self, "cache_dir", Path(self.cache_dir))
        object.__setattr__(self, "quantize_divisors", tuple(self.quantize_divisors))
        object.__setattr__(self, "transpose_semitones", int(self.transpose_semitones))
        object.__setattr__(self, "fit_range", bool(self.fit_range))

        if isinstance(self.part, bool):
            raise TypeError(f"part must be a string or integer, got {type(self.part).__name__}")
        if isinstance(self.part, int):
            object.__setattr__(self, "part", str(self.part))
        for attr in ("part", "title", "composer", "target_key", "tuning"):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, str):
                raise TypeError(f"{attr} must be a string or None, got {type(val).__name__}")
            object.__setattr__(self, attr, (val.strip() or None) if isinstance(val, str) else None)

        if self.render_format is not None:
            object.__setattr__(self, "render_format", RenderFormat(self.render_format))

        if not math.isfinite(self.chord_window_beats) or self.chord_window_beats <= 0.0:
            raise ValueError(
                f"chord_window_beats must be a positive finite number, got {self.chord_window_beats}"
            )
        if not (150 <= self.pdf_dpi <= 600):
            raise ValueError(f"pdf_dpi must be between 150 and 600, got {self.pdf_dpi}")
        if not (-24 <= self.transpose_semitones <= 24):
            raise ValueError(
                f"transpose_semitones must be between -24 and 24, got {self.transpose_semitones}"
            )
        if self.target_key is not None and self.transpose_semitones != 0:
            raise ValueError("Cannot specify both target_key and non-zero transpose_semitones.")

        if self.measures is not None:
            if len(self.measures) != 2:
                raise ValueError(f"measures must be a (start, end) tuple, got {self.measures!r}")
            m_start, m_end = int(self.measures[0]), int(self.measures[1])
            if m_start < 1 or m_end < m_start:
                raise ValueError(f"measures must satisfy 1 <= start <= end, got {(m_start, m_end)}")
            object.__setattr__(self, "measures", (m_start, m_end))

        if self.capo is not None:
            if isinstance(self.capo, bool):
                raise ValueError(f"capo must be an integer 0..12 or 'auto', got {self.capo!r}")
            raw_capo = self.capo.strip().lower() if isinstance(self.capo, str) else self.capo
            if raw_capo == "auto":
                object.__setattr__(self, "capo", "auto")
            else:
                try:
                    capo_val = int(raw_capo)
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"capo must be an integer 0..12 or 'auto', got {self.capo!r}"
                    ) from exc
                if not (0 <= capo_val <= 12):
                    raise ValueError(f"capo must be between 0 and 12, got {capo_val}")
                object.__setattr__(self, "capo", capo_val)

        if (
            self.tuning is not None or self.capo is not None
        ) and self.instrument not in FRETTED_INSTRUMENTS:
            raise ValueError(
                f"tuning and capo are only supported for fretted instruments (guitar, bass), got {self.instrument.value}"
            )


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured result metadata returned by CLI, SDK, and pipeline."""

    job_hash: str
    source_type: SourceType
    source_ref: str
    instrument: Instrument
    musicxml_path: Path
    cached: bool = False
    elapsed_sec: float = 0.0
    measure_count: int = 0
    note_count: int = 0
    chord_count: int = 0
    fingering_count: int = 0
    backend: str | None = None
    selected_part: str | None = None
    selected_capo: int | None = None
    rendered_path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_type", SourceType(self.source_type))
        object.__setattr__(self, "instrument", Instrument(self.instrument))
        object.__setattr__(self, "musicxml_path", Path(self.musicxml_path))
        if self.rendered_path is not None:
            object.__setattr__(self, "rendered_path", Path(self.rendered_path))


@dataclass(frozen=True)
class ScoreSearchResult:
    """Search hit for a downloadable digital symbolic music score."""

    title: str
    format_ext: str
    source: str
    filename: str
    composer: str | None = None
    download_url: str | None = None
    edition_note: str | None = None
    local_corpus_path: str | None = None
    pdmx_dir: str | None = None
    pdmx_member: str | None = None
    gp_dir: str | None = None
    gp_member: str | None = None
    score: float = 0.0
