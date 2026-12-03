"""transcribe-music public Python SDK."""

from importlib.metadata import PackageNotFoundError, version

from transcribe_music.export.musicxml import render_score_with_musescore
from transcribe_music.ingest.digital import inspect_digital_score as inspect_score
from transcribe_music.ingest.gp_catalog import (
    GpCatalogStatus,
    get_gp_catalog_status,
    sync_gp_catalog,
)
from transcribe_music.ingest.pdmx import PdmxStatus, get_pdmx_status, sync_pdmx
from transcribe_music.ingest.search import download_score_result, search_digital_scores
from transcribe_music.models import (
    ChordWindowMode,
    GuitarStaffMode,
    Instrument,
    OmrBackend,
    PartInfo,
    RenderFormat,
    ScoreInspection,
    ScoreSearchResult,
    SourceType,
    TranscriptionConfig,
    TranscriptionResult,
)
from transcribe_music.pipeline import convert_music

try:
    __version__ = version("transcribe-music")
except PackageNotFoundError:
    __version__ = "0.3.0"

__all__ = [
    "ChordWindowMode",
    "GpCatalogStatus",
    "GuitarStaffMode",
    "Instrument",
    "OmrBackend",
    "PartInfo",
    "PdmxStatus",
    "RenderFormat",
    "ScoreInspection",
    "ScoreSearchResult",
    "SourceType",
    "TranscriptionConfig",
    "TranscriptionResult",
    "__version__",
    "convert_music",
    "download_score_result",
    "get_gp_catalog_status",
    "get_pdmx_status",
    "inspect_score",
    "render_score_with_musescore",
    "search_digital_scores",
    "sync_gp_catalog",
    "sync_pdmx",
]
