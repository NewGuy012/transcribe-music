"""Optical Music Recognition (OMR) fallback for PDFs via Audiveris CLI or batched homr."""

from __future__ import annotations

import copy
import shutil
import struct
import zlib
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import music21

from transcribe_music.ingest._io import MAX_MEMBER_BYTES
from transcribe_music.models import FRETTED_INSTRUMENTS, Instrument, OmrBackend
from transcribe_music.score_utils import (
    coerce_to_score,
    find_executable,
    iter_playable_notes,
    run_subprocess,
)

_MAX_PDF_PAGES = 200


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _write_bitmap_png(dest: Path, bitmap: Any) -> None:
    """Encode a pypdfium2 RGB/RGBX/grayscale bitmap directly to an opaque 8-bit PNG."""
    width = int(bitmap.width)
    height = int(bitmap.height)
    stride = int(bitmap.stride)
    channels = int(bitmap.n_channels)
    if width <= 0 or height <= 0 or channels not in (1, 3, 4):
        raise ValueError(f"Unsupported PDF bitmap layout: {width}x{height} ({channels} ch)")

    row_bytes = width * channels
    buf = memoryview(bitmap.buffer)
    raw = bytearray()
    for y in range(height):
        start = y * stride
        row = buf[start : start + row_bytes]
        raw.append(0)  # PNG filter type 0 (None)
        if channels == 4:
            rgb_row = bytearray(row)
            del rgb_row[3::4]
            raw.extend(rgb_row)
        else:
            raw.extend(row)

    color_type = 0 if channels == 1 else 2  # Grayscale or RGB
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=1))
        + _png_chunk(b"IEND", b"")
    )
    dest.write_bytes(png)


def render_pdf_pages(
    pdf_path: Path,
    out_dir: Path,
    dpi: int = 300,
) -> list[Path]:
    """Render every page of a sheet music PDF into opaque RGB PNGs for OMR."""
    if not (150 <= dpi <= 600):
        raise ValueError(f"dpi must be between 150 and 600, got {dpi}")
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Sheet music input must be a .pdf file, got: {pdf_path.suffix}")
    if pdf_path.stat().st_size > MAX_MEMBER_BYTES:
        raise ValueError(f"{pdf_path.name} exceeds {MAX_MEMBER_BYTES} byte safety limit.")

    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            "PDF OMR fallback requires the optional 'pdf' extra (`pypdfium2`). "
            "Install with: uv sync --extra pdf"
        ) from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72.0
    image_paths: list[Path] = []

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        n_pages = len(doc)
        if n_pages == 0:
            raise ValueError(f"PDF has zero pages: {pdf_path}")
        if n_pages > _MAX_PDF_PAGES:
            raise ValueError(
                f"PDF exceeds {_MAX_PDF_PAGES} page OMR safety limit (got {n_pages} pages)."
            )
        for idx, page in enumerate(doc, start=1):
            try:
                bitmap = page.render(scale=scale, rev_byteorder=True)
                try:
                    page_path = out_dir / f"page_{idx:03d}.png"
                    _write_bitmap_png(page_path, bitmap)
                    image_paths.append(page_path)
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        doc.close()

    return image_paths


def _find_audiveris_executable() -> str | None:
    return find_executable(
        ("audiveris", "Audiveris"),
        (
            Path("/Applications/Audiveris.app/Contents/MacOS/Audiveris"),
            Path.home() / "Applications" / "Audiveris.app" / "Contents" / "MacOS" / "Audiveris",
            Path("/opt/homebrew/bin/audiveris"),
            Path("/usr/local/bin/audiveris"),
        ),
    )


def resolve_omr_backend(
    preferred: OmrBackend | str = OmrBackend.AUTO,
) -> Literal["audiveris", "homr"]:
    """Resolve the active PDF OMR backend from user preference and local tooling."""
    backend = OmrBackend(preferred)
    if backend == OmrBackend.AUDIVERIS:
        if _find_audiveris_executable() is None:
            raise RuntimeError(
                "Audiveris OMR was requested, but 'audiveris' CLI was not found. "
                "Install Audiveris or run with --omr-backend homr."
            )
        return "audiveris"
    if backend == OmrBackend.HOMR:
        return "homr"
    return "audiveris" if _find_audiveris_executable() is not None else "homr"


def _run_audiveris_batch(
    pdf_path: Path, work_dir: Path, audiveris_bin: str | None = None
) -> list[Path]:
    resolved_bin = audiveris_bin or _find_audiveris_executable()
    if resolved_bin is None:
        raise RuntimeError(
            "Audiveris CLI executable not found. Install Audiveris or use --omr-backend homr."
        )

    out_dir = Path(work_dir).resolve() / "audiveris_out"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        resolved_bin,
        "-batch",
        "-transcribe",
        "-export",
        "-output",
        str(out_dir),
        "--",
        str(Path(pdf_path).resolve()),
    ]
    proc = run_subprocess(
        cmd,
        cwd=out_dir,
        timeout=900.0,
        timeout_msg=f"Audiveris OMR timed out processing {pdf_path.name}.",
    )

    for ext in ("*.mxl", "*.musicxml"):
        if files := sorted(out_dir.rglob(ext)):
            return files
    if xml_files := sorted(
        p
        for p in out_dir.rglob("*.xml")
        if p.name.lower() != "book.xml" and not p.name.lower().startswith("sheet")
    ):
        return xml_files

    detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
    raise RuntimeError(f"Audiveris OMR produced no MusicXML output in {out_dir}: {detail}")


def _build_homr_command(image_paths: list[Path]) -> list[str]:
    resolved = [str(Path(p).resolve()) for p in image_paths]
    if homr_bin := shutil.which("homr"):
        return [homr_bin, *resolved]

    uvx_bin = find_executable(
        ("uvx",),
        (
            Path.home() / ".local" / "bin" / "uvx",
            Path("/opt/homebrew/bin/uvx"),
            Path("/usr/local/bin/uvx"),
        ),
    )
    if uvx_bin is None:
        raise RuntimeError(
            "PDF OMR fallback requires 'homr' or 'uvx' to run homr[cpu] in an isolated environment."
        )
    return [uvx_bin, "--from", "homr[cpu]==1.0.0", "homr", *resolved]


def _run_homr_batch(image_paths: list[Path], work_dir: Path) -> list[Path]:
    if not image_paths:
        raise ValueError("No page images supplied to homr OMR.")

    work_dir = Path(work_dir).resolve()
    for stale in list(work_dir.glob("*.musicxml")) + list(work_dir.glob("*.xml")):
        stale.unlink(missing_ok=True)

    cmd = _build_homr_command(image_paths)
    proc = run_subprocess(
        cmd,
        cwd=work_dir,
        timeout=max(300, 120 * len(image_paths)),
        timeout_msg=f"homr OMR timed out processing {len(image_paths)} page(s).",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"homr OMR failed: {proc.stderr.strip() or proc.stdout.strip()}")

    first_stem = image_paths[0].stem
    for suffix in (".musicxml", ".xml"):
        if (merged := work_dir / f"merged_{first_stem}{suffix}").exists():
            return [merged]

    per_page: list[Path] = []
    for img in image_paths:
        if (direct := img.with_suffix(".musicxml")).exists():
            per_page.append(direct)
        elif matches := sorted(work_dir.glob(f"{img.stem}*.musicxml")) + sorted(
            work_dir.glob(f"{img.stem}*.xml")
        ):
            per_page.append(matches[0])
    if per_page:
        return per_page

    if any_xml := sorted(work_dir.glob("*.musicxml")) + sorted(work_dir.glob("*.xml")):
        return any_xml
    raise RuntimeError(f"homr produced no MusicXML output in {work_dir}")


def stitch_musicxml_pages(
    page_xml_paths: list[Path],
    instrument: Instrument,
    title: str | None = None,
) -> music21.stream.Score:
    """Merge multi-page MusicXML files into one continuous Score with sequential measures."""
    if not page_xml_paths:
        raise ValueError("No page MusicXML files to stitch")

    if len(page_xml_paths) == 1:
        score, _ = coerce_to_score(music21.converter.parse(str(page_xml_paths[0])), title)
        return score

    merged_score = music21.stream.Score()
    merged_score.metadata = music21.metadata.Metadata(
        title=title or f"{instrument.value.title()} Score"
    )
    merged_parts: list[music21.stream.Part] = []
    active_ks: list[int | None] = []
    active_ts: list[str | None] = []
    next_measure_num = 1

    for page_idx, xml_path in enumerate(page_xml_paths):
        parsed, _ = coerce_to_score(music21.converter.parse(str(xml_path)))
        page_parts = list(parsed.parts)

        while len(merged_parts) < len(page_parts):
            new_part = music21.stream.Part(id=f"P{len(merged_parts) + 1}")
            pad_ts_str = active_ts[0] if active_ts and active_ts[0] else "4/4"
            pad_ql = Fraction(
                music21.meter.TimeSignature(pad_ts_str).barDuration.quarterLength
            ).limit_denominator(24)
            for pad_num in range(1, next_measure_num):
                pad_m = music21.stream.Measure(number=pad_num)
                if pad_num == 1:
                    pad_m.insert(0, music21.meter.TimeSignature(pad_ts_str))
                pad_m.insert(0, music21.note.Rest(quarterLength=pad_ql))
                new_part.append(pad_m)
            merged_parts.append(new_part)
            active_ks.append(None)
            active_ts.append(None)

        page_measure_count = 0
        for p_idx, src_part in enumerate(page_parts):
            dst_part = merged_parts[p_idx]
            measures = list(src_part.getElementsByClass(music21.stream.Measure))
            page_measure_count = max(page_measure_count, len(measures))
            for m_offset, m in enumerate(measures):
                m_copy = copy.deepcopy(m)
                m_copy.number = next_measure_num + m_offset
                if page_idx > 0 and m_offset == 0:
                    for redundant in list(m_copy.getElementsByClass(music21.clef.Clef)):
                        m_copy.remove(redundant)
                    if active_ks[p_idx] is not None:
                        for ks in list(m_copy.getElementsByClass(music21.key.KeySignature)):
                            if ks.sharps is not None and int(ks.sharps) == active_ks[p_idx]:
                                m_copy.remove(ks)
                    if active_ts[p_idx] is not None:
                        for ts in list(m_copy.getElementsByClass(music21.meter.TimeSignature)):
                            if ts.ratioString == active_ts[p_idx]:
                                m_copy.remove(ts)
                for ks in m_copy.getElementsByClass(music21.key.KeySignature):
                    if ks.sharps is not None:
                        active_ks[p_idx] = int(ks.sharps)
                for ts in m_copy.getElementsByClass(music21.meter.TimeSignature):
                    active_ts[p_idx] = ts.ratioString
                dst_part.append(m_copy)

        next_measure_num += max(1, page_measure_count)

    for p in merged_parts:
        merged_score.insert(0, p)
    return merged_score


def _is_omr_tab_part(part: music21.stream.Part) -> bool:
    if any(
        isinstance(c, music21.clef.TabClef)
        for c in part.recurse().getElementsByClass(music21.clef.Clef)
    ):
        return True
    return any(
        getattr(sl, "staffLines", None) in {4, 6}
        for sl in part.recurse().getElementsByClass(music21.layout.StaffLayout)
    )


def _filter_fretted_omr_tab_staves(score: music21.stream.Score, warnings: list[str]) -> None:
    parts = list(score.parts)
    if not parts:
        return
    notation_parts = [p for p in parts if not _is_omr_tab_part(p) and any(iter_playable_notes(p))]
    tab_parts = [p for p in parts if _is_omr_tab_part(p)]
    if notation_parts and tab_parts:
        for tp in tab_parts:
            score.remove(tp)
        warnings.append(
            "Filtered out OMR-recognized TAB staff in favor of paired standard notation staff."
        )
    elif not notation_parts:
        warnings.append(
            "PDF appears to contain guitar/bass TAB or unrecognized staves; prefer digital .gp/.gp5/.tab/.mxl input for exact TAB accuracy."
        )


def _finalize_omr_score(
    xml_paths: list[Path],
    instrument: Instrument,
    title: str,
    warnings: list[str],
) -> music21.stream.Score:
    score = stitch_musicxml_pages(xml_paths, instrument=instrument, title=title)
    if instrument in FRETTED_INSTRUMENTS:
        _filter_fretted_omr_tab_staves(score, warnings)
    return score


def run_pdf_omr(
    pdf_path: Path,
    work_dir: Path,
    instrument: Instrument,
    dpi: int = 300,
    omr_backend: OmrBackend | str = OmrBackend.AUTO,
) -> tuple[music21.stream.Score, str, list[str]]:
    """Run PDF OMR (Audiveris CLI preferred when available, else batched homr) into a music21 Score."""
    pref = OmrBackend(omr_backend)
    audiveris_bin = _find_audiveris_executable() if pref != OmrBackend.HOMR else None
    if pref == OmrBackend.AUDIVERIS and audiveris_bin is None:
        raise RuntimeError(
            "Audiveris OMR was requested, but 'audiveris' CLI was not found. "
            "Install Audiveris or run with --omr-backend homr."
        )
    selected: Literal["audiveris", "homr"] = (
        "audiveris" if (pref == OmrBackend.AUDIVERIS or audiveris_bin is not None) else "homr"
    )
    warnings: list[str] = []

    if selected == "audiveris":
        try:
            xml_paths = _run_audiveris_batch(pdf_path, work_dir, audiveris_bin=audiveris_bin)
            return (
                _finalize_omr_score(xml_paths, instrument, pdf_path.stem, warnings),
                "audiveris",
                warnings,
            )
        except Exception as exc:
            if pref == OmrBackend.AUDIVERIS:
                raise
            warnings.append(f"Audiveris OMR failed ({exc}); fell back to homr.")

    pages_dir = Path(work_dir) / "pdf_pages"
    image_paths = render_pdf_pages(pdf_path, pages_dir, dpi=dpi)
    xml_paths = _run_homr_batch(image_paths, pages_dir)
    return _finalize_omr_score(xml_paths, instrument, pdf_path.stem, warnings), "homr", warnings
