<div align="center">

<img src="docs/images/logo.png" alt="transcribe-music logo" width="112" />

# transcribe-music

**Fast, local-first CLI & Python SDK to convert digital scores (or PDF sheet music) into validated MusicXML with chords, guitar TAB, and fingerings.**

![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?style=flat&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=flat&logo=uv&logoColor=white)
![music21](https://img.shields.io/badge/music21-10.5.2-EE4C2C?style=flat)
![SQLite](https://img.shields.io/badge/SQLite-catalog-0EA5E9?style=flat&logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-BSD--3--Clause-2563EB?style=flat)

<br>

<img src="docs/images/banner.png" alt="Digital sheet music, MIDI piano-roll, and guitar TAB transformed into enriched MusicXML" width="820" />

</div>

---

## Supported Instruments

| Instrument | Capabilities |
| :--- | :--- |
| **Piano** | Preserves 2-staff scores or splits single-track MIDI into Grand Staff (`RH`/`LH`) + O(N) Viterbi fingerings |
| **Guitar** | Treble `8vb` normalization, custom tunings/`--capo auto`, locked-TAB or 24-fret Viterbi solver, power/sus chords, `notation` / `tab` / `both` export |
| **Bass** | Bass `8vb` normalization, 4/5-string presets (`standard`, `drop-d`, `5-string`), locked-TAB or Viterbi solver, `notation` / `tab` / `both` export |
| **Violin** | 4-string Viterbi position and fingering solver |
| **Viola** | Alto clef normalization + 4-string Viterbi position and fingering solver (open strings `C3–A4`) |
| **Cello** | Preserves Bass/Tenor/Treble clefs + 4-string closed, extended, and thumb (`T`) fingering solver |

## Output Preview

<div align="center">
  <img src="docs/images/screenshot.png" alt="transcribe-music CLI output and MuseScore 4 rendered Guitar TAB and Piano Grand Staff scores" width="840" />
  <br>
  <sub>Real CLI runs on <code>tarrega_lagrima.gp3</code> (0.10s) and <code>bach_wtc1_prelude_01_c_major.mxl</code> (0.23s) rendered in MuseScore 4 with <code>&lt;harmony&gt;</code> chords, linked 6-line TAB, and Viterbi fingerings.</sub>
</div>

## Quickstart

Requires **[uv](https://docs.astral.sh/uv/)** (Python `>= 3.12`; `.python-version` targets `3.14` locally).

```bash
uv sync                 # Core CLI + SDK (MusicXML, MIDI, Humdrum/MEI/ABC, GP6/7/8, .tab, .capx)
uv sync --all-extras    # Optional extras: PDF OMR (--extra pdf) and GP3–5 (--extra gp)
```

Search a built-in catalog, inspect parts, and convert to enriched MusicXML:

```bash
# Search catalogs, download #1, and convert immediately
uv run transcribe-music search "Moonlight Sonata" --select 1 --instrument piano

# Inspect parts, clefs, and guitar tuning/capo metadata
uv run transcribe-music inspect haydn_cello_concerto.mxl

# Convert any score with automatic soloist part selection
uv run transcribe-music convert haydn_cello_concerto.mxl -i cello -o haydn_cello.musicxml
```

## Common CLI Options

```bash
# Guitar Pro / ASCII tab -> compressed .mxl with linked notation + TAB & auto-capo
uv run transcribe-music convert song.gp5 -i guitar --staff-mode both --capo auto -o song_guitar.mxl

# Bass 4-string / 5-string tab with custom tuning + PDF render via MuseScore Studio CLI
uv run transcribe-music convert song.gp5 -i bass --tuning drop-d --staff-mode both --render pdf -o bass.musicxml

# Slice measures, transpose to a target key, and shift octaves if out of range
uv run transcribe-music convert piece.mxl -i viola --measures 1-16 --key G --fit-range -o viola_excerpt.musicxml

# Meter-aligned chord window (bar | half-bar | beat | beats), Roman numerals, or JSON output
uv run transcribe-music convert chopin.mxl -i piano --chord-window bar --roman-numerals -o chopin_out.musicxml
uv run transcribe-music convert bach_wtc1.mxl -i piano --chord-window 4.0 --no-slash-chords --json -o wtc1.musicxml

# Target a specific part by name or 1-based index
uv run transcribe-music convert suite.mid -i cello --part "Solo Cello" -o solo_cello.musicxml

# Fallback PDF OMR (prefers Audiveris CLI if installed, else batched homr via --extra pdf)
uv run transcribe-music convert solo_part.pdf -i cello --omr-backend auto -o cello_from_pdf.musicxml
```

<details>
<summary><strong>Optional Catalogs & Cache Commands</strong> (PDMX, DadaGP, SQLite cache)</summary>

```bash
# Search Guitar Pro tabs and export linked notation + TAB
uv run transcribe-music search "Asturias" -i guitar --guitar-staff both

# Sync the 254k-score PDMX SQLite catalog (Zenodo 15571083)
uv run transcribe-music pdmx sync --with-mid   # or --with-mxl for the full .mxl archive
uv run transcribe-music pdmx status
# Pass --include-unsynced to search un-archived PDMX rows

# Index a local DadaGP / Guitar Pro folder or Zenodo record (uses ZENODO_TOKEN if restricted)
uv run transcribe-music dadagp sync --gp-dir /path/to/guitar_tabs
uv run transcribe-music dadagp status

# Inspect or clear the SQLite conversion cache (use --no-cache to bypass)
uv run transcribe-music cache list
uv run transcribe-music cache clear
```

</details>

## Supported Formats

Digital symbolic files are the primary source of truth (99–100% note fidelity in < 0.5s); PDFs serve as a clean-solo OMR fallback.

| Format | Extensions | Notes |
| :--- | :--- | :--- |
| **MusicXML** *(Primary)* | `.musicxml`, `.xml`, `.mxl` | Native parsing, highest fidelity |
| **MIDI** | `.mid`, `.midi` | Quantized + automatic Piano Grand Staff splitting |
| **Humdrum / MEI / ABC** | `.krn`, `.mei`, `.abc` | Native `music21` parsers |
| **Guitar Pro** | `.gp3`–`.gp5`, `.gpx`, `.gp` | `.gp`/`.gpx` native GPIF XML (+ MuseScore fallback); `.gp3`–`.gp5` via `--extra gp` |
| **ASCII Guitar Tab** | `.tab` *(and `.txt` locally)* | Native tab parser |
| **MuseScore / Capella / LilyPond** | `.mscz`, `.mscx`, `.cap`, `.capx`, `.ly` | `.capx` via `music21` (+ MuseScore fallback); others via MuseScore Studio CLI or `ly` (`python-ly`) |
| **PDF** *(Fallback OMR)* | `.pdf` | Auto-selects Audiveris CLI or `pypdfium2` (`--extra pdf`) + batched `homr` via `uvx` |

> **Built-in `search` catalogs:** OpenScore (Orchestra, Lieder, StringQuartets), When-in-Rome, GP Classical Guitar, `music21` Corpus, plus optional local PDMX & DadaGP SQLite catalogs.

## Python SDK

```python
from transcribe_music import Instrument, convert_music, inspect_score

inspection = inspect_score("haydn_cello_concerto.mxl")
print([(p.index, p.name, p.measure_count) for p in inspection.parts])

result = convert_music(
    input_path="haydn_cello_concerto.mxl",
    instrument=Instrument.CELLO,
    output_path="out/haydn_cello.musicxml",
)
print(result.musicxml_path, result.selected_part, result.note_count, result.chord_count, result.fingering_count)
```

<details>
<summary><strong>Architecture & Security Highlights</strong></summary>

- **Ensemble-Aware Harmony**: Isolates the requested solo part while computing harmonic chroma across the full ensemble so solo parts inherit accurate `<harmony>` symbols.
- **Validated Atomic Export**: Preserves key/time signatures and clef changes while enforcing strict bar-duration integrity before atomically writing MusicXML.
- **Pure-Python Enrichment**: Pitch-class Viterbi HMM chord recognition and O(N) instrument fingering solvers with zero `numpy` dependency.
- **Hardened I/O & Storage**: Content-addressed SQLite job cache (`catalog.sqlite`), DNS-pinned public-HTTPS SSRF/redirect checks, Expat entity/DTD rejection across XML inputs, and bounded zip/tar archive validation.

</details>

## Development

```bash
uv run pytest
uv run ruff check src tests
```
