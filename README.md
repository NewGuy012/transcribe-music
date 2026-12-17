<div align="center">

<img src="docs/images/logo.png" alt="transcribe-music logo" width="112" />

# transcribe-music

**Fast, local-first CLI & Python SDK to convert digital scores (or fallback PDFs) into validated MusicXML with ensemble-aware chords, guitar TAB, and fingerings.**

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
| **Piano** | Grand Staff (`RH`/`LH`) auto-splitting for single-track MIDI + hand fingerings |
| **Guitar** | Linked notation & TAB (`notation` / `tab` / `both`), custom tunings, `--capo auto`, power/sus chords |
| **Bass** | 4/5-string presets (`standard`, `drop-d`, `5-string`) + linked notation & TAB |
| **Violin** | 4-string position & fingerings |
| **Viola** | Alto clef normalization + 4-string position & fingerings (`C3–A4`) |
| **Cello** | Bass/Tenor/Treble clefs + closed, extended, and thumb (`T`) fingerings |

## Output Preview

<div align="center">
  <img src="docs/images/screenshot.png" alt="transcribe-music CLI output and MuseScore 4 rendered Guitar TAB and Piano Grand Staff scores" width="840" />
  <br>
  <sub><code>tarrega_lagrima.gp3</code> (0.10s) and <code>bach_wtc1_prelude_01_c_major.mxl</code> (0.23s) converted via CLI and rendered in MuseScore 4 with chords, linked TAB, and fingerings.</sub>
</div>

## Quickstart

Requires **[uv](https://docs.astral.sh/uv/)** and Python `>= 3.12`.

```bash
uv sync                 # Core CLI & SDK
uv sync --all-extras    # Add PDF OMR (--extra pdf) and GP3–5 (--extra gp)
```

Convert a score, inspect its parts, or search built-in catalogs:

```bash
# Convert a score (automatically picks the matching solo part)
uv run transcribe-music convert haydn_cello_concerto.mxl -i cello -o haydn_cello.musicxml

# Inspect parts, clefs, pitch ranges, and guitar tuning/capo metadata
uv run transcribe-music inspect haydn_cello_concerto.mxl

# Search built-in catalogs, download #1, and convert immediately
uv run transcribe-music search "Moonlight Sonata" --select 1 -i piano
```

## Common CLI Options

```bash
# Guitar TAB with linked notation + TAB, auto-capo, and compressed .mxl output
uv run transcribe-music convert song.gp5 -i guitar --staff-mode both --capo auto -o song.mxl

# Bass Drop D TAB rendered to PDF via MuseScore Studio
uv run transcribe-music convert song.gp5 -i bass --tuning drop-d --staff-mode both --render pdf

# Slice measures, transpose to G, fit range, and select a specific part
uv run transcribe-music convert suite.mid -i viola -p "Solo Viola" --measures 1-16 --key G --fit-range

# Meter-aligned chords (bar | half-bar | beat | beats) and Roman numerals
uv run transcribe-music convert chopin.mxl -i piano --chord-window bar --roman-numerals

# Fallback PDF OMR (prefers Audiveris if installed, else homr via --extra pdf)
uv run transcribe-music convert solo_part.pdf -i cello --omr-backend auto -o cello.musicxml
```

Run `uv run transcribe-music convert --help` for all flags (`--transpose`, `--recompute-tab`, `--no-slash-chords`, `--json`, `--no-cache`, etc.).

<details>
<summary><strong>Optional Catalogs & Cache Commands</strong> (PDMX, DadaGP, SQLite cache)</summary>

```bash
# Search Guitar Pro tabs and export linked notation + TAB
uv run transcribe-music search "Asturias" -i guitar --guitar-staff both

# Sync the PDMX SQLite catalog (Zenodo 15571083)
uv run transcribe-music pdmx sync --with-mid   # or --with-mxl for the full .mxl archive
uv run transcribe-music pdmx status            # pass --include-unsynced to search un-archived rows

# Index a local DadaGP / Guitar Pro folder or Zenodo record (uses ZENODO_TOKEN if restricted)
uv run transcribe-music dadagp sync --gp-dir /path/to/guitar_tabs
uv run transcribe-music dadagp status

# Inspect or clear the SQLite conversion cache (use --no-cache to bypass)
uv run transcribe-music cache list
uv run transcribe-music cache clear
```

</details>

## Supported Formats

Symbolic scores parse directly (typically `< 0.5s`); PDFs serve as a clean-solo OMR fallback.

| Format | Extensions | Notes |
| :--- | :--- | :--- |
| **MusicXML** *(Primary)* | `.musicxml`, `.xml`, `.mxl` | Native parsing, highest fidelity |
| **MIDI** | `.mid`, `.midi` | Quantized + automatic Piano Grand Staff (`RH`/`LH`) split |
| **Humdrum / MEI / ABC** | `.krn`, `.mei`, `.abc` | Native `music21` parsers |
| **Guitar Pro** | `.gp3`–`.gp5`, `.gpx`, `.gp` | `.gp`/`.gpx` native (with MuseScore fallback); `.gp3`–`.gp5` via `--extra gp` |
| **ASCII Tab** | `.tab` *(and `.txt` locally)* | Built-in tab parser |
| **MuseScore / Capella / LilyPond** | `.mscz`, `.mscx`, `.cap`, `.capx`, `.ly` | `.capx` native; `.mscz`/`.mscx`/`.cap` via MuseScore CLI; `.ly` via `python-ly` |
| **PDF** *(OMR fallback)* | `.pdf` | Audiveris CLI, or `pypdfium2` (`--extra pdf`) + `homr` via `uvx` |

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
print(
    result.musicxml_path,
    result.selected_part,
    result.note_count,
    result.chord_count,
    result.fingering_count,
)
```

## Architecture & Development

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for pipeline design, enrichment details, security hardening, and codebase layout.

```bash
uv run pytest
uv run ruff check src tests
```
