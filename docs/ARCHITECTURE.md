# Architecture

`transcribe-music` is a local-first Python CLI and SDK (`>= 3.12`) that converts symbolic music scores—or fallback PDF sheet music via OMR—into validated, enriched MusicXML (`.musicxml` / `.mxl`) for a single target instrument (`piano`, `guitar`, `bass`, `violin`, `viola`, or `cello`).

## Design Principles

- **Digital-first, PDF-fallback**: Symbolic inputs (`MusicXML`, `MIDI`, `Guitar Pro`, `ASCII tab`, `Humdrum/MEI/ABC`, `MuseScore`, `Capella`, `LilyPond`) parse directly into `music21` scores in sub-second runs; PDFs fall back to external OMR (`Audiveris` or `pypdfium2` + `homr`).
- **Pure-Python enrichment**: Chord recognition and instrument fingerings run deterministic, zero-`numpy` Viterbi dynamic programming.
- **Ensemble-aware solo output**: The pipeline keeps the full ensemble score as a harmonic reference while isolating and adapting the solo part, so solo parts receive accurate full-ensemble `<harmony>` chord symbols.

---

## Conversion Pipeline

Both the CLI (`cli.py`) and Python SDK (`__init__.py`) run `convert_music()` in `pipeline.py`:

```mermaid
flowchart TD
    In(["Input file + instrument + config"]) --> Cache{"Cached in catalog.sqlite?"}
    Cache -- "Hit" --> Out["Deliver .musicxml / .mxl (+ optional MuseScore render)"]
    Cache -- "Miss" --> Parse{"PDF or digital?"}

    Parse -- "Digital (primary)" --> Digital["Load symbolic score (ingest/digital.py)"]
    Parse -- "PDF (fallback)" --> OMR["Run OMR: Audiveris or pypdfium2 + homr (transcribe/omr_pdf.py)"]

    Digital --> Adapt["Slice measures & transpose → isolate & adapt solo part"]
    OMR --> Adapt

    Adapt --> Enrich["Enrich chords (full ensemble) & fingerings / TAB / auto-capo"]
    Enrich --> Export["Repair/normalize, post-process XML, validate, & cache"]
    Export --> Out
```

Key pipeline mechanics:
1. **Slice, refine key, and transpose before isolating**: Measure slicing (`--measures`), key/mode inference and sounding pitch respelling (`theory.py`), and transposition (`--transpose` / `--key`) run on the full ensemble first, keeping the isolated solo `score` and harmonic reference `raw_score` aligned while ensuring `--key` transposes from the true inferred tonic.
2. **Non-fatal enrichment**: Chord and fingering passes append warnings to `TranscriptionResult.warnings` on edge-case errors instead of aborting MusicXML export.
3. **Content-addressed caching**: `compute_job_hash()` hashes `"pipeline_version"` (`"v12"`), input SHA-256 (`hashlib.file_digest`), and active config fields into a 24-character key stored in `<cache_dir>/catalog.sqlite` with paths relative to `artifacts/` so cache directories are relocatable.

---

## Package Layout

```text
src/transcribe_music/
├── __init__.py          # Public Python SDK
├── cli.py               # argparse CLI (`transcribe-music`)
├── models.py            # Instrument specs, config, and result dataclasses
├── pipeline.py          # End-to-end conversion orchestration
├── theory.py            # Key/KS analysis, pitch spelling, tuning specs, 8vb & transposition
├── score_utils.py       # Shared music21 stream, slicing, grand-staff, and subprocess helpers
├── ingest/
│   ├── _io.py           # SSRF-safe HTTPS, bounded ZIP/TAR, safe XML, atomic writes
│   ├── digital.py       # Format router & score inspection
│   ├── guitarpro.py     # Native GP3–5 (pyguitarpro) & GP6–8 (.gpx / .gp GPIF XML)
│   ├── ascii_tab.py     # Plain-text .tab / .txt guitar tab parser
│   ├── search.py        # Federated search across remote & local catalogs
│   ├── pdmx.py          # Optional PDMX SQLite index (Zenodo 15571083)
│   └── gp_catalog.py    # Optional DadaGP / Guitar Pro SQLite index
├── transcribe/
│   ├── omr_pdf.py       # PDF → Audiveris or pypdfium2 (stdlib PNG) + batched homr
│   └── part_selector.py # Part scoring, Piano RH/LH split, 8vb shift, range fitting
├── enrich/
│   ├── chords.py        # Bass-weighted chroma + Viterbi HMM chord & Roman numeral tagger
│   └── fingering/       # Shared Viterbi DP + piano, guitar/bass (+ auto-capo), & bowed strings
├── export/
│   ├── repair.py        # Duration snapping, OMR overfull re-barring, score normalization
│   └── musicxml.py      # XML post-processing, validation, MXL, MuseScore render
└── storage/
    ├── __init__.py      # Shared SQLite connection & atomic DB rebuild helpers
    └── catalog.py       # Content-addressed job cache (`catalog.sqlite`)
```

---

## Subsystems

### Ingestion & Catalog Search (`ingest/`, `transcribe/omr_pdf.py`)
- **Format routing (`digital.py`)**: Checks file limits/safety via `_io.py`, then routes MusicXML/Humdrum/MEI/ABC/MIDI to `music21`, `.gp3`–`.gp5` to `pyguitarpro`, `.gp`/`.gpx` to GPIF XML (with MuseScore fallback), `.tab`/`.txt` to `ascii_tab.py`, `.mscz`/`.mscx`/`.cap`/`.capx` to `CapellaImporter` or MuseScore CLI, and `.ly` to `python-ly`.
- **PDF OMR fallback (`omr_pdf.py`)**: Uses `Audiveris` if present; otherwise renders up to 200 pages (50 MiB PDF limit) via `pypdfium2` encoded directly to RGB PNGs via stdlib `struct` + `zlib` (no direct `pillow` dependency), runs batched `homr` (via `uvx` without pinning host Python), stitches pages into sequential measures (padding late-appearing parts and stripping unchanged courtesy key/time sigs), and drops redundant OMR TAB staves when notation exists.
- **Federated search (`search.py`)**: Concurrently queries five GitHub corpora (OpenScore Orchestra/Lieder/StringQuartets, When-in-Rome, GP Classical Guitar; 24h cache), the local `music21` corpus, and optional PDMX/DadaGP SQLite catalogs.

### Part Selection & Adaptation (`transcribe/part_selector.py`)
- **Solo selection**: Matches explicit `--part` selectors or ranks parts by GM program, keywords (filtering false positives like `"bassoon"`), `"solo"`/`"lead"` hints, register, and clef.
- **Instrument adaptation**: Keeps 2-staff Piano scores or splits single-track parts around `C4`, emitting `PartStaff`s inside a braced `StaffGroup` so MusicXML always exports one `<part>` with `<staves>2</staves>`; shifts sounding fretted inputs (`MIDI`, `Guitar Pro`, `ASCII tab`) up an octave (`8vb`) with `GuitarTrackMeta` tuning/capo state; adds Bass/Tenor clefs for sounding Cello parts; optionally octave-shifts out-of-range notes (`--fit-range`).

### Chords & Fingerings (`enrich/`)
- **Chord HMM (`chords.py`)**: Defaults to meter-aware `auto` bar-first adaptive segmentation (splitting only when sub-windows pass coverage, score, and alternating-bass/arpeggio guards), with explicit `bar`, `half-bar`, `beat`, and `fixed` modes. Accumulates clamped, pedal-capped, bass-weighted chroma (skipping grace notes and downweighting beat-4.5 tied anticipations), decodes 12 roots × 9 qualities (plus guitar `5`, `sus4`, `sus2`, `add9`) with strict required-tone rules and dominant-9th/13th tolerance via Viterbi HMM, spells chord roots from the rolling local key and bass notes chord-internally, re-emits chords at repeat/volta/section/post-rest boundaries (or every bar with `--repeat-bar-chords`), and optionally adds slash chords and Roman numerals. Default-`0` Guitar Pro/MIDI/TAB inputs also run high-confidence key inference and pitch respelling prior to chord analysis.
- **Biomechanical fingerings (`fingering/`)**: Uses a shared `O(T * S²)` Viterbi solver (`viterbi.py`):
  - **Piano**: Models key coordinates, black-key transitions, and thumb-under motion.
  - **Guitar / Bass**: 24-fret ergonomics (max 4-fret chord span), preserves authored TAB unless transposed/re-tuned/overridden, and searches capos `0..7` under `--capo auto`.
  - **Bowed strings**: Violin/Viola positions `1–12`; Cello closed (`1–7`), extended (`1–6`), and thumb `T` (`7–14`) positions.

### Export, Caching & Security (`export/musicxml.py`, `ingest/_io.py`, `storage/`)
- **Export (`export/repair.py`, `export/musicxml.py`)**: `repair.py` snaps irrational durations, splits overfull OMR measures across barlines (clamping late grace notes), and normalizes score metadata/grand-staff layout; `musicxml.py` aligns chord `<string>`/`<fret>` and power-chord tags, builds linked notation + TAB staves (`GuitarStaffMode.BOTH`) with non-colliding Staff 2 spanner `number` attributes, validates bar durations/rests, and atomically writes `.musicxml`/`.mxl` (with optional MuseScore rendering).
- **Security (`ingest/_io.py`)**: Enforces public-HTTPS downloads with DNS pinning and safe redirects (max 5), bounded ZIP/TAR reads (`50 MiB` member limit, `1,000` ZIP entries, path/symlink checks), entity/DTD-safe XML parsing, and atomic `os.replace` writes.

---

## Key Invariants

- **Written `8vb` vs. sounding pitch**: Guitar and bass sound `-12` semitones below written notation. `part_selector` shifts sounding inputs up an octave for written notation, `guitar.py` shifts back down to compute frets, and `GuitarStaffMode.BOTH` exports written notation on Staff 1 and sounding TAB on Staff 2.
- **Fretted articulation order**: Always attach `Fingering` before `StringIndication`/`FretIndication` (via `viterbi.apply_string_articulations`) so XML post-processing maps `<string>`/`<fret>` tags onto chord tones correctly.
- **Cache invalidation**: Bump `"pipeline_version"` (`"v12"`) in `storage/catalog.py` whenever output XML, chord templates, fingering costs, or part selection logic change.
- **Centralized external I/O**: Route all HTTP requests, archive reads, and untrusted XML parsing through `ingest/_io.py` instead of calling `urllib` or `ElementTree.fromstring` directly.

---

## Where to Edit & Run Tests

| Change | Primary File(s) *(under `src/transcribe_music/`)* |
| :--- | :--- |
| CLI options / SDK API | `cli.py`, `models.py`, `__init__.py`, `pipeline.py` |
| Input format or search catalog | `ingest/digital.py`, `ingest/search.py`, `ingest/_io.py` |
| Part matching, `8vb`, or range fitting | `transcribe/part_selector.py`, `theory.py`, `score_utils.py` |
| Chord templates or fingering costs | `enrich/chords.py`, `enrich/fingering/{piano,guitar,strings}.py` |
| MusicXML repair, tags, TAB layout, or validation | `export/repair.py`, `export/musicxml.py` |
| Cache schema or `pipeline_version` | `storage/catalog.py` |

Tests in `tests/` mock external tools and network calls so everything runs offline in seconds (`test_foundation.py`, `test_search.py`, `test_transcribe.py`, `test_enrichment.py`, `test_end_to_end.py`):

```bash
uv run pytest
uv run ruff check src tests
```
