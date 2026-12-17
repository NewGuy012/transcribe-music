# Architecture Overview

Welcome to `transcribe-music`! This guide gives new contributors a high-level map of how the repository is organized, how a score flows through the conversion pipeline, and the key design invariants to keep in mind when making changes.

---

## 1. Mental Model (30-Second Summary)

`transcribe-music` is a **local-first Python CLI and SDK** (`>= 3.12`) that converts symbolic music files (or fallback PDF sheet music via OMR) into **validated, enriched MusicXML** (`.musicxml` / `.mxl`) tailored to a single target instrument (`piano`, `guitar`, `bass`, `violin`, `viola`, or `cello`).

Three architectural choices define the codebase:

1. **Digital-first, PDF-fallback**: Symbolic inputs (`MusicXML`, `MIDI`, `Guitar Pro`, `ASCII tab`, `Humdrum/MEI/ABC`, `MuseScore`, `Capella`, `LilyPond`) are parsed directly into `music21.stream.Score` objects in sub-second runs. PDFs act as a fallback via external OMR (`Audiveris` or `pypdfium2` + `homr`).
2. **Pure-Python enrichment**: Harmonic chord recognition and biomechanical instrument fingerings use deterministic, zero-`numpy` Viterbi dynamic programming implemented with Python's standard library.
3. **Ensemble-aware solo output**: After loading a multi-part score, the pipeline keeps the full ensemble (`raw_score`) as harmonic reference while isolating and adapting the requested solo instrument (`score`), so solo parts still receive accurate full-ensemble `<harmony>` chord symbols.

---

## 2. High-Level Package Map

All library code lives under `src/transcribe_music/`:

```text
src/transcribe_music/
├── __init__.py              # Public Python SDK exports
├── cli.py                   # Stdlib argparse CLI (`transcribe-music` entrypoint)
├── models.py                # Immutable enums, InstrumentSpec table, Config/Result dataclasses
├── pipeline.py              # End-to-end orchestration (`convert_music`)
├── score_utils.py           # Shared music21 stream, tuning/key/slicing, subprocess, and MuseScore helpers
├── ingest/                  # Input parsing, catalog search, and security boundaries
│   ├── _io.py               # Hardened HTTPS/SSRF, bounded ZIP/TAR, safe XML, atomic writes
│   ├── digital.py           # Unified format router (`load_digital_score`, `inspect_digital_score`)
│   ├── guitarpro.py         # Native GP3-5 (pyguitarpro) & GP6-8 (.gpx BCFZ/BCFS + .gp GPIF XML)
│   ├── ascii_tab.py         # Plain-text .tab / .txt guitar tablature parser
│   ├── search.py            # Federated search & download across remote + local catalogs
│   ├── pdmx.py              # Optional local PDMX (Zenodo 15571083) SQLite index & extractor
│   └── gp_catalog.py        # Optional local/Zenodo DadaGP & Guitar Pro SQLite index & extractor
├── transcribe/              # Score normalization & fallback OMR
│   ├── omr_pdf.py           # PDF -> Audiveris or pypdfium2 + batched homr -> stitched Score
│   └── part_selector.py     # Part scoring, Piano RH/LH split, 8vb adaptation, range fitting
├── enrich/                  # Pure-Python musical intelligence
│   ├── chords.py            # Pitch-class chroma extraction + Viterbi HMM chord & Roman numeral tagger
│   └── fingering/
│       ├── __init__.py      # Fingering dispatcher (`apply_fingering_with_meta`)
│       ├── viterbi.py       # Shared O(N) Viterbi DP engine & string-tag helpers
│       ├── piano.py         # White/black key coordinate solver for RH/LH
│       ├── guitar.py        # 24-fret Guitar/Bass TAB + fingering + `--capo auto` solver
│       └── strings.py       # 4-string position/shift solver for Violin, Viola, and Cello
├── export/
│   └── musicxml.py          # Structure normalization, XML post-processing, validation, MXL, MuseScore render
└── storage/
    ├── __init__.py          # Shared SQLite connection & atomic DB rebuild helpers
    └── catalog.py           # Content-addressed job cache (`catalog.sqlite` + `artifacts/`)
```

```mermaid
flowchart LR
    CLI["CLI (cli.py)"] --> Pipe["Pipeline (pipeline.py)"]
    SDK["Python SDK (__init__.py)"] --> Pipe
    CLI --> Search["Federated Search (ingest/search.py)"]
    SDK --> Search

    Pipe --> Cache["Job Cache (storage/catalog.py)"]
    Pipe --> Ingest["Ingestion (ingest/digital.py & transcribe/omr_pdf.py)"]
    Ingest --> Adapt["Part & Range Adaptation (transcribe/part_selector.py)"]
    Adapt --> Enrich["Enrichment (enrich/chords.py & enrich/fingering/*)"]
    Enrich --> Export["Export & Validation (export/musicxml.py)"]

    Models["Domain Models (models.py)"] -.-> Pipe
    Utils["Score Utilities (score_utils.py)"] -.-> Adapt
    Utils -.-> Enrich
    Utils -.-> Export
    IO["Security & Atomic I/O (ingest/_io.py)"] -.-> Ingest
    IO -.-> Search
    IO -.-> Export
```

---

## 3. Core Conversion Pipeline (`pipeline.py`)

`convert_music()` in `src/transcribe_music/pipeline.py` is the central spine of the application. Both the CLI `convert` command and the Python SDK route through it.

```mermaid
flowchart TD
    Start(["convert_music(input_path, instrument, config)"]) --> Hash["Compute job_hash (pipeline_version + file SHA-256 + config)"]
    Hash --> CacheCheck{"Cached in catalog.sqlite?"}

    CacheCheck -- "Yes (cache hit)" --> Deliver["Deliver .musicxml / .mxl + optional MuseScore render"]

    CacheCheck -- "No (cache miss)" --> Route{"Input is .pdf?"}
    Route -- "No (primary)" --> Digital["load_digital_score(): raw_score + is_sounding"]
    Route -- "Yes (fallback)" --> OMR["run_pdf_omr(): Audiveris or pypdfium2 + homr"]

    Digital --> SliceTrans["slice_score_measures() + _apply_score_transposition()"]
    OMR --> SliceTrans

    SliceTrans --> Select["select_and_adapt_parts(raw_score): isolated solo score"]
    Select --> FrettedMeta["Apply --tuning / fixed --capo metadata (if fretted)"]
    FrettedMeta --> RangeFit["check_and_fit_range() (warn or octave-shift)"]

    RangeFit --> Chords["annotate_chords(score, harmonic_reference_score=raw_score)"]
    Chords --> Finger["apply_fingering_with_meta(score, instrument)"]
    Finger --> KeyMode["_refine_initial_key_mode() (disambiguate major/minor)"]
    KeyMode --> ExportXML["export_musicxml() -> normalize, serialize, post-process, validate"]
    ExportXML --> Record["CatalogStore.record_job()"]
    Record --> Deliver
```

### Important Data-Flow Details

- **Measure slicing & transposition happen before part isolation**: Slicing (`--measures`) and transposition (`--transpose` / `--key`) mutate `raw_score` first so both the isolated solo `score` and the `harmonic_reference_score` stay harmonized in the same key and measure range.
- **Two scores coexist during enrichment**: `raw_score` holds all ensemble parts, while `score` holds a deep copy of the isolated target part(s). When `annotate_chords` runs, it reads pitches from `raw_score` across the full ensemble and inserts `<harmony>` (and optional Roman numeral `TextExpression`s) onto `score`.
- **Non-fatal enrichment fallback**: Chord and fingering enrichment are wrapped so an unexpected musical edge case records a warning on `TranscriptionResult.warnings` instead of aborting MusicXML export.
- **Content-addressed caching**: `compute_job_hash` hashes `pipeline_version` (currently `"v10"`), the input file's SHA-256 digest, and every `TranscriptionConfig` field relevant to the instrument/source type into a 24-character key. Cached artifacts live under `<cache_dir>/artifacts/<job_hash>/` and are indexed in `<cache_dir>/catalog.sqlite`.

---

## 4. Subsystem Breakdown

### 4.1 Domain Models (`models.py` & `score_utils.py`)

`models.py` defines the immutable contract shared across layers:
- **`INSTRUMENT_SPECS`**: Maps each `Instrument` (`PIANO`, `GUITAR`, `BASS`, `VIOLIN`, `VIOLA`, `CELLO`) to its playable MIDI range (`midi_min`/`midi_max`), default `clef_mode`, transposition (`-12` semitones for `GUITAR` and `BASS`), General MIDI program IDs, and open-string MIDI pitches ordered string `1` (highest) to string `N` (lowest).
- **`TranscriptionConfig` & `TranscriptionResult`**: Frozen dataclasses validated in `__post_init__` (e.g., `150 <= pdf_dpi <= 600`, `-24 <= transpose_semitones <= 24`, mutual exclusion between `target_key` and `transpose_semitones`, `capo` restricted to `FRETTED_INSTRUMENTS`).
- **`GuitarTrackMeta`** (`score_utils.py`): Persisted in `part.editorial["guitar_meta"]` so custom tunings (`drop-d`, `dadgad`, `5-string`, or explicit low-to-high pitches) and capo fret values travel seamlessly from ingestion (`guitarpro.py`, `ascii_tab.py`) or CLI overrides through `part_selector`, `guitar.py`, and `export/musicxml.py`.

### 4.2 Ingestion & Federated Search (`ingest/`)

```mermaid
flowchart LR
    File(["Digital File"]) --> Guard["Safety Check (_io.py: size <= 50 MiB, ZIP/XML check)"]
    Guard --> Router{"Extension Router (digital.py)"}

    Router -- ".musicxml, .xml, .mxl, .krn, .mei, .abc" --> M21["music21.converter.parse()"]
    Router -- ".mid, .midi" --> M21Midi["music21 MIDI parser + quantization"]
    Router -- ".gp3, .gp4, .gp5" --> GP35["guitarpro.py via pyguitarpro (--extra gp)"]
    Router -- ".gp, .gpx" --> GPIF["guitarpro.py via ZIP or BCFZ/BCFS + score.gpif XML"]
    Router -- ".tab, .txt" --> Ascii["ascii_tab.py plain-text tab parser"]
    Router -- ".mscz, .mscx, .cap, .capx (+ .gp fallback)" --> MScore["CapellaImporter or MuseScore CLI"]
    Router -- ".ly" --> Ly["python-ly ('ly musicxml' without Scheme exec)"]
```

- **Catalog Search (`ingest/search.py`)**: `search_digital_scores()` queries multiple sources concurrently via `ThreadPoolExecutor` (when network is enabled):
  - **5 remote GitHub-hosted corpora**: OpenScore Orchestra (`MarkGotham/Hauptstimme`), OpenScore Lieder, OpenScore StringQuartets, When-in-Rome, and GP Classical Guitar — indexed into `<cache_dir>/search_index/*.json` with a 24-hour TTL.
  - **Local `music21` corpus**: Built-in corpus search with zero network needed.
  - **Optional local SQLite catalogs**: PDMX (`pdmx.sqlite` from Zenodo `15571083`) and DadaGP / Guitar Pro (`gp_catalog.sqlite`), built atomically via `storage.atomic_sqlite`.
  - Candidates are ranked using normalized query token coverage (with Unicode accent folding and opus/BWV/KV catalog-token splitting), format priority, guitar-intent boosting, and deduplication.

### 4.3 Security & I/O Layer (`ingest/_io.py`)

Because `transcribe-music` downloads remote scores/archives and parses untrusted XML/ZIP/TAR inputs, `_io.py` centralizes all defensive I/O:
- **HTTPS-only SSRF protection**: `validate_https_url` rejects non-HTTPS schemes, credentials, localhost/internal hosts, numeric host obfuscations, and non-public/NAT64 IPs. `_PinnedHTTPSConnection` resolves DNS once, verifies every peer IP is public before opening the socket, and `_SafeHttpsRedirectHandler` re-validates every redirect hop (max `5`) while stripping `Authorization`/`Cookie` headers across origins.
- **Bounded archives & XML**: `check_zip_safety`, `read_bounded_zip_member`, and `read_bounded_tar_member` enforce `MAX_MEMBER_BYTES` (`50 MiB`), max `1,000` ZIP entries, symlink rejection, path-traversal validation (`safe_resolve_member_path`), and Expat XML parsing (`parse_safe_xml`) that rejects entity declarations (and optional DTDs).
- **Atomic writes**: `atomic_write_path` and `atomic_sqlite` write to a closed same-directory temporary file before replacing the target with `os.replace()`.

### 4.4 Part Selection, Adaptation & PDF OMR (`transcribe/`)

- **`part_selector.py`**:
  - Matches an explicit `--part` selector (1-based indices like `"1,2"` or substring match) or auto-scores every part by GM program, instrument keywords (with bass false-positive filtering like `"bassoon"`), `"solo"` / `"lead"` bonuses, ensemble penalties (`"tutti"`, `"ripieno"`), MIDI range overlap, and clef.
  - **Piano**: Keeps two matched parts for Grand Staff, or splits a single-track MIDI/part into `RH` (Treble, `>= C4`) and `LH` (Bass, `< C4`) with dynamic split adjustment for wide chords.
  - **Fretted instruments**: Converts sounding-pitch sources (`MIDI`, `Guitar Pro`, `ASCII tab`) into written `8vb` pitch (`+12` semitones) paired with `Treble8vbClef` / `Bass8vbClef` and `atSoundingPitch = False`.
  - **Cello**: Automatically inserts Bass/Tenor clef changes at measure boundaries for sounding-pitch inputs (`_apply_cello_auto_clefs`).
  - **Range check (`check_and_fit_range`)**: Warns when notes exceed `playable_midi_bounds()`, and with `--fit-range` shifts the whole part by `+/-1` or `+/-2` octaves to minimize out-of-range notes.
- **`omr_pdf.py`**:
  - `resolve_omr_backend` prefers native `Audiveris` CLI when available, otherwise renders PDF pages (bounded at `50 MiB` and `200` pages) to RGB PNGs (150–600 DPI via `pypdfium2`) and executes batched `homr` (`homr[cpu]==1.0.0` via local `homr` or `uvx`).
  - `stitch_musicxml_pages` merges multi-page MusicXML outputs into sequential measures and drops redundant OMR-recognized TAB staves when paired notation exists for guitar/bass.

### 4.5 Enrichment Solvers (`enrich/`)

```mermaid
flowchart LR
    subgraph Harmony ["Chord Recognition (enrich/chords.py)"]
        W["Measure-aligned or fixed beat windows"] --> Chroma["Sounding pitch-class chroma + bass weight (below F3)"]
        Chroma --> HMM["Viterbi HMM (cosine similarity + switch penalty 0.14)"]
        HMM --> Labels["MusicXML harmony tags + slash chords + optional Roman numerals"]
    end

    subgraph Fingering ["Biomechanical Fingering (enrich/fingering/)"]
        DP["Shared solve_viterbi_with_cost (viterbi.py)"]
        DP --- P["piano.py: physical key x-coords + black-key/thumb-under costs"]
        DP --- G["guitar.py: 24-fret positions, max 4-fret span, locked-TAB & --capo auto (0..7)"]
        DP --- S["strings.py: 4-string positions, shifts, cello extensions & thumb (T)"]
    end
```

- **Chord recognition (`enrich/chords.py`)**:
  - Builds windows aligned to measure barlines (`bar`, `half-bar`, `beat`) or fixed quarter-note intervals.
  - Uses sublinear (`sqrt`) pitch-class accumulation with a `1.25x` boost below `F3` (MIDI `53`) so repeated passing notes do not overwhelm sustained roots.
  - Decodes across `9` base chord qualities x `12` roots (plus `5`, `sus4`, `sus2`, `add9` for `Instrument.GUITAR`), enforces required/forbidden chord-tone rules, spells enharmonics from the active key signature timeline, and optionally emits slash inversions and Roman numerals.
- **Instrument fingerings (`enrich/fingering/`)**:
  - `viterbi.py` implements generic `O(T * S^2)` dynamic programming (`solve_viterbi_with_cost`).
  - `guitar.py` preserves authored string/fret pairs (`--preserve-tab`, default) unless transposed, re-tuned, or overridden; under `--capo auto`, it runs the Viterbi solver across candidate capos `0..7` and selects the lowest ergonomic cost (with a mild bias toward open/capo-0).
  - `strings.py` models Violin/Viola (positions 1–12) and Cello (closed positions 1–7, extended positions 1–6, and thumb `T` positions 7–14).

### 4.6 Normalization, XML Post-Processing & Export (`export/musicxml.py`)

`music21`'s built-in MusicXML writer handles general notation well but has structural gaps for fretted TAB, power chords, and OMR timing quirks. `export/musicxml.py` guarantees clean, MuseScore-ready output in three stages:

1. **Pre-write normalization (`normalize_score_structure`)**:
   - Replaces/attaches target `music21.instrument.Instrument` metadata (and `-12` transposition for fretted instruments), ensures initial clefs/time/key signatures, adds a Piano `StaffGroup` brace, snaps unexportable/irrational durations to clean fractions, and (for PDF OMR) splits overfull measures across barlines with ties (`_repair_overfull_measures`).
2. **XML post-processing (`_postprocess_and_validate_xml`)**:
   - Writes via `music21` (with a safe articulation-stripping retry if exotic tags fail export), then modifies the serialized XML tree directly:
     - `_redistribute_chord_technical_tags`: Moves `<string>` and `<fret>` tags from the head `<note>` of a chord 1-to-1 onto each chord tone's `<note>` element.
     - `_normalize_power_chord_harmonies`: Converts `music21`'s `<kind>none</kind><degree>5</degree>` into `<kind text="5">power</kind>`.
     - `_apply_guitar_staff_layout`: Emits `<staff-details>` (`<staff-tuning>`, `<capo>`, and `<staff-lines>` on TAB staves) and, for `GuitarStaffMode.BOTH`, duplicates each measure's timeline via `<backup>` into Staff 1 (written `8vb` notation, no string/fret tags) + Staff 2 (sounding TAB, no fingerings/stems/beams).
     - `_apply_multivoice_fingering_placement`: Sets `placement="above"` on Voice 1 and `"below"` on Voice 2+ in multi-voice Staff 1 measures.
3. **Validation & atomic packaging**:
   - Verifies non-empty `<measure>`s, `<duration>` on all non-grace `<note>`s, absence of duplicate whole-measure rests per `(staff, voice)`, and no time-signature division overflows (`_validate_part_measures`).
   - Packages `.mxl` ZIP containers (`META-INF/container.xml` + `score.musicxml`), writes atomically, and optionally invokes MuseScore Studio CLI (`--render pdf|png|svg|mp3|wav`).

---

## 5. Key Quirks & Invariants to Watch Out For

- **Sounding vs. Written Pitch (`8vb`)**: Guitar and Bass sound an octave lower than written (`transpose_semitones = -12`). Be mindful of `LoadedDigitalScore.is_sounding_pitch_source` and `part.atSoundingPitch`: `part_selector` shifts sounding inputs (`MIDI`, `GP`, `TAB`) up an octave for written staff notation, `guitar.py` shifts back to sounding MIDI to compute frets, and `GuitarStaffMode.BOTH` shifts Staff 2 TAB notes down an octave back to sounding pitch.
- **Articulation Order on Fretted Chords**: `viterbi.apply_string_articulations` appends all `Fingering` tags before `StringIndication`/`FretIndication` tags so `music21` exports them in consistent order for `_redistribute_chord_technical_tags`.
- **Cache Invalidation**: If you change output formatting, chord rules, fingering costs, or part selection behavior, bump `"pipeline_version"` in `storage/catalog.py` (`compute_job_hash`) so users don't get stale cached MusicXML.
- **No Unbounded I/O or Raw XML**: Never use `urllib.request.urlopen` or `xml.etree.ElementTree.fromstring` on external/archive data directly — route HTTP, archive reads, and XML checks through `ingest/_io.py`.

---

## 6. Quick Navigation Cookbook

| Task | Primary Files to Inspect / Edit |
| :--- | :--- |
| Add or adjust CLI flags/commands | `src/transcribe_music/cli.py`, `src/transcribe_music/models.py` |
| Change SDK exports or signatures | `src/transcribe_music/__init__.py`, `src/transcribe_music/pipeline.py` |
| Add a new instrument or tuning preset | `src/transcribe_music/models.py` (`INSTRUMENT_SPECS`), `src/transcribe_music/score_utils.py`, `src/transcribe_music/transcribe/part_selector.py`, `src/transcribe_music/export/musicxml.py` |
| Add a digital input format | `src/transcribe_music/ingest/digital.py` (plus parser module + `_io.py` checks) |
| Tune chord templates or windowing | `src/transcribe_music/enrich/chords.py` |
| Tune fingering costs or capo selection | `src/transcribe_music/enrich/fingering/{piano,guitar,strings}.py` |
| Fix MusicXML tags or linked TAB layout | `src/transcribe_music/export/musicxml.py` |
| Add a search catalog source | `src/transcribe_music/ingest/search.py` |
| Change cache schema or job hash inputs | `src/transcribe_music/storage/catalog.py` |

---

## 7. Development & Test Suite

The test suite lives in `tests/` (using synthetic `music21` fixtures in `tests/conftest.py` and monkeypatched stubs for external tools/network calls so tests run offline in a few seconds):

- `tests/test_foundation.py` — SQLite job cache, `pdf` page rendering, MusicXML repairs, and XML validation.
- `tests/test_search.py` — Federated search ranking, PDMX/DadaGP catalogs, archive extraction, and SSRF/HTTP security guards.
- `tests/test_transcribe.py` — Digital format ingestion (MusicXML, MIDI, GP3–8, ASCII tab, Humdrum/ABC/MEI, MuseScore/Capella/LilyPond), part selection, transposition/slicing, and PDF OMR fallbacks.
- `tests/test_enrichment.py` — Chord HMM, Roman numerals, slash chords, and all instrument fingering / auto-capo solvers.
- `tests/test_end_to_end.py` — Full CLI and SDK flows across digital files, cache hits, `.mxl` export, and MuseScore rendering stubs.

Run checks locally with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras
uv run pytest
uv run ruff check src tests
```
