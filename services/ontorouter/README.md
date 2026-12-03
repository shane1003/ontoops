# OntoRouter

[한국어](README.ko.md)

OntoRouter is a lightweight term routing service for OntoOps. It resolves a term to the graphs and IRIs in which it appears, using the TBox and ABox snapshots exported by the OntoOps pipeline.

Each ontology remains independent. OntoRouter provides entry points into these ontologies without merging them, resolving semantic conflicts, or performing graph traversal.

- Exact matching against normalized labels
- Fuzzy lexical suggestions for similar terms
- Term routing across independent ontologies
- Single-term and batch lookup via REST API

## Quick Start

Set `ONTOROUTER_TTL_DIR` to the host directory containing the pipeline run directories, then start the service using Docker Compose.

```bash
export ONTOROUTER_TTL_DIR=/path/to/runs
docker compose up
```

Check the service status:

```bash
curl -s http://localhost:48678/health
```

Look up a term:

```bash
curl -s 'http://localhost:48678/lookup?term=grace%20period'
```

## API

The Swagger UI at `http://localhost:48678/docs` describes every endpoint, parameter and response field, with examples to try:

- `GET /lookup`: route one term
- `POST /lookup`: route up to 100 terms at once
- `GET /health`: loaded snapshot files and labels

## Matching

OntoRouter distinguishes exact matches from approximate lexical suggestions.

### Exact matching

Query terms and indexed labels undergo the same normalization:

- Unicode NFC normalization
- Lowercasing
- Collapsing consecutive whitespace, underscores (`_`), and hyphens (`-`) into a single space
- Removing parenthetical expressions
- Folding plural suffixes

Exact matches are determined by equality of the resulting normalized keys.

Plural folding is a suffix-based heuristic, not linguistic lemmatization. For example, `buses` is folded to `buse`. The same rule is applied to both queries and indexed labels.

### Lexical suggestions

By default (`tiers=lexical`), OntoRouter also uses RapidFuzz to retrieve similar normalized keys. `tiers=exact` turns this off.

Suggestions are returned separately from exact matches and do not duplicate entries in `results`. Lexical similarity does not imply semantic equivalence.

### Graph resolution

The graph identifier is derived from the IRI path by removing its final segment.

| IRI | Graph |
|---|---|
| `http://ontoops.local/sen/r0/<uuid>` | `sen/r0` |

The returned graph and IRI serve as an entry point for downstream graph traversal. The caller is responsible for retrieving and interpreting the surrounding graph.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `TTL_DIR` | Required | Directory containing pipeline run directories |
| `LEXICAL_MIN_SCORE` | `0.75` | Minimum lexical similarity score, ranging from 0 to 1 |
| `LEXICAL_CANDIDATE_KEYS` | `20` | Number of candidate keys retrieved during fuzzy matching |

For Docker Compose deployments, set `ONTOROUTER_TTL_DIR` to the corresponding host directory.

### Snapshot loading

OntoRouter reads the following files one directory level below `TTL_DIR`:

```text
*/*.tbox.ttl
*/*.abox.ttl
```

Snapshots are loaded and indexed once at startup. If no matching files are found, the service still starts with an empty index, logs a warning, and `/health` reports `files: 0`.

Restart the service to load newly generated snapshots.

## Development

Run the test suite, linting, format checks, and static type checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
```