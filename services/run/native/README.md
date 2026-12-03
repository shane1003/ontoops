# OntoOps native runner

한국어: [README.ko.md](README.ko.md)

Processes one PDF and exports its DB artifacts for experiments. Use Windmill for production.

[Start the services](../../README.md), then run from `run/`. `uv` provides Python 3.12 and the DB driver.

```bash
cd run
cp .env.example .env
```

Set the DB credentials in `run/.env`. The example uses the host address `127.0.0.1:48677`. The DB user needs SELECT access to both services' tables.

`uv` loads `run/.env` into the environment. An existing `DATABASE_URL` environment variable takes precedence; unset or update it.

```bash
# Process and export
uv run --python 3.12 --env-file .env --with 'psycopg[binary]>=3.2' python native/run_document.py path/to/doc.pdf

# Resume from a stage
uv run --python 3.12 --env-file .env --with 'psycopg[binary]>=3.2' python native/run_document.py --document-id <uuid> --from indexing/concept-kind

# Export an existing document only
uv run --python 3.12 --env-file .env --with 'psycopg[binary]>=3.2' python native/run_document.py --document-id <uuid> --dump-only
```

Default service URLs: CQ `http://localhost:48674/api/v1`, OntoAgent `http://localhost:48675/api/v1`. Use `--help` for all options.

Outputs are saved under `runs/` in the working directory.

| Path | Contents |
| --- | --- |
| `<document_id>.jsonl` | Stage responses and durations |
| `<document_id>/<table>.jsonl` | Document data from all 36 tables |
| `<document_id>/<snapshot_id>.{tbox,abox,prov,derived}.ttl` | Stored snapshot Turtle |
| `<document_id>/manifest.json` | Row counts per table |

A call that gets no response is retried up to three times. Any HTTP error status, a verification failure or a DB error exits with code 1.

```bash
uv run --python 3.12 python -m unittest discover -s native
```
