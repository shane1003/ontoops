# OntoOps services

한국어: [README.ko.md](README.ko.md)

`docker-compose.yml` runs the six services of this repository on one host.

| Service | Port on the host | Check |
|---|---|---|
| odl (PDF to ODL JSON) | 48672 | `curl -s http://localhost:48672/health` |
| hermit (HermiT reasoner) | 48673 | `curl -s http://localhost:48673/health` |
| cq-generation | 48674 | `curl -s http://localhost:48674/health` |
| ontoagent | 48675 | `curl -s http://localhost:48675/health` |
| oops (OOPS! pitfall scanner) | 48676 | `docker compose ps oops` shows `healthy` (Tomcat starts in up to three minutes) |
| ontorouter (term → graph and IRI, from TTL snapshots) | 48678 | `curl -s http://localhost:48678/health` |

## Start

This assumes an existing PostgreSQL database; initialize its tables
with [Empty database](#empty-database) before starting the services. For a Compose-managed DB,
follow [Local PostgreSQL](#local-postgresql) instead.

```bash
cp .env.example .env    # first setup only; configure DB, LiteLLM and model names
docker compose up -d --build --wait
docker compose ps       # every service healthy
```

The values in `.env` are read inside the containers, where `localhost` is the container itself.
A service on the host is `host.docker.internal`; the compose file maps that name to the host on Linux as well.
The addresses between the services (`ODL_BASE_URL`, `HERMIT_ENDPOINT`, `OOPS_ENDPOINT`) are set in `docker-compose.yml` and need no entry in `.env`.

## Empty database

The database must already accept connections. Each migration creates its service's tables;
neither references the other's, so the order does not matter. Both commands must exit with code 0.

```bash
docker compose build
docker compose run --rm cq-migrate
docker compose run --rm ontoagent-migrate
```

## Local PostgreSQL

The `db` profile adds `postgres:16` with a named volume, on host port 48677.
Set `DATABASE_URL` in `.env` to the `db` host, for example `postgresql://postgres:postgres@db:5432/ontoops` with the `POSTGRES_*` values beside it.
Containers use `db:5432`; host tools use `127.0.0.1:48677`.
The other services do not wait for `db`; start it, create the tables, then start the services.

```bash
docker compose build
docker compose --profile db up -d --wait db
docker compose run --rm cq-migrate
docker compose run --rm ontoagent-migrate
docker compose --profile db up -d --wait
```

## One service outside compose

Each service keeps its own `.env.example` for a run without containers.

```bash
cd ontoagent            # or cq-generation, port 48674
cp .env.example .env
uv sync
uv run uvicorn app.main:create_app --factory --port 48675
```

odl and hermit stay reachable on their host ports while compose runs them.
