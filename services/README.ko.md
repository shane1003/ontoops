# OntoOps 서비스

English: [README.md](README.md)

`docker-compose.yml` 로 이 저장소의 서비스 여섯 개를 한 호스트에서 실행한다.

| 서비스 | 호스트 포트 | 확인 |
|---|---|---|
| odl (PDF → ODL JSON) | 48672 | `curl -s http://localhost:48672/health` |
| hermit (HermiT 추론기) | 48673 | `curl -s http://localhost:48673/health` |
| cq-generation | 48674 | `curl -s http://localhost:48674/health` |
| ontoagent | 48675 | `curl -s http://localhost:48675/health` |
| oops (OOPS! 결함 검사기) | 48676 | `docker compose ps oops` 가 `healthy` (Tomcat 시작에 최대 3분) |
| ontorouter (용어 → 그래프와 IRI, TTL 스냅샷 기준) | 48678 | `curl -s http://localhost:48678/health` |

## 시작

기존 PostgreSQL 을 사용하는 경우다. 빈 DB 는 서비스를 띄우기 전에 [테이블 생성](#테이블-생성)을 진행한다.
Compose 로 DB 도 띄우려면 [로컬 PostgreSQL](#로컬-postgresql)을 따른다.

```bash
cp .env.example .env    # 처음에만 복사하고 DB, LiteLLM 주소와 모델명을 설정한다
docker compose up -d --build --wait
docker compose ps       # 모든 서비스 healthy
```

`.env` 값은 컨테이너 안에서 쓰므로 `localhost` 는 해당 컨테이너 자신이다.
호스트의 서비스는 `host.docker.internal` 로 부른다. Compose 가 Linux 에서도 이 이름을 호스트로 연결한다.
서비스 간 주소(`ODL_BASE_URL`, `HERMIT_ENDPOINT`, `OOPS_ENDPOINT`)는 `docker-compose.yml` 에 있으므로 `.env` 에 넣지 않는다.

## 테이블 생성

DB 가 먼저 접속 가능한 상태여야 한다. 각 마이그레이션이 해당 서비스의 테이블을 만든다.
서로의 테이블을 참조하지 않으므로 순서는 무관하다. 두 명령 모두 종료 코드 0 이어야 한다.

```bash
docker compose build
docker compose run --rm cq-migrate
docker compose run --rm ontoagent-migrate
```

## 로컬 PostgreSQL

`db` 프로필은 명명된 볼륨을 쓰는 `postgres:16` 을 호스트 포트 48677 로 띄운다.
`.env` 의 `DATABASE_URL` 을 `postgresql://postgres:postgres@db:5432/ontoops` 처럼 설정하고, 계정·암호·DB 이름을 `POSTGRES_*` 와 맞춘다.
컨테이너에서는 `db:5432`, 호스트에서는 `127.0.0.1:48677` 로 접속한다.
다른 서비스는 `db` 를 기다리지 않는다. DB 실행 → 테이블 생성 → 서비스 실행 순서로 진행한다.

```bash
docker compose build
docker compose --profile db up -d --wait db
docker compose run --rm cq-migrate
docker compose run --rm ontoagent-migrate
docker compose --profile db up -d --wait
```

## 서비스 하나를 Compose 밖에서 실행

각 서비스의 `.env.example` 은 컨테이너 없이 실행할 때 쓴다.

```bash
cd ontoagent            # cq-generation 은 포트 48674
cp .env.example .env
uv sync
uv run uvicorn app.main:create_app --factory --port 48675
```

Compose 로 실행 중인 odl 과 hermit 은 호스트 포트로 접근할 수 있다.
