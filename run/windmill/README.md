# OntoOps windmill pipeline

`f/ontoops/pipeline/main` 은 PDF 하나에 cq-generation 과 ontoagent 의 모든 단계를 차례로 부른다.
Windmill 은 실행만 한다. DB, LLM, 보조 서비스 설정은 두 서비스의 `.env` 에 있다.
`f/` 는 Windmill 의 folder 네임스페이스다. 로컬 경로가 서버 경로와 같아야 하고, `wmill.yaml` 이 있는 이 디렉터리가 sync 의 뿌리다.
Windmill 없이 같은 단계를 돌리는 실행기는 `run/native/` 에 있다.

## Before a run

- 두 서비스가 떠 있다 (루트 `README.md` 의 `docker compose up`).
- Windmill worker 가 두 서비스 주소에 닿는다. worker 가 컨테이너이면 `localhost` 대신 서비스 호스트 주소를 입력에 준다.
- 입력 PDF 가 workspace S3 저장소에 있고 worker 가 읽을 수 있다.

## Push

```bash
cd run/windmill
docker build -f wmill-cli.Dockerfile -t wmill-cli:local .
docker run --rm -it --network host \
  --user "$(id -u):$(id -g)" -e HOME=/home/wmill \
  -v "$HOME/.config/windmill":/home/wmill/.config/windmill \
  -v "$PWD":/work \
  wmill-cli:local sh
```

컨테이너 안에서:

```sh
wmill workspace add ontoops ontoops <windmill-url> --token <token>
wmill sync pull                   # 서버 상태를 먼저 본다
wmill sync push --auto-metadata   # lock 과 schema 를 다시 만들고 올린다
```

토큰은 Windmill UI 우상단 계정 → Tokens 에서 만든다.
sync 범위는 `wmill.yaml` 의 `includes` (`f/ontoops/pipeline/**`) 뿐이다.
push 가 만든 `wmill-lock.yaml` 과 `*.script.lock` 은 커밋한다.
CLI 버전은 서버 (CE 1.730.0) 에 맞춰 고정했다. 서버를 올리면 같이 올린다.

## Run

UI 에서 `f/ontoops/pipeline/main` 을 열고 입력을 채운다.

| 입력 | 뜻 |
|---|---|
| `document_file` | 입력 PDF 의 S3 객체 |
| `name` | 문서 이름 |
| `cq_base_url` | cq-generation 주소, 기본 `http://localhost:48674/api/v1` |
| `ontoagent_base_url` | ontoagent 주소, 기본 `http://localhost:48675/api/v1` |
| `base_iri` | tbox-promote 의 base IRI, 기본 `http://ontoops.local/default/` |

모듈마다 단계 하나이고, 결과는 그 단계의 응답 JSON 이다.
단계는 멱등이라 실패한 뒤 다시 돌려도 된다. 다만 다시 돌리면 register 가 새 문서를 만든다.
tbox-verify 가 통과하지 않으면 승격 없이 실패한다.
