# OntoRouter

[English](README.md)

OntoRouter는 OntoOps의 경량 용어 라우팅 서비스다. OntoOps 파이프라인에서 내보낸 TBox·ABox 스냅샷을 기반으로, 입력 용어가 어느 그래프에 어떤 IRI로 존재하는지 반환한다.

각 온톨로지는 독립적으로 유지된다. OntoRouter는 온톨로지 간 병합, 의미적 충돌 해소, 그래프 탐색을 수행하지 않고 각 온톨로지에 접근할 수 있는 진입점을 제공한다.

- 정규화된 라벨 기반 완전 일치 검색
- 유사 용어에 대한 어휘 기반 제안
- 독립된 온톨로지 간 용어 라우팅
- REST API 기반 단일 및 일괄 조회

## 빠른 시작

`ONTOROUTER_TTL_DIR`을 파이프라인 실행 디렉터리들이 위치한 호스트 디렉터리로 지정한 뒤, Docker Compose로 서비스를 실행한다.

```bash
export ONTOROUTER_TTL_DIR=/path/to/runs
docker compose up
```

서비스 상태를 확인한다.

```bash
curl -s http://localhost:48678/health
```

용어를 조회한다.

```bash
curl -s 'http://localhost:48678/lookup?term=grace%20period'
```

## API

엔드포인트, 파라미터, 응답 필드 설명과 바로 실행해 볼 수 있는 예시는 Swagger UI(`http://localhost:48678/docs`)에 있다.

- `GET /lookup`: 용어 하나 조회
- `POST /lookup`: 최대 100개 일괄 조회
- `GET /health`: 로드된 스냅샷 파일과 라벨 수

## 매칭 방식

OntoRouter는 완전 일치 결과와 어휘 유사도 기반 제안을 구분하여 반환한다.

### 완전 일치 (Exact Matching)

입력 용어와 인덱싱된 라벨에 동일한 정규화 규칙을 적용한다.

- 유니코드 NFC 정규화
- 소문자 변환
- 연속된 공백, 언더스코어(`_`), 하이픈(`-`)을 하나의 공백으로 변환
- 괄호 및 괄호 내부 표현 제거
- 복수형 어미 정규화

정규화된 검색 키가 동일한 경우 완전 일치로 판정한다.

복수형 어미 정규화는 언어학적 표제어 추출(Lemmatization)이 아닌 어미 기반 휴리스틱이다. 예를 들어 `buses`는 `buse`로 변환된다. 입력 용어와 인덱싱된 라벨에 동일한 규칙을 적용한다.

### 어휘 기반 제안 (Lexical Suggestions)

기본값(`tiers=lexical`)에서는 RapidFuzz로 유사한 검색 키도 함께 조회한다. `tiers=exact`를 지정하면 끈다.

제안은 완전 일치 결과와 별도로 반환되며, `results`에 포함된 항목을 중복 반환하지 않는다. 어휘적 유사성이 의미적 동등성을 보장하지는 않는다.

### 그래프 식별

IRI 경로에서 마지막 세그먼트를 제거하여 그래프 식별자를 도출한다.

| IRI | 그래프 |
|---|---|
| `http://ontoops.local/sen/r0/<uuid>` | `sen/r0` |

반환된 그래프와 IRI는 후속 그래프 탐색을 위한 진입점으로 사용된다. 주변 그래프의 조회 및 의미 해석은 호출 측에서 수행한다.

## 환경 설정

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `TTL_DIR` | 필수 | 파이프라인 실행 디렉터리들이 위치한 디렉터리 |
| `LEXICAL_MIN_SCORE` | `0.75` | 어휘 유사도 최소 임계값 (0~1) |
| `LEXICAL_CANDIDATE_KEYS` | `20` | 유사도 검색에서 조회할 후보 키 수 |

Docker Compose로 배포하는 경우 `ONTOROUTER_TTL_DIR`에 해당 호스트 디렉터리의 경로를 지정한다.

### 스냅샷 로딩

OntoRouter는 `TTL_DIR`의 한 단계 아래에 위치한 다음 파일을 읽는다.

```text
*/*.tbox.ttl
*/*.abox.ttl
```

스냅샷 로딩 및 인덱스 구축은 서비스 시작 시 한 번 수행된다. 조건에 해당하는 파일이 없어도 빈 인덱스로 기동하며, 경고 로그를 남기고 `/health`가 `files: 0`을 반환한다.

새로 생성된 스냅샷을 반영하려면 서비스를 재시작해야 한다.

## 개발 및 검증

테스트, 린트, 코드 포맷 검사 및 정적 타입 검사를 실행한다.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
```