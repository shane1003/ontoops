# OntoOps native 실행기

PDF 하나를 처리하고 DB 산출물을 저장하는 실험용 실행기다. 운영에는 Windmill을 사용한다.

[서비스 기동](../../README.ko.md) 후 `run/`에서 실행한다. Python 3.12와 DB 드라이버는 `uv`가 준비한다.

```bash
cd run
cp .env.example .env
```

`run/.env`의 DB 계정 정보를 실제 설정에 맞춘다. 예제는 호스트용 주소 `127.0.0.1:48677`을 사용한다. DB 계정에는 두 서비스 테이블의 SELECT 권한이 필요하다.

`uv`가 `run/.env`를 읽어 환경변수로 전달한다. 기존 `DATABASE_URL` 환경변수가 있으면 우선하므로 해제하거나 수정한다.

```bash
# 문서 처리 및 덤프
uv run --python 3.12 --env-file .env --with 'psycopg[binary]>=3.2' python native/run_document.py path/to/doc.pdf

# 중단한 단계부터 재개
uv run --python 3.12 --env-file .env --with 'psycopg[binary]>=3.2' python native/run_document.py --document-id <uuid> --from indexing/concept-kind

# 기존 문서 덤프만 실행
uv run --python 3.12 --env-file .env --with 'psycopg[binary]>=3.2' python native/run_document.py --document-id <uuid> --dump-only
```

기본 서비스 주소는 CQ `http://localhost:48674/api/v1`, OntoAgent `http://localhost:48675/api/v1`이다. 전체 옵션은 `--help`로 확인한다.

산출물은 실행 디렉터리의 `runs/`에 저장한다.

| 경로 | 내용 |
| --- | --- |
| `<document_id>.jsonl` | 단계별 응답과 소요 시간 |
| `<document_id>/<table>.jsonl` | 해당 문서의 DB 데이터, 36개 테이블 |
| `<document_id>/<snapshot_id>.{tbox,abox,prov,derived}.ttl` | 저장된 스냅샷 TTL |
| `<document_id>/manifest.json` | 테이블별 행 수 |

응답이 없는 호출만 최대 3회 재시도한다. HTTP 오류 상태·검증 실패·DB 오류는 종료 코드 1로 끝난다.

```bash
uv run --python 3.12 python -m unittest discover -s native
```
