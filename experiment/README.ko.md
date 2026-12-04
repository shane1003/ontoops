# experiment/

[English](README.md)

OntoOps v1.5 평가 실험의 코드, 입력, 지표, 실행 기록입니다. 실험별 설정과 결과 서술은 [paper/v6](paper/v6)에 있습니다.

## 실험과 폴더

| 실험 | 서술 문서 | 폴더 | 스크립트 |
|---|---|---|---|
| 내부-1 논리 정합성 | [internal-1_logic.md](paper/v6/internal-1_logic.md) | [internal/1_logic](internal/1_logic) | `verify.py` |
| 내부-2 재현성 | [internal-2_reproducibility.md](paper/v6/internal-2_reproducibility.md) | [internal/2_reproducibility](internal/2_reproducibility) | `reproducibility.py` |
| 내부-3 무손실 점검 | [internal-3_lossless.md](paper/v6/internal-3_lossless.md) | [internal/3_lossless](internal/3_lossless) | `lossless.py` |
| 내부-4 출처 사슬 | [internal-4_provenance.md](paper/v6/internal-4_provenance.md) | [internal/4_provenance](internal/4_provenance) | 내부-1의 `verify.py` |
| 내부-6 RAGAS 충실도 | [internal-6_ragas_faithfulness.md](paper/v6/internal-6_ragas_faithfulness.md) | [internal/6_ragas_faithfulness](internal/6_ragas_faithfulness) | `ragas_faithfulness.py` |
| 외부-3 용어 커버리지 | [external-3_term_coverage.md](paper/v6/external-3_term_coverage.md) | [external/3_term_coverage](external/3_term_coverage) | `term_coverage.py` |
| 외부-4 정보 보존 | [external-4_information_retention.md](paper/v6/external-4_information_retention.md) | [external/4_information_retention](external/4_information_retention) | `layer_recall.py` |
| 외부-5 골드 CQ 사전 감사 | [external-5_gold_origin.md](paper/v6/external-5_gold_origin.md) | [external/5_queryability](external/5_queryability) | `gold_origin.py` |
| 외부-6 라우팅 | [external-6_routing.md](paper/v6/external-6_routing.md) | [external/6_routing](external/6_routing) | `r1_routing.py`, `r2_robustness.py`, `r4_terms.py`, `r5_incremental.py` |
| 외부-7 기존 파이프라인 비교 | [external-7_baseline_comparison.md](paper/v6/external-7_baseline_comparison.md) | [external/5_queryability](external/5_queryability) | `explore_run_r6_baselines.sh`, `ablation/1_cq_triple`의 `baselines_r6.py` |
| 절제-1 합의 단계 | [ablation-1_consensus.md](paper/v6/ablation-1_consensus.md) | [ablation/1_cq_triple](ablation/1_cq_triple) | `build_variants.py`, `make_cqs.py`, `run_eval.sh`, `summarize.py`, `analyze_r6.py` |

외부-7과 절제-1의 질의 루프는 `external/5_queryability/explore_loop.py`를 씁니다. 외부-6은 OntoRouter가 필요합니다.

## 나머지 폴더

| 폴더·파일 | 내용 |
|---|---|
| `pdfs/` | 입력 문서 5종입니다. 해시와 출처는 `SOURCES.tsv`에 있습니다. `sen.pdf`, `equi.pdf`는 `baselines/`를 가리키는 링크입니다 |
| `baselines/` | 보험 베이스라인 git submodule입니다(보험 PDF, 골드 CQ, 베이스라인 온톨로지). clone 후 `git submodule update --init`를 한 번 실행합니다 |
| `external/data/` | 보험 골드 CQ(`cq_generator.jsonl`, 처음 쓸 때 `baselines/`에서 생성), 교범 용어집·색인(`corpus/`), IPB 외부 CQ(`ipb_cq_external.tsv`) |
| `lib/` | 여러 스크립트가 함께 쓰는 코드입니다. `textnorm.py`(정규화), `gold.py`(골드 CQ와 답 문자열 검사), `ipb.py`(IPB 실행 읽기), `llm_retry.py`(서버 오류 재시도) |
| `judges/claude_judge.py` | Claude 판정 호출 코드입니다 |
| `run_queue.py`, `queue.tsv`, `compose.yml`, `vllm_load.sh` | 파이프라인 실행 큐와 실험 스택입니다 |
| `runs/` | 파이프라인 실행 덤프(`runs/<document_id>/`, `runs/index.tsv`)와 평가 실행 기록입니다 |

## 지표 재계산 (모델 호출 없음)

`runs/`의 실행 덤프와 판정 기록에서 지표를 다시 계산합니다. [uv](https://docs.astral.sh/uv/)와 Python 3.12만 있으면 됩니다. 각 스크립트는 `metrics.json` 같은 새 파일을 쓰고, 그 값은 함께 들어 있는 `*_r6` 파일과 같습니다.

```bash
cd experiment
(cd internal/1_logic && uv run --python 3.12 --with rdflib python verify.py)          # 내부-1, 내부-4
(cd internal/2_reproducibility && python3 reproducibility.py > metrics.json)          # 내부-2
python3 internal/3_lossless/lossless.py                                               # 내부-3
python3 external/3_term_coverage/term_coverage.py                                     # 외부-3
python3 external/4_information_retention/layer_recall.py                              # 외부-4
uv run --python 3.12 --with pypdf python external/5_queryability/gold_groups.py       # 외부-5 (문자열 구분)
uv run --python 3.12 --with anthropic --with pypdf python external/5_queryability/gold_origin.py score
(cd internal/6_ragas_faithfulness && uv run --python 3.12 --with ragas==0.4.4 --with anthropic python ragas_faithfulness.py score --round 6)
python3 ablation/1_cq_triple/summarize.py --dir runs/ablation/1_cq_triple_r6 --names r6 --rounds 7
python3 ablation/1_cq_triple/analyze_r6.py                                            # 절제-1
python3 ablation/1_cq_triple/baselines_r6.py                                          # 외부-7
```

외부-6은 OntoRouter 패키지가 필요합니다. `R`에 그 경로를 넣습니다.

```bash
cd experiment/external/6_routing
R=../../../ontorouter
uv run --project $R python r1_routing.py --pool domain --tag repro
uv run --project $R python r2_robustness.py --pool domain --tag repro
uv run --project $R python r4_terms.py --pool domain --tag repro
uv run --project $R --with python-dotenv python r5_incremental.py
```

## 처음부터 다시 실행 (모델 호출)

모델 서버가 필요합니다. `.env.example`을 `.env`로 복사하고 엔드포인트와 키를 채웁니다. 생성 모델의 출력은 실행마다 달라지므로 수치가 그대로 재현되지는 않습니다.

- **파이프라인 실행:** `compose.yml` 머리말의 명령으로 스택을 띄운 뒤 `run_queue.py`가 `queue.tsv`의 15개 실행을 돌립니다. 생성 모델은 gemma-4-31B-it입니다.
- **절제-1과 외부-7:** 절제-1은 `build_variants.py`, `make_cqs.py`, `run_eval.sh` 순서로 실행합니다. 외부-7은 `external/5_queryability/explore_run_r6_baselines.sh`이며, 베이스라인 온톨로지는 스크립트 머리말의 명령으로 내려받습니다. 질의 루프 모델은 gpt-oss-120b이고, `LLM_BASE_URL`로 서버를 지정합니다.
- **Claude 판정:** `ragas_faithfulness.py run`과 `gold_origin.py run`은 `ANTHROPIC_API_KEY`가 필요합니다.
