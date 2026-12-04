# experiment/

[한국어](README.ko.md)

Code, inputs, metrics and run records of the OntoOps v1.5 evaluation. The setup and results of each experiment are described in [paper/v6](paper/v6) (in Korean).

## Experiments and folders

| Experiment | Description | Folder | Scripts |
|---|---|---|---|
| Internal-1 logical consistency | [internal-1_logic.md](paper/v6/internal-1_logic.md) | [internal/1_logic](internal/1_logic) | `verify.py` |
| Internal-2 reproducibility | [internal-2_reproducibility.md](paper/v6/internal-2_reproducibility.md) | [internal/2_reproducibility](internal/2_reproducibility) | `reproducibility.py` |
| Internal-3 lossless check | [internal-3_lossless.md](paper/v6/internal-3_lossless.md) | [internal/3_lossless](internal/3_lossless) | `lossless.py` |
| Internal-4 provenance chain | [internal-4_provenance.md](paper/v6/internal-4_provenance.md) | [internal/4_provenance](internal/4_provenance) | `verify.py` of Internal-1 |
| Internal-6 RAGAS faithfulness | [internal-6_ragas_faithfulness.md](paper/v6/internal-6_ragas_faithfulness.md) | [internal/6_ragas_faithfulness](internal/6_ragas_faithfulness) | `ragas_faithfulness.py` |
| External-3 term coverage | [external-3_term_coverage.md](paper/v6/external-3_term_coverage.md) | [external/3_term_coverage](external/3_term_coverage) | `term_coverage.py` |
| External-4 information retention | [external-4_information_retention.md](paper/v6/external-4_information_retention.md) | [external/4_information_retention](external/4_information_retention) | `layer_recall.py` |
| External-5 gold CQ audit | [external-5_gold_origin.md](paper/v6/external-5_gold_origin.md) | [external/5_queryability](external/5_queryability) | `gold_origin.py` |
| External-6 routing | [external-6_routing.md](paper/v6/external-6_routing.md) | [external/6_routing](external/6_routing) | `r1_routing.py`, `r2_robustness.py`, `r4_terms.py`, `r5_incremental.py` |
| External-7 baseline comparison | [external-7_baseline_comparison.md](paper/v6/external-7_baseline_comparison.md) | [external/5_queryability](external/5_queryability) | `explore_run_r6_baselines.sh`, `baselines_r6.py` in `ablation/1_cq_triple` |
| Ablation-1 consensus step | [ablation-1_consensus.md](paper/v6/ablation-1_consensus.md) | [ablation/1_cq_triple](ablation/1_cq_triple) | `build_variants.py`, `make_cqs.py`, `run_eval.sh`, `summarize.py`, `analyze_r6.py` |

The query loop of External-7 and Ablation-1 is `external/5_queryability/explore_loop.py`. External-6 needs OntoRouter.

## Other folders

| Folder / file | Contents |
|---|---|
| `pdfs/` | The 5 input documents. Hashes and sources are in `SOURCES.tsv`. `sen.pdf` and `equi.pdf` link into `baselines/` |
| `baselines/` | The life-insurance baseline as a git submodule (insurance PDFs, gold CQs, baseline ontologies). Run `git submodule update --init` once after cloning |
| `external/data/` | Insurance gold CQs (`cq_generator.jsonl`, built from `baselines/` on first use), field manual glossaries and indexes (`corpus/`), IPB external CQs (`ipb_cq_external.tsv`) |
| `lib/` | Code shared by several scripts: `textnorm.py` (normalization), `gold.py` (gold CQs and answer string checks), `ipb.py` (reading IPB runs), `llm_retry.py` (retry on server errors) |
| `judges/claude_judge.py` | Claude judge calls |
| `run_queue.py`, `queue.tsv`, `compose.yml`, `vllm_load.sh` | Pipeline run queue and experiment stack |
| `runs/` | Pipeline run dumps (`runs/<document_id>/`, `runs/index.tsv`) and evaluation run records |

## Recompute the metrics (no model calls)

Recomputes the metrics from the run dumps and judgment records in `runs/`. Needs only [uv](https://docs.astral.sh/uv/) and Python 3.12. Each script writes a new file such as `metrics.json`; its values equal those of the `*_r6` file next to it.

```bash
cd experiment
(cd internal/1_logic && uv run --python 3.12 --with rdflib python verify.py)          # Internal-1, Internal-4
(cd internal/2_reproducibility && python3 reproducibility.py > metrics.json)          # Internal-2
python3 internal/3_lossless/lossless.py                                               # Internal-3
python3 external/3_term_coverage/term_coverage.py                                     # External-3
python3 external/4_information_retention/layer_recall.py                              # External-4
uv run --python 3.12 --with pypdf python external/5_queryability/gold_groups.py       # External-5 (string match)
uv run --python 3.12 --with anthropic --with pypdf python external/5_queryability/gold_origin.py score
(cd internal/6_ragas_faithfulness && uv run --python 3.12 --with ragas==0.4.4 --with anthropic python ragas_faithfulness.py score --round 6)
python3 ablation/1_cq_triple/summarize.py --dir runs/ablation/1_cq_triple_r6 --names r6 --rounds 7
python3 ablation/1_cq_triple/analyze_r6.py                                            # Ablation-1
python3 ablation/1_cq_triple/baselines_r6.py                                          # External-7
```

External-6 needs the OntoRouter package. Set `R` to its path.

```bash
cd experiment/external/6_routing
R=../../../ontorouter
uv run --project $R python r1_routing.py --pool domain --tag repro
uv run --project $R python r2_robustness.py --pool domain --tag repro
uv run --project $R python r4_terms.py --pool domain --tag repro
uv run --project $R --with python-dotenv python r5_incremental.py
```

## Rerun from scratch (model calls)

Needs model servers. Copy `.env.example` to `.env` and fill in the endpoints and keys. Generation model output differs between runs, so the numbers are not reproduced exactly.

- **Pipeline runs:** start the stack with the command at the top of `compose.yml`, then `run_queue.py` runs the 15 runs in `queue.tsv`. The generation model is gemma-4-31B-it.
- **Ablation-1 and External-7:** for Ablation-1 run `build_variants.py`, `make_cqs.py`, then `run_eval.sh`. External-7 is `external/5_queryability/explore_run_r6_baselines.sh`; download the baseline ontologies with the command at the top of that script. The query loop model is gpt-oss-120b; `LLM_BASE_URL` sets the server.
- **Claude judgments:** `ragas_faithfulness.py run` and `gold_origin.py run` need `ANTHROPIC_API_KEY`.
