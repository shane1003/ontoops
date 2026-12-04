# OntoOps

Evaluation code and results of the OntoOps paper.

OntoOps turns a document into an OWL ontology through competency questions
(CQs): it generates and refines CQs per paragraph, extracts annotated
components from them, and builds a validated TBox (plus individuals). A lookup
service then routes a term to every per-document ontology that defines it.

This repository holds the OntoOps services, the stack that runs them, and the
code, inputs, metrics and run records of the paper's experiments
(`experiment/`).

## Setup

```sh
git clone --recursive https://github.com/shane1003/ontoops.git
# or, in an existing clone:
git submodule update --init
```

The submodule is the life-insurance baseline the experiments compare against;
it also provides two of the input documents and their gold CQs. Recomputing
the paper's numbers then needs only [uv](https://docs.astral.sh/uv/) and
Python 3.12. Running the pipeline again needs the full stack (Docker, a GPU
and LLM servers); see [SETUP.md](SETUP.md).

## Reproduce the paper's numbers

Every number in the paper is recomputed from the run dumps and judgment
records in `experiment/runs/`, with no model calls. For example:

```sh
cd experiment
python3 internal/3_lossless/lossless.py                                          # Internal-3
python3 external/4_information_retention/layer_recall.py                         # External-4
uv run --python 3.12 --with pypdf python external/5_queryability/gold_groups.py  # External-5
```

Each script writes a new file such as `metrics.json` whose values equal those
of the `*_r6` file next to it. The full list of commands is in
[experiment/README.md](experiment/README.md).

## Experiments

The corpus is three public US Army doctrine manuals, ATP 2-01.3 (IPB),
ADP 3-90 and ADRP 3-0, and two synthetic life-insurance contracts from the
baseline. Each manual's own glossary and index and the baseline's CQs are
the gold standard. The setup and results of each experiment are described in
[experiment/paper/v6](experiment/paper/v6) (in Korean).

| Experiment | Question | Folder |
|---|---|---|
| Internal-1 Logical consistency | Is every ontology well formed: valid Turtle, no punning, HermiT-consistent, free of OOPS! pitfalls? | `internal/1_logic` |
| Internal-2 Reproducibility | Do repeated runs of the same document give the same ontology? | `internal/2_reproducibility` |
| Internal-3 Lossless check | Is every item a stage drops recorded, so that nothing is lost silently? | `internal/3_lossless` |
| Internal-4 Provenance chain | Does every element trace back to its source triple, paragraph and PDF page? | `internal/1_logic` |
| Internal-6 Faithfulness | Is each ontology element supported by its source paragraph? | `internal/6_ragas_faithfulness` |
| External-3 Term coverage | Do the ontology's labels cover each manual's glossary, abbreviations and index? | `external/3_term_coverage` |
| External-4 Information retention | Where on the way from paragraph to CQ, triple and ontology are the gold answers lost? | `external/4_information_retention` |
| External-5 Gold CQ audit | Do the baseline's gold CQs come from the contracts, or from the generator prompt's examples? | `external/5_queryability` |
| External-6 Routing | Does the lookup service find the document graph that holds the answer? | `external/6_routing` |
| External-7 Baseline comparison | On the same contracts, how many gold CQs can OntoOps answer compared with an existing CQ-driven pipeline? | `external/5_queryability` |
| Ablation-1 Consensus step | How does the consensus step change what the ontology can answer? | `ablation/1_cq_triple` |

Folders are under `experiment/`. To run the pipeline again, start the
stack with the command at the top of `experiment/compose.yml`, then
`run_queue.py` runs the 15 runs in `queue.tsv`. Generation model output differs
between runs, so the numbers are not reproduced exactly. The Claude judgments
need `ANTHROPIC_API_KEY` in `.env`.

## Repository layout

| Path | What it is |
|---|---|
| `odl/`, `cq-generation/`, `ontoagent/`, `hermit/`, `ontorouter/` | The method: PDF parsing, CQ generation, ontoagent (conceptualizer, TBox, ABox), the HermiT check and the lookup service |
| `docker-compose.yml`, `.env.example` | The stack (with OOPS! and an optional PostgreSQL) and its configuration; see [SETUP.md](SETUP.md) |
| `run/` | Runners that process a document through every stage |
| `experiment/` | Experiment code, inputs, metrics and run records |
| `experiment/baselines/` | The life-insurance baseline (git submodule) |

## Citation

The paper is under review. Until it is published, please cite this repository
with the metadata in [CITATION.cff](CITATION.cff).

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
