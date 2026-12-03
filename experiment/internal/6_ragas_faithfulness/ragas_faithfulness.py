"""Internal-6: RAGAS Faithfulness of the ontology elements (Term, Predicate, Triple) against their source paragraphs.

The metric is the ragas package's own (ragas 0.4.4, `ragas.metrics.collections.Faithfulness`), with Claude
Sonnet 5.5 as its LLM through `ragas.llms.llm_factory(provider="anthropic")`. For each element the script
calls the metric's two steps and its score function, which is what `Faithfulness.ascore` does, so that
the statements and the per-statement verdicts and reasons are kept:
  1. metric._create_statements(question, answer)     statements, no context
  2. metric._create_verdicts(statements, context)     1 / 0 per statement (context = paragraphs joined by "\n")
  3. metric._compute_score(verdicts)                  supported / statements
Reported per unit as mean and share of 1.0 / 0.0.

Elements and their answer text (context = paragraphs reached through *_source -> triple_product -> paragraph):
  term       onto_entity      'The document mentions "{pref}". The document also refers to "{pref}" as A, B.'
                               (no class/individual claim: it is not something a paragraph states, and judged apart
                               in the pilot it flipped both ways, e.g. "suicide exclusion clause" 0)
  predicate  onto_property    'In the document, {definition}.' with "the subject"/"the object" replaced by the subject
                               and object of the first source triple in the context (ontology meta claims such as
                               "is a relation" got 0 in the pilot because no paragraph states them)
  triple     triple_product   '{subject} {predicate} {object} ({annotation})'
A context holds at most CAP paragraphs, sampled with a fixed seed from the element's source paragraphs.
Deterministic lower bound (no model): the term label (normalized) occurs in its context.

    U="uv run -q --python 3.12 --with ragas==0.4.4 --with anthropic"
    $U python ragas_faithfulness.py pilot --n 2         # a few elements per run and unit, printed
    $U python ragas_faithfulness.py run [--workers 32]  # resumable; elements already in the output are skipped
    $U python ragas_faithfulness.py score               # metrics.json (+ comparison with the Internal-5 Claude verdicts)

Key: ANTHROPIC_API_KEY in experiment/.env. Model claude-sonnet-5-5, thinking off ({"type": "between_tools"}),
no sampling parameters (ragas drops its temperature/top_p defaults for Anthropic), max_tokens 4096.
ragas telemetry is off (RAGAS_DO_NOT_TRACK).
Output: runs/internal/6_ragas_faithfulness/judgments.jsonl (one record per element), metrics.json here.
"""

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "judges"), str(ROOT / "lib")]
from claude_judge import MODEL, THINKING, api_key  # noqa: E402
from textnorm import norm  # noqa: E402

OUT = ROOT / "runs" / "internal" / "6_ragas_faithfulness"
JUDGMENTS = OUT / "judgments.jsonl"
METRICS = HERE / "metrics.json"
RUNS = {"IPB-r0": "e2421713-ba15-4261-8b4b-4c6a4bc30389", "sen-r0": "bbc39e63-f41f-4b03-b0cd-9af642c2dd22"}
CAP, SEED, MAX_TOKENS = 5, 0, 4096
UNITS = ("term", "predicate", "triple")
QUESTION = {
    "term": "Which term does the document use, and what does it denote?",
    "predicate": "Which relation does the document express with this predicate, and what does it mean?",
    "triple": "What does the source paragraph state?",
}
USAGE = Counter()


def rows(run: str, table: str) -> list[dict]:
    path = ROOT / "runs" / RUNS[run] / f"{table}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def elements() -> list[dict]:
    """Every element of every run with its answer text and context paragraph ids (sorted, capped)."""
    out = []
    for run in RUNS:
        para = {p["paragraph_id"]: p for p in rows(run, "paragraph")}
        tri = {t["triple_id"]: t for t in rows(run, "triple_product")}
        defs = {d["triple_id"]: d["definition"].strip() for d in rows(run, "concept_definition")}

        def ctx(triple_ids):
            ps = sorted({tri[t]["paragraph_id"] for t in triple_ids if t in tri}, key=lambda p: para[p]["seq"])
            if len(ps) > CAP:
                ps = sorted(random.Random(SEED).sample(ps, CAP), key=lambda p: para[p]["seq"])
            return ps, len({tri[t]["paragraph_id"] for t in triple_ids if t in tri})

        for unit, table, key in (("term", "onto_entity", "entity_id"), ("predicate", "onto_property", "property_id")):
            src = {}
            for s in rows(run, f"{table}_source"):
                src.setdefault(s[key], []).append(s["triple_id"])
            for e in rows(run, table):
                ps, n = ctx(src.get(e[key], []))
                if unit == "term":
                    ans = f'The document mentions "{e["pref"]}".'
                    if e["alter"]:
                        ans += f' The document also refers to "{e["pref"]}" as ' + ", ".join(f'"{a}"' for a in e["alter"]) + "."
                else:
                    # the definition is stated over "the subject"/"the object" and was written for one source triple
                    # (concept_definition); put that triple in, and its paragraph into the context. A definition with no
                    # matching source triple takes the first source triple in the context. (First version used the
                    # first triple in the context always: 68 of 513 IPB predicates got another triple, mean 0.66 vs 0.84.)
                    order = sorted((t for t in src.get(e[key], []) if t in tri), key=lambda t: (para[tri[t]["paragraph_id"]]["seq"], t))
                    d = (e.get("definition") or "").strip()
                    origin = [t for t in order if defs.get(t) == d]
                    use = tri[origin[0]] if origin else next((tri[t] for t in order if tri[t]["paragraph_id"] in ps), None)
                    if use and use["paragraph_id"] not in ps:
                        ps = sorted([use["paragraph_id"]] + ps[:CAP - 1], key=lambda p: para[p]["seq"])
                    d = d.rstrip(".")
                    if use and d:
                        d = d.replace("the subject", f'"{use["subject"]}"').replace("the object", f'"{use["object"]}"')
                    ans = f'In the document, {d}.' if d else f'The document uses the relation "{e["pref"]}".'
                out.append({"run": run, "unit": unit, "id": e[key], "label": e["pref"], "kind": e.get("kind") or e["property_type"],
                            "answer": ans, "paragraphs": ps, "source_paragraphs": n})
        for t in tri.values():
            ann = f" ({t['annotation']})" if t.get("annotation") else ""
            out.append({"run": run, "unit": "triple", "id": t["triple_id"], "label": t["predicate"], "kind": "",
                        "answer": f"{t['subject']} {t['predicate']} {t['object']}{ann}",
                        "paragraphs": [t["paragraph_id"]], "source_paragraphs": 1})
    for i, e in enumerate(out):
        e["custom_id"] = f"{e['unit'][:2]}-{i:05d}"
    return out


def contexts(e: dict, para: dict) -> list[str]:
    return [para[p]["text"] for p in e["paragraphs"]] or ["(no source paragraph)"]


def context_text(e: dict, para: dict) -> str:
    return "\n".join(contexts(e, para))  # as Faithfulness.ascore joins retrieved_contexts


def paragraphs_all() -> dict:
    return {p["paragraph_id"]: p for run in RUNS for p in rows(run, "paragraph")}


def metric():
    # ragas sends a usage event per call to its telemetry server; off (outbound, and it serialized the calls: 16 calls 9.5 s -> 1.9 s)
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from anthropic import AsyncAnthropic
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness
    c = AsyncAnthropic(api_key=api_key(), max_retries=8, default_headers={"Accept-Encoding": "gzip, deflate"})
    create = c.messages.create

    async def counted(*a, **kw):  # token usage, before instructor parses the answer
        r = await create(*a, **kw)
        USAGE.update({k: v for k, v in r.usage.model_dump().items() if isinstance(v, int)})
        return r
    c.messages.create = counted
    return Faithfulness(llm=llm_factory(MODEL, provider="anthropic", client=c, max_tokens=MAX_TOKENS, thinking=THINKING))


async def judge(m, e: dict, para: dict) -> dict:
    statements = await m._create_statements(QUESTION[e["unit"]], e["answer"])
    rec = {k: e[k] for k in ("custom_id", "run", "unit", "id", "label", "kind", "answer", "paragraphs", "source_paragraphs")}
    rec["statements"] = statements
    if statements:
        v = await m._create_verdicts(statements, context_text(e, para))
        rec["verdicts"] = [x.model_dump() for x in v.statements]
        rec["faithfulness"] = m._compute_score(v)
    else:
        rec["verdicts"], rec["faithfulness"] = [], float("nan")
    return rec


def done_ids() -> set:
    if not JUDGMENTS.exists():
        return set()
    return {json.loads(l)["custom_id"] for l in JUDGMENTS.read_text(encoding="utf-8").splitlines() if l.strip()}


async def run_all(es: list[dict], workers: int, out: Path | None) -> list[dict]:
    m, para, sem, got = metric(), paragraphs_all(), asyncio.Semaphore(workers), []
    f = open(out, "a", encoding="utf-8") if out else None
    t0, fails = time.time(), Counter()

    async def one(e):
        async with sem:
            for i in range(3):
                try:
                    rec = await judge(m, e, para)
                    break
                except Exception as x:
                    err = f"{type(x).__name__}: {str(x)[:200]}"
            else:
                fails[err] += 1
                return
            got.append(rec)
            if f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if len(got) % 200 == 0:
                print(f"{len(got)}/{len(es)} {time.time() - t0:.0f}s usage {dict(USAGE)}", flush=True)
    await asyncio.gather(*(one(e) for e in es))
    if f:
        f.close()
    print(f"judged {len(got)}, failed {sum(fails.values())} {dict(fails)}, usage {dict(USAGE)}", flush=True)
    return got


def pilot(n: int) -> None:
    picked, seen = [], Counter()
    for e in elements():
        if seen[(e["run"], e["unit"])] < n:
            seen[(e["run"], e["unit"])] += 1
            picked.append(e)
    for r in asyncio.run(run_all(picked, 8, None)):
        print(f"\n[{r['run']} {r['unit']}] {r['answer'][:200]}  faithfulness {r['faithfulness']}")
        for x in r["verdicts"]:
            print(f"  {x['verdict']}  {x['statement']}\n     - {x['reason']}")


def run(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = done_ids()
    es = [e for e in elements() if e["custom_id"] not in done]
    print(f"to judge {len(es)} (done {len(done)})", flush=True)
    asyncio.run(run_all(es, workers, JUDGMENTS))


def summary(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": statistics.fmean(xs) if xs else None,
            "share_1": sum(x == 1 for x in xs) / len(xs) if xs else None,
            "share_0": sum(x == 0 for x in xs) / len(xs) if xs else None}


def score() -> None:
    import ragas
    para, all_es = paragraphs_all(), elements()
    last = {}
    for l in JUDGMENTS.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            last[r["custom_id"]] = r
    nan = [r for r in last.values() if math.isnan(r["faithfulness"])]
    scored = [r for r in last.values() if not math.isnan(r["faithfulness"])]
    res = {"model": MODEL, "thinking": THINKING, "ragas": ragas.__version__, "metric": "ragas.metrics.collections.Faithfulness",
           "cap": CAP, "seed": SEED, "runs": RUNS, "elements": len(all_es), "judged": len(last),
           "no_statements": len(nan), "by": {}}
    for run in RUNS:
        for unit in UNITS:
            es = [e for e in scored if e["run"] == run and e["unit"] == unit]
            r = {"all": summary([e["faithfulness"] for e in es]),
                 "statements": sum(len(e["statements"]) for e in es)}
            if unit == "term":
                for k in ("class", "individual"):
                    r[k] = summary([e["faithfulness"] for e in es if e["kind"] == k])
                # deterministic lower bound: normalized label in the context
                terms = [e for e in all_es if e["run"] == run and e["unit"] == "term"]
                r["label_in_context"] = sum(f" {norm(e['label'])} " in f" {norm(context_text(e, para))} " for e in terms) / len(terms)
            if unit == "predicate":
                for k in ("object", "datatype"):
                    r[k] = summary([e["faithfulness"] for e in es if e["kind"] == k])
            if unit == "triple":
                r["be"] = summary([e["faithfulness"] for e in es if e["label"].split()[0] == "be"])
                r["other"] = summary([e["faithfulness"] for e in es if e["label"].split()[0] != "be"])
            if unit != "triple":
                r["context_capped"] = sum(e["source_paragraphs"] > CAP for e in es)
            res["by"][f"{run}:{unit}"] = r
    # IPB r0 triples: against the Internal-5 Claude verdicts (same triples, one verdict each)
    cm = ROOT / "runs" / "judges" / "claude"
    if (cm / "results.jsonl").exists():
        tid = {m["custom_id"]: m["triple_id"] for m in map(json.loads, open(cm / "meta.jsonl")) if m["exp"] == "e6"}
        old = {}
        for r in map(json.loads, open(cm / "results.jsonl")):
            if r["custom_id"] in tid and r["type"] == "succeeded":
                try:
                    old[tid[r["custom_id"]]] = json.loads(next(b["text"] for b in r["message"]["content"] if b["type"] == "text"))["verdict"]
                except Exception:
                    pass
        cmp = {}
        for e in scored:
            if e["run"] == "IPB-r0" and e["unit"] == "triple" and e["id"] in old:
                cmp.setdefault(old[e["id"]], []).append(e["faithfulness"])
        res["vs_internal5_claude"] = {k: summary(v) for k, v in sorted(cmp.items())}
    METRICS.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["by"], indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pilot", "run", "score"])
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--round", type=int, default=5,
                   help="5: the fixed 5th-round runs and paths above; 6+: IPB r0 and sen r0 of runs/index.tsv, "
                        "written to runs/internal/6_ragas_faithfulness/r<round>/ and metrics_r<round>.json")
    a = p.parse_args()
    if a.round != 5:
        global OUT, JUDGMENTS, METRICS, RUNS
        index = (ROOT / "runs" / "index.tsv").read_text(encoding="utf-8").splitlines()
        rows_ = [dict(zip(index[0].split("\t"), l.split("\t"))) for l in index[1:] if l.strip()]
        RUNS = {f"{s}-r0": next(r["document_id"] for r in rows_ if r["slug"] == s and r["run"] == "0") for s in ("IPB", "sen")}
        OUT = ROOT / "runs" / "internal" / "6_ragas_faithfulness" / f"r{a.round}"
        JUDGMENTS = OUT / "judgments.jsonl"
        METRICS = HERE / f"metrics_r{a.round}.json"
        print(f"round {a.round}: {RUNS} -> {JUDGMENTS}", flush=True)
    if a.cmd == "pilot":
        pilot(a.n)
    elif a.cmd == "run":
        run(a.workers)
    else:
        score()


if __name__ == "__main__":
    main()
