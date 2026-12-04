"""Re-judge E3, E6, E7 and E8 with a model of another family (Claude), keeping everything else fixed.

Only the judging is redone. The gemma loops of E3 and E8 are not rerun: for every CQ the last query gemma's
judge scored is executed again on the same graph (rdflib, deterministic) and that result goes to Claude with
the same judge prompt (e3_eval.judge_prompt). E6 and E7 send the same prompts as fidelity_judge.py and
triple_judge.py. Requests go through the Message Batches API (half price).

    U="uv run -q --python 3.12 --with anthropic --with openai --with rdflib"
    $U python claude_judge.py build              # runs/judges/claude/requests.jsonl + meta.jsonl (no model call)
    $U python claude_judge.py pilot --n 3        # a few direct calls per experiment, checks parsing
    $U python claude_judge.py submit             # one batch; id in runs/judges/claude/batch.json
    $U python claude_judge.py collect            # waits, then writes runs/judges/claude/results.jsonl
    $U python claude_judge.py retry              # direct calls for answers that do not parse
    $U python claude_judge.py score              # claude/claude_metrics.json, E6/E7 metrics with Claude

Key: ANTHROPIC_API_KEY, read from experiment/.env by this script (the line may have spaces around "=").
Model: claude-sonnet-5-5, thinking off ({"type": "between_tools"}), no sampling parameters (the model
takes none). JSON comes from output_config.format; Claude's schemas take no length or count limits, so
those keywords are dropped from the schemas of the earlier scripts and checked here instead, and E7's
per-unit enums of ids and numbers are dropped so a dataset has one schema.

E3/E8 comparison is on the same attempt: gemma's score of that attempt against Claude's. "claude_cq_score"
replaces the CQ score where the swap is exact: a CQ that ended on a judgment takes Claude's score of that
attempt; a CQ that ran out of cycles takes Claude's score when Claude gives more than 0 (the loop would
have stopped there), else keeps the eval.py rule (0.25 if a query ran, else 0). Earlier attempts are not
re-judged, so a CQ that Claude would have accepted earlier is not seen; this is a bound, not a rerun.
"""

import argparse
import copy
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "runs" / "judges" / "claude"
METRICS = HERE
MODULES = [ROOT / "lib", ROOT / "external" / "5_queryability", ROOT / "internal" / "5_triple_fidelity", ROOT / "external" / "2_triple_vs_gold_triple"]
MODEL = "claude-sonnet-5-5"
THINKING = {"type": "between_tools"}
DROP = {"minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "multipleOf"}
MAX_TOKENS = {"e3": 1024, "e8": 1024, "e6": 1024, "e7": 8192}


def api_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "ANTHROPIC_API_KEY":
            return v.strip().strip('"').strip("'")
    raise SystemExit("ANTHROPIC_API_KEY not found in experiment/.env")


def client():
    import anthropic
    # brotli responses fail to decode in this environment (httpx brotli decoder vs the installed Brotli),
    # so ask for gzip only
    return anthropic.Anthropic(api_key=api_key(), max_retries=8, default_headers={"Accept-Encoding": "gzip, deflate"})


def clean(schema: dict, drop_enum: set[str] = frozenset()) -> dict:
    """A JSON schema Claude takes: no length/count limits, additionalProperties false, optional enums dropped."""
    s = copy.deepcopy(schema)

    def walk(node, key=None):
        if isinstance(node, dict):
            for k in list(node):
                if k in DROP or (k == "enum" and key in drop_enum):
                    node.pop(k)
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for k, v in node.items():
                if k == "properties":
                    for pk, pv in v.items():
                        walk(pv, pk)
                elif k == "items":
                    walk(v, key)
                elif isinstance(v, (dict, list)):
                    walk(v, k)
        elif isinstance(node, list):
            for x in node:
                walk(x, key)
    walk(s)
    return s


def params(exp: str, text: str, schema: dict) -> dict:
    return {"model": MODEL, "max_tokens": MAX_TOKENS[exp], "thinking": THINKING,
            "messages": [{"role": "user", "content": text}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}


# ---------- build ----------

def last_by_key(path: Path) -> list[dict]:
    last = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[r["key"]] = r
    return list(last.values())


def graph_of(files: list[Path]):
    import rdflib
    g = rdflib.Graph()
    g.parse(data="\n".join(f.read_text(encoding="utf-8") for f in files), format="turtle")
    return g


def sparql_items(exp: str, name: str, path: Path, graph) -> tuple[list, Counter]:
    import sparql_loop as e3_eval
    schema = clean(e3_eval.EVAL_SCHEMA["schema"])
    out, stat = [], Counter()
    for r in last_by_key(path):
        judged = [a for a in r["attempts"] if "judge" in a]
        if not judged:
            stat["no_judged_attempt"] += 1
            continue
        a = judged[-1]
        try:
            result = e3_eval.run_query(graph, a["query"])
        except Exception:
            stat["rerun_failed"] += 1
            continue
        stat["same_result" if result[:2000] == a.get("result", "")[:2000] else "result_differs"] += 1
        shown = result[:e3_eval.RESULT_CHARS]
        text = e3_eval.judge_prompt({"question": r["question"], "answer": r["answer"]}, a["query"], shown)
        meta = {"exp": exp, "target": name, "key": r["key"], "gemma_attempt_score": a["judge"]["score"],
                "cq_score": r["score"], "end": r["end"], "result_empty": result.strip() in ("[]", ""),
                "final_result_empty": r["final_result_empty"], "last_judged_is_final": a is r["attempts"][-1]}
        out.append((meta, params(exp, text, schema)))
    return out, stat


def build_e3() -> list:
    from gold import TARGETS
    out = []
    with open(ROOT / "runs" / "index.tsv", encoding="utf-8") as f:
        index = {(x["slug"], x["run"]): x["document_id"] for x in csv.DictReader(f, delimiter="\t")}
    for names in TARGETS.values():
        for name in names:
            if name.startswith("ontoops-"):
                _, doc, r = name.split("-")
                d = ROOT / "runs" / index[(doc, r[1:])]
                files = sorted(d.glob("*.tbox.ttl")) + sorted(d.glob("*.abox.ttl"))
            else:
                files = [ROOT / "baselines" / "towards_automated_ontology_generation" / "ontology" / f"{name}.ttl"]
            g = graph_of(files)
            for cond in ("off", "on"):
                items, stat = sparql_items("e3", f"{name}-leak-{cond}", ROOT / "runs" / "external" / "5_queryability" / "sen_equi" / f"{name}-leak-{cond}.jsonl", g)
                print(f"e3 {name} leak-{cond}: {len(items)} {dict(stat)}", flush=True)
                out += items
    return out


def build_e8() -> list:
    out = []
    with open(ROOT / "runs" / "index.tsv", encoding="utf-8") as f:
        index = {x["run"]: x["document_id"] for x in csv.DictReader(f, delimiter="\t") if x["slug"] == "IPB"}
    for r, doc in sorted(index.items()):
        d = ROOT / "runs" / doc
        g = graph_of(sorted(d.glob("*.tbox.ttl")) + sorted(d.glob("*.abox.ttl")))
        items, stat = sparql_items("e8", f"IPB-r{r}", ROOT / "runs" / "external" / "5_queryability" / "ipb" / f"IPB-r{r}-leak-off.jsonl", g)
        print(f"e8 IPB-r{r}: {len(items)} {dict(stat)}", flush=True)
        out += items
    return out


def build_e6() -> list:
    import fidelity_judge as e6_judge
    schema = clean(e6_judge.SCHEMA["schema"])
    paragraphs = {p["paragraph_id"]: p["text"] for p in e6_judge.rows("paragraph")}
    gemma = {}
    for line in e6_judge.OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            x = json.loads(line)
            if x.get("verdict") or x["triple_id"] not in gemma:
                gemma[x["triple_id"]] = x.get("verdict")
    out = []
    for t in sorted(e6_judge.rows("triple_product"), key=lambda t: t["triple_id"]):
        text = e6_judge.PROMPT.format(paragraph=paragraphs[t["paragraph_id"]], subject=t["subject"], predicate=t["predicate"],
                                      object=t["object"], annotation=t.get("annotation") or "(none)")
        meta = {"exp": "e6", "triple_id": t["triple_id"], "paragraph_id": t["paragraph_id"], "subject": t["subject"],
                "predicate": t["predicate"], "object": t["object"], "annotation": t.get("annotation") or "",
                "paragraph_chars": len(paragraphs[t["paragraph_id"]]), "gemma": gemma.get(t["triple_id"])}
        out.append((meta, params("e6", text, schema)))
    print(f"e6: {len(out)}", flush=True)
    return out


def build_e7() -> list:
    import triple_judge as j
    golds = {"benchie": j.benchie_gold(), "wire57": j.wire57_gold(), "hyperred": j.hyperred_gold()}
    out = []
    for run in j.RUNS:
        ds = run.split("-")[0]
        n_units = 0
        for rec, facts in j.units(run, golds):
            if rec.get("status") != "ok" and not rec.get("triples"):
                continue  # extraction failed: scored as all absent without a judge, as in e7_judge
            n = len(rec.get("triples", []))
            chunks = [facts[i:i + j.CHUNK] for i in range(0, len(facts), j.CHUNK)] if ds == "wire57" else [facts]
            for ci, part in enumerate(chunks):
                numbers = [f["n"] for f in part] if ds == "wire57" else list(range(1, len(part) + 1))
                q = max((len(f["qualifiers"]) for f in part), default=0) if ds == "hyperred" else 0
                schema = clean(j.schema(ds, n, numbers, q)["schema"], {"fact", "triple", "triples", "qualifier"})
                meta = {"exp": "e7", "run": run, "unit_id": rec["unit_id"], "chunk": ci, "chunks": len(chunks),
                        "numbers": numbers, "triples": n, "qualifiers": q}
                out.append((meta, params("e7", j.prompt(ds, rec, part), schema)))
            n_units += 1
        print(f"e7 {run}: {n_units} units", flush=True)
    return out


def build() -> None:
    sys.path[:0] = [str(p) for p in MODULES]
    items = build_e3() + build_e8() + build_e6() + build_e7()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "requests.jsonl", "w", encoding="utf-8") as fr, open(OUT / "meta.jsonl", "w", encoding="utf-8") as fm:
        for i, (meta, p) in enumerate(items):
            cid = f"{meta['exp']}-{i:05d}"
            fr.write(json.dumps({"custom_id": cid, "params": p}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({"custom_id": cid, **meta}, ensure_ascii=False) + "\n")
    print("requests:", Counter(m["exp"] for m, _ in items), "total", len(items))


# ---------- calls ----------

def load(name: str) -> list[dict]:
    return [json.loads(l) for l in (OUT / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def parse(exp: str, msg: dict, meta: dict) -> dict:
    """msg: {stop_reason, content:[...], usage}. Returns the parsed answer or raises."""
    if msg["stop_reason"] != "end_turn":
        raise ValueError(f"stop_reason={msg['stop_reason']}")
    text = next(b["text"] for b in msg["content"] if b["type"] == "text")
    out = json.loads(text)
    if exp in ("e3", "e8"):
        s = float(out["score"])
        if not 0 <= s <= 1:
            raise ValueError(f"score {s}")
    elif exp == "e6":
        if out["verdict"] not in ("supported", "partial", "unsupported"):
            raise ValueError(out["verdict"])
    else:
        # without the enum the model sometimes adds a fact the prompt has not (e.g. 0); drop it
        out["facts"] = [f for f in out["facts"] if f["fact"] in meta["numbers"]]
        got = sorted(f["fact"] for f in out["facts"])
        if got != sorted(meta["numbers"]):
            raise ValueError(f"facts {got} != {meta['numbers']}")
        if meta["run"].startswith("benchie") and sorted(t["triple"] for t in out.get("triples", [])) != sorted(f"T{i}" for i in range(1, meta["triples"] + 1)):
            raise ValueError("triple support list does not cover T1..Tn")
    return out


def pilot(n: int) -> None:
    c = client()
    reqs, metas = load("requests.jsonl"), {m["custom_id"]: m for m in load("meta.jsonl")}
    seen, usage = Counter(), Counter()
    for r in reqs:
        exp = metas[r["custom_id"]]["exp"]
        if seen[exp] >= n:
            continue
        seen[exp] += 1
        m = c.messages.create(**r["params"]).model_dump()
        for k, v in m["usage"].items():
            if isinstance(v, int):
                usage[k] += v
        try:
            out = parse(exp, m, metas[r["custom_id"]])
            print(r["custom_id"], "ok", json.dumps(out, ensure_ascii=False)[:160])
        except Exception as e:
            print(r["custom_id"], "FAILED", e, json.dumps(m["content"], ensure_ascii=False)[:300])
    print("pilot usage", dict(usage))


def submit() -> None:
    c = client()
    reqs = load("requests.jsonl")
    if (OUT / "batch.json").exists():
        raise SystemExit("runs/judges/claude/batch.json exists; collect it or move it away first")
    b = c.messages.batches.create(requests=reqs)
    (OUT / "batch.json").write_text(json.dumps({"id": b.id, "requests": len(reqs), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}), encoding="utf-8")
    print("batch", b.id, b.processing_status, len(reqs))


def collect() -> None:
    c = client()
    bid = json.loads((OUT / "batch.json").read_text())["id"]
    while True:
        b = c.messages.batches.retrieve(bid)
        print(time.strftime("%H:%M:%S"), b.processing_status, b.request_counts.model_dump(), flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(120)
    with open(OUT / "results.jsonl", "w", encoding="utf-8") as f:
        for r in c.messages.batches.results(bid):
            rec = {"custom_id": r.custom_id, "type": r.result.type}
            if r.result.type == "succeeded":
                rec["message"] = r.result.message.model_dump()
            elif r.result.type == "errored":
                rec["error"] = r.result.error.model_dump()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("results written")


# ---------- score ----------

def kappa(pairs: list[tuple]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else None


def band(s: float) -> str:
    return "0" if s == 0 else "1" if s == 1 else "mid"


def retry() -> None:
    """Calls again, one at a time, the requests whose batch answer does not parse (up to 3 tries each),
    and replaces their lines in results.jsonl."""
    c = client()
    metas = {m["custom_id"]: m for m in load("meta.jsonl")}
    reqs = {r["custom_id"]: r for r in load("requests.jsonl")}
    results = load("results.jsonl")
    fixed = still = 0
    for i, r in enumerate(results):
        m = metas[r["custom_id"]]
        try:
            if r["type"] == "succeeded":
                parse(m["exp"], r["message"], m)
                continue
        except Exception:
            pass
        for _ in range(3):
            msg = c.messages.create(**reqs[r["custom_id"]]["params"]).model_dump()
            try:
                parse(m["exp"], msg, m)
                results[i] = {"custom_id": r["custom_id"], "type": "succeeded", "message": msg, "retried": True}
                fixed += 1
                break
            except Exception:
                continue
        else:
            still += 1
    with open(OUT / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"retried: fixed {fixed}, still failing {still}")


def score() -> None:
    sys.path[:0] = [str(p) for p in MODULES]
    metas = {m["custom_id"]: m for m in load("meta.jsonl")}
    answers, failed, usage = {}, Counter(), Counter()
    for r in load("results.jsonl"):
        m = metas[r["custom_id"]]
        if r["type"] != "succeeded":
            failed[f"{m['exp']}:{r['type']}"] += 1
            continue
        for k, v in r["message"]["usage"].items():
            if isinstance(v, int):
                usage[k] += v
        try:
            answers[r["custom_id"]] = parse(m["exp"], r["message"], m)
        except Exception as e:
            failed[f"{m['exp']}:parse"] += 1
    res = {"model": MODEL, "thinking": THINKING, "failed": dict(failed), "usage": dict(usage), "sparql": {}}
    METRICS.mkdir(exist_ok=True)

    # E3 / E8
    groups = {}
    for cid, m in metas.items():
        if m["exp"] in ("e3", "e8") and cid in answers:
            groups.setdefault((m["exp"], m["target"]), []).append((m, float(answers[cid]["score"])))
    per_cq = open(METRICS / "sparql_per_cq.jsonl", "w", encoding="utf-8")
    for (exp, target), rows in sorted(groups.items()):
        for m, sc in rows:
            cqs = sc if m["end"] == "judged" or sc > 0 else m["cq_score"]
            per_cq.write(json.dumps({"exp": exp, "target": target, "key": m["key"], "claude_cq_score": cqs,
                                     "claude_attempt_score": sc, "gemma_cq_score": m["cq_score"],
                                     "result_empty": m["result_empty"]}) + "\n")
        g = [m["gemma_attempt_score"] for m, _ in rows]
        c = [s for _, s in rows]
        cq = []
        for m, s in rows:
            if m["end"] == "judged":
                cq.append(s)
            else:
                cq.append(s if s > 0 else m["cq_score"])
        corrected = [0.0 if m["result_empty"] else x for (m, _), x in zip(rows, cq)]
        res["sparql"][f"{exp}:{target}"] = {
            "n": len(rows), "gemma_attempt_mean": statistics.mean(g), "claude_attempt_mean": statistics.mean(c),
            "gemma_cq_mean": statistics.mean(m["cq_score"] for m, _ in rows),
            "claude_cq_score": statistics.mean(cq), "claude_cq_corrected": statistics.mean(corrected),
            "band_agreement": sum(band(a) == band(b) for a, b in zip(g, c)) / len(rows),
            "band_kappa": kappa([(band(a), band(b)) for a, b in zip(g, c)]),
            "zero_agreement": sum((a == 0) == (b == 0) for a, b in zip(g, c)) / len(rows),
            "claude_lower": sum(b < a for a, b in zip(g, c)), "claude_higher": sum(b > a for a, b in zip(g, c)),
            "mean_abs_diff": statistics.mean(abs(a - b) for a, b in zip(g, c)),
            "claude_credit_on_empty": sum(m["result_empty"] and s > 0 for m, s in rows),
            "gemma_credit_on_empty": sum(m["result_empty"] and m["gemma_attempt_score"] > 0 for m, _ in rows)}

    per_cq.close()

    # E6: write records in e6_judge's format, then reuse its scorer
    import fidelity_judge as e6_judge
    e6dir = OUT / "e6"
    e6dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    with open(e6dir / "judgments.jsonl", "w", encoding="utf-8") as f:
        for cid, m in metas.items():
            if m["exp"] != "e6":
                continue
            a = answers.get(cid)
            rec = {k: m[k] for k in ("triple_id", "paragraph_id", "subject", "predicate", "object", "annotation", "paragraph_chars")}
            rec.update(model=MODEL, prompt_sha256=e6_judge.PROMPT_SHA, verdict=a["verdict"] if a else None,
                       reason=(a or {}).get("reason", ""))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if a and m["gemma"]:
                pairs.append((m["gemma"], a["verdict"]))
    e6_judge.OUT, e6_judge.METRICS, e6_judge.MODEL = e6dir / "judgments.jsonl", METRICS / "triple_fidelity_claude.json", MODEL
    METRICS.mkdir(exist_ok=True)
    e6_judge.score()
    res["e6_agreement"] = {"n": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
                           "kappa": kappa(pairs), "confusion_gemma_to_claude": {f"{a}->{b}": n for (a, b), n in Counter(pairs).items()}}

    # E7: merge chunks into e7_judge records, then reuse score_run
    import triple_judge as j
    e7dir = OUT / "e7" / "judgments"
    e7dir.mkdir(parents=True, exist_ok=True)
    golds = {"benchie": j.benchie_gold(), "wire57": j.wire57_gold(), "hyperred": j.hyperred_gold()}
    by_unit = {}
    for cid, m in metas.items():
        if m["exp"] == "e7":
            by_unit.setdefault((m["run"], m["unit_id"]), []).append((m, answers.get(cid)))
    fact_pairs = Counter()
    for run in j.RUNS:
        gem = {x["unit_id"]: x for x in j.judgments(run)}
        with open(e7dir / f"{run}.jsonl", "w", encoding="utf-8") as f:
            for rec, facts in j.units(run, golds):
                base = {"run": run, "unit_id": rec["unit_id"], "model": MODEL, "triples": len(rec.get("triples", [])),
                        "grounded": [bool(t.get("grounded")) for t in rec.get("triples", [])], "gold_facts": len(facts)}
                if rec.get("status") != "ok" and not rec.get("triples"):
                    out = gem.get(rec["unit_id"]) or {**base, "status": "ok", "facts": [], "support": []}
                    f.write(json.dumps({**out, "model": MODEL}, ensure_ascii=False) + "\n")
                    continue
                parts = sorted(by_unit.get((run, rec["unit_id"]), []), key=lambda x: x[0]["chunk"])
                if not parts or any(a is None for _, a in parts):
                    f.write(json.dumps({**base, "status": "failed", "error": "claude judgment missing"}) + "\n")
                    continue
                fs = [x for _, a in parts for x in a["facts"]]
                f.write(json.dumps({**base, "status": "ok", "extract_status": rec.get("status"), "facts": fs,
                                    "support": parts[0][1].get("triples", [])}, ensure_ascii=False) + "\n")
                g = gem.get(rec["unit_id"])
                if g:
                    gv = {x["fact"]: x["verdict"] for x in g["facts"]}
                    for x in fs:
                        if x["fact"] in gv:
                            fact_pairs[(gv[x["fact"]], x["verdict"])] += 1
    j.OUT = e7dir
    res["e7"] = {r: j.score_run(r, golds) for r in j.RUNS}
    pl = [k for k, n in fact_pairs.items() for _ in range(n)]
    res["e7_agreement"] = {"n": len(pl), "agreement": sum(a == b for a, b in pl) / len(pl) if pl else None, "kappa": kappa(pl),
                           "confusion_gemma_to_claude": {f"{a}->{b}": n for (a, b), n in fact_pairs.items()}}
    (METRICS / "claude_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("e7",)}, ensure_ascii=False, indent=1)[:6000])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "pilot", "submit", "collect", "retry", "score"])
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()
    {"build": build, "pilot": lambda: pilot(a.n), "submit": submit, "collect": collect, "retry": retry, "score": score}[a.cmd]()


if __name__ == "__main__":
    main()
