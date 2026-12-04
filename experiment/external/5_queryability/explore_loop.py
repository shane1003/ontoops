"""외부-5b (pilot): answerability of a CQ when the generator explores the ontology with tools instead of
reading the whole TTL at once.

The ontology is loaded into an rdflib Dataset with two named graphs, <urn:tbox> and <urn:abox>, queried
as their union (no inference, the same engine as sparql_loop.py). A baseline is a single file, split by
one rule: a triple whose subject is an individual (owl:NamedIndividual or typed by an owl:Class) goes to
the ABox, the rest to the TBox.

Loop of one CQ (leak-off only: the expected answer is never shown to the generator): up to MAX_ROUNDS
independent rounds. Each round is a fresh conversation (system prompt with the @prefix lines of the TTL,
and the question; of the earlier rounds only the submission of the round just before and its
feedback: the syntax error, the execution error, or the fixed NO_LEAK_FEEDBACK after a 0.0 score): the generator explores with search_label, describe,
list_schema, run_sparql (at most EXPLORE calls; a repeated call is not answered again, and the
REPEAT_STOP-th repeated call ends the exploration of the round) and submits one
query with submit_query, judged with the prompt of sparql_loop.py. A score > 0 ends the CQ. After
MAX_ROUNDS rounds the CQ fails (0.0, no 0.25 credit).

Scores: score is the judge's score of the judged round; penalized_score = max(0, score - PENALTY x failed
rounds before it), i.e. 1 point of 10 off per failed round.

Server outages (5xx, connection errors, timeouts that outlast llm_retry's waits) do not count as a
failed round: the CQ is left without a record and a rerun asks it again.

Langfuse: one trace per CQ (session ext5b-<target>-<start>, tags external-5b and the target), with the
generator and judge calls and a span per tool call. Keys come from experiment/.env (LANGFUSE_HOST, ...).

Output: runs/external/5_queryability/explore/<target>.jsonl, one record per CQ with every tool call,
and whether the final result is non-empty on the TBox or the ABox graph alone.
"""

import argparse
import ctypes
import json
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import rdflib
import rdflib.plugins.sparql.parser
try:
    from langfuse import get_client, propagate_attributes
    from langfuse.openai import OpenAI  # same client, every call traced to Langfuse
except ImportError:  # tracing is optional: without langfuse every trace call is a no-op
    from openai import OpenAI

    class _NoTrace:
        def __getattr__(self, _): return lambda *a, **k: self
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    get_client = propagate_attributes = lambda *a, **k: _NoTrace()
from rdflib import OWL, RDF, RDFS, Literal, URIRef
from rdflib.namespace import SKOS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparql_loop import (EVAL_SCHEMA, NO_LEAK_FEEDBACK, RESULT_CHARS, ROOT, Llm,  # noqa: E402
                         judge_prompt, load_gold)
import sparql_loop  # noqa: E402
import llm_retry  # noqa: E402  (sparql_loop puts experiment/lib on sys.path)

EXTRA: dict = {}  # {"reasoning_effort": ...} for gpt-oss (--reasoning-effort), sent with every generator call

EXPLORE = 20
MAX_ROUNDS = 10
REPEAT_STOP = 2  # the second repeated call in a round ends its exploration
PENALTY = 0.1  # per failed round before the judged one (1 point of 10)
TRIMMED = "[earlier result removed to save context]"
TOOL_CHARS = 2000  # one tool result shown to the generator (4000 overflowed the context)
LABELS = (RDFS.label, SKOS.prefLabel, SKOS.altLabel)
TBOX, ABOX = URIRef("urn:tbox"), URIRef("urn:abox")
MULTITURN = False  # --multiturn: one conversation per CQ across its rounds
TRIM_TOKENS = 90000  # multiturn: above this prompt size the oldest tool results are blanked (gpt-oss context 131072)
OVER_STOP = 200  # calls after the exploration budget before a round ends without a submission (one baseline run kept
# calling tools for hours); every round of the 절제-1 6차 records stayed at 118 or fewer, so those are unchanged
QUERY_SECONDS = 60  # one SPARQL run; rdflib has no limit and one runaway query held the graph lock for hours (절제-1)


class QueryTimeout(Exception):
    pass


def run_query(graph, query, seconds=QUERY_SECONDS) -> str:
    """sparql_loop.run_query, cut after `seconds`: a timer raises QueryTimeout in this thread (rdflib is pure Python,
    so the async exception lands at the next bytecode). The callers already turn any exception into an error result."""
    # ponytail: not checked inside C code (a catastrophic re backtrack would still hang); a subprocess if that happens
    tid, done, guard = threading.get_ident(), [False], threading.Lock()

    def fire():
        with guard:
            if not done[0]:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(QueryTimeout))
    timer = threading.Timer(seconds, fire)
    timer.start()
    try:
        return sparql_loop.run_query(graph, query)
    finally:
        with guard:
            done[0] = True
        timer.cancel()

SYSTEM = """You are an expert in SPARQL and OWL ontologies. Your task is to answer a natural language question with a SPARQL query over an ontology stored in a database.

You cannot see the ontology file. Explore it with the tools (search_label, describe, list_schema, run_sparql), then call submit_query with the final SPARQL query. The submitted query is executed and its result is evaluated. You have at most {explore} exploration calls and one submission.

The prefixes declared in the ontology file (declare the ones you use with PREFIX in every query):
{prefixes}"""


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


EXPLORE_TOOLS = [
    _fn("search_label", "Find classes, individuals and properties whose rdfs:label, skos:prefLabel or skos:altLabel "
        "contains the text (case-insensitive).", {"text": {"type": "string"}}, ["text"]),
    _fn("describe", "Every triple with the IRI as subject or object, each IRI shown with its label.",
        {"iri": {"type": "string"}}, ["iri"]),
    _fn("list_schema", "Number of triples and classes, the most used classes and predicates.", {}, []),
    _fn("run_sparql", "Run any SPARQL query for exploration. The result is not evaluated.",
        {"query": {"type": "string"}}, ["query"]),
]
SUBMIT_TOOL = _fn("submit_query", "Submit the final SPARQL query that answers the question.",
                  {"query": {"type": "string"}}, ["query"])


def load(tbox=None, abox=None, single=None) -> rdflib.Dataset:
    ds = rdflib.Dataset(default_union=True)
    t, a = ds.graph(TBOX), ds.graph(ABOX)
    if single:
        g = rdflib.Graph().parse(single, format="turtle")
        classes = set(g.subjects(RDF.type, OWL.Class))
        inds = set(g.subjects(RDF.type, OWL.NamedIndividual)) | {s for s, o in g.subject_objects(RDF.type) if o in classes}
        for tr in g:
            (a if tr[0] in inds else t).add(tr)
    else:
        t.parse(tbox, format="turtle")
        a.parse(abox, format="turtle")
    return ds


def _label(ds, n):
    if not isinstance(n, URIRef):
        return None
    return next((str(o) for p in LABELS for o in ds.objects(n, p)), None)


def _node(ds, n):
    return [str(n), _label(ds, n)] if isinstance(n, URIRef) else str(n)


LABEL_PREDICATES = False  # --label-predicates: each label comes with the property that holds it


def search_label(ds, text, limit=20):
    t, hits = text.lower(), {}
    for s, p, o in ds.triples((None, None, None)):
        if p in LABELS and isinstance(o, Literal) and t in str(o).lower():
            hits.setdefault(s, set()).add((str(p), str(o)) if LABEL_PREDICATES else str(o))
    return json.dumps([{"iri": str(s), "labels": sorted(v), "types": [_node(ds, x) for x in ds.objects(s, RDF.type)]}
                       for s, v in list(hits.items())[:limit]], ensure_ascii=False)


def describe(ds, iri):
    n, out = URIRef(iri), {"iri": iri, "label": _label(ds, URIRef(iri)), "as_subject": [], "as_object": []}
    if LABEL_PREDICATES:
        out["label"] = next(([str(p), str(o)] for p in LABELS for o in ds.objects(n, p)), None)
    for g in (TBOX, ABOX):
        name = str(g).split(":")[1]
        out["as_subject"] += [[_node(ds, p), _node(ds, o), name] for p, o in ds.graph(g).predicate_objects(n)]
        out["as_object"] += [[_node(ds, s), _node(ds, p), name] for s, p in ds.graph(g).subject_predicates(n)]
    return json.dumps(out, ensure_ascii=False)


def list_schema(ds, top=30):
    classes = set(ds.subjects(RDF.type, OWL.Class))
    preds = Counter(p for _, p, _ in ds.triples((None, None, None)))
    use = Counter(o for o in ds.objects(None, RDF.type) if o in classes)
    return json.dumps({
        "triples": {"tbox": len(ds.graph(TBOX)), "abox": len(ds.graph(ABOX))}, "classes": len(classes),
        "top_classes": [_node(ds, c) + [use[c]] for c in sorted(classes, key=lambda c: -use[c])[:top]],
        "top_predicates": [_node(ds, p) + [k] for p, k in preds.most_common(top)],
    }, ensure_ascii=False)


def nonempty_on(ds, graph, query) -> bool:
    try:
        return run_query(ds.graph(graph), query).strip() not in ("[]", "", '{"boolean": false}')
    except Exception:
        return False


class InfraDown(Exception):
    """The model server stayed down through llm_retry's waits (5xx, connection, timeout)."""


def traced(cq, session, target, *args) -> dict:
    with propagate_attributes(session_id=session, tags=["external-5b", target], trace_name=f"ext5b {target}",
                              metadata={"cq_key": cq["key"]}):
        with get_client().start_as_current_observation(name="explore-cq", as_type="agent",
                                                       input={"question": cq["question"]}) as span:
            rec = evaluate(cq, *args)
            span.update(output={k: rec[k] for k in ("score", "end", "explored", "cycles", "final_query")})
            return rec


def evaluate(cq, ds, prefixes, lock, client, model, judge, temperature, max_tokens) -> dict:
    """Up to MAX_ROUNDS rounds. A round is a fresh conversation (only the submission and feedback of the round before),
    or with --multiturn the same conversation continued: up to EXPLORE exploration calls, then one submission.
    A score > 0 ends the CQ."""
    calls, explored, cycles, ran, max_prompt, prev = [], 0, 0, False, 0, None
    end = score = justification = query = result = None
    messages, last_prompt, trims = [], 0, 0
    while end is None:
        cycles += 1
        if MULTITURN and messages:  # the same conversation goes on: earlier exploration, submissions, feedback stay
            messages.append({"role": "user", "content": (
                f"Round {cycles} of {MAX_ROUNDS}: your submission was not accepted (see the feedback above). Everything "
                f"you found in earlier rounds is still above. You have {EXPLORE} new exploration calls, then submit a "
                "different query with submit_query.")})
        else:
            messages = [{"role": "system", "content": SYSTEM.format(explore=EXPLORE, prefixes=prefixes)},
                        {"role": "user", "content": f'Question: "{cq["question"]}"' + (
                            "\n\nYour submission in the previous round:\n```sparql\n" + prev[0] + "\n```\n" + prev[1]
                            if prev else "")}]
        used, seen, sub, repeats, over = 0, set(), None, 0, 0  # repeats are counted within a round, multiturn or not
        prev = None  # only the round just before is shown, never more
        while sub is None:
            tools = ([*EXPLORE_TOOLS] if used < EXPLORE else []) + [SUBMIT_TOOL]
            if MULTITURN and last_prompt > TRIM_TOKENS:
                # ponytail: blanks the older half of the kept tool results in one go; a token count per message if it misfires
                kept = [x for x in messages if x["role"] == "tool" and x["content"] != TRIMMED]
                for x in kept[:max(1, len(kept) // 2)]:
                    x["content"] = TRIMMED
                trims += 1
                last_prompt = 0
            try:
                r = llm_retry.create(client, model=model, messages=messages, tools=tools, tool_choice="auto",
                                     temperature=temperature, max_tokens=max_tokens, **EXTRA)
            except Exception as e:  # context overflow etc.: the round ends without a submission
                if llm_retry.infra(e):  # server down after llm_retry's waits: not the model's failure
                    raise InfraDown(str(e)[:200]) from e
                calls.append({"round": cycles, "tool": None, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                sub = {}
                break
            last_prompt = r.usage.prompt_tokens if r.usage else 0
            max_prompt = max(max_prompt, last_prompt)
            m = r.choices[0].message
            # The reasoning of earlier turns is not sent back: with it, gpt-oss-120b on vLLM 0.23 ended half of
            # the turns with neither a tool call nor text (10 tries each: 5/10 empty vs 0/10).
            # gemma returns no reasoning field, so its runs are unchanged.
            messages.append({k: v for k, v in m.model_dump(exclude_none=True).items() if k not in ("reasoning", "reasoning_content")})
            if not m.tool_calls:  # a text answer; counts as an exploration step
                used += 1
                calls.append({"round": cycles, "tool": None, "content": (m.content or "")[:500]})
                messages.append({"role": "user", "content": "Call one of the tools."})
                if used >= EXPLORE + 5:
                    sub = {}
                continue
            for tc in m.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                rec = {"round": cycles, "tool": name, "args": args}
                calls.append(rec)
                if sub is not None:  # a parallel call after the submission
                    out = "ignored"
                elif name == "submit_query":
                    query = args.get("query", "")
                    out, sub = submit(cq, ds, lock, judge, query, rec)
                    sub = sub or {}
                    prev = (query, out)  # shown at the start of the next round if this one fails
                    if rec.get("ran"):
                        ran, result = True, rec.pop("result_full")
                elif name in ("search_label", "describe", "list_schema", "run_sparql") and used < EXPLORE:
                    used += 1
                    explored += 1
                    sig = json.dumps([name, args], sort_keys=True)
                    if sig in seen:  # still counts toward the budget; the result is not sent again
                        rec["repeat"] = True
                        repeats += 1
                        out = "You already made this exact call in this round. Try a different call or submit_query."
                        if repeats >= REPEAT_STOP:  # the rest of the round offers submit_query only
                            used = EXPLORE
                            rec["exploration_stopped"] = True
                            out = "You repeated the same call again. Exploration is over for this round. Call submit_query."
                    else:
                        seen.add(sig)
                        try:
                            with get_client().start_as_current_observation(name=name, as_type="tool", input=args), lock:
                                out = {"search_label": lambda: search_label(ds, args.get("text", "")),
                                       "describe": lambda: describe(ds, args.get("iri", "")),
                                       "list_schema": lambda: list_schema(ds),
                                       "run_sparql": lambda: run_query(ds, args.get("query", ""))}[name]()
                        except Exception as e:
                            out = f"Error: {type(e).__name__}: {str(e)[:500]}"
                        rec["result_chars"] = len(out)
                        if len(out) > TOOL_CHARS:
                            out = out[:TOOL_CHARS] + (f"\n...[{len(out) - TOOL_CHARS} chars cut; "
                                                      "narrow the query or add LIMIT to see the rest]")
                else:
                    over += 1
                    out = "Exploration budget used up. Call submit_query." if used >= EXPLORE else f"Unknown tool {name}."
                rec["shown"] = out[:300]
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
            if sub is None and over >= OVER_STOP:
                calls.append({"round": cycles, "tool": None, "error": f"no submission after {over} calls past the exploration budget"})
                sub = {}
        if sub.get("score", 0) > 0:
            end, score, justification = "judged", sub["score"], sub["justification"]
        elif cycles >= MAX_ROUNDS:  # every round failed: a failure, no partial credit
            end, score = "max_rounds", 0.0
            last = next((c for c in reversed(calls) if c["tool"] == "submit_query"), {})
            justification = (last.get("judge") or {}).get("justification") or f"no correct answer in {cycles} rounds"
    rec = {"key": cq["key"], "document": cq["document"], "question": cq["question"], "answer": cq["answer"],
           "score": score, "penalized_score": round(max(0.0, score - PENALTY * (cycles - 1)), 4) if end == "judged" else 0.0,
           "end": end, "cycles": cycles, "explored": explored, "max_prompt_tokens": max_prompt,
           "final_query": query, "final_result": None if result is None else result[:4000],
           "final_result_empty": result is None or result.strip() in ("[]", ""),
           "justification": justification, "calls": calls, "multiturn": MULTITURN, "trims": trims,
           **({"dup_keys": cq["dup_keys"]} if "dup_keys" in cq else {})}
    if query and result is not None:
        with lock:
            rec["nonempty_tbox_only"] = nonempty_on(ds, TBOX, query)
            rec["nonempty_abox_only"] = nonempty_on(ds, ABOX, query)
    return rec


def submit(cq, ds, lock, judge, query, rec):
    """One submission. Returns (feedback text, evaluation if score > 0 else None)."""
    try:
        with lock:
            rdflib.plugins.sparql.parser.parseQuery(query)
    except Exception as e:
        rec["syntax_error"] = str(e)[:500]
        return f"Your query failed with a syntax error. Error: Invalid SPARQL syntax. Details: {e}", None
    try:
        with lock:
            result = run_query(ds, query)
    except Exception:
        rec["execution_error"] = traceback.format_exc()[-500:]
        return ("Your query was syntactically valid but failed during execution. "
                f"Error: {traceback.format_exc()[-1500:]}"), None
    rec["ran"], rec["result_full"], rec["result"] = True, result, result[:2000]
    try:
        ev = judge.structured([{"role": "user", "content": judge_prompt(cq, query, result[:RESULT_CHARS])}], EVAL_SCHEMA)
    except Exception as e:
        if llm_retry.infra(e):
            raise InfraDown(str(e)[:200]) from e
        rec["judge_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return NO_LEAK_FEEDBACK, None
    rec["judge"] = ev
    return ("Accepted.", ev) if ev["score"] > 0 else (NO_LEAK_FEEDBACK, None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--document", required=True, choices=["sen", "equi", "IPB"])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="document_id under runs/, or a directory path (tbox + abox)")
    g.add_argument("--single", help="one Turtle file (baseline)")
    p.add_argument("--model", default="local-model")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="", choices=["", "low", "medium", "high"],
                   help="sent only when set (gpt-oss); the reasoning tokens count toward --max-tokens")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cqs", default="", help="a CQ jsonl (key, question, answer, ...) instead of the gold, "
                   "e.g. runs/ablation/1_cq_triple/cqs/IPB_sample.jsonl (절제-1)")
    p.add_argument("--shard", default="", help="i/n: only the CQs at positions i, i+n, ... (split one target over n processes; "
                   "each writes <target>.shard<i>of<n>.jsonl)")
    p.add_argument("--sample", type=int, default=0, help="N CQs drawn with random.Random(--seed) instead of the first N")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-rounds", type=int, default=10,
                   help="rounds per CQ before it fails (default 10; 6th round answerability uses 7)")
    p.add_argument("--multiturn", action="store_true",
                   help="one conversation per CQ: later rounds keep the earlier exploration, submissions and feedback "
                   "; without it every round is a fresh conversation")
    p.add_argument("--label-predicates", action="store_true",
                   help="search_label and describe name the property of each label (e.g. skos:prefLabel)")
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "external" / "5_queryability" / "explore"))
    a = p.parse_args()
    global MAX_ROUNDS, MULTITURN
    MAX_ROUNDS, MULTITURN = a.max_rounds, a.multiturn

    if a.run:
        d = Path(a.run) if Path(a.run).is_dir() else ROOT / "runs" / a.run
        files = [next(d.glob("*.tbox.ttl")), next(d.glob("*.abox.ttl"))]
        ds = load(tbox=files[0], abox=files[1])
    else:
        files = [Path(a.single)]
        ds = load(single=a.single)
    prefixes = "\n".join(dict.fromkeys(m.group(0).strip() for f in files for m in
                                        re.finditer(r"(?im)^\s*@prefix\s.*$", f.read_text(encoding="utf-8"))))
    global LABEL_PREDICATES
    LABEL_PREDICATES = a.label_predicates
    gold = [json.loads(x) for x in Path(a.cqs).read_text(encoding="utf-8").splitlines() if x.strip()] if a.cqs else load_gold(a.document)
    if a.sample:
        import random
        gold = random.Random(a.seed).sample(gold, a.sample)
    gold = gold[:a.limit or None]  # after the sample: --limit 5 --sample 200 is a smoke test of the sample's first 5
    name = a.target
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        gold, name = gold[i::n], f"{a.target}.shard{i}of{n}"
    out = Path(a.out_dir) / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["key"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()} if out.exists() else set()
    todo = [cq for cq in gold if cq["key"] not in done]
    session = f"ext5b-{a.target}-{datetime.now():%Y%m%d-%H%M%S}"
    env = {"langfuse_session": session, "at": datetime.now().astimezone().isoformat(timespec="seconds"), "target": a.target, "document": a.document,
           "source": a.run or a.single, "llm_base_url": os.environ["LLM_BASE_URL"], "tbox": len(ds.graph(TBOX)), "abox": len(ds.graph(ABOX)), "model": a.model,
           "temperature": a.temperature, "max_tokens": a.max_tokens, "reasoning_effort": a.reasoning_effort, "label_predicates": a.label_predicates, "sample": a.sample, "seed": a.seed, "cq_file": a.cqs or "gold", "shard": a.shard, "explore": EXPLORE, "max_rounds": MAX_ROUNDS, "multiturn": MULTITURN, "repeat_stop": REPEAT_STOP, "penalty": PENALTY, "cqs": len(gold), "todo": len(todo),
           "prefixes": prefixes.count("\n") + 1 if prefixes else 0}
    with open(out.parent / "env.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(env) + "\n")
    print(json.dumps(env), flush=True)

    client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY") or "none", timeout=1800)  # high reasoning, 32768 tokens, busy server
    EXTRA.update({"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {})
    judge = Llm(a.model, a.temperature, a.max_tokens, a.reasoning_effort)
    judge.client = client
    lock, start = threading.Lock(), time.time()
    with ThreadPoolExecutor(a.workers) as pool, open(out, "a", encoding="utf-8") as f:
        futs = [pool.submit(traced, cq, session, a.target, ds, prefixes, lock, client, a.model, judge, a.temperature, a.max_tokens) for cq in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except InfraDown as e:  # no record: a rerun asks this CQ again
                print(f"{a.target} {n}/{len(todo)} skipped (server down: {e})", flush=True)
                continue
            except Exception:  # any other bug of one CQ: no record, the rest goes on (an escaping error would leave
                # the pool running every remaining CQ with nothing written)
                print(f"{a.target} {n}/{len(todo)} skipped (error)\n{traceback.format_exc()}", flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{a.target} {n}/{len(todo)} {time.time() - start:.0f}s score={rec['score']} end={rec['end']} "
                  f"penalized={rec['penalized_score']} explored={rec['explored']} rounds={rec['cycles']}", flush=True)
    get_client().flush()
    print(f"langfuse session {session}", flush=True)


if __name__ == "__main__":
    main()
