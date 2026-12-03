"""E3: answerability of the gold CQs on an ontology, by the SPARQL loop of the earlier work.

Port of towards_automated_ontology_generation/agents/eval.py (commit aa2fb01) without LangChain:
the prompts, the rubric, the loop (generate -> syntax check -> rdflib execute -> judge, back to
generate on a syntax error, an execution error or a 0.0 score, at most MAX_CYCLES), the 3 tries of
the generator and the failure rule (0.25 when a query ran but the cycles ran out before a judgment)
are the same. Two switches are added:

- --leak on|off. on is the original: the generation prompt shows the expected answer, and after a
  0.0 score the judge's justification (which can quote the expected answer) goes back to the
  generator. off drops the expected answer from the prompt and sends a fixed text instead of the
  justification. The judge sees the expected answer in both.
- --gen-model / --judge-model. The original uses one model for both.
- --reasoning-effort (for gpt-oss-120b).

Gold: the jsonl of ontoops-experiment-v1-5 (document, page, index, question, answer), all rows kept
(duplicates included, as in the earlier reports). The scorer applies process_eval_0 (an empty
result scores 0) on top of the raw score; both are reported.

Output: runs/external/5_queryability/sen_equi/<target>-<condition>.jsonl, one record per CQ with every attempt. A rerun skips the
CQs that already have a record.
"""

import argparse
import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import llm_retry  # noqa: E402
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import rdflib
import rdflib.plugins.sparql.parser
from openai import OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = ROOT / "external" / "data" / "cq_generator.jsonl"  # copy of ontoops-experiment-v1-5 data/life-insurance-synthetic/v1/gold
BASELINES = ROOT / "baselines" / "towards_automated_ontology_generation" / "ontology"
MAX_CYCLES = 15
GEN_TRIES = 3
# A judge prompt with a result longer than this is cut and flagged; eval.py has no cap and would crash.
RESULT_CHARS = 40000
NO_LEAK_FEEDBACK = (
    "Your previous query executed successfully, but the result was judged as incorrect (Score: 0.0). "
    "Please re-read the question and schema carefully, and generate a new query that produces the correct answer."
)

QUERY_SCHEMA = {
    "name": "SparqlQuery",
    "schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "The syntactically correct SPARQL query."}},
        "required": ["query"],
    },
}
EVAL_SCHEMA = {
    "name": "EvaluationResult",
    "schema": {
        "type": "object",
        "properties": {
            "justification": {"type": "string"},
            "score": {"type": "number"},
        },
        "required": ["justification", "score"],
    },
}


def gen_prompt(ttl: str, cq: dict, leak: bool) -> str:
    """The initial prompt of eval.py; without leak the Expected Answer block is left out."""
    answer = f"""
        **Expected Answer:**
        "{cq['answer']}"
""" if leak else ""
    return f"""You are an expert in SPARQL and OWL ontologies. Your task is to convert a natural language question into a SPARQL query based on the provided ontology schema.

        **Ontology Schema (TTL format):**
        ```turtle
        {ttl}
        ```
        **Natural Language Question:**
        "{cq['question']}"
        {answer}
        Based ONLY on the schema, write the corresponding SPARQL query. Output ONLY the SPARQL query inside a JSON object.
        """


def judge_prompt(cq: dict, query: str, result: str) -> str:
    return f"""You are a strict and fair evaluator. Your task is to assess if the result of a SPARQL query correctly answers a given question.

    **Scoring Rubric:**
    - **1.0 (Correct):** The query result contains the information needed to confirm the expected answer.
    - **0.X (Partially Correct):** The query RESULT is related but incomplete or contains some incorrect data. You decide the exact score from 0.0 to 0.99 based on how close it is to being correct. DO NOT grade based on just query syntax but mainly judge on the actual result.
    - **0.0 (Incorrect):** The query result is completely wrong, or it returned no results when an answer was expected.

    **Evaluation Task:**
    - **Original Question:** "{cq['question']}"
    - **Expected Answer:** "{cq['answer']}"
    - **Generated SPARQL Query:** ```sparql
    {query}
    ```
    - **Actual Query Result (JSON):**
    ```json
    {result}
    ```

    Based on the rubric, provide your evaluation. In your justification, briefly comment on why the SPARQL query was correct or incorrect for the task.
    """


class Llm:
    def __init__(self, model: str, temperature: float, max_tokens: int, reasoning_effort: str = "") -> None:
        self.client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY") or "none",
                             timeout=1800)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}

    def structured(self, messages: list[dict], schema: dict) -> dict:
        response = llm_retry.create(self.client,
            model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens,
            response_format={"type": "json_schema", "json_schema": schema}, **self.extra)
        return json.loads(response.choices[0].message.content)


def run_query(graph: rdflib.Graph, query: str) -> str:
    results = graph.query(query)
    if results.type == "SELECT":
        return json.dumps([row.asdict() for row in results], indent=2, default=str)
    if results.type == "ASK":
        return json.dumps({"boolean": results.askAnswer}, indent=2)
    if results.type in ("CONSTRUCT", "DESCRIBE"):
        return results.serialize(format="turtle")
    return "Unknown query result type."


def evaluate(cq: dict, ttl: str, graph: rdflib.Graph, lock: threading.Lock, gen: Llm, judge: Llm,
             leak: bool) -> dict:
    """One CQ through the loop of eval.py. Returns the record with every attempt."""
    messages = [{"role": "user", "content": gen_prompt(ttl, cq, leak)}]
    attempts, cycles = [], 0
    query = result = None
    syntax_error = execution_error = None
    evaluation = None
    while True:
        if syntax_error:
            messages.append({"role": "user", "content": (
                "Your previous query failed with a syntax error. "
                "Analyze the error and generate a new, valid query. " f"Error: {syntax_error}")})
        elif execution_error:
            messages.append({"role": "user", "content": (
                "Your query was syntactically valid but failed during execution. "
                "This likely means the entities or properties in the query do not exist in the ontology. "
                "Re-examine the schema and the error message to write a corrected query. "
                f"Error: {execution_error}")})
        elif evaluation and evaluation["score"] == 0.0:
            messages.append({"role": "user", "content": (
                "Your previous query executed successfully, but the result was judged as incorrect (Score: 0.0). "
                f"The evaluator's justification was: '{evaluation['justification']}'. Please analyze this feedback, re-read the "
                "question and schema carefully, and generate a new query that produces the correct answer."
            ) if leak else NO_LEAK_FEEDBACK})
        err = None
        for _ in range(GEN_TRIES):
            try:
                query = gen.structured(messages, QUERY_SCHEMA)["query"]
                err = None
                break
            except Exception as e:  # eval.py retries any exception
                err = f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(0.6)
        if err:
            attempts.append({"step": "generate", "error": err})
            return finish(cq, attempts, cycles, query, result, 0.0,
                          f"Query generation failed after 3 attempts: {err}", "generator_failed")
        messages.append({"role": "assistant", "content": query})
        attempt = {"query": query}
        attempts.append(attempt)
        syntax_error = execution_error = None
        evaluation = None
        try:
            with lock:  # the pyparsing grammar behind parseQuery is not thread-safe either
                rdflib.plugins.sparql.parser.parseQuery(query)
        except Exception as e:
            syntax_error = f"Invalid SPARQL syntax. Details: {e}"
            attempt["syntax_error"] = syntax_error[:500]
            cycles += 1
            if cycles >= MAX_CYCLES:
                return fail(cq, attempts, cycles, query, result)
            continue
        try:
            with lock:  # rdflib graphs are not safe to query from several threads
                result = run_query(graph, query)
        except Exception:
            execution_error = f"Query execution failed. See details below:\n\n{traceback.format_exc()}"
            attempt["execution_error"] = execution_error[-500:]
            cycles += 1
            if cycles >= MAX_CYCLES:
                return fail(cq, attempts, cycles, query, result)
            continue
        attempt["result"] = result[:2000]
        attempt["result_chars"] = len(result)
        shown = result if len(result) <= RESULT_CHARS else result[:RESULT_CHARS]
        attempt["result_cut"] = len(result) > RESULT_CHARS
        try:
            evaluation = judge.structured([{"role": "user", "content": judge_prompt(cq, query, shown)}], EVAL_SCHEMA)
        except Exception as e:  # eval.py would crash here; recorded as its own end
            attempt["judge_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            return finish(cq, attempts, cycles, query, result, 0.0, attempt["judge_error"], "judge_failed")
        attempt["judge"] = evaluation
        if evaluation["score"] == 0.0:
            cycles += 1
            if cycles >= MAX_CYCLES:
                return finish(cq, attempts, cycles, query, result, 0.0, evaluation["justification"], "max_cycles")
            continue
        return finish(cq, attempts, cycles, query, result, evaluation["score"], evaluation["justification"], "judged")


def fail(cq, attempts, cycles, query, result) -> dict:
    """handle_failure of eval.py when the cycles run out before a judgment."""
    text = f"Agent failed to produce a correct answer after {cycles} attempts."
    score = 0.25 if result is not None else 0.0
    if score:
        text += " Partial credit (0.25) awarded because at least one query was successfully executed."
    return finish(cq, attempts, cycles, query, result, score, text, "max_cycles")


def finish(cq, attempts, cycles, query, result, score, justification, end) -> dict:
    return {"key": cq["key"], "document": cq["document"], "page": cq["page"], "index": cq["index"],
            "question": cq["question"], "answer": cq["answer"], "score": score, "end": end,
            "cycles": cycles, "generations": sum(1 for a in attempts if "query" in a),
            "final_query": query, "final_result": None if result is None else result[:4000],
            "final_result_empty": result is None or result.strip() in ("[]", ""),
            "justification": justification, "attempts": attempts}


def load_gold(document: str) -> list[dict]:
    rows = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["document"] == f"{document}.pdf"]
    for i, r in enumerate(rows):
        r["key"] = f"{r['page']}-{r['index']}-{i}"
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, help="output name, e.g. ontoops-sen-r0 or base_sen")
    p.add_argument("--document", required=True, choices=["sen", "equi"])
    p.add_argument("--ttl", required=True, nargs="+", help="one or more Turtle files, joined in order")
    p.add_argument("--leak", required=True, choices=["on", "off"])
    p.add_argument("--gen-model", default="local-model")
    p.add_argument("--judge-model", default="local-model")
    p.add_argument("--temperature", type=float, default=0.3, help="eval.py: connect_to_vllm default 0.3")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="", choices=["", "low", "medium", "high"],
                   help="sent only when set (gpt-oss); the reasoning tokens count toward --max-tokens")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--cqs", default="", help="a CQ jsonl (key, document, page, index, question, answer) instead of the gold, "
                   "e.g. runs/external/5_queryability/cross/cqs/sen-r0.jsonl from cross_prep.py")
    p.add_argument("--limit", type=int, default=0, help="first N CQs only (smoke test)")
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "external" / "5_queryability" / "sen_equi"))
    a = p.parse_args()

    ttl = "\n".join(Path(f).read_text(encoding="utf-8") for f in a.ttl)
    graph = rdflib.Graph()
    for f in a.ttl:
        graph.parse(f, format="turtle")
    if a.cqs:
        gold = [json.loads(x) for x in Path(a.cqs).read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        gold = load_gold(a.document)
    if a.limit:
        gold = gold[:a.limit]
    cond = f"leak-{a.leak}"
    out = Path(a.out_dir) / f"{a.target}-{cond}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [cq for cq in gold if cq["key"] not in done]
    env = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "target": a.target, "document": a.document,
           "ttl": a.ttl, "ttl_chars": len(ttl), "triples": len(graph), "condition": cond,
           "gen_model": a.gen_model, "judge_model": a.judge_model, "temperature": a.temperature,
           "max_tokens": a.max_tokens, "reasoning_effort": a.reasoning_effort,
           "llm_base_url": os.environ["LLM_BASE_URL"], "cq_file": a.cqs or "gold", "cqs": len(gold), "todo": len(todo)}
    with open(Path(a.out_dir) / "env.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(env) + "\n")
    print(json.dumps(env), flush=True)

    gen = Llm(a.gen_model, a.temperature, a.max_tokens, a.reasoning_effort)
    judge = gen if a.judge_model == a.gen_model else Llm(a.judge_model, a.temperature, a.max_tokens, a.reasoning_effort)
    lock, write = threading.Lock(), threading.Lock()
    start = time.time()
    with ThreadPoolExecutor(a.workers) as pool, open(out, "a", encoding="utf-8") as f:
        futures = [pool.submit(evaluate, cq, ttl, graph, lock, gen, judge, a.leak == "on") for cq in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with write:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"{a.target} {cond} {n}/{len(todo)} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
