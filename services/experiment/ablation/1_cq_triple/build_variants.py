"""절제-1 (합의의 효과): three ontologies per document built from r0's sets with 합의
cut down to select_triples, set against r0 itself (T_c, CQ_c: built with full 합의).

    CQ    = cq_draft rows of r0 with review_id null (the first generation, before cq-refine)
    CQ_r  = cq_product of r0 (after cq-refine and cq-promote)
    T     = triple_draft of r0 (map_triples output, before triple-review)
    T_r   = triple_product of r0 (passed check_grounded)

    triple block (CQ_r fixed): t-cqr = T + CQ_r,   tr-cqr = T_r + CQ_r,   T_c  = r0
    CQ block     (T_r fixed):  tr-cq = T_r + CQ,   tr-cqr = T_r + CQ_r,   CQ_c = r0

합의 = judge_support (select_triples -> answer_question -> judge_answer), run by concept-support (round
source) and concept-verify (round concept). "합의 없음" keeps select_triples and drops the answer and the
grade: select_only.py runs those two stages inside the experiment's ontoagent container (same image as r0)
with judge_support swapped. Every other stage is the service's own, called over HTTP.

A product row is its draft row unchanged (checked on sen, equi, IPB r0: 0 rows differ), so putting the
draft rows into cq_product / triple_product is the pipeline with the review left out.

Per variant: copy r0 into a new document of the experiment DB (document, paragraphs, every CQ and
triple draft, their reviews and the unmapped spans, all under new ids), fill cq_product and
triple_product with the chosen sets, run concept-support .. tbox-promote, and dump the document
(tables + tbox/abox/prov TTL) to runs/ablation/1_cq_triple/<document_id>/. r0 itself is not touched.

    cd experiment
    uv run --python 3.12 --env-file ../run/.env --with 'psycopg[binary]>=3.2' \
      python ablation/1_cq_triple/build_variants.py --slug sen IPB equi [--variant tr-cqr ...]

6차: --out runs/ablation/1_cq_triple_r6 (r0 from --index, default runs/index.tsv).

Documents run one after another in the given order; the variants of one document run in parallel.
index.tsv next to the dumps: slug, variant, source document, new document, status, start, end.
A rerun skips a variant whose status is done and resumes one that failed at the first unfinished stage.
"""

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
import uuid
from argparse import Namespace
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "run" / "native"))
import document_dump  # noqa: E402
import run_document  # noqa: E402

OUT = EXP / "runs" / "ablation" / "1_cq_triple"  # --out
INDEX = OUT / "index.tsv"
SOURCE_INDEX = EXP / "runs" / "index.tsv"  # --index
FIELDS = ("slug", "variant", "source_document", "document_id", "status", "started", "finished")
VARIANTS = {  # name: (CQ set, triple set)
    "t-cqr": ("product", "draft"),
    "tr-cqr": ("product", "product"),
    "tr-cq": ("draft", "product"),
}
CONTAINER = "ontoops-v15-exp-ontoagent-1"
SELECT_ONLY = {"indexing/concept-support": "source", "indexing/concept-verify": "concept"}
FIRST = run_document.PATHS.index("indexing/concept-support")
STAGES = run_document.STAGES[FIRST:]
lock = threading.Lock()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def source_document(slug: str) -> str:
    with open(SOURCE_INDEX, encoding="utf-8") as f:
        return next(r["document_id"] for r in csv.DictReader(f, delimiter="\t")
                    if r["slug"] == slug and r["run"] == "0" and r["status"] == "done")


def read_index() -> dict:
    if not INDEX.exists():
        return {}
    with open(INDEX, encoding="utf-8") as f:
        return {(r["slug"], r["variant"]): r for r in csv.DictReader(f, delimiter="\t")}


def write_index(row: dict) -> None:
    with lock:
        rows = read_index()
        rows[(row["slug"], row["variant"])] = row
        OUT.mkdir(parents=True, exist_ok=True)
        with open(INDEX, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS, delimiter="\t")
            w.writeheader()
            w.writerows(rows.values())


def clone(conn, src: str, slug: str, variant: str) -> tuple[str, dict]:
    """Copies r0 into a new document with the variant's cq_product and triple_product; one transaction."""
    cq_set, triple_set = VARIANTS[variant]
    new = lambda: str(uuid.uuid4())  # noqa: E731
    doc = new()
    with conn.transaction(), conn.cursor() as c:
        c.execute("INSERT INTO document (document_id, name, sha256, pdf) "
                  "SELECT %s, name || %s, sha256, pdf FROM document WHERE document_id = %s",
                  (doc, f" [ablation-1 no-consensus {variant}]", src))
        c.execute("SELECT paragraph_id, seq, heading_path, pages, text FROM paragraph WHERE document_id = %s", (src,))
        par = {}
        for pid, seq, heading, pages, text in c.fetchall():
            par[pid] = new()
            c.execute("INSERT INTO paragraph (paragraph_id, document_id, seq, heading_path, pages, text) "
                      "VALUES (%s, %s, %s, %s, %s, %s)", (par[pid], doc, seq, heading, pages, text))
        pids = list(par)

        c.execute("SELECT draft_id, paragraph_id, question, answer, review_id, created_at FROM cq_draft "
                  "WHERE paragraph_id = ANY(%s)", (pids,))
        cq_drafts = c.fetchall()
        c.execute("SELECT r.review_id, r.draft_id, r.reviewer, r.action, r.feedback, r.created_at FROM cq_review r "
                  "JOIN cq_draft d USING (draft_id) WHERE d.paragraph_id = ANY(%s)", (pids,))
        cq_reviews = c.fetchall()
        cqd = {r[0]: new() for r in cq_drafts}
        cqr = {r[0]: new() for r in cq_reviews}
        for did, pid, q, a, rid, at in cq_drafts:
            c.execute("INSERT INTO cq_draft (draft_id, paragraph_id, question, answer, review_id, created_at) "
                      "VALUES (%s, %s, %s, %s, %s, %s)", (cqd[did], par[pid], q, a, cqr.get(rid) if rid else None, at))
        for rid, did, who, act, fb, at in cq_reviews:
            c.execute("INSERT INTO cq_review (review_id, draft_id, reviewer, action, feedback, created_at) "
                      "VALUES (%s, %s, %s, %s, %s, %s)", (cqr[rid], cqd[did], who, act, fb, at))
        if cq_set == "draft":
            cq_rows = [(cqd[did], par[pid], q, a) for did, pid, q, a, rid, _ in cq_drafts if rid is None]
        else:
            c.execute("SELECT cq_id, paragraph_id, question, answer FROM cq_product WHERE paragraph_id = ANY(%s)", (pids,))
            cq_rows = [(cqd[i], par[p], q, a) for i, p, q, a in c.fetchall()]
        for row in cq_rows:
            c.execute("INSERT INTO cq_product (cq_id, paragraph_id, question, answer) VALUES (%s, %s, %s, %s)", row)

        c.execute("SELECT draft_id, paragraph_id, subject, predicate, object, annotation, created_at FROM triple_draft "
                  "WHERE paragraph_id = ANY(%s)", (pids,))
        t_drafts = c.fetchall()
        c.execute("SELECT r.review_id, r.draft_id, r.reviewer, r.action, r.feedback, r.created_at FROM triple_review r "
                  "JOIN triple_draft d USING (draft_id) WHERE d.paragraph_id = ANY(%s)", (pids,))
        t_reviews = c.fetchall()
        td = {r[0]: new() for r in t_drafts}
        for did, pid, s, p, o, ann, at in t_drafts:
            c.execute("INSERT INTO triple_draft (draft_id, paragraph_id, subject, predicate, object, annotation, created_at) "
                      "VALUES (%s, %s, %s, %s, %s, %s, %s)", (td[did], par[pid], s, p, o, ann, at))
        for rid, did, who, act, fb, at in t_reviews:
            c.execute("INSERT INTO triple_review (review_id, draft_id, reviewer, action, feedback, created_at) "
                      "VALUES (%s, %s, %s, %s, %s, %s)", (new(), td[did], who, act, fb, at))
        if triple_set == "draft":
            t_rows = [(td[did], par[pid], s, p, o, ann) for did, pid, s, p, o, ann, _ in t_drafts]
        else:
            c.execute("SELECT triple_id, paragraph_id, subject, predicate, object, annotation FROM triple_product "
                      "WHERE paragraph_id = ANY(%s)", (pids,))
            t_rows = [(td[i], par[p], s, pr, o, ann) for i, p, s, pr, o, ann in c.fetchall()]
        for row in t_rows:
            c.execute("INSERT INTO triple_product (triple_id, paragraph_id, subject, predicate, object, annotation) "
                      "VALUES (%s, %s, %s, %s, %s, %s)", row)
        c.execute("INSERT INTO paragraph_unmapped (paragraph_id, position, span) "
                  "SELECT m.new, u.position, u.span FROM paragraph_unmapped u "
                  "JOIN unnest(%s::uuid[], %s::uuid[]) AS m(old, new) ON m.old = u.paragraph_id",
                  (pids, [par[p] for p in pids]))
    counts = {"paragraphs": len(par), "cq_draft": len(cq_drafts), "cq_product": len(cq_rows),
              "triple_draft": len(t_drafts), "triple_product": len(t_rows)}
    return doc, counts


def stages_done(doc: str) -> set[str]:
    log = run_document.RUNS_DIR / f"{doc}.jsonl"
    if not log.exists():
        return set()
    out = set()
    for line in log.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if 200 <= r.get("status", 0) < 300:
            out.add(r["stage"])
    return out


def select_only(ns: Namespace, path: str) -> None:
    """Runs one support round with 합의 cut down to select_triples and logs it like a called stage."""
    t = time.monotonic()
    with open(HERE / "select_only.py", encoding="utf-8") as script:
        done = subprocess.run(["docker", "exec", "-i", CONTAINER, "python", "-", ns.document_id, SELECT_ONLY[path]],
                              stdin=script, capture_output=True, text=True)
    status = 200 if done.returncode == 0 else 500
    run_document.log(ns, {"stage": path, "attempt": 1, "status": status, "seconds": round(time.monotonic() - t, 1),
                          "body": done.stdout.strip() or done.stderr.strip()[-2000:], "select_only": True})
    if status != 200:
        raise RuntimeError(f"{path} (select only): exit {done.returncode}, see the stage log")


def build(slug: str, variant: str, url: str, args: argparse.Namespace) -> None:
    row = read_index().get((slug, variant))
    if row and row["status"] == "done":
        print(f"{slug} {variant}: done already ({row['document_id']})", flush=True)
        return
    src = source_document(slug)
    if row and row["document_id"]:
        doc = row["document_id"]
    else:
        with document_dump.database_connection(url) as conn:
            doc, counts = clone(conn, src, slug, variant)
        print(f"{slug} {variant}: cloned {doc} {counts}", flush=True)
        (OUT / "clones.jsonl").parent.mkdir(parents=True, exist_ok=True)
        with lock, open(OUT / "clones.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": now(), "slug": slug, "variant": variant, "source_document": src,
                                "document_id": doc, **counts}) + "\n")
    started = row["started"] if row and row["started"] else now()
    write_index({"slug": slug, "variant": variant, "source_document": src, "document_id": doc,
                 "status": "running", "started": started, "finished": ""})
    ns = Namespace(document_id=doc, cq_url=args.cq_url, ontoagent_url=args.ontoagent_url,
                   base_iri=f"http://ontoops.local/{slug}/ablation1-{variant}/")
    done = stages_done(doc)
    try:
        for stage in STAGES:
            if stage[1] in done:
                continue
            t = time.monotonic()
            if stage[1] in SELECT_ONLY:
                select_only(ns, stage[1])
            else:
                run_document.call_stage(ns, stage)
            print(f"{slug} {variant}: {stage[1]} {time.monotonic() - t:.0f}s", flush=True)
        document_dump.dump_document(doc, url, OUT)
    except Exception as e:
        write_index({"slug": slug, "variant": variant, "source_document": src, "document_id": doc,
                     "status": f"failed: {type(e).__name__}", "started": started, "finished": now()})
        print(f"{slug} {variant}: FAILED {e}", flush=True)
        return
    write_index({"slug": slug, "variant": variant, "source_document": src, "document_id": doc,
                 "status": "done", "started": started, "finished": now()})
    print(f"{slug} {variant}: done", flush=True)


def main() -> None:
    global OUT, INDEX, SOURCE_INDEX
    p = argparse.ArgumentParser()
    p.add_argument("--slug", required=True, nargs="+", choices=["sen", "IPB", "equi"])
    p.add_argument("--variant", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--cq-url", default="http://localhost:48774/api/v1")
    p.add_argument("--ontoagent-url", default="http://localhost:48775/api/v1")
    p.add_argument("--out", type=Path, default=OUT, help="dumps, index.tsv, clones.jsonl, stage_logs/")
    p.add_argument("--index", type=Path, default=SOURCE_INDEX, help="the runs index r0 is taken from")
    a = p.parse_args()
    OUT, INDEX, SOURCE_INDEX = a.out.resolve(), a.out.resolve() / "index.tsv", a.index.resolve()
    url = document_dump.database_url()
    run_document.RUNS_DIR = OUT / "stage_logs"
    for slug in a.slug:
        threads = [threading.Thread(target=build, args=(slug, v, url, a)) for v in a.variant]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

if __name__ == "__main__":
    main()
