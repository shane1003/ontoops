"""E4: count identities per stage, from the run dumps and the stage responses.

    python3 lossless.py         # writes metrics.json, summary.md

Each identity compares counts, never ids. "kind" says why it can fail:
- cross: two different counters (a stage response and a table, or two tables) -> can really fail
- struct: one counter written by the same code path -> holds by construction, reported for completeness
Stage responses are runs/<document_id>.jsonl (last 200 attempt per stage). Tables are the dumps.

Notes on the identities:
- CQ refine: a rejected draft can have several children, so the identity is
  rejected = rejected drafts with >= 1 child + dropped (not children + dropped).
- TBox draft: concept triples = asserts edges + value_subject_triples (triples whose subject is a
  value cluster have no entity to hang on; tboxcraft/draft.py). subclass_of edges come from
  kind pairs, not from concept triples, and are counted apart.
- Triple review: triple_draft = accept + reject + failed (response). A failed draft gets no review row
  and does not reach triple_product; it is counted, not lost silently. CQ generation and triple map
  already carry the failed term.
- New identities: concept-support and concept-verify (selection rows of the round = judged CQs,
  failed CQs are stored as empty rows), concept-lexicon (paragraphs of supported triples = paragraphs
  with words + failed + empty, and the response's calls = those paragraphs).
- The failure row also gives each stage's unit count, so the share lost to failures can be reported.

"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
OUT = HERE


def rows(d: Path, table: str) -> list[dict]:
    return [json.loads(x) for x in (d / f"{table}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def responses(doc: str) -> dict[str, dict]:
    out = {}
    for line in (RUNS / f"{doc}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("status") == 200:
            out[r["stage"].split("/")[-1]] = json.loads(r["body"])
    return out


def run_identities(doc: str) -> list[dict]:
    d = RUNS / doc
    resp = responses(doc)
    out = []

    def check(stage, name, left, right, kind, note=""):
        out.append({"stage": stage, "identity": name, "left": left, "right": right,
                    "ok": left == right, "kind": kind, "note": note})

    paragraphs = rows(d, "paragraph")
    pids = {p["paragraph_id"] for p in paragraphs}
    check("paragraph-extract", "응답 paragraphs = paragraph 행", resp["paragraph-extract"]["paragraphs"], len(paragraphs), "cross")

    # CQ generate
    drafts = rows(d, "cq_draft")
    first = [x for x in drafts if x["review_id"] is None]
    children = [x for x in drafts if x["review_id"] is not None]
    g = resp["cq-generate"]
    with_draft = {x["paragraph_id"] for x in first}
    check("cq-generate", "응답 drafts = 첫 초안 행", g["drafts"], len(first), "cross")
    empty = len(pids - with_draft) - g["failed"]
    check("cq-generate", "문단 = 초안 문단 + 실패 + 초안 0개 문단", g["paragraphs"],
          len(with_draft) + g["failed"] + max(empty, 0), "cross", f"초안 0개로 끝난 문단 {max(empty, 0)}")

    # CQ refine
    reviews = rows(d, "cq_review")
    act = Counter(r["action"] for r in reviews)
    rf = resp["cq-refine"]
    check("cq-refine", "응답 checks = accept + reject + note (응답)", rf["checks"],
          rf["accepted"] + rf["rejected"] + rf["noted"], "struct")
    check("cq-refine", "응답 checks = cq_review 행", rf["checks"], len(reviews), "cross")
    check("cq-refine", "응답 accept/reject/note = 행 action별", (rf["accepted"], rf["rejected"], rf["noted"]),
          (act["accept"], act["reject"], act["note"]), "cross")
    rejected_ids = {r["review_id"] for r in reviews if r["action"] == "reject"}
    child_parent = Counter(x["review_id"] for x in children)
    with_child = sum(1 for rid in rejected_ids if child_parent.get(rid))
    check("cq-refine", "응답 children = 하위 초안 행", rf["children"], len(children), "cross")
    check("cq-refine", "rejected = 하위 CQ가 있는 rejected + dropped", rf["rejected"], with_child + rf["dropped"], "cross",
          f"하위 CQ가 있는 거절 {with_child}, 하위 CQ 수 {len(children)}")
    check("cq-refine", "하위 초안의 부모는 모두 reject 검토", sum(child_parent.values()),
          sum(n for rid, n in child_parent.items() if rid in rejected_ids), "cross")
    # reviewer chain: a draft rejected by one checker is not seen by the next
    by_rev = defaultdict(Counter)
    for r in reviews:
        by_rev[r["reviewer"]][r["action"]] += 1
    order = sorted(by_rev, key=lambda k: -sum(by_rev[k].values()))
    for a, b in zip(order, order[1:]):
        check("cq-refine", f"{b} 검사 수 = {a} 검사 수 − {a} reject", sum(by_rev[b].values()),
              sum(by_rev[a].values()) - by_rev[a]["reject"], "cross")
    check("cq-refine", f"{order[0]} 검사 수 = 전체 초안", sum(by_rev[order[0]].values()), len(drafts), "cross")

    # CQ promote
    products = rows(d, "cq_product")
    rejected_drafts = {r["draft_id"] for r in reviews if r["action"] == "reject"}
    check("cq-promote", "cq_product = 전체 초안 − 거절된 초안", len(products), len(drafts) - len(rejected_drafts), "cross")

    # triple map / review / promote
    tdraft = rows(d, "triple_draft")
    treview = rows(d, "triple_review")
    tproduct = rows(d, "triple_product")
    unmapped = rows(d, "paragraph_unmapped")
    tm = resp["triple-map"]
    check("triple-map", "응답 triples = triple_draft 행", tm["triples"], len(tdraft), "cross")
    with_t = {t["paragraph_id"] for t in tdraft}
    only_u = {u["paragraph_id"] for u in unmapped} - with_t
    none = len(pids - with_t - only_u) - tm["failed"]
    check("triple-map", "문단 = 트리플 문단 + unmapped만 있는 문단 + 실패 + 빈 문단", tm["paragraphs"],
          len(with_t) + len(only_u) + tm["failed"] + max(none, 0), "cross",
          f"unmapped만 {len(only_u)}, 둘 다 없음 {max(none, 0)}, unmapped 구간 {len(unmapped)}")
    ta = Counter(r["action"] for r in treview)
    tr = resp["triple-review"]
    check("triple-review", "triple_draft = accept + reject (행) + 실패 (응답)", len(tdraft),
          ta["accept"] + ta["reject"] + tr.get("failed", 0), "cross",
          f"검토 실패로 최종 트리플에서 빠진 초안 {tr['failed']}" if tr.get("failed") else "")
    check("triple-review", "응답 accept/reject = 행", (tr["accepted"], tr["rejected"]), (ta["accept"], ta["reject"]), "cross")
    check("triple-promote", "triple_product = accept 검토", len(tproduct), ta["accept"], "cross")
    check("triple-promote", "응답 triples = triple_product 행", resp["triple-promote"]["triples"], len(tproduct), "cross")

    # concept stages
    csrc = rows(d, "concept_triple_source")
    ctrip = rows(d, "concept_triple")
    ckind = rows(d, "concept_triple_kind")
    cs = resp["concept-support"]
    supported = {s["triple_id"] for s in csrc}
    check("concept-support", "응답 triples = 지지된 트리플(concept_triple_source의 triple)", cs["triples"], len(supported), "cross")
    check("concept-support", "triple_product = 지지된 트리플 + 지지 없음", len(tproduct),
          len(supported) + len({t["triple_id"] for t in tproduct} - supported), "struct",
          f"지지 없음으로 개념 단계에 안 간 트리플 {len({t['triple_id'] for t in tproduct} - supported)}")
    sel = Counter(s["round"] for s in rows(d, "concept_selection"))
    for stage, rnd in (("concept-support", "source"), ("concept-verify", "concept")):
        st = resp[stage]
        check(stage, f"concept_selection({rnd}) 행 = 응답 calls (실패한 CQ는 빈 행)", sel[rnd], st["calls"], "cross",
              f"판정 실패로 빈 행이 된 CQ {st['failed']}" if st.get("failed") else "")
    tp_para = {t["triple_id"]: t["paragraph_id"] for t in tproduct}
    sup_paras = {tp_para[t] for t in supported if t in tp_para}
    worded = {w["paragraph_id"] for w in rows(d, "concept_paragraph_word")} & sup_paras
    lx = resp["concept-lexicon"]
    empty_lx = len(sup_paras - worded) - lx["failed"]
    check("concept-lexicon", "응답 calls = 지지된 트리플이 나온 문단", lx["calls"], len(sup_paras), "cross")
    check("concept-lexicon", "지지된 트리플 문단 = 단어가 나온 문단 + 실패 + 빈 결과", len(sup_paras),
          len(worded) + lx["failed"] + max(empty_lx, 0), "cross",
          f"단어 추출 실패로 어휘에서 빠진 문단 {lx['failed']}" if lx["failed"] else "")
    check("concept-kind", "응답 labeled = concept_triple_kind 행", resp["concept-kind"]["labeled"], len(ckind), "cross")
    kk = Counter(k["kind"] for k in ckind)
    ck = resp["concept-kind"]
    check("concept-kind", "labeled = intensional + extensional + other", ck["labeled"],
          ck["intensional"] + ck["extensional"] + ck["other"], "struct")
    check("concept-kind", "응답 종류별 = 행 종류별", (ck["intensional"], ck["extensional"], ck["other"]),
          (kk["intensional"], kk["extensional"], kk["other"]), "cross")
    check("concept-prefer", "응답 concept_triples = concept_triple 행", resp["concept-prefer"]["concept_triples"], len(ctrip), "cross")
    ct_ids = {c["concept_triple_id"] for c in ctrip}
    check("concept-prefer", "출처 링크의 concept triple은 모두 concept_triple에 있음", len({s['concept_triple_id'] for s in csrc}),
          len({s['concept_triple_id'] for s in csrc} & ct_ids), "cross",
          f"출처 {len(csrc)}개가 이름 통일 후 {len(ctrip)}개로 합쳐짐")
    clusters = rows(d, "concept_cluster")
    terms = [c for c in clusters if c["kind"] == "term"]
    ccl = resp["concept-cluster"]
    check("concept-cluster", "응답 terms/predicates = 클러스터 행", (ccl["terms"], ccl["predicates"]),
          (len(terms), sum(c["kind"] == "predicate" for c in clusters)), "cross")
    check("concept-cluster", "응답 gray_pairs = concept_gray_pair 행", ccl["gray_pairs"], len(rows(d, "concept_gray_pair")), "cross")
    cck = rows(d, "concept_cluster_kind")
    kc = Counter(c["kind"] for c in cck)
    cl = resp["concept-classify"]
    check("concept-classify", "term 클러스터 = class + individual + value (행)", len(terms),
          kc["class"] + kc["individual"] + kc["value"], "cross")
    check("concept-classify", "응답 종류별 = 행 종류별", (cl["classes"], cl["individuals"], cl["values"]),
          (kc["class"], kc["individual"], kc["value"]), "cross")

    # tbox draft / promote
    ent_d, prop_d, edge_d = rows(d, "onto_entity_draft"), rows(d, "onto_property_draft"), rows(d, "onto_edge_draft")
    td = resp["tbox-draft"]
    check("tbox-draft", "class + individual 클러스터 = onto_entity_draft", kc["class"] + kc["individual"], len(ent_d), "cross")
    asserts = sum(e["relation"] == "asserts" for e in edge_d)
    sub = sum(e["relation"] == "subclass_of" for e in edge_d)
    check("tbox-draft", "concept_triple = asserts 엣지 + 값 주어 트리플", len(ctrip), asserts + td["value_subject_triples"], "cross",
          f"subclass_of 엣지 {sub}개는 kind 쌍에서 따로 나옴")
    check("tbox-draft", "응답 entities/properties/edges = 초안 행", (td["entities"], td["properties"], td["edges"]),
          (len(ent_d), len(prop_d), len(edge_d)), "cross")
    for t in ("entity", "property", "edge"):
        check("tbox-promote", f"onto_{t}_draft = onto_{t}", len(rows(d, f"onto_{t}_draft")), len(rows(d, f"onto_{t}")), "cross")
    tp = resp["tbox-promote"]
    check("tbox-promote", "응답 = 스냅샷 행", (tp["entities"], tp["properties"], tp["edges"]),
          (len(rows(d, "onto_entity")), len(rows(d, "onto_property")), len(rows(d, "onto_edge"))), "cross")

    unit_key = {"cq-generate": "paragraphs", "triple-map": "paragraphs"}
    failures = {k: {"failed": v["failed"], "units": v.get(unit_key.get(k, "calls")) or v.get("calls")}
                for k, v in resp.items() if isinstance(v, dict) and v.get("failed")}
    if "triple-review" in failures:
        failures["triple-review"]["units"] = len(tdraft)
    out.append({"stage": "_failures", "identity": "단계별 단위 실패", "left": failures, "right": None, "ok": None, "kind": "info", "note": ""})
    return out


def main() -> None:
    import argparse
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=RUNS / "index.tsv")
    ap.add_argument("--tag", default="", help="writes metrics_<tag>.json / summary_<tag>.md instead")
    a = ap.parse_args()
    RUNS = a.index.resolve().parent
    sfx = f"_{a.tag}" if a.tag else ""
    with open(a.index, encoding="utf-8") as f:
        index = [r for r in csv.DictReader(f, delimiter="\t") if r["status"] == "done"]
    result = {}
    for r in index:
        result[f"{r['slug']}-r{r['run']}"] = run_identities(r["document_id"])
    OUT.mkdir(exist_ok=True)
    (OUT / f"metrics{sfx}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    names = list(result)
    ids = [(x["stage"], x["identity"], x["kind"]) for x in result[names[0]] if x["kind"] != "info"]
    lines = ["| 단계 | 항등식 | 종류 | 통과 | 실패한 실행 |", "|---|---|---|---|---|"]
    for i, (stage, name, kind) in enumerate(ids):
        bad = [n for n in names if not result[n][i]["ok"]]
        lines.append(f"| {stage} | {name} | {kind} | {len(names) - len(bad)}/{len(names)} | {', '.join(bad) or '–'} |")
    notes = defaultdict(list)
    for n in names:
        for x in result[n]:
            if x["note"]:
                notes[x["identity"]].append(f"{n}: {x['note']}")
            if x["kind"] == "info":
                notes["단위 실패"].append(f"{n}: {x['left']}")
    md = "\n".join(lines) + "\n\n" + "\n".join(f"- **{k}**\n  - " + "\n  - ".join(v) for k, v in notes.items())
    (OUT / f"summary{sfx}.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
