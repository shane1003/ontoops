"""E5 형식 검증·출처.

덤프(runs/<document_id>/)만 읽는다. 모델을 부르지 않는다.

실행 (experiment/에서):
    uv run --python 3.12 --with rdflib python verify.py

출력: metrics.json, 표준출력에 요약 표.

정의
- 네임스페이스 순수성: tbox/abox/prov.ttl에 나오는 모든 URIRef(주어·술어·목적어)를
  base(실행 base_iri 아래), std(owl·rdf·rdfs·skos·prov·xsd), ns(http://ontoops.local/ns/,
  프로젝트 공용 어휘), other로 나눈다. purity = base / (base + other).
  std와 ns는 분모에서 빼고 개수만 따로 보고한다.
- 출처 폐포: 요소 X가 onto_*_source로 triple_id를 1개 이상 갖고, 그 triple_id가 모두
  triple_product에 있고, 그 paragraph_id가 모두 paragraph에 있으면 완결.
  edge는 relation별로 따로 센다(subclass_of는 트리플이 아니라 개념 계층에서 오므로
  설계상 source가 없다).
- 페이지 추적: 위 사슬로 도달한 문단 중 pages가 비어 있지 않은 비율.
- prov.ttl 일치: 요소별로 DB 사슬의 문단 집합과 prov:wasQuotedFrom 문단 집합을 비교.
  요소는 IRI <base_iri><id>로 찾는다. 추가로 prov:wasDerivedFrom이 해당 문서인지 본다.
  서비스(tboxcraft/graphs.py quoted_paragraphs)는 entity에 한해 트리플 문단에 더해
  어휘 문단(클러스터 멤버 word → concept_word.text → concept_word_source.paragraph_id,
  store.entity_paragraphs)도 넣는다. 그래서 entity는 두 기준으로 비교한다.
  triple: 트리플 사슬만, service: 트리플 사슬 ∪ 어휘 문단(서비스 정의와 같음).
  페이지 추적도 두 기준(트리플 사슬, 어휘 문단 포함)으로 낸다.
- 덤프 TTL 파일과 onto_snapshot의 *_ttl 컬럼이 같은지도 본다.
"""
import collections
import csv
import glob
import json
import os
import sys

import rdflib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(ROOT, "runs")
OUT = HERE

STD = (
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2004/02/skos/core#",
    "http://www.w3.org/ns/prov#",
    "http://www.w3.org/2001/XMLSchema#",
)
NS = "http://ontoops.local/ns/"
PROV = rdflib.Namespace("http://www.w3.org/ns/prov#")


def rows(d, t):
    p = os.path.join(d, t + ".jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def ratio(a, b):
    return None if b == 0 else a / b


def run_one(slug, r, doc):
    d = os.path.join(RUNS, doc)
    out = {"slug": slug, "run": r, "document_id": doc}

    # 1. 검증 결과
    ver = rows(d, "onto_verification")
    v = ver[-1] if ver else {}
    rep = json.loads(v.get("report") or "{}")
    pits = rep.get("pitfalls") or []
    sev = collections.Counter()
    kind = collections.Counter()
    for p in pits:
        if isinstance(p, dict):
            sev[str(p.get("importance") or p.get("severity") or "?")] += 1
            kind[str(p.get("code") or p.get("name") or p.get("title") or "?")] += 1
        else:
            kind[str(p)] += 1
    out["verification"] = {
        "rows": len(ver),
        "passed": v.get("passed"),
        "syntax_ok": v.get("syntax_ok"),
        "punning_ok": v.get("punning_ok"),
        "consistent": v.get("consistent"),
        "reasoner_note": rep.get("reasoner_note"),
        "oops_note": rep.get("oops_note"),
        "syntax_error": rep.get("syntax_error"),
        "punned": rep.get("punned"),
        "pitfalls": len(pits),
        "pitfall_severity": dict(sev),
        "pitfall_kind": dict(kind.most_common()),
    }

    # 2. 네임스페이스 순수성
    snap = rows(d, "onto_snapshot")[-1]
    base = snap["base_iri"]
    sid = snap["snapshot_id"]
    ns_out = {"base_iri": base}
    graphs = {}
    for part in ("tbox", "abox", "prov"):
        path = os.path.join(d, f"{sid}.{part}.ttl")
        text = open(path).read()
        g = rdflib.Graph().parse(data=text, format="turtle")
        graphs[part] = g
        iris = set()
        for t in g:
            for x in t:
                if isinstance(x, rdflib.URIRef):
                    iris.add(str(x))
        c = collections.Counter()
        others = []
        for i in iris:
            if i.startswith(base):
                c["base"] += 1
            elif i.startswith(STD):
                c["std"] += 1
            elif i.startswith(NS):
                c["ns"] += 1
            else:
                c["other"] += 1
                others.append(i)
        ns_out[part] = {
            "iris": len(iris),
            **{k: c[k] for k in ("base", "std", "ns", "other")},
            "purity": ratio(c["base"], c["base"] + c["other"]),
            "other_examples": sorted(others)[:5],
            "file_matches_snapshot": text.strip() == (snap.get(part + "_ttl") or "").strip(),
        }
    out["namespace"] = ns_out

    # 3. 출처 폐포와 페이지 추적
    tp = {t["triple_id"]: t for t in rows(d, "triple_product")}
    para = {p["paragraph_id"]: p for p in rows(d, "paragraph")}
    elems = {
        "entity": ([e["entity_id"] for e in rows(d, "onto_entity")], "onto_entity_source", "entity_id", None),
        "property": ([p["property_id"] for p in rows(d, "onto_property")], "onto_property_source", "property_id", None),
    }
    edges = rows(d, "onto_edge")
    rel_of = {e["edge_id"]: e["relation"] for e in edges}
    src = {}
    for name, key in (("entity", "entity_id"), ("property", "property_id"), ("edge", "edge_id")):
        m = collections.defaultdict(set)
        for s in rows(d, f"onto_{name}_source"):
            m[s[key]].add(s["triple_id"])
        src[name] = m

    def chain(name, ids):
        res = {"n": len(ids), "complete": 0, "no_source": 0, "dangling_triple": 0, "dangling_paragraph": 0}
        db_paras = {}
        for i in ids:
            ts = src[name].get(i, set())
            if not ts:
                res["no_source"] += 1
                db_paras[i] = set()
                continue
            if any(t not in tp for t in ts):
                res["dangling_triple"] += 1
                db_paras[i] = {tp[t]["paragraph_id"] for t in ts if t in tp}
                continue
            ps = {tp[t]["paragraph_id"] for t in ts}
            db_paras[i] = ps
            if any(p not in para for p in ps):
                res["dangling_paragraph"] += 1
                continue
            res["complete"] += 1
        res["closure"] = ratio(res["complete"], res["n"])
        return res, db_paras

    prov_out = {}
    db_all = {}
    for name in ("entity", "property"):
        prov_out[name], db_all[name] = chain(name, elems[name][0])
    by_rel = collections.defaultdict(list)
    for e in edges:
        by_rel[e["relation"]].append(e["edge_id"])
    db_all["edge"] = {}
    for rel, ids in sorted(by_rel.items()):
        prov_out[f"edge:{rel}"], dp = chain("edge", ids)
        db_all["edge"].update(dp)
    reached = set()
    for name in db_all:
        for ps in db_all[name].values():
            reached |= {p for p in ps if p in para}
    with_pages = sum(1 for p in reached if para[p].get("pages"))
    out["provenance"] = prov_out
    # 어휘 문단 (store.entity_paragraphs와 같은 조인)
    word_ids = collections.defaultdict(set)
    for w in rows(d, "concept_word"):
        word_ids[w["text"]].add(w["word_id"])
    wsrc = collections.defaultdict(set)
    for ws in rows(d, "concept_word_source"):
        wsrc[ws["word_id"]].add(ws["paragraph_id"])
    members = collections.defaultdict(set)
    for m in rows(d, "concept_cluster_member"):
        members[m["cluster_id"]].add(m["word"])
    lex = {}
    for e in rows(d, "onto_entity"):
        ps = set()
        for w in members.get(e["cluster_id"], ()):
            for wid in word_ids.get(w, ()):
                ps |= wsrc[wid]
        lex[e["entity_id"]] = ps
    reached_lex = reached | {p for ps in lex.values() for p in ps if p in para}
    lex_missing_para = sum(1 for ps in lex.values() for p in ps if p not in para)
    with_pages_lex = sum(1 for p in reached_lex if para[p].get("pages"))
    out["page_trace"] = {
        "reached_paragraphs": len(reached),
        "with_pages": with_pages,
        "ratio": ratio(with_pages, len(reached)),
        "reached_with_lexicon": len(reached_lex),
        "with_pages_lexicon": with_pages_lex,
        "ratio_lexicon": ratio(with_pages_lex, len(reached_lex)),
        "lexicon_dangling_paragraph": lex_missing_para,
        "paragraphs_total": len(para),
    }
    service = {"entity": {i: db_all["entity"][i] | lex.get(i, set()) for i in db_all["entity"]}}

    # 4. prov.ttl 일치
    g = graphs["prov"]
    doc_iri = rdflib.URIRef(base + doc)
    cmp = {}
    examples = []
    for name, table in (("entity", db_all["entity"]), ("entity_service", service["entity"]),
                        ("property", db_all["property"]), ("edge", db_all["edge"])):
        c = collections.Counter()
        for i, dbp in table.items():
            node = rdflib.URIRef(base + i)
            pv = {str(o)[len(base):] for o in g.objects(node, PROV.wasQuotedFrom)}
            in_graph = (node, None, None) in g
            derived = set(g.objects(node, PROV.wasDerivedFrom))
            if not in_graph:
                c["missing_in_prov"] += 1
                if len(examples) < 5:
                    examples.append({"kind": name, "id": i, "issue": "missing_in_prov"})
                continue
            if pv == dbp:
                c["match"] += 1
            else:
                c["mismatch"] += 1
                if len(examples) < 5 and name != "entity":
                    examples.append({
                        "kind": name, "id": i,
                        "relation": rel_of.get(i),
                        "db_only": sorted(dbp - pv), "prov_only": sorted(pv - dbp),
                    })
            if derived and derived != {doc_iri}:
                c["derived_wrong_doc"] += 1
            if not derived:
                c["no_derived"] += 1
        cmp[name] = dict(c)
    # prov에 있지만 DB에 없는 요소
    known = {base + i for n in db_all for i in db_all[n]}
    extra = 0
    for s in set(g.subjects(PROV.wasQuotedFrom, None)):
        if str(s) not in known:
            extra += 1
    cmp["prov_only_elements"] = extra
    cmp["examples"] = examples
    out["prov_match"] = cmp
    return out


def main():
    with open(os.path.join(RUNS, "index.tsv")) as f:
        idx = list(csv.DictReader(f, delimiter="\t"))
    results = [run_one(x["slug"], x["run"], x["document_id"]) for x in idx]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    def f3(x):
        return "-" if x is None else f"{x:.3f}"

    hdr = ["run", "passed", "syn", "pun", "cons", "pit", "ns_tbox", "ns_abox", "ns_prov",
           "ent", "prop", "asserts", "subcls", "pages", "pages_lex", "ent_mis_triple", "prov_mis_service", "prov_missing"]
    print("\t".join(hdr))
    for r in results:
        v, n, p, pm = r["verification"], r["namespace"], r["provenance"], r["prov_match"]
        mis = pm["entity"].get("mismatch", 0)
        mis_s = sum(pm[k].get("mismatch", 0) for k in ("entity_service", "property", "edge"))
        miss = sum(pm[k].get("missing_in_prov", 0) for k in ("entity_service", "property", "edge"))
        print("\t".join(str(x) for x in [
            f"{r['slug']}-r{r['run']}", v["passed"], v["syntax_ok"], v["punning_ok"], v["consistent"], v["pitfalls"],
            f3(n["tbox"]["purity"]), f3(n["abox"]["purity"]), f3(n["prov"]["purity"]),
            f3(p["entity"]["closure"]), f3(p["property"]["closure"]),
            f3(p.get("edge:asserts", {}).get("closure")),
            f"{p.get('edge:subclass_of', {}).get('complete', 0)}/{p.get('edge:subclass_of', {}).get('n', 0)}",
            f3(r["page_trace"]["ratio"]), f3(r["page_trace"]["ratio_lexicon"]), mis, mis_s, miss,
        ]))


if __name__ == "__main__":
    sys.exit(main())
