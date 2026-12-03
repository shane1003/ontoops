import itertools
import urllib.request
from collections import Counter
from http.client import HTTPException
from xml.sax import SAXException

from rdflib import OWL, RDF, Graph, Namespace
from rdflib.exceptions import ParserError
from rdflib.plugins.parsers.notation3 import BadSyntax

from tboxcraft.config import HERMIT_TIMEOUT_SECONDS, OOPS_TIMEOUT_SECONDS
from tboxcraft.models import (
    HermitAnswer,
    OopsResult,
    Pitfall,
    ReasonerResult,
    TboxGraphs,
    Verification,
    VerificationReport,
    VerifyTools,
)


def punned_iris(graph: Graph) -> list[str]:
    """Lists the IRIs typed as more than one of class, object property and datatype property.

    Note:
        A class that is also an individual is allowed punning in OWL 2 DL and is not listed.
    """
    kinds = (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
    counts = Counter(
        itertools.chain.from_iterable(graph.subjects(RDF.type, kind) for kind in kinds)
    )
    return sorted(str(subject) for subject, count in counts.items() if count > 1)


def check_consistency(graph: Graph, endpoint: str) -> ReasonerResult:
    """Asks the HermiT service whether the graph is consistent; never raises for the service.

    Returns:
        consistent True or False as the service answered; skipped when no endpoint is
        configured; consistent None with the reason in note when the request, the service or
        its answer failed.

    Note:
        The graph goes as N-Triples, which the service loads as is.
    """
    if not endpoint:
        return ReasonerResult(
            consistent=None, skipped=True, note="no HermiT endpoint is configured"
        )
    try:
        request = urllib.request.Request(
            f"{endpoint}/api/v1/reason",
            data=graph.serialize(format="nt", encoding="utf-8"),
            headers={"Content-Type": "application/n-triples"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=HERMIT_TIMEOUT_SECONDS) as response:
            answer = HermitAnswer.model_validate_json(response.read())
    except (OSError, HTTPException, ValueError) as error:
        return ReasonerResult(
            consistent=None, skipped=False, note=f"{type(error).__name__}: {error}"
        )
    return ReasonerResult(consistent=answer.consistent, skipped=False, note="")


def oops_request(rdfxml: str) -> str:
    """Wraps an RDF/XML ontology in the OOPS! request envelope, asking for RDF/XML back."""
    # CDATA cannot hold "]]>", so it is split across two CDATA sections.
    content = rdfxml.replace("]]>", "]]]]><![CDATA[>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<OOPSRequest>\n"
        "  <OntologyURI></OntologyURI>\n"
        f"  <OntologyContent><![CDATA[{content}]]></OntologyContent>\n"
        "  <Pitfalls></Pitfalls>\n"
        "  <OutputFormat>RDF/XML</OutputFormat>\n"
        "</OOPSRequest>"
    )


def parse_pitfalls(response: str) -> list[Pitfall]:
    """Reads the pitfalls of an OOPS! RDF/XML response.

    Returns:
        One pitfall per subject with a code, by code; severity is kept as OOPS! wrote it.
    """
    oops = Namespace("http://www.oeg-upm.net/oops#")
    graph = Graph().parse(data=response, format="xml")
    pitfalls = []
    for subject in set(graph.subjects(oops.hasCode, None)):
        affected = graph.value(subject, oops.hasNumberAffectedElements)
        pitfalls.append(
            Pitfall(
                code=str(graph.value(subject, oops.hasCode)).strip(),
                name=str(graph.value(subject, oops.hasName) or "").strip(),
                severity=str(graph.value(subject, oops.hasImportanceLevel) or "").strip(),
                affected=int(str(affected)) if affected is not None else None,
            )
        )
    return sorted(pitfalls, key=lambda pitfall: pitfall.code)


def scan_oops(tbox: Graph, endpoint: str) -> OopsResult:
    """Posts the TBox to OOPS! as RDF/XML and reads its pitfalls; never raises for the service.

    Returns:
        The pitfalls, or none and the reason: no endpoint, a TBox RDF/XML cannot write (a
        property IRI with no letter after the base), or a failed request or parse.
    """
    if not endpoint:
        return OopsResult(pitfalls=[], note="no OOPS! endpoint is configured")
    try:
        body = oops_request(tbox.serialize(format="xml")).encode("utf-8")
        request = urllib.request.Request(
            endpoint, data=body, headers={"Content-Type": "application/xml"}, method="POST"
        )
        with urllib.request.urlopen(request, timeout=OOPS_TIMEOUT_SECONDS) as response:
            pitfalls = parse_pitfalls(response.read().decode("utf-8"))
    except (ValueError, OSError, HTTPException, SAXException, ParserError) as error:
        return OopsResult(pitfalls=[], note=f"{type(error).__name__}: {error}")
    return OopsResult(pitfalls=pitfalls, note="")


def verify_graphs(graphs: TboxGraphs, tools: VerifyTools) -> Verification:
    """Checks syntax, then punning, then consistency, then OOPS! pitfalls.

    Returns:
        passed when the four Turtle texts parse, no IRI is punned across class and property, and
        HermiT found the TBox and ABox together consistent or was skipped for want of an
        endpoint. A
        failed check ends the run; OOPS! pitfalls never fail it.
    """
    ontology = Graph()
    try:
        ontology.parse(data=graphs.tbox_ttl, format="turtle")
        ontology.parse(data=graphs.abox_ttl, format="turtle")
        Graph().parse(data=graphs.prov_ttl, format="turtle")
        Graph().parse(data=graphs.derived_ttl, format="turtle")
    except BadSyntax as error:
        report = VerificationReport(
            syntax_error=str(error), punned=[], reasoner_note="", oops_note="", pitfalls=[]
        )
        return Verification(
            passed=False, syntax_ok=False, punning_ok=False, consistent=None, report=report
        )
    punned = punned_iris(ontology)
    if punned:
        report = VerificationReport(
            syntax_error="", punned=punned, reasoner_note="", oops_note="", pitfalls=[]
        )
        return Verification(
            passed=False, syntax_ok=True, punning_ok=False, consistent=None, report=report
        )
    reasoner = check_consistency(ontology, tools.hermit_endpoint)
    oops = scan_oops(Graph().parse(data=graphs.tbox_ttl, format="turtle"), tools.oops_endpoint)
    report = VerificationReport(
        syntax_error="",
        punned=[],
        reasoner_note=reasoner.note,
        oops_note=oops.note,
        pitfalls=oops.pitfalls,
    )
    return Verification(
        passed=bool(reasoner.consistent or reasoner.skipped),
        syntax_ok=True,
        punning_ok=True,
        consistent=reasoner.consistent,
        report=report,
    )
