import threading
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from uuid import UUID

import pytest
from rdflib import OWL, RDF, Graph, URIRef
from tbox_samples import SAMPLE

from tboxcraft.graphs import render_graphs
from tboxcraft.models import Pitfall, TboxGraphs, VerifyTools
from tboxcraft.verify import (
    check_consistency,
    oops_request,
    parse_pitfalls,
    punned_iris,
    scan_oops,
    verify_graphs,
)

FLEET = "http://example.org/fleet/"
VEHICLE = URIRef(f"{FLEET}vehicle")
CARRIES = URIRef(f"{FLEET}carries")
# An OOPS! answer for an ontology whose properties have no domain or range, as the service sends it.
OOPS_RESPONSE = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:oops="http://www.oeg-upm.net/oops#">
  <oops:pitfall rdf:about="http://www.oeg-upm.net/oops/P11">
    <oops:hasCode>P11</oops:hasCode>
    <oops:hasName>Missing domain or range in properties</oops:hasName>
    <oops:hasImportanceLevel>Important</oops:hasImportanceLevel>
    <oops:hasNumberAffectedElements rdf:datatype="http://www.w3.org/2001/XMLSchema#int">3</oops:hasNumberAffectedElements>
  </oops:pitfall>
  <oops:pitfall rdf:about="http://www.oeg-upm.net/oops/P08">
    <oops:hasCode>P08</oops:hasCode>
    <oops:hasName>Missing annotations</oops:hasName>
    <oops:hasImportanceLevel>Minor</oops:hasImportanceLevel>
  </oops:pitfall>
</rdf:RDF>
"""


class ReasonHandler(BaseHTTPRequestHandler):
    """Answers as the HermiT service does: inconsistent under /inconsistent, else consistent."""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        inconsistent = self.path.startswith("/inconsistent/")
        body = b'{"consistent": false}' if inconsistent else b'{"consistent": true}'
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def hermit() -> Iterator[str]:
    """The address of a local stand-in for the HermiT service, on a free port."""
    server = HTTPServer(("127.0.0.1", 0), ReasonHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_punned_iris_list_a_class_that_is_also_a_property() -> None:
    graph = Graph()
    graph.add((VEHICLE, RDF.type, OWL.Class))
    graph.add((VEHICLE, RDF.type, OWL.ObjectProperty))
    graph.add((CARRIES, RDF.type, OWL.ObjectProperty))
    graph.add((CARRIES, RDF.type, OWL.DatatypeProperty))
    assert punned_iris(graph) == [str(CARRIES), str(VEHICLE)], f"{punned_iris(graph)}"


def test_punned_iris_allow_a_class_that_is_also_an_individual() -> None:
    graph = Graph()
    graph.add((VEHICLE, RDF.type, OWL.Class))
    graph.add((VEHICLE, RDF.type, OWL.NamedIndividual))
    assert punned_iris(graph) == [], f"punned were {punned_iris(graph)}"


def test_verify_graphs_passes_a_draft_without_hermit_or_oops() -> None:
    result = verify_graphs(render_graphs(SAMPLE), VerifyTools(hermit_endpoint="", oops_endpoint=""))
    flags = (result.passed, result.syntax_ok, result.punning_ok, result.consistent)
    assert flags == (True, True, True, None), f"result was {result}"
    report = result.report
    assert report.reasoner_note == "no HermiT endpoint is configured", f"report was {report}"
    assert report.oops_note == "no OOPS! endpoint is configured", f"report was {report}"


def test_verify_graphs_fails_on_turtle_that_does_not_parse() -> None:
    graphs = render_graphs(SAMPLE)
    broken = graphs.model_copy(update={"abox_ttl": graphs.abox_ttl + "\nod:dangling a ."})
    result = verify_graphs(broken, VerifyTools(hermit_endpoint="", oops_endpoint=""))
    assert (result.passed, result.syntax_ok) == (False, False), f"result was {result}"
    assert result.report.syntax_error, "the parse error was not recorded"


def test_verify_graphs_fails_on_punning_before_the_reasoner() -> None:
    graph = Graph()
    graph.add((VEHICLE, RDF.type, OWL.Class))
    graph.add((VEHICLE, RDF.type, OWL.DatatypeProperty))
    graphs = TboxGraphs(
        tbox_ttl=graph.serialize(format="turtle"), abox_ttl="", prov_ttl="", derived_ttl=""
    )
    result = verify_graphs(graphs, VerifyTools(hermit_endpoint="", oops_endpoint=""))
    flags = (result.passed, result.syntax_ok, result.punning_ok, result.consistent)
    assert flags == (False, True, False, None), f"result was {result}"
    assert result.report.punned == [str(VEHICLE)], f"report was {result.report}"
    assert result.report.reasoner_note == "", "the reasoner ran on a punned ontology"


def test_verify_graphs_fails_when_the_hermit_request_fails() -> None:
    # A file URL fails inside urllib without any network.
    tools = VerifyTools(hermit_endpoint="file:///nonexistent/hermit", oops_endpoint="")
    result = verify_graphs(render_graphs(SAMPLE), tools)
    assert (result.passed, result.consistent) == (False, None), f"result was {result}"
    note = result.report.reasoner_note
    assert note.startswith("URLError: "), f"note was {note}"


def test_verify_graphs_notes_an_endpoint_without_a_scheme() -> None:
    # A bare host name is a request that urllib cannot even build.
    tools = VerifyTools(hermit_endpoint="hermit", oops_endpoint="")
    result = verify_graphs(render_graphs(SAMPLE), tools)
    assert (result.passed, result.consistent) == (False, None), f"result was {result}"
    note = result.report.reasoner_note
    assert note.startswith("ValueError: "), f"note was {note}"


def test_check_consistency_skips_without_an_endpoint() -> None:
    result = check_consistency(Graph(), "")
    expected = (None, True, "no HermiT endpoint is configured")
    assert (result.consistent, result.skipped, result.note) == expected, f"result was {result}"


def test_check_consistency_reads_a_consistent_answer(hermit: str) -> None:
    graphs = render_graphs(SAMPLE)
    graph = Graph().parse(data=graphs.tbox_ttl, format="turtle")
    graph.parse(data=graphs.abox_ttl, format="turtle")
    result = check_consistency(graph, hermit)
    assert (result.consistent, result.skipped) == (True, False), f"result was {result}"


def test_check_consistency_reads_an_inconsistent_answer(hermit: str) -> None:
    result = check_consistency(Graph(), f"{hermit}/inconsistent")
    assert (result.consistent, result.skipped) == (False, False), f"result was {result}"


def test_oops_request_wraps_the_ontology_in_cdata() -> None:
    body = oops_request("<rdf:RDF>a]]>b</rdf:RDF>")
    content = "<OntologyContent><![CDATA[<rdf:RDF>a]]]]><![CDATA[>b</rdf:RDF>]]></OntologyContent>"
    assert content in body, f"body was {body}"
    assert "<OutputFormat>RDF/XML</OutputFormat>" in body, f"body was {body}"


def test_parse_pitfalls_reads_code_name_severity_and_count_by_code() -> None:
    pitfalls = parse_pitfalls(OOPS_RESPONSE)
    expected = [
        Pitfall(code="P08", name="Missing annotations", severity="Minor", affected=None),
        Pitfall(
            code="P11",
            name="Missing domain or range in properties",
            severity="Important",
            affected=3,
        ),
    ]
    assert pitfalls == expected, f"pitfalls were {pitfalls}"


def test_scan_oops_skips_without_an_endpoint() -> None:
    result = scan_oops(Graph(), "")
    assert (result.pitfalls, result.note) == ([], "no OOPS! endpoint is configured"), f"{result}"


def test_scan_oops_notes_a_tbox_rdfxml_cannot_write_before_any_request() -> None:
    tbox = Graph()
    # RDF/XML names a property by a suffix that starts with a letter; this IRI has none.
    tbox.add((VEHICLE, URIRef(f"{FLEET}{UUID(int=41)}"), VEHICLE))
    result = scan_oops(tbox, "http://oops.invalid/rest")
    assert result.pitfalls == [], f"result was {result}"
    assert result.note.startswith("ValueError: "), f"note was {result.note}"


def test_scan_oops_notes_a_failed_request() -> None:
    tbox = Graph()
    tbox.add((VEHICLE, CARRIES, VEHICLE))
    # A file URL fails inside urllib without any network.
    result = scan_oops(tbox, "file:///nonexistent/oops")
    assert result.pitfalls == [], f"result was {result}"
    assert result.note.startswith("URLError: "), f"note was {result.note}"
