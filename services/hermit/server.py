"""HTTP wrapper around HermiT through owlready2: POST N-Triples, receive their consistency."""

import tempfile
from http import HTTPStatus
from pathlib import Path

import owlready2
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

app = FastAPI(title="HermiT reasoner")


def is_consistent(ntriples: bytes) -> bool:
    """Runs HermiT on the triples in a world of their own; raises owlready2's Java error."""
    world = owlready2.World()
    with tempfile.TemporaryDirectory() as work:
        ontology = Path(work) / "ontology.nt"
        ontology.write_bytes(ntriples)
        world.get_ontology(ontology.as_uri()).load()
        try:
            owlready2.sync_reasoner_hermit(world, debug=0)
        except owlready2.OwlReadyInconsistentOntologyError:
            return False
    return True


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/reason")
async def reason(request: Request) -> dict[str, bool]:
    ntriples = await request.body()
    try:
        consistent = await run_in_threadpool(is_consistent, ntriples)
    except owlready2.OwlReadyJavaError as error:
        raise HTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, str(error)) from error
    return {"consistent": consistent}
