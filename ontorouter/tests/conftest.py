from pathlib import Path

import pytest

from ontorouter.routing import Options, Router
from ontorouter.store import TtlStore, files_under

PREFIXES = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""
SEN_TBOX = """@prefix od: <http://ontoops.local/sen/r0/> .
od:a1 a owl:Class ; skos:prefLabel "grace period" ; skos:altLabel "grace-term" .
od:a2 a owl:Class ; skos:prefLabel "grace periodic" .
od:p1 a owl:ObjectProperty ; skos:prefLabel "pay to" ; skos:hiddenLabel "paid to" .
od:d1 a owl:DatatypeProperty ; skos:prefLabel "lapse" .
od:x1 skos:prefLabel "untyped" .
"""
SEN_ABOX = """@prefix od: <http://ontoops.local/sen/r0/> .
od:i1 a owl:NamedIndividual ; skos:prefLabel "Eleanor B. Raynor" .
"""
EQUI_TBOX = """@prefix od: <http://ontoops.local/equi/r0/> .
od:b1 a owl:Class ; skos:prefLabel "Grace Period" .
od:b2 a owl:Class ; skos:altLabel "pay-to" .
"""


@pytest.fixture
def ttl_dir(tmp_path: Path) -> Path:
    files = {
        "sen/x.tbox.ttl": SEN_TBOX,
        "sen/x.abox.ttl": SEN_ABOX,
        "sen/x.prov.ttl": "not turtle: provenance is never read",
        "equi/y.tbox.ttl": EQUI_TBOX,
        "_archive/sen/x.tbox.ttl": SEN_TBOX.replace("grace period", "archived"),
    }
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body if name.endswith("prov.ttl") else PREFIXES + body)
    return tmp_path


@pytest.fixture
def router(ttl_dir: Path) -> Router:
    return Router(TtlStore(files_under(ttl_dir)), Options())
