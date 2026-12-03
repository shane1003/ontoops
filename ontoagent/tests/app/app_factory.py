import uuid
from uuid import UUID

from fake_models import WordEmbedder, keyed_chat
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import AppSettings
from app.models import (
    ClusterBatch,
    ClusterKindRow,
    ConceptTripleBatch,
    LexiconBatch,
    TripleDefinition,
)
from app.services import Services
from app.store import Store
from conceptualizer.lexicon import align_slots, reduce_words
from conceptualizer.models import (
    ClusterKind,
    ListedTriple,
    ListedWord,
    MergedTriple,
    SourcedWord,
    WordCluster,
    WordClusters,
    WordCount,
)
from terminologizer.models import Triple, Triples

HEADING_PATH = ["Chapter 2 Functional Tactics", "Defensive Zones"]
PAGES = [1]
SECURITY_ZONE = Triple(subject="security zone", predicate="be", object="geographical area")
MAIN_BATTLE_AREA = Triple(subject="main battle area", predicate="extend from", object="FEBA")
SOURCE_TEXT = (
    "The security zone is a geographical area. The main battle area extends from the FEBA."
)
# Joins the subject of one sentence to the verb of the other, so the paragraph does not state it.
MISATTACHED = Triple(subject="security zone", predicate="extend from", object="FEBA")


def document_with(store: Store, texts: tuple[str, ...]) -> UUID:
    """Adds paragraphs numbered from zero under HEADING_PATH to a new document id."""
    document_id = uuid.uuid4()
    with store.connection() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO paragraph (document_id, seq, heading_path, pages, text) "
            "VALUES (%s, %s, %s::text[], %s::int[], %s)",
            [(document_id, seq, HEADING_PATH, PAGES, text) for seq, text in enumerate(texts)],
        )
    return document_id


def services_with(store: Store, chat: BaseChatModel) -> Services:
    return Services(store=store, chat=chat, embedder=WordEmbedder({}))


def embedding_services(store: Store, embedder: Embeddings) -> Services:
    return Services(store=store, chat=keyed_chat({}), embedder=embedder)


def document_with_drafts(store: Store, triples: list[Triple]) -> UUID:
    """Adds one paragraph holding SOURCE_TEXT and stores the triples as its drafts."""
    document_id = document_with(store, (SOURCE_TEXT,))
    store.add_drafts(store.paragraphs(document_id)[0].paragraph_id, Triples(triples=triples))
    return document_id


class CqText(BaseModel):
    question: str
    answer: str


class ParagraphContent(BaseModel):
    text: str
    triples: list[Triple]
    cqs: list[CqText]


PURPOSE_TEXT = "Commanders conduct planning to envision a desired future."
ROLE_TEXT = "The commander conducts planning with the staff."
CONDUCTS = Triple(subject="Commanders", predicate="conduct", object="planning")
ENVISIONS = Triple(subject="Commanders", predicate="envision", object="desired future")
COMMANDER_CONDUCTS = Triple(subject="commander", predicate="conduct", object="planning")
STAFF_ASSISTS = Triple(subject="staff", predicate="assist", object="commander")
PURPOSE_CQ = CqText(
    question="Why do commanders conduct planning?", answer="To envision a desired future."
)
ROLE_CQ = CqText(question="Who conducts planning with the staff?", answer="The commander.")
PURPOSE = ParagraphContent(text=PURPOSE_TEXT, triples=[CONDUCTS, ENVISIONS], cqs=[PURPOSE_CQ])
ROLE = ParagraphContent(text=ROLE_TEXT, triples=[COMMANDER_CONDUCTS, STAFF_ASSISTS], cqs=[ROLE_CQ])
CONDUCT_DEFINITION = "The subject carries out the object as an activity."
# Commanders and commander share a vector; planning and the conduct definition point elsewhere.
PLANNING_VECTORS = {
    "Commanders": [1.0, 0.0, 0.0],
    "commander": [1.0, 0.0, 0.0],
    "planning": [0.0, 1.0, 0.0],
    CONDUCT_DEFINITION: [0.0, 0.0, 1.0],
}


def document_with_content(store: Store, paragraphs: list[ParagraphContent]) -> UUID:
    """Adds the paragraphs with their triples promoted to products and their CQs."""
    document_id = document_with(store, tuple(item.text for item in paragraphs))
    with store.connection() as conn, conn.cursor() as cursor:
        for row in store.paragraphs(document_id):
            content = paragraphs[row.seq]
            store.add_drafts(row.paragraph_id, Triples(triples=content.triples))
            cursor.executemany(
                "INSERT INTO cq_product (cq_id, paragraph_id, question, answer) "
                "VALUES (%s, %s, %s, %s)",
                [
                    (uuid.uuid4(), row.paragraph_id, item.question, item.answer)
                    for item in content.cqs
                ],
            )
    store.add_products(store.drafts(document_id))
    return document_id


# No HermiT service, so tbox-verify skips the reasoner on every machine.
NO_HERMIT_SETTINGS = AppSettings(hermit_endpoint="", oops_endpoint="")
ROUTE_TEXT = (
    "A wheeled vehicle requires a road. A vehicle carries cargo. Convoy Alpha travels the road "
    "for two kilometers, which exceeds the minimum distance."
)
ROUTE = ParagraphContent(
    text=ROUTE_TEXT,
    triples=[
        Triple(subject="wheeled vehicle", predicate="require", object="road"),
        Triple(subject="vehicle", predicate="carry", object="cargo"),
        Triple(subject="Convoy Alpha", predicate="travel", object="road"),
        Triple(subject="Convoy Alpha", predicate="travel", object="two kilometers"),
        Triple(subject="two kilometers", predicate="exceed", object="minimum distance"),
    ],
    cqs=[],
)
ROUTE_WORDS = [
    ListedWord(text="wheeled vehicle", kind="compound", head="vehicle"),
    ListedWord(text="vehicle", kind="noun"),
    ListedWord(text="road", kind="noun"),
    ListedWord(text="Convoy Alpha", kind="term"),
]
ROUTE_KINDS: dict[str, ClusterKind] = {
    "wheeled vehicle": "class",
    "vehicle": "class",
    "road": "class",
    "cargo": "class",
    "Convoy Alpha": "individual",
    "two kilometers": "value",
    "minimum distance": "value",
}
ROUTE_PREDICATES = ["require", "carry", "travel", "exceed"]
TRAVEL_DEFINITION = "The subject moves along or over the object."


def tbox_services(store: Store) -> Services:
    return Services(store, keyed_chat({}), WordEmbedder({}), NO_HERMIT_SETTINGS)


def classified_document(store: Store) -> UUID:
    """Stores ROUTE as concept-classify leaves it, every cluster one word and none named.

    The lexicon, the clusters, the concept triples, the travel definitions and the cluster kinds
    are stored by hand; each product triple is its own concept triple.
    """
    document_id = document_with_content(store, [ROUTE])
    products = store.products(document_id)
    paragraph_id = products[0].paragraph_id
    entries = reduce_words(
        [SourcedWord(paragraph_id=paragraph_id, **word.model_dump()) for word in ROUTE_WORDS]
    )
    listed = [ListedTriple.model_validate(row.model_dump()) for row in products]
    store.add_lexicon(
        LexiconBatch(document_id=document_id, entries=entries, slots=align_slots(entries, listed))
    )
    terms = [WordCluster(members=[WordCount(word=word, occurrences=1)]) for word in ROUTE_KINDS]
    predicates = [
        WordCluster(members=[WordCount(word=word, occurrences=1)]) for word in ROUTE_PREDICATES
    ]
    store.add_clusters(
        ClusterBatch(
            document_id=document_id,
            terms=WordClusters(clusters=terms, gray_pairs=[]),
            predicates=WordClusters(clusters=predicates, gray_pairs=[]),
        )
    )
    merged = [
        MergedTriple(
            subject=row.subject,
            predicate=row.predicate,
            object=row.object,
            source_ids=[row.triple_id],
        )
        for row in products
    ]
    store.add_concept_triples(ConceptTripleBatch(document_id=document_id, triples=merged))
    store.add_definitions(
        [
            TripleDefinition(triple_id=row.triple_id, definition=TRAVEL_DEFINITION)
            for row in products
            if row.predicate == "travel"
        ]
    )
    store.add_cluster_kinds(
        [
            ClusterKindRow(
                cluster_id=row.cluster_id,
                kind=ROUTE_KINDS[row.word],
                decided_by="rule",
                rule="subject",
            )
            for row in store.cluster_members(document_id)
            if row.kind == "term"
        ]
    )
    return document_id
