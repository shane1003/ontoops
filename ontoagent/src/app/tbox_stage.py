from collections import defaultdict
from uuid import UUID

from app.concept_ledger import group_clusters
from app.config import KIND_TERM
from app.errors import StageOrderError
from app.models import (
    SnapshotBatch,
    TboxDraftBatch,
    TboxDrafted,
    TboxPlan,
    TboxPromoted,
    TboxRequest,
    TboxVerified,
    VerificationBatch,
)
from app.services import Services
from app.stage import require_paragraphs
from app.store import Store
from app.tbox_ledger import draft_input
from conceptualizer.models import NodeRelation, TermNode, TermStructure
from tboxcraft.draft import draft_tbox
from tboxcraft.graphs import render_graphs
from tboxcraft.models import GraphSource, TboxGraphs, VerifyTools
from tboxcraft.verify import verify_graphs


def draft_tbox_document(document_id: UUID, services: Services) -> TboxDrafted:
    """Drafts the document's entities, properties and edges once from its classified clusters.

    Returns:
        The stored draft counts and the concept triples left out for a value subject.

    Raises:
        StageOrderError: when the document has no term cluster or one without a kind.

    Note:
        The draft is computed on every call and written only when the document has none, so a
        rerun writes nothing and reports the same counts.
    """
    store = services.store
    require_paragraphs(document_id, store)
    clusters = group_clusters(store.cluster_members(document_id))
    kinds = store.cluster_kinds(document_id)
    classified = {row.cluster_id for row in kinds}
    terms = [cluster.cluster_id for cluster in clusters if cluster.kind == KIND_TERM]
    if not terms or not classified.issuperset(terms):
        raise StageOrderError(
            f"document {document_id} has no term clusters or one without a kind; "
            "run concept-classify first"
        )
    plan = TboxPlan(
        clusters=clusters,
        names=store.names(document_id),
        kinds=kinds,
        triples=store.concept_triples(document_id),
        sources=store.concept_sources(document_id),
        definitions=store.definitions(document_id),
        kind_pairs=store.kind_word_pairs(document_id),
    )
    result = draft_tbox(draft_input(plan))
    stored = store.tbox_draft(document_id)
    if not stored.entities and not stored.properties:
        store.add_tbox_draft(TboxDraftBatch(document_id=document_id, draft=result.draft))
        stored = store.tbox_draft(document_id)
    return TboxDrafted(
        document_id=document_id,
        entities=len(stored.entities),
        properties=len(stored.properties),
        edges=len(stored.edges),
        value_subject_triples=result.value_subject_triples,
    )


def render_document(request: TboxRequest, store: Store) -> TboxGraphs:
    """Renders the document's stored draft as Turtle under the requested base IRI.

    Raises:
        StageOrderError: when the document has no draft.
    """
    document_id = request.document_id
    require_paragraphs(document_id, store)
    draft = store.tbox_draft(document_id)
    if not draft.entities and not draft.properties:
        raise StageOrderError(f"document {document_id} has no tbox draft; run tbox-draft first")
    word_paragraphs: dict[UUID, list[UUID]] = defaultdict(list)
    for row in store.entity_paragraphs(document_id):
        word_paragraphs[row.entity_id].append(row.paragraph_id)
    nodes = store.nodes(document_id)
    index_of = {node.node_id: index for index, node in enumerate(nodes)}
    structure = TermStructure(
        nodes=[TermNode(terms=node.terms, cq_ids=node.cq_ids) for node in nodes],
        relations=[
            NodeRelation(
                first=index_of[row.first_node_id],
                second=index_of[row.second_node_id],
                relation=row.relation,
                cq_ids=row.cq_ids,
            )
            for row in store.node_relations(document_id)
        ],
    )
    source = GraphSource(
        document_id=document_id,
        base_iri=request.base_iri,
        draft=draft,
        paragraph_of={row.triple_id: row.paragraph_id for row in store.products(document_id)},
        word_paragraphs=word_paragraphs,
        cq_paragraphs={row.cq_id: row.paragraph_id for row in store.cq_products(document_id)},
        structure=structure,
    )
    return render_graphs(source)


def verify_tbox_document(document_id: UUID, services: Services) -> TboxVerified:
    """Verifies the draft rendered under the default base IRI and stores the result.

    Raises:
        StageOrderError: when the document has no draft.

    Note:
        Punning and consistency do not depend on the base IRI, so one verification serves a
        promotion under any base IRI.
    """
    graphs = render_document(TboxRequest(document_id=document_id), services.store)
    settings = services.settings
    tools = VerifyTools(
        hermit_endpoint=settings.hermit_endpoint, oops_endpoint=settings.oops_endpoint
    )
    result = verify_graphs(graphs, tools)
    services.store.add_verification(VerificationBatch(document_id=document_id, verification=result))
    return TboxVerified(
        document_id=document_id,
        passed=result.passed,
        syntax_ok=result.syntax_ok,
        punning_ok=result.punning_ok,
        consistent=result.consistent,
        pitfalls=len(result.report.pitfalls),
    )


def promote_tbox_document(request: TboxRequest, services: Services) -> TboxPromoted:
    """Copies the verified draft to the prod tables under a new snapshot with its Turtle.

    Raises:
        StageOrderError: when the document has no draft, or its latest verification is missing
            or failed.
    """
    store = services.store
    document_id = request.document_id
    graphs = render_document(request, store)
    latest = store.latest_verification(document_id)
    if latest is None or not latest.passed:
        raise StageOrderError(
            f"document {document_id} has no passing verification; run tbox-verify first"
        )
    snapshot_id = store.promote_tbox(
        SnapshotBatch(document_id=document_id, base_iri=request.base_iri, graphs=graphs)
    )
    draft = store.tbox_draft(document_id)
    return TboxPromoted(
        document_id=document_id,
        snapshot_id=snapshot_id,
        entities=len(draft.entities),
        properties=len(draft.properties),
        edges=len(draft.edges),
    )
