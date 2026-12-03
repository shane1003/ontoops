-- paragraph_id names a row of the paragraph table of another service. No key references that
-- table, so this file runs on a database with or without it.
-- clock_timestamp() differs per row, so rows inserted in one transaction keep their order.
-- triple_draft holds the mapped drafts and triple_review the checks on them; both are this
-- service's working ledger. triple_product holds the drafts every review passed and is the only
-- table other services read.

CREATE TABLE IF NOT EXISTS triple_draft (
    draft_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    paragraph_id uuid NOT NULL,
    subject      text NOT NULL,
    predicate    text NOT NULL,
    object       text NOT NULL,
    annotation   text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS triple_review (
    review_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    draft_id   uuid NOT NULL REFERENCES triple_draft (draft_id),
    reviewer   text NOT NULL,
    action     text NOT NULL,
    feedback   text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS triple_product (
    triple_id    uuid PRIMARY KEY REFERENCES triple_draft (draft_id),
    paragraph_id uuid NOT NULL,
    subject      text NOT NULL,
    predicate    text NOT NULL,
    object       text NOT NULL,
    annotation   text NOT NULL DEFAULT ''
);

-- paragraph_unmapped holds the spans of a paragraph that make no statement, in paragraph order.
-- The primary key starts with paragraph_id, so it also serves lookups by paragraph.
CREATE TABLE IF NOT EXISTS paragraph_unmapped (
    paragraph_id uuid NOT NULL,
    position     int NOT NULL,
    span         text NOT NULL,
    PRIMARY KEY (paragraph_id, position)
);

CREATE INDEX IF NOT EXISTS triple_draft_paragraph_id_idx ON triple_draft (paragraph_id);
CREATE INDEX IF NOT EXISTS triple_review_draft_id_idx ON triple_review (draft_id);
CREATE INDEX IF NOT EXISTS triple_product_paragraph_id_idx ON triple_product (paragraph_id);

-- The concept tables below build one document's concepts from its product triples and the CQs
-- in cq_product, a table of another service that this file does not reference.
-- concept_selection holds one row per CQ per round. chosen_ids and used_ids point into
-- triple_product (round 'source') or concept_triple (round 'concept'), so they carry no foreign key.
CREATE TABLE IF NOT EXISTS concept_selection (
    selection_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    round        text NOT NULL,
    paragraph_id uuid NOT NULL,
    cq_id        uuid NOT NULL,
    chosen_ids   uuid[] NOT NULL,
    answer       text,
    used_ids     uuid[] NOT NULL,
    correct      boolean NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- Cluster, concept triple and node ids come from the writer, so child rows in the same
-- transaction can point at their parent.
CREATE TABLE IF NOT EXISTS concept_cluster (
    cluster_id  uuid PRIMARY KEY,
    document_id uuid NOT NULL,
    kind        text NOT NULL
);

CREATE TABLE IF NOT EXISTS concept_cluster_member (
    cluster_id  uuid NOT NULL REFERENCES concept_cluster (cluster_id),
    word        text NOT NULL,
    occurrences int NOT NULL,
    PRIMARY KEY (cluster_id, word)
);

CREATE TABLE IF NOT EXISTS concept_gray_pair (
    document_id uuid NOT NULL,
    kind        text NOT NULL,
    first_word  text NOT NULL,
    second_word text NOT NULL,
    cosine      double precision NOT NULL,
    PRIMARY KEY (document_id, kind, first_word, second_word)
);

CREATE TABLE IF NOT EXISTS concept_name (
    cluster_id uuid PRIMARY KEY REFERENCES concept_cluster (cluster_id),
    pref       text NOT NULL,
    alter      text[] NOT NULL,
    hidden     text[] NOT NULL
);

CREATE TABLE IF NOT EXISTS concept_triple (
    concept_triple_id uuid PRIMARY KEY,
    document_id       uuid NOT NULL,
    subject           text NOT NULL,
    predicate         text NOT NULL,
    object            text NOT NULL
);

CREATE TABLE IF NOT EXISTS concept_triple_source (
    concept_triple_id uuid NOT NULL REFERENCES concept_triple (concept_triple_id),
    triple_id         uuid NOT NULL REFERENCES triple_product (triple_id),
    PRIMARY KEY (concept_triple_id, triple_id)
);

-- One predicate definition per supported product triple, written by the define call of its
-- paragraph. The document is reached through triple_product and paragraph.
CREATE TABLE IF NOT EXISTS concept_definition (
    triple_id  uuid PRIMARY KEY REFERENCES triple_product (triple_id),
    definition text NOT NULL
);

CREATE TABLE IF NOT EXISTS concept_node (
    node_id     uuid PRIMARY KEY,
    document_id uuid NOT NULL,
    terms       text[] NOT NULL,
    cq_ids      uuid[] NOT NULL
);

-- relation 'contains': first_node_id is the broader node. relation 'shares': neither
-- contains the other. cq_ids are the CQs both nodes carry. relation 'kind_of': first_node_id
-- holds a kind compound and second_node_id its head; cq_ids is empty.
CREATE TABLE IF NOT EXISTS concept_node_relation (
    first_node_id  uuid NOT NULL REFERENCES concept_node (node_id),
    second_node_id uuid NOT NULL REFERENCES concept_node (node_id),
    relation       text NOT NULL,
    cq_ids         uuid[] NOT NULL,
    PRIMARY KEY (first_node_id, second_node_id, relation)
);

-- concept_paragraph_word holds each paragraph's word list as the model gave it, in list order.
-- A paragraph with rows has been asked; the lexicon tables below are derived from these rows.
CREATE TABLE IF NOT EXISTS concept_paragraph_word (
    paragraph_id uuid NOT NULL,
    position     int NOT NULL,
    text         text NOT NULL,
    kind         text NOT NULL,
    head         text,
    PRIMARY KEY (paragraph_id, position)
);

-- One entry per word key of a document. head_word_id points at another entry of the same document
-- and is checked at commit, so one transaction inserts entries in any order.
CREATE TABLE IF NOT EXISTS concept_word (
    word_id      uuid PRIMARY KEY,
    document_id  uuid NOT NULL,
    key          text NOT NULL,
    text         text NOT NULL,
    kind         text NOT NULL,
    occurrences  int NOT NULL,
    head_word_id uuid REFERENCES concept_word (word_id) DEFERRABLE INITIALLY DEFERRED,
    UNIQUE (document_id, key)
);

CREATE TABLE IF NOT EXISTS concept_word_source (
    word_id      uuid NOT NULL REFERENCES concept_word (word_id),
    paragraph_id uuid NOT NULL,
    occurrences  int NOT NULL,
    PRIMARY KEY (word_id, paragraph_id)
);

-- One row per supported source triple side whose key is an entry; a side with no entry has none.
CREATE TABLE IF NOT EXISTS concept_triple_word (
    triple_id uuid NOT NULL REFERENCES triple_product (triple_id),
    side      text NOT NULL,
    word_id   uuid NOT NULL REFERENCES concept_word (word_id),
    PRIMARY KEY (triple_id, side)
);

-- One knowledge kind per supported product triple (intensional, extensional or other), written
-- by the label call of its paragraph. The document is reached through triple_product and paragraph.
CREATE TABLE IF NOT EXISTS concept_triple_kind (
    triple_id uuid PRIMARY KEY REFERENCES triple_product (triple_id),
    kind      text NOT NULL
);

-- One kind per term cluster (class, individual or value). decided_by 'rule' names the rule that
-- fired in rule; decided_by 'llm' names in rule the conflict that sent the cluster to the model.
CREATE TABLE IF NOT EXISTS concept_cluster_kind (
    cluster_id uuid PRIMARY KEY REFERENCES concept_cluster (cluster_id),
    kind       text NOT NULL,
    decided_by text NOT NULL,
    rule       text NOT NULL
);

-- The onto_ tables hold one document's TBox and ABox, drafted from its classified term clusters,
-- its predicate clusters and its concept triples. Entity, property and edge ids come from the
-- writer, so source rows in the same transaction can point at them, and each id is the last part
-- of the resource's IRI. A value cluster is no entity; its pref is an edge's object_text.
CREATE TABLE IF NOT EXISTS onto_entity_draft (
    entity_id   uuid PRIMARY KEY,
    document_id uuid NOT NULL,
    cluster_id  uuid NOT NULL REFERENCES concept_cluster (cluster_id),
    kind        text NOT NULL CHECK (kind IN ('class', 'individual')),
    pref        text NOT NULL,
    alter       text[] NOT NULL,
    hidden      text[] NOT NULL
);

-- A predicate cluster used with both entity and text objects has two rows, one per type.
CREATE TABLE IF NOT EXISTS onto_property_draft (
    property_id   uuid PRIMARY KEY,
    document_id   uuid NOT NULL,
    cluster_id    uuid NOT NULL REFERENCES concept_cluster (cluster_id),
    property_type text NOT NULL CHECK (property_type IN ('object', 'datatype')),
    pref          text NOT NULL,
    alter         text[] NOT NULL,
    hidden        text[] NOT NULL,
    definition    text NOT NULL
);

-- relation 'asserts' comes from one concept triple and has a property; 'subclass_of' comes from
-- a kind compound and its head and has none. The object is an entity or text, never both.
CREATE TABLE IF NOT EXISTS onto_edge_draft (
    edge_id           uuid PRIMARY KEY,
    document_id       uuid NOT NULL,
    relation          text NOT NULL CHECK (relation IN ('asserts', 'subclass_of')),
    subject_entity_id uuid NOT NULL REFERENCES onto_entity_draft (entity_id),
    property_id       uuid REFERENCES onto_property_draft (property_id),
    object_entity_id  uuid REFERENCES onto_entity_draft (entity_id),
    object_text       text,
    CHECK ((relation = 'asserts') = (property_id IS NOT NULL)),
    CHECK (num_nonnulls(object_entity_id, object_text) = 1)
);

-- Source rows name the product triples a draft row comes from. Promoted rows keep their draft id,
-- so these rows serve them too.
CREATE TABLE IF NOT EXISTS onto_entity_source (
    entity_id uuid NOT NULL REFERENCES onto_entity_draft (entity_id),
    triple_id uuid NOT NULL REFERENCES triple_product (triple_id),
    PRIMARY KEY (entity_id, triple_id)
);

CREATE TABLE IF NOT EXISTS onto_property_source (
    property_id uuid NOT NULL REFERENCES onto_property_draft (property_id),
    triple_id   uuid NOT NULL REFERENCES triple_product (triple_id),
    PRIMARY KEY (property_id, triple_id)
);

CREATE TABLE IF NOT EXISTS onto_edge_source (
    edge_id   uuid NOT NULL REFERENCES onto_edge_draft (edge_id),
    triple_id uuid NOT NULL REFERENCES triple_product (triple_id),
    PRIMARY KEY (edge_id, triple_id)
);

-- One row per tbox-verify call. consistent is NULL when the reasoner was skipped, failed or not
-- reached; report holds the details as JSON text.
CREATE TABLE IF NOT EXISTS onto_verification (
    verification_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     uuid NOT NULL,
    passed          boolean NOT NULL,
    syntax_ok       boolean NOT NULL,
    punning_ok      boolean NOT NULL,
    consistent      boolean,
    report          text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- A snapshot is one promotion of a document's verified draft with the Turtle it rendered. The
-- tables after it copy the promoted draft rows under their snapshot.
CREATE TABLE IF NOT EXISTS onto_snapshot (
    snapshot_id uuid PRIMARY KEY,
    document_id uuid NOT NULL,
    base_iri    text NOT NULL,
    tbox_ttl    text NOT NULL,
    abox_ttl    text NOT NULL,
    prov_ttl    text NOT NULL,
    derived_ttl text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS onto_entity (
    snapshot_id uuid NOT NULL REFERENCES onto_snapshot (snapshot_id),
    entity_id   uuid NOT NULL REFERENCES onto_entity_draft (entity_id),
    document_id uuid NOT NULL,
    cluster_id  uuid NOT NULL,
    kind        text NOT NULL,
    pref        text NOT NULL,
    alter       text[] NOT NULL,
    hidden      text[] NOT NULL,
    PRIMARY KEY (snapshot_id, entity_id)
);

CREATE TABLE IF NOT EXISTS onto_property (
    snapshot_id   uuid NOT NULL REFERENCES onto_snapshot (snapshot_id),
    property_id   uuid NOT NULL REFERENCES onto_property_draft (property_id),
    document_id   uuid NOT NULL,
    cluster_id    uuid NOT NULL,
    property_type text NOT NULL,
    pref          text NOT NULL,
    alter         text[] NOT NULL,
    hidden        text[] NOT NULL,
    definition    text NOT NULL,
    PRIMARY KEY (snapshot_id, property_id)
);

CREATE TABLE IF NOT EXISTS onto_edge (
    snapshot_id       uuid NOT NULL REFERENCES onto_snapshot (snapshot_id),
    edge_id           uuid NOT NULL REFERENCES onto_edge_draft (edge_id),
    document_id       uuid NOT NULL,
    relation          text NOT NULL,
    subject_entity_id uuid NOT NULL,
    property_id       uuid,
    object_entity_id  uuid,
    object_text       text,
    PRIMARY KEY (snapshot_id, edge_id),
    FOREIGN KEY (snapshot_id, subject_entity_id) REFERENCES onto_entity (snapshot_id, entity_id),
    FOREIGN KEY (snapshot_id, property_id) REFERENCES onto_property (snapshot_id, property_id),
    FOREIGN KEY (snapshot_id, object_entity_id) REFERENCES onto_entity (snapshot_id, entity_id)
);

CREATE INDEX IF NOT EXISTS concept_selection_paragraph_id_idx ON concept_selection (paragraph_id);
CREATE INDEX IF NOT EXISTS concept_cluster_document_id_idx ON concept_cluster (document_id);
CREATE INDEX IF NOT EXISTS concept_triple_document_id_idx ON concept_triple (document_id);
CREATE INDEX IF NOT EXISTS concept_triple_source_triple_id_idx ON concept_triple_source (triple_id);
CREATE INDEX IF NOT EXISTS concept_node_document_id_idx ON concept_node (document_id);
CREATE INDEX IF NOT EXISTS concept_triple_word_word_id_idx ON concept_triple_word (word_id);
CREATE INDEX IF NOT EXISTS onto_entity_draft_document_id_idx ON onto_entity_draft (document_id);
CREATE INDEX IF NOT EXISTS onto_property_draft_document_id_idx ON onto_property_draft (document_id);
CREATE INDEX IF NOT EXISTS onto_edge_draft_document_id_idx ON onto_edge_draft (document_id);
CREATE INDEX IF NOT EXISTS onto_verification_document_id_idx ON onto_verification (document_id);
CREATE INDEX IF NOT EXISTS onto_snapshot_document_id_idx ON onto_snapshot (document_id);
