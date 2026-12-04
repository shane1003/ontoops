-- gen_random_uuid() needs PostgreSQL 13 or newer.
-- clock_timestamp() differs per row, so rows inserted in one transaction keep their insert order.

CREATE TABLE IF NOT EXISTS document (
    document_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    sha256      text NOT NULL,
    pdf         bytea NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS paragraph (
    paragraph_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  uuid NOT NULL REFERENCES document (document_id),
    seq          int NOT NULL,
    heading_path text[] NOT NULL,
    pages        int[] NOT NULL,
    text         text NOT NULL,
    UNIQUE (document_id, seq)
);

CREATE TABLE IF NOT EXISTS cq_draft (
    draft_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    paragraph_id uuid NOT NULL REFERENCES paragraph (paragraph_id),
    question     text NOT NULL,
    answer       text NOT NULL,
    -- The review this draft was revised from. cq_review points back at cq_draft, so no key
    -- is declared here: the store inserts a review and its revised drafts in one transaction.
    review_id    uuid,
    created_at   timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS cq_review (
    review_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    draft_id   uuid NOT NULL REFERENCES cq_draft (draft_id),
    reviewer   text NOT NULL,
    action     text NOT NULL,
    feedback   text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS cq_product (
    cq_id        uuid PRIMARY KEY REFERENCES cq_draft (draft_id),
    paragraph_id uuid NOT NULL REFERENCES paragraph (paragraph_id),
    question     text NOT NULL,
    answer       text NOT NULL
);

CREATE INDEX IF NOT EXISTS paragraph_document_id_idx ON paragraph (document_id);
CREATE INDEX IF NOT EXISTS cq_draft_paragraph_id_idx ON cq_draft (paragraph_id);
CREATE INDEX IF NOT EXISTS cq_draft_review_id_idx ON cq_draft (review_id);
CREATE INDEX IF NOT EXISTS cq_review_draft_id_idx ON cq_review (draft_id);
CREATE INDEX IF NOT EXISTS cq_product_paragraph_id_idx ON cq_product (paragraph_id);
