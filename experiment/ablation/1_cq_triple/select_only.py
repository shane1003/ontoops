"""Runs one support round of a document with 합의 cut down to select_triples (절제-1).

judge_support selects the triples a CQ needs, answers the CQ from them and grades that answer against
the CQ's own; a triple is supported only when the grade passed and the answer cited it. Here the answer
and the grade are left out: every chosen triple counts as cited and every CQ that chose one as correct.
The rest of the round (jobs, concurrency, breaker, stored rows) is the service's own code.

Runs inside the experiment's ontoagent container (same image as r0, its env and DB):
    docker exec -i ontoops-v15-exp-ontoagent-1 python - <document_id> <source|concept> < select_only.py
Prints the round's SupportJudged as JSON.
"""

import sys
from uuid import UUID

from app import concept_stage
from app.services import default_services
from conceptualizer.models import QuestionTriples, SupportJudgement, SupportRequest
from conceptualizer.selection import select_triples


def select_only(request: SupportRequest, chat) -> SupportJudgement:
    chosen = select_triples(QuestionTriples(question=request.question, triples=request.triples), chat)
    return SupportJudgement(chosen_ids=chosen, answer=None, used_ids=chosen, correct=bool(chosen))


concept_stage.judge_support = select_only  # judge_cq looks the name up in concept_stage
document_id, round_name = UUID(sys.argv[1]), sys.argv[2]
stage = {"source": concept_stage.support_document, "concept": concept_stage.verify_document}[round_name]
print(stage(document_id, default_services()).model_dump_json())
