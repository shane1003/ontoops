from ontorouter.routing import Options, Router, Suggestion

SINGLE_SUGGESTION = 1


def test_a_term_routes_to_every_graph_holding_it(router: Router) -> None:
    outcome = router.lookup("Grace_Period")
    assert outcome.normalized_key == "grace period", f"key was {outcome.normalized_key!r}"
    pointers = [(e.graph_id, e.iri) for e in outcome.results]
    assert pointers == [
        ("equi/r0", "http://ontoops.local/equi/r0/b1"),
        ("sen/r0", "http://ontoops.local/sen/r0/a1"),
    ], f"results were {pointers}"
    assert not any(isinstance(e, Suggestion) for e in outcome.results), (
        "a result is not a suggestion"
    )


def test_suggestions_never_repeat_a_result(router: Router) -> None:
    outcome = router.lookup("grace period")
    confirmed = {e.iri for e in outcome.results}
    preferred = [e.pref_label for e in outcome.lexical]
    assert preferred == ["grace periodic"], f"suggested {preferred}"
    repeated = confirmed & {e.iri for e in outcome.lexical}
    assert not repeated, f"suggestions repeat confirmed results {repeated}"


def test_a_typo_only_suggests(router: Router) -> None:
    outcome = router.lookup("grace perod")
    assert outcome.results == [], f"a typo confirmed {outcome.results}"
    top = outcome.lexical[0].pref_label
    assert top in {"grace period", "Grace Period"}, f"top suggestion was {top!r}"
    assert outcome.tiers_executed == ["exact", "lexical"], f"ran {outcome.tiers_executed}"
    scores = [e.score for e in outcome.lexical]
    assert scores == sorted(scores, reverse=True), f"suggestions not best first: {scores}"


def test_results_order_pref_before_alter(router: Router) -> None:
    outcome = router.lookup("pay to")
    forms = [e.label_form for e in outcome.results]
    assert forms == ["PREF", "ALTER"], f"label forms were {forms}"


def test_exact_tier_skips_suggestions(router: Router) -> None:
    outcome = router.lookup("grace perod", Options(tiers="exact"))
    answer = (outcome.results, outcome.lexical, outcome.tiers_executed)
    assert answer == ([], [], ["exact"]), f"exact tier answered {answer}"


def test_k_caps_suggestions_and_threshold_drops_far_ones(router: Router) -> None:
    capped = router.lookup("grace perod", Options(k=SINGLE_SUGGESTION)).lexical
    assert len(capped) == SINGLE_SUGGESTION, f"k=1 returned {len(capped)} suggestions"
    far = router.lookup("banana bread recipe").lexical
    assert far == [], f"an out-of-domain query was suggested {far}"


def test_folding_matches_a_plural_or_glossed_label(router: Router) -> None:
    lapse = "http://ontoops.local/sen/r0/d1"
    folded = [e.iri for e in router.lookup("lapses").results]
    assert folded == [lapse], f"plural query matched {folded}"
    glossed = [e.iri for e in router.lookup("pay to (benefit)").results][:1]
    assert glossed == ["http://ontoops.local/sen/r0/p1"], f"gloss query matched {glossed}"
