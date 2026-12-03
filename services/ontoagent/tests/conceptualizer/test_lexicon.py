import uuid
from uuid import UUID

import pytest
from fake_models import keyed_chat, lexicon_key, words_output
from langchain_core.exceptions import OutputParserException

from conceptualizer.config import LEXICON_MAX_TOKENS, PROMPTS, SLOT_OBJECT, SLOT_SUBJECT
from conceptualizer.errors import LexiconLLMError
from conceptualizer.lexicon import (
    align_slots,
    apply_lexicon,
    extract_words,
    head_key,
    reduce_words,
    word_key,
)
from conceptualizer.models import (
    LexiconEntry,
    LexiconRequest,
    ListedTriple,
    ListedWord,
    SlotText,
    SlotWord,
    SourcedWord,
    WordKind,
    WordSource,
)

HEADING_PATH = ["Chapter 6 Offense", "Deliberate Attack"]
TEXT = "A deliberate attack is an attack the commander plans in detail."
DELIBERATE_ATTACK = ListedWord(text="deliberate attack", kind="compound", head="attack")
ATTACK = ListedWord(text="attack", kind="term")
COMMANDERS = ListedWord(text="Commanders", kind="term")
COMMANDER = ListedWord(text="commander", kind="noun")
ADVANTAGE = ListedWord(text="position of relative advantage", kind="other", head="position")
POSITION = ListedWord(text="position", kind="noun")
FIRST = uuid.uuid4()
SECOND = uuid.uuid4()
REQUEST = LexiconRequest(heading_path=HEADING_PATH, text=TEXT)
KEY = lexicon_key(HEADING_PATH, TEXT)


def sourced(word: ListedWord, paragraph_id: UUID) -> SourcedWord:
    return SourcedWord(paragraph_id=paragraph_id, **word.model_dump())


def entry_of(entries: list[LexiconEntry], key: str) -> LexiconEntry:
    return next(entry for entry in entries if entry.key == key)


def triple(subject: str, object_: str) -> ListedTriple:
    return ListedTriple(triple_id=uuid.uuid4(), subject=subject, predicate="be", object=object_)


def test_extract_words_sends_the_headings_then_the_paragraph() -> None:
    chat = keyed_chat({KEY: [words_output(ATTACK)]})
    extract_words(REQUEST, chat)
    expected = f"Chapter 6 Offense\nDeliberate Attack\n{TEXT}"
    call = chat.calls[0]
    assert call.human == expected, f"message was {call.human!r}"
    assert call.system == PROMPTS.system("extract_words"), "system prompt differs"
    assert call.max_tokens == LEXICON_MAX_TOKENS, f"max_tokens was {call.max_tokens}"


def test_extract_words_sends_only_the_text_under_no_heading() -> None:
    chat = keyed_chat({TEXT: [words_output(ATTACK)]})
    extract_words(LexiconRequest(heading_path=[], text=TEXT), chat)
    human = chat.calls[0].human
    assert human == TEXT, f"message was {human!r}"


def test_extract_words_returns_the_words_in_list_order() -> None:
    chat = keyed_chat({KEY: [words_output(DELIBERATE_ATTACK, ATTACK)]})
    words = extract_words(REQUEST, chat)
    assert words == [DELIBERATE_ATTACK, ATTACK], f"words were {words}"


def test_extract_words_leaves_fields_the_model_left_out_empty() -> None:
    answer = '{"words": [{"text": "attack", "kind": "other"}]}'
    words = extract_words(REQUEST, keyed_chat({KEY: [answer]}))
    assert words == [ListedWord(text="attack", kind="other")], f"words were {words}"


def test_extract_words_reads_a_null_head_as_none() -> None:
    answer = '{"words": [{"text": "attack", "kind": "term", "head": null}]}'
    words = extract_words(REQUEST, keyed_chat({KEY: [answer]}))
    assert words == [ListedWord(text="attack", kind="term")], f"words were {words}"


def test_extract_words_reads_the_noun_kind() -> None:
    answer = '{"words": [{"text": "commander", "kind": "noun", "head": null}]}'
    words = extract_words(REQUEST, keyed_chat({KEY: [answer]}))
    assert words == [ListedWord(text="commander", kind="noun")], f"words were {words}"


def test_extract_words_wraps_an_unknown_kind_without_leaking_it() -> None:
    answer = '{"words": [{"text": "attack", "kind": "concept"}]}'
    with pytest.raises(LexiconLLMError) as raised:
        extract_words(REQUEST, keyed_chat({KEY: [answer, answer]}))
    assert str(raised.value) == "extract_words returned no parseable object", (
        f"message was {raised.value}"
    )
    assert "concept" not in str(raised.value), "the model output leaked"
    cause = raised.value.__cause__
    assert isinstance(cause, OutputParserException), f"cause {cause!r}"


def test_extract_words_rejects_the_phrase_kind() -> None:
    answer = '{"words": [{"text": "position of relative advantage", "kind": "phrase"}]}'
    with pytest.raises(LexiconLLMError, match="extract_words returned no parseable object"):
        extract_words(REQUEST, keyed_chat({KEY: [answer, answer]}))


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("The commanders", "commander"),
        ("types of operations", "types of operation"),
        ("an area of operations", "area of operation"),
        ("Security Zones.", "security zone"),
        ("activities", "activity"),
        ("classes", "class"),
        ("branches", "branch"),
        ("ambushes", "ambush"),
        ("boxes", "box"),
        ("status", "status"),
        ("analysis", "analysis"),
        ("lies", "lie"),
        ("AOs", "ao"),
        ("complex OEs", "complex oe"),
        ("COAs", "coa"),
        ("LOS", "los"),
        ("gas", "gas"),
        ("EMS", "ems"),
        ("U.S.", "u.s"),
        ("the", ""),
    ],
)
def test_word_key_joins_spellings_of_one_noun_phrase(text: str, key: str) -> None:
    assert word_key(text) == key, f"{text!r} keyed as {word_key(text)!r}"


@pytest.mark.parametrize(
    ("text", "head", "key"),
    [
        ("Deliberate attacks", "attacks", "attack"),
        ("desired end state", "end state", "end state"),
        ("in transit visibility", "visibility", "visibility"),
        ("deliberate attack", None, ""),
        ("attacks", "attack", ""),
        ("Deliberate attack", "deliberate attack", ""),
        ("deliberate attack", "assault", ""),
        ("counterattack plans", "attack", ""),
        ("measures of performance", "measures", ""),
        ("commander's area of interest", "area of interest", ""),
    ],
)
def test_head_key_counts_only_a_head_inside_a_phrase_without_a_preposition(
    text: str, head: str | None, key: str
) -> None:
    word = ListedWord(text=text, kind="other", head=head)
    assert head_key(word) == key, f"{text!r} with head {head!r} gave {head_key(word)!r}"


def test_reduce_words_merges_spellings_of_one_key() -> None:
    entries = reduce_words([sourced(COMMANDERS, FIRST), sourced(COMMANDER, SECOND)])
    assert len(entries) == len(["commander"]), f"entries were {entries}"
    entry = entries[0]
    assert (entry.key, entry.text, entry.kind) == ("commander", "Commanders", "term"), f"{entry}"
    assert entry.occurrences == len([FIRST, SECOND]), f"occurrences {entry.occurrences}"
    expected = [
        WordSource(paragraph_id=FIRST, occurrences=1),
        WordSource(paragraph_id=SECOND, occurrences=1),
    ]
    assert entry.sources == expected, f"sources {entry.sources}"


def test_reduce_words_takes_the_majority_kind() -> None:
    noun = ListedWord(text="commanders", kind="noun")
    words = [sourced(COMMANDERS, FIRST), sourced(COMMANDER, FIRST), sourced(noun, SECOND)]
    entry = reduce_words(words)[0]
    assert entry.kind == "noun", f"kind was {entry.kind}"


@pytest.mark.parametrize(
    ("text", "first", "second"),
    [
        ("attack", "noun", "term"),
        ("deliberate attack", "compound", "term"),
        ("deliberate attack", "other", "compound"),
        ("end state", "noun", "compound"),
        ("attack", "other", "noun"),
    ],
)
def test_reduce_words_breaks_a_kind_tie_in_kind_order(
    text: str, first: WordKind, second: WordKind
) -> None:
    words = [ListedWord(text=text, kind=first), ListedWord(text=text, kind=second)]
    entries = reduce_words([sourced(word, FIRST) for word in words])
    assert entries[0].kind == second, f"{first} and {second} gave {entries[0].kind}"


def test_reduce_words_links_a_compound_to_an_existing_head() -> None:
    entries = reduce_words([sourced(DELIBERATE_ATTACK, FIRST), sourced(ATTACK, FIRST)])
    entry = entry_of(entries, "deliberate attack")
    assert entry.head == "attack", f"head was {entry.head}"


def test_reduce_words_links_an_other_word_to_its_head() -> None:
    effort = ListedWord(text="effort", kind="noun")
    staff = ListedWord(text="staff effort", kind="other", head="effort")
    entry = entry_of(reduce_words([sourced(staff, FIRST), sourced(effort, FIRST)]), "staff effort")
    assert (entry.kind, entry.head) == ("other", "effort"), f"entry was {entry}"


def test_reduce_words_links_a_head_of_several_words() -> None:
    state = ListedWord(text="end state", kind="other")
    desired = ListedWord(text="desired end state", kind="other", head="end state")
    entries = reduce_words([sourced(desired, FIRST), sourced(state, FIRST)])
    entry = entry_of(entries, "desired end state")
    assert entry.head == "end state", f"head was {entry.head}"


def test_reduce_words_takes_the_most_common_head_over_all_kinds() -> None:
    other = ListedWord(text="desired end state", kind="other")
    compound = ListedWord(text="desired end state", kind="compound", head="end state")
    words = [
        other,
        other,
        other.model_copy(update={"head": "state"}),
        compound,
        compound,
        ListedWord(text="end state", kind="other"),
        ListedWord(text="state", kind="noun"),
    ]
    entries = reduce_words([sourced(word, FIRST) for word in words])
    entry = entry_of(entries, "desired end state")
    assert (entry.kind, entry.head) == ("other", "end state"), f"entry was {entry}"


def test_reduce_words_makes_no_entry_for_a_missing_head() -> None:
    entries = reduce_words([sourced(DELIBERATE_ATTACK, FIRST)])
    assert len(entries) == len([DELIBERATE_ATTACK]), f"entries were {entries}"
    assert entries[0].head is None, f"head was {entries[0].head}"


def test_reduce_words_never_heads_an_entry_to_itself() -> None:
    attacks = ListedWord(text="the attacks", kind="compound", head="attacks")
    entries = reduce_words([sourced(attacks, FIRST)])
    assert entries[0].head is None, f"head was {entries[0].head}"


def test_reduce_words_ignores_a_head_inside_a_prepositional_phrase() -> None:
    entries = reduce_words([sourced(ADVANTAGE, FIRST), sourced(POSITION, FIRST)])
    entry = entry_of(entries, word_key(ADVANTAGE.text))
    assert entry.head is None, f"head was {entry.head}"


def test_reduce_words_drops_a_word_with_no_key() -> None:
    entries = reduce_words([sourced(ListedWord(text="the", kind="other"), FIRST)])
    assert entries == [], f"entries were {entries}"


def test_align_slots_pairs_each_side_with_its_entry() -> None:
    entries = reduce_words([sourced(DELIBERATE_ATTACK, FIRST), sourced(ATTACK, FIRST)])
    listed = triple("Deliberate attacks", "attack")
    slots = align_slots(entries, [listed])
    expected = [
        SlotWord(triple_id=listed.triple_id, side=SLOT_SUBJECT, key="deliberate attack"),
        SlotWord(triple_id=listed.triple_id, side=SLOT_OBJECT, key="attack"),
    ]
    assert slots == expected, f"slots were {slots}"


def test_align_slots_keeps_a_prepositional_slot_on_its_own_entry() -> None:
    entries = reduce_words([sourced(ADVANTAGE, FIRST), sourced(POSITION, FIRST)])
    listed = triple("geographical area", "position of relative advantage")
    slots = align_slots(entries, [listed])
    expected = [
        SlotWord(triple_id=listed.triple_id, side=SLOT_OBJECT, key=word_key(ADVANTAGE.text))
    ]
    assert slots == expected, f"slots were {slots}"


def test_align_slots_skips_a_side_with_no_entry() -> None:
    entries = reduce_words([sourced(DELIBERATE_ATTACK, FIRST), sourced(ATTACK, FIRST)])
    listed = triple("Deliberate attacks", "geographical area")
    slots = align_slots(entries, [listed])
    assert [slot.side for slot in slots] == [SLOT_SUBJECT], f"slots were {slots}"


def test_apply_lexicon_writes_aligned_sides_as_their_entry_text() -> None:
    listed = triple("Deliberate attacks", "attacks")
    slots = [
        SlotText(triple_id=listed.triple_id, side=SLOT_SUBJECT, text="deliberate attack"),
        SlotText(triple_id=listed.triple_id, side=SLOT_OBJECT, text="attack"),
    ]
    applied = apply_lexicon([listed], slots)
    expected = [listed.model_copy(update={"subject": "deliberate attack", "object": "attack"})]
    assert applied == expected, f"triples were {applied}"


def test_apply_lexicon_keeps_a_side_with_no_slot() -> None:
    listed = triple("Deliberate attacks", "geographical area")
    slots = [SlotText(triple_id=listed.triple_id, side=SLOT_SUBJECT, text="deliberate attack")]
    (applied,) = apply_lexicon([listed], slots)
    sides = (applied.subject, applied.object)
    assert sides == ("deliberate attack", "geographical area"), f"triple was {applied}"


def test_apply_lexicon_keeps_triple_order_and_leaves_other_triples_alone() -> None:
    first = triple("attacks", "objective")
    second = triple("Deliberate attacks", "attacks")
    slots = [SlotText(triple_id=second.triple_id, side=SLOT_OBJECT, text="attack")]
    applied = apply_lexicon([first, second], slots)
    ids = [item.triple_id for item in applied]
    assert ids == [first.triple_id, second.triple_id], f"order was {ids}"
    assert applied[0] == first, f"first triple became {applied[0]}"
    assert applied[1].object == "attack", f"second triple became {applied[1]}"
