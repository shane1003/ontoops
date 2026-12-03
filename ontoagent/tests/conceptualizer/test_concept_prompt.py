import hashlib

import pytest

from conceptualizer.config import PROMPTS
from conceptualizer.definitions import DEFINE_PREDICATES
from conceptualizer.naming import CHOOSE_NAME

PINNED_SHA256 = {
    "select_triples": "b437dbdf16e50e96f94f7797797b8ec7da2731d17184fdf701e02a3b96c8fad5",
    CHOOSE_NAME: "4c34103944b53162647a8f4ec18dba45cfb5ddc0ed08c24ddc1128bf80c53a88",
    "answer_question": "5199e4fc40a1c620c27713e2921189d6526a61cc34a4bf9a7630d913ff8dbcd6",
    "judge_answer": "9a6908b15ab21dc8eeef0a2749f6bb6a233b2b066bc36d68645aeb345c3c48e6",
}


@pytest.mark.parametrize("name", PINNED_SHA256)
def test_prompt_is_the_pinned_text(name: str) -> None:
    digest = hashlib.sha256(PROMPTS.system(name).encode("utf-8")).hexdigest()
    assert digest == PINNED_SHA256[name], f"{name} prompt hashes to {digest}"


@pytest.mark.parametrize("name", PINNED_SHA256)
def test_prompt_puts_instructions_before_format(name: str) -> None:
    prompt = PROMPTS.system(name)
    assert "\n\nReturn JSON only, with this shape:\n{" in prompt, (
        f"{name} prompt has no format section after the instructions"
    )
    assert prompt.endswith("}"), f"{name} prompt ends with {prompt[-10:]!r}"


DEFINE_PREDICATES_SHA256 = "47aaa4e9e6d09c5559278253edf1683253c0614e34ad9c01175d049143a14c1f"


def test_define_prompt_is_the_pinned_text() -> None:
    digest = hashlib.sha256(PROMPTS.system(DEFINE_PREDICATES).encode("utf-8")).hexdigest()
    assert digest == DEFINE_PREDICATES_SHA256, f"{DEFINE_PREDICATES} prompt hashes to {digest}"


EXTRACT_WORDS_SHA256 = "9b6905ce007c72adf5db89a1491bbdc9636ead5b0f62a0d5beeabe5923fbadaf"


def test_extract_words_prompt_is_the_pinned_text() -> None:
    digest = hashlib.sha256(PROMPTS.system("extract_words").encode("utf-8")).hexdigest()
    assert digest == EXTRACT_WORDS_SHA256, f"extract_words prompt hashes to {digest}"


LABEL_KINDS_SHA256 = "8bf9662ade72d54d32d993125c6ae3081873610e3921c0f408e9f0bacae5fa78"


def test_label_kinds_prompt_is_the_pinned_text() -> None:
    digest = hashlib.sha256(PROMPTS.system("label_kinds").encode("utf-8")).hexdigest()
    assert digest == LABEL_KINDS_SHA256, f"label_kinds prompt hashes to {digest}"


CHOOSE_CLUSTER_KIND_SHA256 = "9318dbfb47061b27cf3ea57d4d2d9483c3ecc0cd6672c43533dc8fc5331ab569"


def test_choose_cluster_kind_prompt_is_the_pinned_text() -> None:
    digest = hashlib.sha256(PROMPTS.system("choose_cluster_kind").encode("utf-8")).hexdigest()
    assert digest == CHOOSE_CLUSTER_KIND_SHA256, f"choose_cluster_kind prompt hashes to {digest}"
