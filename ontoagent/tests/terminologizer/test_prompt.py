import hashlib

from terminologizer.config import PROMPTS

MAP_TRIPLES_SHA256 = "558dca0b821ec5b7c885d59417c5378516643a4f56a7206b0e3b179c785f1ce5"


def test_map_triples_prompt_is_the_pinned_text() -> None:
    prompt = PROMPTS.system("map_triples")
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    assert digest == MAP_TRIPLES_SHA256, f"map_triples prompt text changed, sha256 is {digest}"


def test_map_triples_prompt_puts_instructions_before_format() -> None:
    prompt = PROMPTS.system("map_triples")
    assert prompt.startswith("You map the statements"), f"unexpected prompt start: {prompt[:40]!r}"
    assert "\n\nReturn a single JSON object" in prompt, "format section is not after instructions"
    assert prompt.endswith("no code fences."), f"unexpected prompt end: {prompt[-40:]!r}"


CHECK_GROUNDED_SHA256 = "d47e8c749a495056889b41ac4250e540be3fa5c8640304630ded7fcf6edb28f0"


def test_check_grounded_prompt_is_the_pinned_text() -> None:
    prompt = PROMPTS.system("check_grounded")
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    assert digest == CHECK_GROUNDED_SHA256, (
        f"check_grounded prompt text changed, sha256 is {digest}"
    )


def test_check_grounded_prompt_puts_instructions_before_format() -> None:
    prompt = PROMPTS.system("check_grounded")
    assert prompt.startswith("You check whether"), f"unexpected prompt start: {prompt[:40]!r}"
    assert "\n\nReturn a single JSON object" in prompt, "format section is not after instructions"
    assert prompt.endswith("no code fences."), f"unexpected prompt end: {prompt[-40:]!r}"
