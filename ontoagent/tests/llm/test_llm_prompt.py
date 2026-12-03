from pathlib import Path

from llm.prompt import Prompts, render_sections


def test_system_puts_instructions_before_format(tmp_path: Path) -> None:
    (tmp_path / "echo.instructions.txt").write_text("Echo the pair.\n", encoding="utf-8")
    (tmp_path / "echo.format.txt").write_text("Return the pair.\n", encoding="utf-8")
    prompt = Prompts(tmp_path).system("echo")
    assert prompt == "Echo the pair.\n\nReturn the pair.", f"got {prompt!r}"


def test_render_sections_joins_titled_parts_with_dashes() -> None:
    rendered = render_sections({"PARAGRAPH": "p", "SECTION": "s"})
    assert rendered == "PARAGRAPH\np\n---\nSECTION\ns", f"got {rendered!r}"
