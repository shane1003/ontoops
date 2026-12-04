from pathlib import Path


class Prompts:
    """The prompt files of one package: <name>.instructions.txt and <name>.format.txt."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._cache: dict[str, str] = {}

    def system(self, name: str) -> str:
        """Joins an operation's instructions and output format into one system prompt.

        Note:
            The two parts live in separate files so either can change alone in an experiment.
        """
        if name not in self._cache:
            instructions = (self._directory / f"{name}.instructions.txt").read_text(
                encoding="utf-8"
            )
            output_format = (self._directory / f"{name}.format.txt").read_text(encoding="utf-8")
            self._cache[name] = f"{instructions.strip()}\n\n{output_format.strip()}"
        return self._cache[name]


def render_sections(sections: dict[str, str]) -> str:
    """Separates titled parts with dashes so the model can tell where each one ends."""
    return "\n---\n".join(f"{title}\n{body}" for title, body in sections.items())
