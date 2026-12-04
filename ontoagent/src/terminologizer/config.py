from pathlib import Path

from llm.prompt import Prompts

PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPTS = Prompts(PROMPTS_DIR)
# Largest observed output was 29 triples, ~3.1k chars of JSON, over 236 paragraphs in 3 documents.
# Prompt and paragraph share the serving's 16384-token context with this output.
MAP_MAX_TOKENS = 4000
# No paragraph holds this many statements; the most seen was 65 triples (issue #10).
MAP_MAX_ITEMS = 80
# One boolean and a one-sentence reason.
CHECK_MAX_TOKENS = 128
# SECTION body for a paragraph that sits under no heading.
NO_SECTION = "(none)"
