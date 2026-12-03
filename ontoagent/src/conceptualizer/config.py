from pathlib import Path

from llm.prompt import Prompts

PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPTS = Prompts(PROMPTS_DIR)
# A 361-call run on one 26-paragraph document used this value; no answer was cut off.
CHOICE_MAX_TOKENS = 1000
# The longest of 352 answers in the exp-consensus compact run was 943 characters with 11 cited
# triples, about 300 tokens.
ANSWER_MAX_TOKENS = 1000
# A verdict is one boolean field, about 6 tokens.
JUDGE_MAX_TOKENS = 100
# About 39 tokens per `be` triple and 32 per other triple on IPB-FULL; its largest paragraph holds
# 66 triples, about 2,600 tokens.
DEFINE_MAX_TOKENS = 3000
# A numbered answer may hold a number outside its list; twice the list's items is a loop.
NUMBERED_ITEMS_FACTOR = 2
# SECTION body for a paragraph that sits under no heading.
NO_SECTION = "(none)"
# Two words fall into one cluster only when the cosine of their embeddings reaches this.
# Calibrated for embeddinggemma-300m on IPB-FULL; recalibrate when the embedding model changes.
TAU_HIGH = 0.90
# Pairs from here up to TAU_HIGH are recorded as gray pairs and left apart. Same calibration.
TAU_LOW = 0.80
RELATION_CONTAINS = "contains"
RELATION_SHARES = "shares"
RELATION_KIND_OF = "kind_of"
# The largest of 870 measured word-list answers on IPB-FULL was 4,543 tokens; 8,000 cut none off.
LEXICON_MAX_TOKENS = 8000
# About twice the 141 words of the longest of 1,245 word lists from the IPB-FULL lexicon runs.
LEXICON_MAX_ITEMS = 300
WORD_TERM = "term"
WORD_COMPOUND = "compound"
WORD_NOUN = "noun"
WORD_OTHER = "other"
# A majority vote over word kinds breaks ties in this order.
WORD_KIND_ORDER = (WORD_TERM, WORD_COMPOUND, WORD_NOUN, WORD_OTHER)
SLOT_SUBJECT = "subject"
SLOT_OBJECT = "object"
TRIPLE_INTENSIONAL = "intensional"
TRIPLE_EXTENSIONAL = "extensional"
TRIPLE_OTHER = "other"
# Strongest first: a concept triple takes the first kind any of its sources has.
TRIPLE_KIND_ORDER = (TRIPLE_INTENSIONAL, TRIPLE_EXTENSIONAL, TRIPLE_OTHER)
CLUSTER_CLASS = "class"
CLUSTER_INDIVIDUAL = "individual"
CLUSTER_VALUE = "value"
# The largest of 884 label-only answers on IPB-FULL was 656 tokens, for 66 triples.
KIND_MAX_TOKENS = 2000
