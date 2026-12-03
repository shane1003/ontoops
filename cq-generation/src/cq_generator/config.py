from pathlib import Path

from llm.prompt import Prompts

PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPTS = Prompts(PROMPTS_DIR)
# 문단 하나의 CQ 목록 응답 상한. 문단, 프롬프트와 함께 서빙 컨텍스트 16384 토큰(입력+출력)에 든다
GENERATE_MAX_TOKENS = 4000
# IPB-FULL 문단 하나의 CQ 는 많아야 72 개였다
GENERATE_MAX_ITEMS = 100
# 판정 하나와 한 문장 사유
CHECK_MAX_TOKENS = 128
# 질문 하나와 답 하나
REPHRASE_MAX_TOKENS = 512
# 질문·답 쌍 몇 개
SPLIT_MAX_TOKENS = 1024
# 질문 하나를 이보다 많이 쪼갤 일은 없다
SPLIT_MAX_ITEMS = 20
# 쪼갰다고 볼 최소 질문 수. 원래 질문을 그대로 돌려준 1개는 쪼개지지 않은 것이다
MIN_SPLIT_PARTS = 2
# 질문 하나와 답 하나
REWRITE_MAX_TOKENS = 512
# 답 하나
REANSWER_MAX_TOKENS = 512
