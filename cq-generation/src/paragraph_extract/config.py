import re
from functools import cache
from pathlib import Path

from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

from llm.prompt import Prompts


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    odl_base_url: str = "http://localhost:48672"
    # 기본값: H100 1장, gemma-4-31b-it 단독 측정
    paragraph_extract_concurrency: PositiveInt = 16


@cache
def get_settings() -> Settings:
    return Settings()


# ODL 컨테이너의 변환 엔드포인트 계약(multipart `file` → ODL JSON)
ODL_CONVERT_PATH = "/api/v1/parser-odl"
# 컨테이너는 파일명을 다운로드 이름에만 쓴다
ODL_UPLOAD_FILENAME = "document.pdf"
# ODL 컨테이너가 받는 PDF 상한(50MB)
ODL_MAX_PDF_BYTES = 50 * 1024 * 1024
# 컨테이너가 JVM을 120s에 끊고 504를 준다. 그 위에 50MB 업로드와 응답 전송 30s
ODL_REQUEST_TIMEOUT_SECONDS = 150.0
# 표/이미지/캡션은 문단이 아니다. `list`는 텍스트 없는 컨테이너라 자연히 빠진다
TEXT_BLOCK_TYPES = frozenset({"paragraph", "heading", "list item", "text block"})
# 창 입력 ≈ 40 후보 × 3줄 × 70자 ≈ 4.7k 토큰(후보 줄 1.8자/토큰, 측정 2026-11-03).
# 최근 heading, 프롬프트, `WINDOW_MAX_TOKENS`를 더해도 16384 토큰 컨텍스트에 들어간다
WINDOW_CANDIDATES = 40
# ODL은 "Chapter 3" 같은 라벨을 heading 바로 앞 paragraph 한 블록으로 찍는다
CANDIDATE_OVERLAP = 1
RECENT_TAIL = 5
LINE_TEXT_CHARS = 64
# 자식 heading은 부모보다 한 단계만 깊다
MAX_DEPTH_STEP = 1
# 6개 문서에서 창 폐기가 문서당 0-4건(측정 2026-11-05, gemma-4-31B-it, TSV 줄, 동시 16)
WINDOW_BLOCKS = 40
PARAGRAPH_EXTRACT_CONCURRENCY = get_settings().paragraph_extract_concurrency
# U+F000-U+F0FF는 Symbol 글꼴 기호(예: U+F06C)가 PDF 텍스트에 남는 사용자 정의 영역이다
BULLET_START = re.compile(r"^[-●■▪○•\uf000-\uf0ff]")
# 사용자 정의 영역 기호는 글꼴 없이 읽을 수 없다
PRIVATE_USE_BULLET = re.compile(r"^[\uf000-\uf0ff]")
# 글꼴 없이 읽히는 bullet 기호(U+2022)
BULLET_MARK = "•"
# 뒤 단계 프롬프트의 계약: 줄 앞 공백 두 칸이 bullet depth 하나다
BULLET_INDENT = "  "
# IPB-FULL bullet 1,381: 같은 depth 흔들림 ≤ 2pt, depth 간격 18pt (2026-11-18)
INDENT_TOLERANCE_PT = 3.0
# 이보다 긴 block을 본문 줄로 본다(IPB-FULL 들여쓰기 실험, 2026-11-18)
MARGIN_LINE_CHARS = 40
# 창 응답 ≈ heading 40개 × 20토큰 = 800토큰. 서빙 컨텍스트는 입력+출력 16384 토큰(측정 2026-11-03)
WINDOW_MAX_TOKENS = 2000
# 창 답이 후보 밖 range 를 하나쯤 낼 수 있다. 후보 수의 두 배는 반복이다
RANGE_ITEMS_FACTOR = 2
PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPTS = Prompts(PROMPTS_DIR)
HEADING_INSTRUCTIONS_PATH = PROMPTS_DIR / "heading.instructions.txt"
HEADING_FORMAT_PATH = PROMPTS_DIR / "heading.format.txt"
PARAGRAPH_INSTRUCTIONS_PATH = PROMPTS_DIR / "paragraph.instructions.txt"
PARAGRAPH_FORMAT_PATH = PROMPTS_DIR / "paragraph.format.txt"
