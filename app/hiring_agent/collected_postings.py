"""
수동 수집 공고(data/collected_postings.json) 로더 + 직무 대분류 매핑.

사람인 API 연동에 실패해, 잡코리아·링커리어 공개 공고를(본문은 항목별로 요약해) AI 도구의 도움을 받아 소량 옮겨 적은
데이터를 쓴다(실시간 연동 아님). 공고 한 건은 JSON에 한 번만 적고, 기업 분석 통계와
JD 근거 검색이 같은 파일을 읽는다. 신입 공채 일정(data/gongchae_history.json)은
보도자료·기사에서 옮긴 것으로 항목마다 출처 링크를 둔다.

공고를 추가할 때:
- role은 아래 JOB_CATEGORIES의 세부 직무 중 하나만 고른다(태그가 여러 개면 제목·담당업무 기준).
- posted_date는 상세 페이지의 "접수 시작일"이다. 없으면 제외된다.
- required_keywords는 자격요건에, preferred_keywords는 우대사항에 적힌 기술만 넣는다.
  "팀에서 쓰는 기술"처럼 요건이 아닌 안내는 stack_keywords(선택)에 넣는다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# 공고 파일은 .gitignore 대상이라 이미지에 없다. 배포 환경(Render Secret File 등)에서는
# COLLECTED_POSTINGS_PATH로 위치를 지정한다(예: /etc/secrets/collected_postings.json).
DATA_PATH = Path(os.getenv("COLLECTED_POSTINGS_PATH") or Path(__file__).parent / "data" / "collected_postings.json")
GONGCHAE_PATH = Path(__file__).parent / "data" / "gongchae_history.json"

# 대분류 -> 잡코리아 세부 직무. FE의 hiringJobCategories(constants.tsx)와 같이 고칠 것.
JOB_CATEGORIES: dict[str, list[str]] = {
    "데이터": ["데이터분석가", "데이터엔지니어", "데이터사이언티스트"],
    "AI": ["AI/ML연구원", "AI/ML엔지니어", "MLOps엔지니어", "AI서비스개발자"],
    "개발": ["백엔드개발자", "프론트엔드개발자", "앱개발자", "웹개발자", "소프트웨어개발자"],
    "서비스기획": ["웹기획", "PL·PM·PO"],
    "마케팅": ["마케팅기획", "퍼포먼스마케터", "브랜드마케터", "CRM마케터"],
    "사업·전략": ["사업기획", "전략·리서치"],
    "디자인": ["UX/UI디자이너", "콘텐츠·브랜드디자이너"],
    "운영·MD": ["서비스운영", "MD"],
    "경영지원": ["인사·채용", "총무·법무", "재무·회계·구매"],
}


def roles_for(job_family: str) -> list[str]:
    """대분류면 하위 세부 직무 전부, 세부 직무면 그것 하나."""
    return JOB_CATEGORIES.get(job_family, [job_family])


def load_postings() -> list[dict]:
    postings = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    return [p for p in postings if p.get("posted_date")]


def load_gongchae(company: str) -> list[dict]:
    records = json.loads(GONGCHAE_PATH.read_text(encoding="utf-8"))
    return sorted((r for r in records if r["company"] == company), key=lambda r: r["start_date"])


def jd_chunks(posting: dict) -> list[str]:
    sections = (("담당업무", "responsibilities"), ("자격요건", "requirements"), ("우대사항", "preferred"))
    return [f"{label}: {' '.join(posting[key])}" for label, key in sections if posting.get(key)]
