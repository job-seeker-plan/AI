"""
채용 트렌드 분석: 직무를 고르면 (1) 전체 회사의 필수/우대 요구 스킬, (2) 회사별 비교와
신입 공채 시기, (3) LLM 요약, (4) 공고 원문 근거를 돌려준다.

사람인 API 연동에 실패해, 직접 수집한 공고와 보도자료로 확인한 공채 일정을 쓴다
(collected_postings.py 참고). 숫자는 전부 코드가 세고 LLM은 문장만 쓴다.
공고 수는 우리가 수집한 표본 크기일 뿐 회사의 채용 규모가 아니다.
엔드포인트(/hiring/season)와 company 파라미터는 BE를 안 고치려고 그대로 둔다(값은 쓰지 않음).
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter, defaultdict

from dotenv import load_dotenv
from openai import OpenAI

from .collected_postings import load_gongchae, load_postings, roles_for

load_dotenv()
logger = logging.getLogger(__name__)
_llm_client: OpenAI | None = None

CAVEAT = "⚠️ 잡코리아·링커리어 공고를 AI 도구로 소량 수집한 데이터이며 실시간 연동이 아니에요. 회사의 전체 공고를 대표하지 않아요."
MAX_SKILLS = 8
COMPARE_SKILLS = 5


def _get_llm_client() -> OpenAI | None:
    """키 없으면(아직 설정 전) None 반환 - 호출부에서 템플릿으로 폴백한다."""
    global _llm_client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    if _llm_client is None:
        _llm_client = OpenAI(api_key=api_key)
    return _llm_client


# =====================================================================
# 기업명 표준화 (Entity Resolution) - 관심기업 소수 스케일이라 수동 매핑 우선
# =====================================================================

_STRIP_PATTERN = re.compile(r"(주식회사|\(주\)|㈜)")


def normalize_company_name(name_raw: str) -> str:
    """"(주)삼성전자", "삼성전자㈜", "삼성전자 " -> "삼성전자" 로 정규화.
    이 정도 문자열 제거만으로 안 잡히는 케이스는 COMPANY_ALIASES에 수동으로 추가.

    앞뒤 공백만 strip()으로 제거하고 내부 공백은 건드리지 않는다 - "\\s+" 전체를 지우면
    "CJ ENM" 같은 다단어 회사명이 "CJENM"으로 뭉개져서, "(주)씨제이이엔엠"에서 정규화된
    "CJ ENM"과 서로 다른 company_id로 갈라진다."""
    return _STRIP_PATTERN.sub("", name_raw).strip()


# 정규화로도 안 잡히는 표기(완전히 다른 이름을 쓰는 경우)는 여기 수동 등록.
COMPANY_ALIASES: dict[str, str] = {
    "NAVER": "네이버",
    "라인플러스": "라인",
    "우아한형제들": "배달의민족",
    "당근마켓": "당근",
}

# 수집 대상 관심기업과 업종 태그.
COMPANY_INDUSTRY: dict[str, str] = {
    "네이버": "IT 플랫폼",
    "카카오": "IT 플랫폼",
    "당근": "IT 플랫폼",
    "라인": "IT 플랫폼",
    "쿠팡": "IT 플랫폼",
    "배달의민족": "IT 플랫폼",
    "토스": "IT 플랫폼",
    "네이버클라우드": "IT 플랫폼",
    "네이버제트": "IT 플랫폼",
    "넥슨": "게임",
    "크래프톤": "게임",
    "엔씨소프트": "게임",
    "넷마블": "게임",
    "하이브": "엔터·콘텐츠",
    "CJENM": "엔터·콘텐츠",
    "네이버웹툰": "엔터·콘텐츠",
    "네이버파이낸셜": "금융",
    "카카오페이": "금융",
    "카카오게임즈": "게임",
    "카카오엔터테인먼트": "엔터·콘텐츠",
    "카카오모빌리티": "IT 플랫폼",
    "카카오스타일": "IT 플랫폼",
    "토스뱅크": "금융",
    "토스씨엑스": "IT 플랫폼",
    "우아한청년들": "IT 플랫폼",
    "쿠팡풀필먼트서비스": "IT 플랫폼",
    "쿠팡로지스틱스서비스": "IT 플랫폼",
    "카카오뱅크": "금융",
    "신한은행": "금융",
    "하나은행": "금융",
    "우리은행": "금융",
    "현대카드": "금융",
    "LG전자": "전자·제조",
    "SK하이닉스": "전자·제조",
    "삼성전자": "전자·제조",
    "LG디스플레이": "전자·제조",
    "삼성SDI": "전자·제조",
    "기아": "자동차",
    "현대자동차": "자동차",
    "SK텔레콤": "IT서비스·통신",
    "LG유플러스": "IT서비스·통신",
    "신세계": "유통·소비재",
    "신세계푸드": "유통·소비재",
    "롯데쇼핑": "유통·소비재",
    "롯데웰푸드": "유통·소비재",
    "CJ제일제당": "유통·소비재",
    "CJ올리브영": "유통·소비재",
    "LG생활건강": "유통·소비재",
    "아모레퍼시픽": "유통·소비재",
    "포스코": "중공업·방산",
    "한화에어로스페이스": "중공업·방산",
}


def search_companies(query: str) -> list[dict]:
    """자동완성용 - COMPANY_INDUSTRY에서 query가 포함된 회사명만 찾는다(빈 문자열이면 전체).
    available_roles는 수집된 공고가 있는 세부 직무 - FE가 없는 직무 버튼을 흐리게 하는 데 쓴다."""
    q = query.strip().lower()
    roles_by_company: dict[str, set[str]] = defaultdict(set)
    for posting in load_postings():
        roles_by_company[resolve_company(posting["company"])].add(posting["role"])
    return [
        {"company": name, "industry": industry, "available_roles": sorted(roles_by_company[name])}
        for name, industry in COMPANY_INDUSTRY.items()
        if q in name.lower()
    ]


def resolve_company(name_raw: str) -> str:
    """canonical_name(표준 회사명)을 반환. 새 회사면 정규화된 이름을 그대로 씀."""
    normalized = normalize_company_name(name_raw)
    return COMPANY_ALIASES.get(normalized, normalized)


# =====================================================================
# 집계
# =====================================================================

def count_skills(postings: list[dict]) -> dict[str, Counter]:
    """스킬별 공고 수: 필수 / 우대로만 / 팀 사용 기술로만(요건 아님). 한 공고는 한 번만 센다."""
    counts = {"required": Counter(), "preferred": Counter(), "stack": Counter()}
    for p in postings:
        must = set(p.get("required_keywords", []))
        plus = set(p.get("preferred_keywords", [])) - must
        counts["required"].update(must)
        counts["preferred"].update(plus)
        counts["stack"].update(set(p.get("stack_keywords", [])) - must - plus)
    return counts


def skill_rows(counts: dict[str, Counter], skills: list[str]) -> list[dict]:
    return [{"skill": s, **{kind: counter[s] for kind, counter in counts.items()}} for s in skills]


def build_skill_table(postings: list[dict]) -> list[dict]:
    """언급된 공고가 많은 순(같으면 필수·우대로 적힌 쪽 먼저)."""
    counts = count_skills(postings)
    must, plus, stack = counts["required"], counts["preferred"], counts["stack"]
    skills = sorted(set(must) | set(plus) | set(stack), key=lambda s: (-(must[s] + plus[s] + stack[s]), -(must[s] + plus[s]), -must[s], s))
    return skill_rows(counts, skills[:MAX_SKILLS])


def describe_composition(postings: list[dict]) -> str:
    """"인턴 4건 · 2025년 공고". 인턴/경력이 섞이면 요구 수준이 달라서 항상 같이 보여준다."""
    kinds = Counter(p.get("employment_type") or "형태 미상" for p in postings)
    years = "·".join(sorted({p["posted_date"][:4] for p in postings}))
    return " · ".join(f"{k} {c}건" for k, c in kinds.most_common()) + f" · {years}년 공고"


def describe_recruit(postings: list[dict]) -> str:
    """채용 방식. 제목에 공채·상하반기가 있으면 공채, 나머지는 직무별 개별 공고(수시·상시)로 센다."""
    open_recruit = sum(bool(re.search(r"공채|공개\s?채용|상반기|하반기", p["title"])) for p in postings)
    return f"공채 {open_recruit} · 개별 {len(postings) - open_recruit}"


def gongchae_months(records: list[dict]) -> str:
    months = sorted({int(r["start_date"][5:7]) for r in records})
    if not months:
        return "기록 없음"
    return f"{months[0]}월" if len(months) == 1 else f"{months[0]}~{months[-1]}월"


def build_company_comparison(by_company: dict[str, list[dict]], skills: list[str]) -> list[dict]:
    result = []
    for company, postings in sorted(by_company.items(), key=lambda item: (-len(item[1]), item[0])):
        counts = count_skills(postings)
        records = load_gongchae(company)
        result.append({
            "company": company,
            "industry": COMPANY_INDUSTRY.get(company, "기타"),
            "postings": [
                {
                    "title": x["title"], "posted_date": x["posted_date"], "employment_type": x.get("employment_type", ""),
                    "source_url": x.get("source_url", ""),
                    "requirements": x.get("requirements", []), "preferred": x.get("preferred", []),
                    "required_keywords": x.get("required_keywords", []), "preferred_keywords": x.get("preferred_keywords", []),
                    "stack_keywords": x.get("stack_keywords", []),
                }
                for x in sorted(postings, key=lambda x: x["posted_date"], reverse=True)
            ],
            "n_postings": len(postings),
            "composition": describe_composition(postings),
            "recruit": describe_recruit(postings),
            "skills": skill_rows(counts, skills),
            "gongchae_months": gongchae_months(records),
            "gongchae": records,
        })
    return result


def _company_facts(company: str, by_company: dict[str, list[dict]]) -> dict:
    """조언의 근거가 되는 값은 전부 코드가 센다. LLM은 이 값과 공고 문장으로 글만 쓴다."""
    mine = by_company[company]
    others = [p for name, group in by_company.items() if name != company for p in group]
    names = lambda table: [row["skill"] for row in table]
    mine_top, others_top = names(build_skill_table(mine)), names(build_skill_table(others))
    years = sorted({p["posted_date"][:4] for p in mine})
    return {
        "n": len(mine),
        "composition": describe_composition(mine),
        "recruit": describe_recruit(mine),
        "others_recruit": describe_recruit(others),
        "yearly": [
            (y, len(group), [f"{r['skill']} {r['required'] + r['preferred']}건" for r in build_skill_table(group)[:5]])
            for y in years for group in [[p for p in mine if p["posted_date"].startswith(y)]]
        ],
        "mine_top": mine_top[:6],
        "others_top": others_top[:6],
        "only_mine": [s for s in mine_top if s not in others_top][:5],
        "n_others": len(others),
    }


def generate_company_advice(job_family: str, company: str, by_company: dict[str, list[dict]]) -> dict | None:
    if company not in by_company:
        return None
    f = _company_facts(company, by_company)
    top = ", ".join(f["mine_top"][:3]) or "공고에 적힌 스킬 없음"
    fallback = {
        "headline": f"{company} {job_family} 준비의 핵심: {top}",
        "recent": f"{company} 수집 공고 {f['n']}건에서 자주 나온 스킬은 {top}예요.",
        "change": "연도별 변화는 위 표에서 확인해 주세요.",
        "compare": f"다른 기업과 비교해 {company}에서만 보이는 것은 {', '.join(f['only_mine']) or '뚜렷하지 않아요'}.",
        "prepare": [f"{skill} 준비하기" for skill in f["mine_top"][:3]],
    }
    client = _get_llm_client()
    if client is None:
        return fallback

    yearly = "\n".join(f"- {y}년 (공고 {n}건): {', '.join(skills) or '없음'}" for y, n, skills in f["yearly"])
    texts = "\n".join(
        f"[{p['posted_date'][:4]} / {p.get('employment_type', '')}] {p['title']}\n 필수: {' '.join(p.get('requirements', []))}\n 우대: {' '.join(p.get('preferred', []))}"
        for p in sorted(by_company[company], key=lambda p: p["posted_date"], reverse=True)[:25]
    )
    # 받침이 있으면 "은", 없으면 "는".
    topic = "은" if (ord(company[-1]) - 0xAC00) % 28 else "는"
    prompt = f"""{company}의 {job_family} 직무를 준비하는 취업준비생에게 조언해주세요.

[코드가 센 값]
{company} 공고: {f['n']}건 ({f['composition']})
연도별 자주 나온 스킬:
{yearly}
{company} 상위 스킬: {', '.join(f['mine_top'])}
다른 기업 {f['n_others']}건의 상위 스킬: {', '.join(f['others_top'])}
{company}에서 상대적으로 두드러지는 스킬: {', '.join(f['only_mine']) or '없음'}

[{company} 공고 문장]
{texts}

JSON으로만 답하세요. 키와 내용:
"headline": {company}을 꼭 넣은 핵심 한 줄 (40자 안팎)
"recent": 요즘(가장 최근 연도) {company}이 중시하는 것 1~2문장
"change": 해가 갈수록 무엇이 새로 보이거나 줄었는지 1~2문장. 연도가 하나뿐이면 비교할 수 없다고 쓰세요.
"compare": "{company}{topic} 타 기업에 비해 ..." 로 시작하는 1~2문장
"prepare": 지금 준비할 것 3개의 문자열 배열. 각각 무엇을 해보면 좋은지 구체적으로 한 문장.

규칙:
- 위에 있는 내용만 근거로 쓰고 새로운 숫자·스킬·시기를 만들지 마세요.
- 공고 수가 적으면 "수집한 공고 기준"이라고 밝히고 단정하지 마세요.
- 채용 방식(공채·수시·상시)은 쓰지 마세요. 따로 계산해 붙입니다.
- 경력직 공고의 요건은 신입이 당장 갖춰야 할 것처럼 말하지 마세요."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        advice = {key: str(data.get(key) or fallback[key]) for key in ("headline", "recent", "change", "compare")}
        advice["prepare"] = [str(x) for x in data.get("prepare") or fallback["prepare"]][:3]
        # 채용 방식은 LLM이 거꾸로 쓴 적이 있어 코드가 센 값으로 문장을 만든다.
        if f["recruit"] != f["others_recruit"] and any(not r.startswith("공채 0 ") for r in (f["recruit"], f["others_recruit"])):
            advice["compare"] += f" 채용 방식은 수집한 공고 기준으로 {company} {f['recruit']}건, 다른 기업 {f['others_recruit']}건이에요."
        return advice
    except Exception:
        logger.exception("회사 조언 생성 실패 (company=%s, job_family=%s)", company, job_family)
        return fallback


def _fetch_jd_evidence(job_family: str, table: list[dict]) -> list[dict]:
    """상위 스킬을 벡터 쿼리로 써서 공고 본문 근거를 가져온다. pgvector DB가 연결 안 돼도
    나머지 결과는 완성되므로 빈 리스트로 폴백하되 원인은 로그에 남긴다."""
    try:
        from .jd_embeddings import get_jd_evidence
        skill_query = ", ".join(item["skill"] for item in table) or None
        return get_jd_evidence(roles_for(job_family), query=skill_query)
    except Exception:
        logger.exception("jd_evidence 조회 실패 (job_family=%s)", job_family)
        return []


# =====================================================================
# FastAPI 엔드포인트에서 호출하는 진입점
# =====================================================================

def get_hiring_season(job_family: str, company: str = "전체") -> dict:
    """job_family는 대분류("데이터") 또는 세부 직무("데이터분석가")."""
    roles = roles_for(job_family)
    selected = [p for p in load_postings() if p["role"] in roles]
    by_company: dict[str, list[dict]] = defaultdict(list)
    for posting in selected:
        by_company[resolve_company(posting["company"])].append(posting)

    result = {
        "job_family": job_family,
        "n_postings_analyzed": len(selected),
        "composition": "",
        "skills": [],
        "companies": [],
        "jd_evidence": [],
        "basis": "선택한 직무의 수집 공고가 없어요.",
        "company_advice": None,
        "caveat": CAVEAT,
    }
    if selected and company != "전체":
        # 회사 조언만 필요한 호출 - 다른 생성·검색은 건너뛴다.
        result["basis"] = ""
        result["company_advice"] = generate_company_advice(job_family, resolve_company(company), by_company)
    elif selected:
        table = build_skill_table(selected)
        result["composition"] = describe_composition(selected)
        result["skills"] = table
        result["companies"] = build_company_comparison(by_company, [s["skill"] for s in table[:COMPARE_SKILLS]])
        result["basis"] = ""
        result["jd_evidence"] = _fetch_jd_evidence(job_family, table)
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(get_hiring_season("AI"), ensure_ascii=False, indent=2))
