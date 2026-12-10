"""링커리어 공고 목록(txt) -> 본문 수집 -> LLM 직무 분류·요건 추출 -> 검토용 파일 -> 데이터에 병합.

  python scripts/collect_pipeline.py run  <회사_목록.txt ...> [--limit 30]   # 검토용 파일까지만
  python scripts/collect_pipeline.py merge <회사_목록.txt>             # 검토 후 데이터에 병합

원칙: 한 건씩 3초 간격, 200이 아니면 전체 중단, 요건이 없으면 버림.
글자 공고의 업무·요건·우대 문장은 원문에 실제로 있는 줄만 남긴다.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz  # PyMuPDF: 긴 이미지를 잘라 읽는 데 사용
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "app" / "hiring_agent" / "data" / "collected_postings.json"
sys.path.insert(0, str(ROOT / "app" / "hiring_agent"))
from collected_postings import JOB_CATEGORIES  # noqa: E402

ROLES = [role for roles in JOB_CATEGORIES.values() for role in roles]
MODEL = "gpt-5-mini"    # gpt-4o는 이미지의 문장을 지어내는 경우가 있었다
PRICE = (0.25, 2.00)    # 달러/100만 토큰(입력, 출력), 어림값
MIN_TEXT = 500          # 본문 글자가 이보다 적으면 이미지를 읽는다
SLICE_HEIGHT, MAX_SLICES = 760, 24  # 낮게 잘라야 글자가 축소되지 않는다
DELAY = 3
# 직군 9개에 없는 직무는 LLM이 가끔 끼워 넣어서 제목으로 한 번 더 거른다.
OUT_OF_SCOPE = re.compile(r"상담사|심리|간호|약사|방사선|안전관리|보건관리|기능직|수리 ?기사|생산직|Operator|Maintenance|통번역|통역|비서|소방|바리스타|조리사|라이더|영업 ?(담당|사원|직|직군|관리자)")
# 제목에 이 단어가 있는 공고만 받는다(분야 태그까지 보면 거의 다 걸려서 제목만 본다).
IN_SCOPE = re.compile(
    r"데이터|\bAI\b|\bML\b|머신러닝|개발|엔지니어|프론트|백엔드|서버|서비스 ?기획|\bP[MO]\b|기획|마케|브랜드|CRM|콘텐츠"
    r"|디자인|디자이너|\bUX|\bUI\b|사업|전략|리서치|운영|\bMD\b|인사|\bHR\b|총무|법무|재무|회계|구매"
    r"|Data|Analy|Engineer|Developer|Software|\bSW\b|Frontend|Backend|Server|Android|\biOS\b|DevOps|Security"
    r"|Product|Planner|Planning|Strategy|Business|Marketing|Marketer|Communication|Brand|Content|Design"
    r"|Operation|Recruit|Talent|People|Legal|Counsel|Finance|Account|Treasury|Tax|Procurement|\bSCM\b|Research",
    re.I)
# 링커리어 목록 한 줄은 "제목 분야/태그, ... 경력 지역"이라 태그 앞에서 자른다.
TITLE_END = re.compile(r"\s+(?:[가-힣A-Za-z]+/[가-힣A-Za-z/()]+|기타)(?=,| 외 | 신입| 경력| 인턴| 계약)"
                       r"|\s+(?:신입|경력직|인턴|계약직)(?=,| )(?=.*~)")


def list_title(line: str) -> str:
    match = TITLE_END.search(line)
    return line[:match.start()] if match else line


SINCE = "2020-01-01"
SINCE_ID = 30000        # 링커리어 공고 번호가 이보다 작으면 2020년 이전
BATCH = 20
NETWORK_RETRIES = 20    # 15초씩 최대 5분 기다린다
WORKERS = 8             # LLM 요청 동시 실행 수(링커리어 요청은 한 건씩)
usage = [0, 0]


def api_key() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    for env in (ROOT / ".env", ROOT.parent / "BE" / ".env"):
        if env.exists():
            match = re.search(r"^OPENAI_API_KEY=[\"']?([^\"'\r\n]+)", env.read_text(encoding="utf-8"), re.M)
            if match:
                return match.group(1).strip()
    sys.exit("OPENAI_API_KEY가 없습니다(AI/.env 또는 BE/.env).")


def fetch(url: str, path: Path, delay: float = DELAY) -> bytes:
    if path.exists() and path.stat().st_size:
        return path.read_bytes()
    body = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
    path.write_bytes(body)
    time.sleep(delay)
    return body


def day(ms) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone(dt.timedelta(hours=9))).date().isoformat() if ms else ""


def parse(aid: str, page: str) -> dict:
    data = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    state = json.loads(data.group(1))["props"]["pageProps"]["__APOLLO_STATE__"]
    activity = state.get(f"Activity:{aid}", {})
    body = "".join(v.get("text", "") for k, v in state.items() if k.startswith("ActivityText:"))
    text = re.sub(r"<(br|/p|/li|/div|/h\d|/tr)[^>]*>", "\n", body)
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).replace("\xa0", " ")
    return {
        "title": activity.get("title", ""),
        "posted": day(activity.get("recruitStartAt")),
        "closing": day(activity.get("recruitCloseAt")),
        "text": "\n".join(line.strip() for line in text.split("\n") if line.strip()),
        "images": [html.unescape(u) for u in re.findall(r'<img[^>]+src="([^"]+)"', body) if u.startswith("https://")],
    }


def image_parts(urls: list[str], cache: Path, aid: str) -> list[dict]:
    parts: list[dict] = []
    for i, url in enumerate(urls[:6]):
        raw = cache / f"{aid}-{i}.img"
        try:
            fetch(url, raw, delay=0.2)
            doc = fitz.open(stream=raw.read_bytes())
            page = doc[0]
            pix = fitz.Pixmap(raw.read_bytes())
        except Exception as error:
            print(f"    이미지 실패 {url}: {error}")
            continue
        scale = pix.width / page.rect.width  # 페이지 좌표 -> 원본 픽셀
        step = SLICE_HEIGHT / scale
        top = 0.0
        while top < page.rect.height and len(parts) < MAX_SLICES:
            clip = fitz.Rect(0, top, page.rect.width, min(top + step, page.rect.height))
            png = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip).tobytes("png")
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode(), "detail": "high"}})
            top += step
    return parts


def extract(client: OpenAI, company: str, parsed: dict, vocabulary: list[str], images: list[dict]) -> dict:
    prompt = f"""채용공고 하나를 JSON으로 정리하세요. 회사: {company} / 제목: {parsed['title']}

JSON 키:
"skip_reason": 다음 중 하나면 이유 문자열, 아니면 null
  - 직무별 업무·요건이 없음(학력·병역·경력연수 같은 공통 조건만 있어도 해당)
  - 여러 직무를 한 번에 뽑는 공고라 직무 하나로 정할 수 없음
  - 아래 직무 목록 어디에도 맞지 않음(예: 영업, 생산, 간호, 기계·화학·전기 등 하드웨어 연구개발)
  - 채용 공고가 아님(장학생·계약학과·설명회·공모전·교육과정 모집)
직무 판단 주의: "AI/ML"은 AI·머신러닝 모델이나 AI 서비스를 직접 개발하는 일일 때만. AI 데이터센터용 장비 설계처럼 AI가 배경일 뿐이면 해당 없음.
  - 상담·의료·수리·설치·현장 기능직
CI/CD·DevOps·플랫폼 엔지니어링은 "소프트웨어개발자"입니다("서비스운영" 아님).
요건 문장에는 소제목(■ …), 병역·해외여행·보훈·지원서 작성 안내를 넣지 말고 키워드로도 쓰지 마세요.
"role": 직무 목록 중 정확히 하나 {ROLES}
"experience_level": "신입" | "경력" | "신입·경력" | "인턴" | "명시 없음"
데이터 라벨링·데이터 구축 보조는 "서비스운영"입니다.
"서비스운영"은 다른 직무에 안 맞을 때만 고르세요. 마케팅·프로모션 운영은 마케팅 직무, 상품 소싱·CM은 "MD", 콘텐츠·영상 제작 운영은 "콘텐츠·브랜드디자이너"입니다.
"employment_type": "정규직" | "계약직" | "인턴" | "형태 미상"  (공고에 적힌 경우만, 추측 금지)
"responsibilities", "requirements", "preferred": 담당업무 / 자격요건 / 우대사항 문장 배열. 원문 문장을 글머리표만 떼고 글자 그대로 옮기세요. 요약·수정·생성 금지.
"required_keywords": 자격요건에 적힌 기술·역량의 짧은 이름만
"preferred_keywords": 우대사항에 적힌 기술·역량의 짧은 이름만
"stack_keywords": "개발환경·사용 기술"처럼 요건이 아닌 안내에 적힌 기술

키워드는 같은 뜻이면 아래 기존 표기를 쓰세요:
{', '.join(vocabulary)}
"""
    content: list[dict] = [{"type": "text", "text": prompt}]
    if images:
        content += images
    else:
        content.append({"type": "text", "text": "[공고 본문]\n" + parsed["text"][:12000]})
    response = client.chat.completions.create(
        model=MODEL, reasoning_effort="low", response_format={"type": "json_object"}, max_completion_tokens=10000,
        messages=[{"role": "user", "content": content}],
    )
    usage[0] += response.usage.prompt_tokens
    usage[1] += response.usage.completion_tokens
    return json.loads(response.choices[0].message.content or "{}")


ALIASES = {"엑셀": "Excel", "파워포인트": "PowerPoint", "피그마": "Figma", "포토샵": "Photoshop",
           "일러스트레이터": "Illustrator", "파이썬": "Python", "의사소통": "커뮤니케이션"}
NOT_SKILL = re.compile(r"병역|석사|박사|학력|학위|해외여행|보훈|장애|취업보호|전공|졸업|\d+년")


def clean_keywords(words: list, vocabulary: list[str]) -> list[str]:
    """직무명·지원 조건은 빼고, 같은 뜻은 이미 쓰는 표기로 맞춘다."""
    known = {k.replace(" ", "").lower(): k for k in vocabulary}
    roles = {r.replace(" ", "").lower() for r in ROLES + list(JOB_CATEGORIES)}
    result: list[str] = []
    for word in words:
        word = re.sub(r"\s*(보유|경험|역량|능력|이해도|이해|스킬)$", "", str(word).strip()).strip()
        word = ALIASES.get(word, word)
        key = word.replace(" ", "").lower()
        if not word or len(word) > 25 or key in roles or NOT_SKILL.search(word):
            continue
        word = known.get(key, word)
        if word not in result:
            result.append(word)
    return result


def squash(text: str) -> str:
    return re.sub(r"[\s\-•·∙*ㆍ○●▪■]+", "", text)


def company_of(list_path: Path) -> str:
    return list_path.stem.removesuffix("_목록")


def staging_path(list_path: Path) -> Path:
    return list_path.parent / "_pipeline" / f"{company_of(list_path)}_검토.json"


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def run(list_path: Path, limit: int) -> None:
    company = company_of(list_path)
    cache = list_path.parent / "_pipeline" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    existing = load_json(DATA_PATH, [])
    have = {m.group(1) for p in existing if (m := re.search(r"linkareer\.com/activity/(\d+)", p.get("source_url", "")))}
    staged = load_json(staging_path(list_path), {"added": [], "skipped": {}})
    done = {p["posting_id"].split("-")[1] for p in staged["added"]} | set(staged["skipped"])
    vocabulary: dict[str, int] = {}
    for p in existing:
        for k in p["required_keywords"] + p["preferred_keywords"]:
            vocabulary[k] = vocabulary.get(k, 0) + 1
    top_words = sorted(vocabulary, key=lambda k: -vocabulary[k])[:150]

    ids: dict[str, str] = {}
    for line in list_path.read_text(encoding="utf-8-sig").splitlines():
        if m := re.search(r"linkareer\.com/activity/(\d+)", line):
            ids.setdefault(m.group(1), line.split("|")[0])
    todo = [i for i in sorted(ids, key=int, reverse=True)
            if i not in have and i not in done and int(i) >= SINCE_ID and IN_SCOPE.search(list_title(ids[i])) and not OUT_OF_SCOPE.search(ids[i])][:limit]
    print(f"{company}: 목록 {len(ids)} / 이번에 처리 {len(todo)}")
    client = OpenAI(api_key=api_key())

    def analyze(aid: str, parsed: dict, images: list[dict]):
        result = extract(client, company, parsed, top_words, images)
        lines = {k: [str(x).strip() for x in result.get(k) or [] if str(x).strip()] for k in ("responsibilities", "requirements", "preferred")}
        if not images:  # 글자 공고는 원문에 있는 문장만 남긴다
            source = squash(parsed["text"])
            lines = {k: [x for x in v if squash(x) in source] for k, v in lines.items()}
        reason = result.get("skip_reason")
        if not reason and OUT_OF_SCOPE.search(re.sub(r"\[[^\]]*\]", "", parsed["title"])):
            reason = "직군에 없는 직무(제목)"
        if not reason and result.get("role") not in ROLES:
            reason = "직무 목록에 없음"
        if not reason and not lines["requirements"]:
            reason = "원문에서 확인되는 자격요건 없음"
        if not reason and not parsed["posted"]:
            reason = "접수 시작일 없음"
        return result, lines, reason

    started = time.time()
    stopped, failures = False, 0
    for start in range(0, len(todo), BATCH):
      if stopped:
        break
      with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {}
        for aid in todo[start:start + BATCH]:  # 받기는 한 건씩, 분석은 동시에
            page = error = None
            for attempt in range(NETWORK_RETRIES):
                try:
                    page = fetch(f"https://linkareer.com/activity/{aid}", cache / f"{aid}.html").decode("utf-8")
                    break
                except urllib.error.HTTPError as http_error:  # 사이트가 거절: 이 주소는 다시 요청하지 않는다
                    error = http_error
                    break
                except OSError as network_error:  # 와이파이 전환 등: 잠시 기다렸다가 다시
                    error = network_error
                    print(f"  연결 끊김, 15초 뒤 다시 ({attempt + 1}/{NETWORK_RETRIES})")
                    time.sleep(15)
            if page is None:
                if not isinstance(error, urllib.error.HTTPError):
                    print("중단: 인터넷 연결이 돌아오지 않아요. 다시 실행하면 이어집니다.")
                    stopped = True
                    break
                failures += 1
                print(f"  {aid} 요청 실패 ({error}) - 다시 요청하지 않음")
                staged["skipped"][aid] = f"요청 실패 | {error}"
                staging_path(list_path).parent.mkdir(exist_ok=True)
                staging_path(list_path).write_text(json.dumps(staged, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(DELAY)
                if failures >= 3:
                    print("중단: 연속 3번 실패. 링커리어가 막는 중일 수 있어요.")
                    stopped = True
                    break
                continue
            failures = 0
            try:
                parsed = parse(aid, page)
                bare = re.sub(r"\[[^\]]*\]", "", parsed["title"])
                if parsed["posted"] < SINCE or OUT_OF_SCOPE.search(bare):
                    staged["skipped"][aid] = f"기간 밖 또는 직군 밖(제목) | {bare[:60]}"
                    continue
                images = image_parts(parsed["images"], cache, aid) if len(parsed["text"]) < MIN_TEXT else []
                if len(parsed["text"]) < MIN_TEXT and not images:
                    raise ValueError("본문과 이미지 없음")
            except Exception as error:
                print(f"  {aid} 처리 실패: {error}")
                continue
            jobs[pool.submit(analyze, aid, parsed, images)] = (aid, parsed, images)

        for job in as_completed(jobs):
            aid, parsed, images = jobs[job]
            try:
                result, lines, reason = job.result()
            except Exception as error:
                print(f"  {aid} 처리 실패: {error}")
                continue

            title = re.sub(r"^\[[^\]]+\]\s*", "", parsed["title"])
            if reason:
                staged["skipped"][aid] = f"{reason} | {title[:60]}"
                print(f"  - {aid} 제외: {reason}")
            else:
                item = {
                    "posting_id": f"linkareer-{aid}", "company": company, "title": title,
                    "role": result["role"], "job_tags": [result["role"]],
                    "experience_level": result.get("experience_level") or "명시 없음",
                    "employment_type": result.get("employment_type") or "형태 미상",
                    "posted_date": parsed["posted"], "closing_date": parsed["closing"],
                    "source_url": f"https://linkareer.com/activity/{aid}",
                    "collected_at": dt.date.today().isoformat(),
                    "required_keywords": clean_keywords(result.get("required_keywords") or [], top_words),
                    "preferred_keywords": clean_keywords(result.get("preferred_keywords") or [], top_words),
                    **lines,
                    "extracted_by": MODEL + (" image" if images else ""),
                }
                if result.get("stack_keywords"):
                    item["stack_keywords"] = [str(x) for x in result["stack_keywords"]]
                staged["added"].append(item)
                print(f"  + {aid} {result['role']} {'(이미지)' if images else ''} {title[:40]}")
            staging_path(list_path).write_text(json.dumps(staged, ensure_ascii=False, indent=2), encoding="utf-8")

    if stopped:
        sys.exit(2)
    print(f"걸린 시간 {time.time() - started:.0f}초")
    staging_path(list_path).parent.mkdir(exist_ok=True)
    staging_path(list_path).write_text(json.dumps(staged, ensure_ascii=False, indent=2), encoding="utf-8")
    cost = usage[0] / 1e6 * PRICE[0] + usage[1] / 1e6 * PRICE[1]
    print(f"누적 검토: 추가 {len(staged['added'])} / 제외 {len(staged['skipped'])} · 이번 비용 약 ${cost:.3f}")
    print(f"검토 파일: {staging_path(list_path)}")


def merge(list_path: Path) -> None:
    staged = load_json(staging_path(list_path), {"added": []})
    data = load_json(DATA_PATH, [])
    have = {p["posting_id"] for p in data}
    new = [p for p in staged["added"] if p["posting_id"] not in have]
    text = json.dumps(data + new, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\r\n"
    DATA_PATH.write_bytes(text.encode("utf-8"))
    print(f"병합 {len(new)}건 / 전체 {len(data) + len(new)}건")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "merge"])
    parser.add_argument("list_files", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=100000)
    args = parser.parse_args()
    handled: set[Path] = set()
    while True:  # 폴더를 주면 돌리는 중에 새로 넣은 목록도 이어서 처리한다
        files = [f for entry in args.list_files for f in (sorted(entry.glob("*_목록.txt")) if entry.is_dir() else [entry])]
        waiting = [f for f in files if f not in handled]
        if not waiting:
            break
        handled.add(waiting[0])
        run(waiting[0], args.limit) if args.command == "run" else merge(waiting[0])
