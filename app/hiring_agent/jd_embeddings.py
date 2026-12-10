"""
JD(채용공고 본문) RAG - OpenAI 임베딩(text-embedding-3-small) 사용.

기본 1536차원을 dimensions=384로 잘라서 요청 - job_jd_embeddings 테이블의
VECTOR(384)와 맞추고, 가계부AI RAG의 user_context_embeddings 테이블도 같은
384차원이라 두 테이블이 같은 pgvector 확장을 공유해도 임베딩 계열이 다르지 않게 통일.

DB 연결 정보는 지금은 로컬 테스트용 pgvector 컨테이너(포트 5433)를 가리킨다.
나중에 BE 공용 DB로 옮기면 DATABASE_* 환경변수만 바꾸면 됨(코드 수정 불필요).
"""
from __future__ import annotations

import os

import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

from .collected_postings import jd_chunks, load_postings

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 384

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY가 .env에 없습니다 - AI/.env 확인할 것")
        _client = OpenAI(api_key=api_key)
    return _client


def embed_text(text: str) -> list[float]:
    """텍스트 하나를 384차원 벡터로 변환."""
    response = _get_client().embeddings.create(
        model=EMBEDDING_MODEL, input=text, dimensions=EMBEDDING_DIM
    )
    return response.data[0].embedding


def embed_texts(texts: list[str]) -> list[list[float]]:
    """여러 개를 한 번의 API 호출로 변환(건별 호출보다 빠르고 저렴)."""
    response = _get_client().embeddings.create(
        model=EMBEDDING_MODEL, input=texts, dimensions=EMBEDDING_DIM
    )
    return [item.embedding for item in response.data]


def get_connection():
    return psycopg2.connect(
        host=os.getenv("PGVECTOR_HOST", "localhost"),
        port=int(os.getenv("PGVECTOR_PORT", "5433")),
        dbname=os.getenv("PGVECTOR_DB", "jobtest"),
        user=os.getenv("PGVECTOR_USER", "postgres"),
        password=os.getenv("PGVECTOR_PASSWORD", "test1234"),
    )


def store_jd_chunks(chunks: list[dict]) -> None:
    """chunks: [{posting_id, company_id, job_family, posted_date, chunk_text}, ...]"""
    texts = [c["chunk_text"] for c in chunks]
    embeddings = embed_texts(texts)

    conn = get_connection()
    cur = conn.cursor()
    for chunk, embedding in zip(chunks, embeddings):
        cur.execute(
            """INSERT INTO job_jd_embeddings (posting_id, company_id, job_family, posted_date, chunk_text, embedding)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (chunk["posting_id"], chunk["company_id"], chunk["job_family"],
             chunk["posted_date"], chunk["chunk_text"], embedding),
        )
    conn.commit()
    cur.close()
    conn.close()
    print(f"{len(chunks)}건 저장 완료")


def search_jd_chunks(roles: list[str], query: str | None = None, top_k: int = 3) -> list[dict]:
    """세부 직무로 먼저 필터링 후, query가 있으면 유사도 검색으로 top_k만 추림.
    query가 없으면 최신순으로 top_k 반환 - 굳이 임베딩 검색 안 함."""
    conn = get_connection()
    cur = conn.cursor()

    if query:
        query_embedding = embed_text(query)
        cur.execute(
            """SELECT company_id, chunk_text, posted_date, embedding <=> %s::vector AS distance
               FROM job_jd_embeddings
               WHERE job_family = ANY(%s)
               ORDER BY distance ASC LIMIT %s""",
            (query_embedding, roles, top_k),
        )
        rows = [{"company": r[0], "chunk_text": r[1], "posted_date": str(r[2]), "distance": float(r[3])} for r in cur.fetchall()]
    else:
        cur.execute(
            """SELECT company_id, chunk_text, posted_date FROM job_jd_embeddings
               WHERE job_family = ANY(%s)
               ORDER BY posted_date DESC LIMIT %s""",
            (roles, top_k),
        )
        rows = [{"company": r[0], "chunk_text": r[1], "posted_date": str(r[2]), "distance": None} for r in cur.fetchall()]

    cur.close()
    conn.close()
    return rows


def sync_collected_chunks() -> None:
    """DB를 data/collected_postings.json과 맞춘다 - 파일에 없는 공고(예전 목업 포함)는 지우고,
    새로 추가됐거나 내용이 바뀐 공고만 다시 임베딩한다."""
    wanted = {p["posting_id"]: p for p in load_postings() if jd_chunks(p)}

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT posting_id, company_id, job_family, posted_date, chunk_text FROM job_jd_embeddings")
    stored: dict[str, set] = {}
    for posting_id, company_id, job_family, posted_date, chunk_text in cur.fetchall():
        stored.setdefault(posting_id, set()).add((company_id, job_family, str(posted_date), chunk_text))

    new_chunks, stale_ids = [], [i for i in stored if i not in wanted]
    for posting_id, p in wanted.items():
        rows = {(p["company"], p["role"], p["posted_date"], text) for text in jd_chunks(p)}
        if stored.get(posting_id) == rows:
            continue
        if posting_id in stored:
            stale_ids.append(posting_id)
        new_chunks += [
            {"posting_id": posting_id, "company_id": c, "job_family": f, "posted_date": d, "chunk_text": t}
            for c, f, d, t in rows
        ]

    if stale_ids:
        cur.execute("DELETE FROM job_jd_embeddings WHERE posting_id = ANY(%s)", (stale_ids,))
        conn.commit()
    cur.close()
    conn.close()
    if new_chunks:
        store_jd_chunks(new_chunks)


def get_jd_evidence(roles: list[str], query: str | None = None, top_k: int = 3) -> list[dict]:
    """hiring_pattern_pipeline.get_hiring_season()에서 부르는 진입점."""
    sync_collected_chunks()
    return search_jd_chunks(roles, query=query, top_k=top_k)
