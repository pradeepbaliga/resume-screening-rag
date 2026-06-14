"""
Step 5: RAG Fusion with Reciprocal Rank Fusion (RRF).

Baseline RAG (Step 4) searches once with the raw job description. A messy,
multi-part job description ("Swift, Objective-C, Core Animation, shipped apps")
confuses a single vector search. RAG Fusion fixes this:

  1. The LLM rewrites the job description into N focused sub-queries.
  2. We retrieve a ranked list of resumes for EACH query (original + sub-queries).
  3. Reciprocal Rank Fusion merges those lists into one ranking. Resumes that
     rank highly across MANY queries win; a resume that only matched one shallow
     signal gets pushed down.
  4. From there it's identical to Step 4: top resumes -> prompt -> Claude.

Run it:
    pip install anthropic sentence-transformers faiss-cpu pandas
    export ANTHROPIC_API_KEY=sk-ant-...
    python rag_fusion.py
"""
import json
import numpy as np

from rag_pipeline import (
    load, build_prompt, SYSTEM, LLM_MODEL, EMBED_MODEL,
    TOP_K_CHUNKS, TOP_K_RESUMES,
)


# ---------- 1. LLM expands the query into facets ----------
def generate_subqueries(job_description: str, n: int = 4) -> list:
    import anthropic
    client = anthropic.Anthropic()
    system = (
        f"You expand a job description into {n} diverse search queries for a "
        "resume search engine. Each query should target a DIFFERENT facet: a "
        "specific hard skill, a tool/framework, a responsibility, or seniority. "
        f"Output ONLY a JSON array of exactly {n} short query strings."
    )
    resp = client.messages.create(
        model=LLM_MODEL, max_tokens=300, system=system,
        messages=[{"role": "user", "content": job_description}],
    )
    text = resp.content[0].text.strip().replace("```json", "").replace("```", "")
    start, end = text.find("["), text.rfind("]")
    return json.loads(text[start:end + 1])


# ---------- 2. retrieve a ranked resume list for one query ----------
def embed_queries(texts) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    vecs = model.encode(list(texts), normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


def ranked_resumes_for_query(index, meta, qvec, k_chunks=TOP_K_CHUNKS) -> list:
    scores, ids = index.search(qvec.reshape(1, -1), k_chunks)
    best = {}
    for row_id, score in zip(ids[0], scores[0]):
        if row_id < 0:
            continue
        rid = int(meta.iloc[row_id]["resume_id"])
        if rid not in best or score > best[rid]:
            best[rid] = float(score)
    return [rid for rid, _ in sorted(best.items(), key=lambda kv: kv[1], reverse=True)]


# ---------- 3. Reciprocal Rank Fusion ----------
def reciprocal_rank_fusion(ranked_lists: list, k: int = 60) -> list:
    """Merge several ranked lists of resume_ids into one.
    A resume's fused score = sum over each list of 1 / (k + its_rank).
    Appearing near the top of MANY lists beats topping a single list.
    k (default 60) damps the influence of exact rank positions."""
    scores = {}
    for lst in ranked_lists:
        for rank, rid in enumerate(lst, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


# ---------- 4. full fusion retrieval ----------
def retrieve_fusion(index, meta, resumes, jd, n_subqueries=4,
                    k_chunks=TOP_K_CHUNKS, k_resumes=TOP_K_RESUMES):
    subqueries = generate_subqueries(jd, n_subqueries)
    queries = [jd] + subqueries                      # original counts as a query too
    qvecs = embed_queries(queries)

    ranked_lists = [
        ranked_resumes_for_query(index, meta, qvecs[i], k_chunks)
        for i in range(len(queries))
    ]
    fused = reciprocal_rank_fusion(ranked_lists)[:k_resumes]

    candidates = [
        {"resume_id": rid, "rrf": score,
         "resume": resumes.loc[resumes["ID"] == rid, "Resume"].iloc[0]}
        for rid, score in fused
    ]
    return subqueries, candidates


def screen_fusion(jd: str):
    import anthropic
    index, meta, resumes = load()
    subqueries, candidates = retrieve_fusion(index, meta, resumes, jd)
    prompt = build_prompt(jd, candidates)
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=LLM_MODEL, max_tokens=1024, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text, subqueries, candidates


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Screen resumes against a job description using RAG Fusion."
    )
    parser.add_argument(
        "job_description", nargs="?",
        default=("iOS Developer with strong Swift and Objective-C experience, "
                 "Core Animation, and a track record of shipping native iOS apps."),
        help="Job description to screen against (wrap in quotes). "
             "Uses a sample iOS role if omitted.",
    )
    args = parser.parse_args()

    answer, subqueries, candidates = screen_fusion(args.job_description)
    print("Job description:\n  ", args.job_description, "\n")
    print("Sub-queries Claude generated:")
    for q in subqueries:
        print("  -", q)
    print("\nFused top candidates:", [c["resume_id"] for c in candidates])
    print("\n=== Claude's screening ===\n")
    print(answer)
