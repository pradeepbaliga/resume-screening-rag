"""
Step 4: Baseline RAG — retrieve resumes, then have an LLM analyse them.

Flow:
  job description
      -> embed the query (same local model used to embed the chunks)
      -> FAISS finds the most similar chunks
      -> small-to-big: map chunks back to their FULL resumes
      -> build one prompt containing the job description + those resumes
      -> Claude ranks the candidates and justifies each with evidence

This is the BASELINE (plain top-k retrieval). Step 5 upgrades the retrieval
with RAG Fusion; everything else here stays the same.

Run it:
    pip install anthropic sentence-transformers faiss-cpu pandas
    export ANTHROPIC_API_KEY=sk-ant-...
    python rag_pipeline.py
"""
import faiss
import numpy as np
import pandas as pd

INDEX_PATH = "data/resume_chunks.index"
META_PATH = "data/chunks_indexed.csv"
RESUMES_PATH = "data/resumes-sample-100.csv"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "claude-sonnet-4-6"     # swap for whichever model you have access to

TOP_K_CHUNKS = 15                   # how many chunks FAISS returns
TOP_K_RESUMES = 5                   # how many full resumes we hand the LLM

SYSTEM = (
    "You are a meticulous technical recruiter. You evaluate candidates ONLY on "
    "evidence present in their resume. You never invent skills or experience. "
    "If a candidate is a weak fit, you say so plainly."
)


# ---------- load persisted artifacts ----------
def load():
    index = faiss.read_index(INDEX_PATH)
    meta = pd.read_csv(META_PATH)        # row order matches the FAISS ids
    resumes = pd.read_csv(RESUMES_PATH)
    return index, meta, resumes


# ---------- embed the query with the SAME model used for the chunks ----------
def embed_query(text: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)   # in a real app, load once and cache
    vec = model.encode([text], normalize_embeddings=True)
    return np.asarray(vec, dtype="float32")


# ---------- retrieve + small-to-big ----------
def retrieve(index, meta, resumes, query, k_chunks=TOP_K_CHUNKS, k_resumes=TOP_K_RESUMES):
    qv = embed_query(query)
    scores, ids = index.search(qv, k_chunks)

    best = {}                                  # resume_id -> best chunk score
    for row_id, score in zip(ids[0], scores[0]):
        if row_id < 0:
            continue
        rid = int(meta.iloc[row_id]["resume_id"])
        if rid not in best or score > best[rid]:
            best[rid] = float(score)

    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k_resumes]
    return [
        {
            "resume_id": rid,
            "score": score,
            "resume": resumes.loc[resumes["ID"] == rid, "Resume"].iloc[0],
        }
        for rid, score in ranked
    ]


# ---------- assemble the prompt the LLM sees ----------
def build_prompt(job_description: str, candidates: list) -> str:
    blocks = []
    for c in candidates:
        blocks.append(
            f'<candidate id="{c["resume_id"]}">\n{c["resume"].strip()}\n</candidate>'
        )
    context = "\n\n".join(blocks)
    return (
        f"# Job description\n{job_description.strip()}\n\n"
        f"# Retrieved candidates ({len(candidates)})\n"
        "These are the most relevant resumes pulled from the database.\n\n"
        f"{context}\n\n"
        "# Task\n"
        "Rank these candidates from best to worst fit for the job description. "
        "For each, give a one-line justification citing specific evidence from "
        "their resume (named skills, years of experience, projects). Call out any "
        "weak fit explicitly. Do not credit qualifications that aren't in the resume."
    )


# ---------- the LLM call ----------
def screen(job_description: str):
    import anthropic

    index, meta, resumes = load()
    candidates = retrieve(index, meta, resumes, job_description)
    prompt = build_prompt(job_description, candidates)

    client = anthropic.Anthropic()             # reads ANTHROPIC_API_KEY from env
    resp = client.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text, candidates, prompt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Screen resumes against a job description (baseline RAG)."
    )
    parser.add_argument(
        "job_description", nargs="?",
        default=("iOS Developer with strong Swift and Objective-C experience, Core "
                 "Animation, and a track record of shipping native iOS apps."),
        help="Job description to screen against (wrap in quotes). "
             "Uses a sample iOS role if omitted.",
    )
    args = parser.parse_args()

    answer, candidates, _ = screen(args.job_description)
    print("Job description:\n  ", args.job_description, "\n")
    print("Retrieved resume IDs:", [c["resume_id"] for c in candidates])
    print("\n=== Claude's screening ===\n")
    print(answer)
