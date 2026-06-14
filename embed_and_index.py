"""
Step 3: Embed chunks with a local HuggingFace model and build a FAISS index.

What this does:
  1. Load the chunks from Step 2.
  2. Turn each chunk's text into a vector (embedding) with a small, free,
     locally-run HuggingFace model -- no API key, no network calls after the
     one-time model download (~90 MB).
  3. Store all vectors in a FAISS index so we can do fast similarity search.
  4. Save the index + chunk metadata to disk so we never have to re-embed.
  5. Demo: search the index with a job description, then use small-to-big
     retrieval to pull back the FULL resumes behind the matching chunks.

Run it:
    pip install sentence-transformers faiss-cpu pandas
    python embed_and_index.py
"""
import numpy as np
import pandas as pd
import faiss

CHUNKS_PATH = "data/chunks.csv"
INDEXED_META_PATH = "data/chunks_indexed.csv"   # chunk rows, in the same order as the index
INDEX_PATH = "data/resume_chunks.index"
RESUMES_PATH = "data/resumes-sample-100.csv"    # for fetching full resume text
MODEL_NAME = "BAAI/bge-small-en-v1.5"            # small, strong, runs on CPU


# ---------- embedding ----------
def build_embedder(model_name: str = MODEL_NAME):
    # Imported lazily so the FAISS helpers below can be reused without loading
    # the model (handy for tests / alternate embedders).
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed_texts(embedder, texts) -> np.ndarray:
    # normalize_embeddings=True makes every vector unit length, so an inner
    # product between two vectors equals their cosine similarity.
    vecs = embedder.encode(
        list(texts), normalize_embeddings=True, show_progress_bar=True
    )
    return np.asarray(vecs, dtype="float32")


# ---------- FAISS (reusable, embedder-agnostic) ----------
def build_index(vectors: np.ndarray) -> faiss.Index:
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)   # IP = inner product; on normalized vectors = cosine
    index.add(vectors)
    return index


def search(index: faiss.Index, query_vec: np.ndarray, k: int = 5):
    scores, ids = index.search(query_vec, k)
    return scores[0], ids[0]         # we pass one query at a time


# ---------- small-to-big lookup ----------
def top_resumes(meta: pd.DataFrame, ids, scores, resumes: pd.DataFrame, k_resumes=3):
    """Map matched CHUNK rows -> their resume_id -> the FULL resume text.
    Keeps the best score seen per resume and returns the top resumes."""
    best = {}
    for row_id, score in zip(ids, scores):
        if row_id < 0:
            continue
        rid = int(meta.iloc[row_id]["resume_id"])
        if rid not in best or score > best[rid]:
            best[rid] = float(score)
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k_resumes]
    out = []
    for rid, score in ranked:
        full_text = resumes.loc[resumes["ID"] == rid, "Resume"].iloc[0]
        out.append({"resume_id": rid, "score": score, "resume": full_text})
    return out


def main():
    meta = pd.read_csv(CHUNKS_PATH)
    resumes = pd.read_csv(RESUMES_PATH)

    embedder = build_embedder()
    print(f"Embedding {len(meta)} chunks with {MODEL_NAME} ...")
    vectors = embed_texts(embedder, meta["text"].astype(str).tolist())
    print(f"Vector shape: {vectors.shape}  (chunks x dimensions)")

    index = build_index(vectors)
    faiss.write_index(index, INDEX_PATH)
    meta.to_csv(INDEXED_META_PATH, index=False)   # row order matches FAISS ids
    print(f"Saved index -> {INDEX_PATH}  ({index.ntotal} vectors)")

    # --- demo query ---
    jd = ("iOS Developer with strong Swift and Objective-C experience, "
          "Core Animation, and shipping native iOS apps.")
    qv = embed_texts(embedder, [jd])
    scores, ids = search(index, qv, k=8)

    print("\nTop matching resumes for the iOS job description:")
    for hit in top_resumes(meta, ids, scores, resumes, k_resumes=3):
        snippet = hit["resume"][:120].replace("\n", " ")
        print(f"  resume {hit['resume_id']:>3}  score={hit['score']:.3f}  {snippet}...")


if __name__ == "__main__":
    main()
