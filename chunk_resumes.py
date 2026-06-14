"""
Step 2: Ingest resumes and split them into chunks.

Each resume is split into smaller overlapping pieces. Every chunk carries the
ID of the resume it came from (`resume_id`). That link is what makes
"small-to-big" retrieval possible later: we search over small chunks, then use
resume_id to pull back the FULL resume to give the LLM complete context.

    python chunk_resumes.py
"""
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- config (tune these) ---
DATA_PATH = "data/resumes-sample-100.csv"   # switch to data/synthetic-resumes.csv for all 1,000
OUT_PATH = "data/chunks.csv"
CHUNK_SIZE = 600       # characters per chunk (~150 tokens). Stays well under the
                       # 512-token limit of small HuggingFace embedding models.
CHUNK_OVERLAP = 100    # characters shared between neighbouring chunks, so a fact
                       # that straddles a boundary isn't lost.

# RecursiveCharacterTextSplitter tries each separator in order: it splits on
# blank lines first, then single newlines, then sentence ends, then spaces, and
# only falls back to mid-word splitting if nothing else fits. This keeps chunks
# aligned to natural boundaries (a Skills block, an Experience entry, etc.).
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)


def chunk_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        resume_id = int(r["ID"])
        text = str(r["Resume"]).strip()
        for i, piece in enumerate(splitter.split_text(text)):
            rows.append(
                {
                    "chunk_id": f"{resume_id}-{i}",  # unique per chunk
                    "resume_id": resume_id,          # link back to the full resume
                    "chunk_index": i,                # position within the resume
                    "text": piece,
                }
            )
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA_PATH)
    chunks = chunk_dataframe(df)
    chunks.to_csv(OUT_PATH, index=False)

    per_resume = chunks.groupby("resume_id").size()
    print(f"Resumes in:        {len(df)}")
    print(f"Chunks out:        {len(chunks)}  ->  {OUT_PATH}")
    print(f"Chunks per resume: min={per_resume.min()} "
          f"avg={per_resume.mean():.1f} max={per_resume.max()}")
    print(f"Chunk length (chars): avg={int(chunks['text'].str.len().mean())} "
          f"max={chunks['text'].str.len().max()}")

    print("\n--- example: resume 0 split into chunks ---")
    for _, c in chunks[chunks["resume_id"] == 0].iterrows():
        preview = c["text"][:90].replace("\n", " ")
        print(f"[{c['chunk_id']}] {preview}...")


if __name__ == "__main__":
    main()
