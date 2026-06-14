"""
Step 1 sanity check: load the resume data and confirm it's usable.
Run this in your own environment to verify everything is wired up.

    python peek_data.py
"""
import pandas as pd

# Use the 100-row sample while developing; switch to the full file later.
DATA_PATH = "data/resumes-sample-100.csv"
# DATA_PATH = "data/synthetic-resumes.csv"   # full 1,000 resumes

def main():
    df = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(df)} resumes from {DATA_PATH}")
    print(f"Columns: {list(df.columns)}")

    lengths = df["Resume"].astype(str).str.len()
    print(
        f"Resume length (chars): min={lengths.min()} "
        f"median={int(lengths.median())} max={lengths.max()}"
    )
    print(f"Unique IDs: {df['ID'].nunique()} | empty resumes: {df['Resume'].isna().sum()}")

    print("\n--- First resume (ID = {}) ---".format(df.iloc[0]["ID"]))
    print(df.iloc[0]["Resume"][:400], "...")

    # This is the lookup you'll rely on later for "small-to-big" retrieval:
    # given an ID, get the full resume text back.
    def get_resume(resume_id: int) -> str:
        return df.loc[df["ID"] == resume_id, "Resume"].iloc[0]

    print("\n--- Lookup test: get_resume(3) ---")
    print(get_resume(3)[:200], "...")

if __name__ == "__main__":
    main()
