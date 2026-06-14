"""
Step 9: Evaluation harness — measure retrieval quality, baseline vs RAG Fusion.

"I built a RAG pipeline" is a weak resume line. "RAG Fusion lifted retrieval
hit-rate from X% to Y% on a 6-role benchmark" is a strong one. This file is how
you get that number.

How it works:
  1. Weak-label each resume with a role, by keyword signature.
  2. Define one job description per role. The "relevant" resumes for that JD are
     all resumes carrying that role label (ground truth, approximate).
  3. For each JD, run a retriever, look at its top-k, and score it:
       - hit_rate@k : did at least one relevant resume make the top-k?
       - recall@k   : what fraction of the relevant resumes made the top-k?
       - mrr@k      : 1 / rank of the first relevant resume (higher = ranked sooner)
  4. Average across all JDs, for baseline retrieval and for RAG Fusion.

Caveat to put in your README: the labels are heuristic (keyword-based), so these
are approximate. They're consistent across both retrievers, so the *comparison*
is meaningful even if the absolute numbers are rough. For grading the LLM's
written answer (faithfulness, not retrieval), add an LLM-as-judge or RAGAS pass.

Run it:
    pip install anthropic sentence-transformers faiss-cpu pandas
    export ANTHROPIC_API_KEY=sk-ant-...
    python eval.py
"""
import pandas as pd

RESUMES_PATH = "data/resumes-sample-100.csv"
K = 5

ROLE_SIGNATURES = {
    "iOS": ["ios", "swift", "objective-c", "xcode", "core animation"],
    "Flutter": ["flutter", "dart"],
    "DevOps": ["devops", "kubernetes", "docker", "ci/cd", "jenkins", "ansible", "terraform"],
    "Database Admin": ["database administrator", "dba", "sql server", "oracle", "backup and recovery", "pl/sql"],
    "Backend/Python": ["python", "django", "flask", "fastapi", "rest api"],
    "Frontend/Web": ["react", "javascript", "frontend", "angular", "vue", "html", "css"],
}

EVAL_SET = [
    {"jd": "iOS developer with Swift and Objective-C, building and shipping native iPhone apps.", "role": "iOS"},
    {"jd": "Flutter developer building cross-platform mobile apps with Dart and Firebase.", "role": "Flutter"},
    {"jd": "DevOps engineer skilled in Docker, Kubernetes, CI/CD pipelines and cloud infrastructure.", "role": "DevOps"},
    {"jd": "Database administrator managing SQL databases, backups, performance tuning and recovery.", "role": "Database Admin"},
    {"jd": "Backend engineer building REST APIs in Python with Django or Flask.", "role": "Backend/Python"},
    {"jd": "Frontend web developer building responsive UIs with React, JavaScript, HTML and CSS.", "role": "Frontend/Web"},
]


def label_resumes(resumes: pd.DataFrame) -> dict:
    labels = {}
    for _, r in resumes.iterrows():
        text = str(r["Resume"]).lower()
        best_role, best_hits = None, 0
        for role, kws in ROLE_SIGNATURES.items():
            hits = sum(text.count(k) for k in kws)
            if hits > best_hits:
                best_role, best_hits = role, hits
        labels[int(r["ID"])] = best_role
    return labels


def relevant_sets(labels: dict) -> dict:
    out = {}
    for rid, role in labels.items():
        if role:
            out.setdefault(role, set()).add(rid)
    return out


def evaluate(retrieve_ids, eval_set, relevant_by_role, k=K) -> dict:
    """retrieve_ids: function(jd) -> ranked list of resume_ids (best first)."""
    hit, recall, rr = [], [], []
    for ex in eval_set:
        rel = relevant_by_role.get(ex["role"], set())
        if not rel:
            continue
        ids = retrieve_ids(ex["jd"])[:k]
        found = [i for i in ids if i in rel]
        hit.append(1.0 if found else 0.0)
        recall.append(len(set(ids) & rel) / min(len(rel), k))
        first = next((rank for rank, i in enumerate(ids, 1) if i in rel), None)
        rr.append(1.0 / first if first else 0.0)
    n = len(hit)
    return {
        "hit_rate@k": sum(hit) / n,
        "recall@k": sum(recall) / n,
        "mrr@k": sum(rr) / n,
    }


def main():
    # Real retrievers (need the HF model + index from Steps 3-5).
    from rag_pipeline import load, retrieve
    from rag_fusion import retrieve_fusion

    resumes = pd.read_csv(RESUMES_PATH)
    labels = label_resumes(resumes)
    rel = relevant_sets(labels)

    index, meta, resumes = load()

    def baseline_ids(jd):
        return [c["resume_id"] for c in retrieve(index, meta, resumes, jd)]

    def fusion_ids(jd):
        _, cands = retrieve_fusion(index, meta, resumes, jd)
        return [c["resume_id"] for c in cands]

    base = evaluate(baseline_ids, EVAL_SET, rel)
    fused = evaluate(fusion_ids, EVAL_SET, rel)

    print(f"{'metric':<14}{'baseline':>10}{'fusion':>10}{'delta':>10}")
    for m in ["hit_rate@k", "recall@k", "mrr@k"]:
        print(f"{m:<14}{base[m]:>10.3f}{fused[m]:>10.3f}{fused[m]-base[m]:>+10.3f}")


if __name__ == "__main__":
    main()
