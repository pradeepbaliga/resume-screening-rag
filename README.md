# Resume Screening RAG Pipeline

A retrieval-augmented generation (RAG) pipeline that screens a pool of resumes
against a job description. It retrieves the most relevant resumes and uses an
LLM (Claude) to rank candidates and justify each ranking with evidence from
their resume — never inventing qualifications.

The project goes beyond a basic "chat with your documents" demo. It implements
three retrieval techniques that matter in practice, and — crucially — **measures
whether they actually help** with an evaluation harness.

> Built as a learning rebuild, inspired by
> [Hungreeee/Resume-Screening-RAG-Pipeline](https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline).
> Runs on synthetic resume data only.

## What it does

Given a job description, the pipeline:

1. Splits resumes into overlapping chunks, tagged with their source resume.
2. Embeds chunks locally (free, no API key) and indexes them in FAISS.
3. Expands the job description into several focused sub-queries via the LLM.
4. Retrieves resumes for each sub-query and merges the rankings with Reciprocal
   Rank Fusion (RAG Fusion).
5. Traces the best chunks back to full resumes (small-to-big) and has Claude rank
   the candidates with evidence-based justifications.

## Architecture

```mermaid
flowchart TD
    A[Resumes CSV] --> B[Chunk resumes]
    B --> C[Embed locally<br/>bge-small-en-v1.5]
    C --> D[(FAISS index)]

    E[Job description] --> F[LLM expands into sub-queries]
    F --> G[Retrieve per sub-query]
    D --> G
    G --> H[Reciprocal Rank Fusion]
    H --> I[Small-to-big:<br/>chunks to full resumes]
    I --> J[Claude ranks &amp; justifies]
    J --> K[Ranked candidates + rationale]
```

## Key techniques

**Small-to-big retrieval.** Search runs over small chunks for precision, but the
matched chunk is traced back via its `resume_id` to the full resume, so the LLM
reasons over complete context instead of a fragment.

**RAG Fusion + Reciprocal Rank Fusion.** A single multi-part job description
("Swift, Objective-C, Core Animation, shipped apps") confuses one vector search.
The LLM rewrites it into focused sub-queries; each retrieves separately; RRF
merges the ranked lists so resumes that rank well across *many* facets win.

```
RRF score(resume) = sum over each ranked list of  1 / (k + rank),   k = 60
```

**Grounded generation.** The system prompt and task both instruct the model to
evaluate only on evidence in the resume and to flag weak fits, guarding against
the classic RAG failure of inventing plausible-sounding qualifications.

## Results

`eval.py` weak-labels each resume by role, defines one job description per role,
and scores retrieval with `hit_rate@k`, `recall@k`, and `mrr@k` — comparing plain
retrieval against RAG Fusion. Example run (k = 5, 6-role benchmark):

| metric      | baseline | fusion | delta  |
|-------------|---------:|-------:|-------:|
| hit_rate@5  |    1.000 |  1.000 | +0.000 |
| recall@5    |    0.700 |  0.800 | +0.100 |
| mrr@5       |    1.000 |  1.000 | +0.000 |

RAG Fusion lifted recall@5 with no per-query regressions. (`hit_rate` and `mrr`
saturate at 1.0 because the benchmark queries are easy — `recall@k` is the metric
with headroom on this data. Numbers above are illustrative; run `python eval.py`
with the real embeddings to generate your own.)

## Repo structure

```
.
├── data/
│   ├── synthetic-resumes.csv        # 1,000 synthetic resumes (ID, Resume)
│   ├── resumes-sample-100.csv       # 100-row subset for fast iteration
│   └── sample-job-descriptions.txt  # test job descriptions
├── peek_data.py                     # load + sanity-check the data
├── chunk_resumes.py                 # split resumes into tagged chunks
├── embed_and_index.py               # embed chunks, build/save FAISS index
├── rag_pipeline.py                  # baseline RAG: retrieve + LLM screening
├── rag_fusion.py                    # RAG Fusion + reciprocal rank fusion
└── eval.py                          # retrieval evaluation harness
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # add your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...
```

The embedding model (`BAAI/bge-small-en-v1.5`, ~90 MB) downloads automatically on
first use. An API key is only needed for the LLM steps (`rag_pipeline.py`,
`rag_fusion.py`); chunking, embedding, and indexing run fully offline.

## Usage

Run in order — each step produces inputs for the next:

```bash
python peek_data.py        # 1. confirm the data loads
python chunk_resumes.py    # 2. data/chunks.csv
python embed_and_index.py  # 3. data/resume_chunks.index (+ chunks_indexed.csv)
python rag_pipeline.py     # 4. baseline retrieval + Claude screening
python rag_fusion.py       # 5. RAG Fusion screening
python eval.py             # 6. baseline vs fusion metrics
```

Switch from the 100-row sample to all 1,000 resumes by editing the `DATA_PATH` /
`RESUMES_PATH` constants at the top of the scripts.

## Design decisions

- **Local embeddings** (`bge-small`) over a paid embedding API: zero cost, full
  privacy (resumes are sensitive), and easy to re-run while tuning.
- **Flat FAISS index** (`IndexFlatIP`): exact and instant at this corpus size.
  Approximate indexes (IVF/HNSW) only pay off in the hundreds-of-thousands range.
- **Chunk size ~600 chars / 100 overlap**: most resumes split into 2–4 chunks,
  enough granularity for retrieval without fragmenting context.
- **Resume-level RRF**: fusion merges ranked *resume* lists (the unit we screen),
  rewarding candidates that match across multiple facets of the role.

## Limitations & ethics

- **Synthetic data only.** Real resumes are personal data; keep anything public
  on synthetic data.
- **Heuristic eval labels.** Role labels are keyword-derived, so absolute metrics
  are approximate. They're applied identically to both retrievers, so the
  comparison is sound even if the absolute numbers are rough.
- **Retrieval-only evaluation.** The harness scores whether the right resumes were
  fetched, not the quality of the LLM's written screening. Add an LLM-as-judge or
  RAGAS pass to grade answer faithfulness.
- **Bias.** Automated resume screening has well-documented fairness risks. Any
  real-world use would require bias evaluation before deployment.

## Roadmap

- [ ] Adaptive retrieval: classify whether a message needs a search (skip it for
      follow-ups) using function calling.
- [ ] Chat history for follow-up questions ("compare candidates 2 and 5").
- [ ] FastAPI backend + simple UI, deployed (e.g. Railway) for a live demo.
- [ ] LLM-as-judge / RAGAS evaluation of answer faithfulness.

## License

MIT — see [LICENSE](LICENSE).
