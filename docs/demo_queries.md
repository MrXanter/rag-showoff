# Example queries with expected citations

These three demo queries show the multilingual Q&A behavior of the Space and
the citations the retriever/generator is expected to ground answers in. Each
entry is taken verbatim from `evals/golden_set.jsonl` (ground truth chunks and
sections), so the expected citation is fixed and checkable.

- **Live Space:** https://huggingface.co/spaces/MrXanter/rag-showoff
- **Index Dataset:** https://huggingface.co/datasets/MrXanter/rag-showoff-index
- **Golden set:** [`evals/golden_set.jsonl`](../evals/golden_set.jsonl)

## 1. English (EN) — GDPR Article 15 right of access

- **Golden item:** `gs-en-001` (single-doc factual, EN)
- **Query:**

  > What rights does a data subject have regarding access to personal data under GDPR Article 15?

- **Expected citation:**
  - Chunk ID: `dp01_gdpr:en:article-15:f5384292`
  - Section: `GDPR > Article 15`
- **Reference answer:**

  > The data subject has the right to obtain from the controller confirmation as to whether personal data concerning them are being processed and, where that is the case, access to the personal data and information such as the purposes of processing, categories of data, and recipients.

- **What to check on the live Space:** answer is in English, cites the GDPR
  Article 15 source chunk (e.g. `[1]`), and the Sources panel lists chunk
  `dp01_gdpr:en:article-15:f5384292`.

## 2. German (DE) — AI Act uniform protection level

- **Golden item:** `gs-de-015` (single-doc factual, DE)
- **Query:**

  > Welches Schutzniveau verfolgt der KI-Gesetz in der gesamten Union?

- **Expected citation:**
  - Chunk ID: `ai01_ai_act:de:section-1:38a9012d`
  - Section: `VERORDNUNG (EU) 2024/1689 DES > Section 1`
- **Reference answer:**

  > Ein durchgehend hohes Schutzniveau in der gesamten Union soll gewährleistet werden, um vertrauenswürdige KI zu erreichen.

- **What to check on the live Space:** answer is in German, cites the AI Act
  Section 1 chunk (`[1]`), and the Sources panel lists chunk
  `ai01_ai_act:de:section-1:38a9012d`.

## 3. French (FR) — AI Act internal market and AI actors

- **Golden item:** `gs-fr-019` (single-doc factual, FR)
- **Query:**

  > Que dit le règlement sur l'IA sur le marché intérieur et les acteurs de l'IA ?

- **Expected citation:**
  - Chunk ID: `ai01_ai_act:fr:section-1:cba70d7c`
  - Section: `RÈGLEMENT (EU) 2024/1689 DU > Section 1`
- **Reference answer:**

  > Des règles nationales divergentes peuvent fragmenter le marché intérieur et diminuer la sécurité juridique des acteurs qui développent, importent ou utilisent des systèmes d'IA.

- **What to check on the live Space:** answer is in French, cites the AI Act
  Section 1 chunk (`[1]`), and the Sources panel lists chunk
  `ai01_ai_act:fr:section-1:cba70d7c`.

---

## Notes

- These queries are part of the curated 70-item golden set; `gs-en-001`,
  `gs-de-015`, and `gs-fr-019` are the demo set used by the Space's example
  query buttons (the Space's FR button omits the space before `?`; same query).
- Expected citations are generated/curated offline; on the live Space the
  answer text varies with generation, but cited chunk IDs and sections must
  match the ground truth above for a correctly grounded answer.
- For reproducible offline metrics behind these items, see
  `evals/retrieval_metrics_rerank.json` and `evals/generation_metrics.json`;
  the full ablation summary is in [`README.md`](../README.md#evaluation).
