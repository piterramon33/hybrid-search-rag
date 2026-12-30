# Hybrid Search RAG over Internal Docs

[![CI](https://github.com/piterramon33/hybrid-search-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/hybrid-search-rag/actions/workflows/ci.yml)

Question answering over internal documentation with **hybrid retrieval** and **verified citations**.

Dense vectors (Pinecone) find answers phrased differently from the question. BM25 finds exact terms such as error codes, service names and CLI flags, which embeddings often miss. The two result lists are merged with **reciprocal rank fusion**, reranked with **Cohere**, and **Claude** writes an answer whose citations are checked in code against the source chunks before the answer is returned.

```
              ┌────────────── 01 ──────────────┐
 data/docs ─▶ chunk (LangChain) ─▶ embed (Cohere) ─▶ Pinecone
                    │
                    └──▶ data/chunks.jsonl ─▶ BM25 index (rank_bm25)      02

 question ─▶ Pinecone top 25 ┐
          ─▶ BM25 top 25     ┴▶ reciprocal rank fusion (k=60) ─▶ 30 candidates   03
                               ─▶ Cohere rerank ─▶ top 6                         04
                               ─▶ Claude + citations API ─▶ claim verifier ─▶ answer [1][2]   05
```

## The five steps

| Step | What happens | Code |
|---|---|---|
| 01 | Markdown and text files are split with LangChain's `RecursiveCharacterTextSplitter`. Each chunk keeps its title and section heading and gets a deterministic ID (a hash of source, offset, headings and text). Chunks are embedded, title and section included, with Cohere `embed-v4.0` and upserted to a Pinecone serverless index through `langchain-pinecone`. Re-ingesting embeds only new or changed chunks and deletes stale vectors. | `chunking.py`, `dense.py`, `pipeline.py` |
| 02 | The same chunk set is written to `data/chunks.jsonl`, and a `BM25Okapi` index is built from it at startup and after every ingest. Titles and headings are indexed too. | `store.py`, `sparse.py` |
| 03 | Both retrievers run, and the lists are merged with reciprocal rank fusion: `score = Σ weight / (k + rank)`, with equal weights by default. Only ranks are used, so cosine and BM25 scores never need to be normalized. A chunk found by both retrievers rises to the top. | `fusion.py` |
| 04 | The fused candidates are reranked with Cohere `rerank-v4.0-pro` and the top k are kept. An optional minimum relevance score drops weak matches. | `rerank.py` |
| 05 | Claude (`claude-opus-5-5`) gets each chunk as a `document` block with the **citations API** enabled, so every cited span is an exact quote from a source. The verifier then checks each claim (see below). | `generation.py`, `verification.py` |

### How claims are verified

The citations API splits Claude's answer into text blocks at citation boundaries. Each cited block is one claim. Uncited blocks are split into lines and sentences, because framing text, list markers and stray statements can arrive together in one block. Every uncited sentence that makes a statement (five or more words, not a markdown heading and not a lead-in ending in ":") becomes an `unsupported` claim. A heading is a `#` line or a line wholly in bold, without sentence-ending punctuation; a bold sentence such as "**Saturday deploys are fine.**" is still a claim. When an uncited sentence opening runs straight into a cited block on the same line ("When you type `/incident declare`," followed by the cited "the bot creates a channel ..."), the two are checked as one claim, so the opening's words still count in the overlap check below.

For each cited claim the verifier checks that:

1. every citation points at a document that was actually sent (one of the reranked top k);
2. the cited text appears in that chunk (whitespace-normalized), and whether the character offsets match exactly;
3. the claim's content words overlap the cited text (`MIN_SUPPORT_OVERLAP`, default 0.3).

A claim with a valid citation is `supported`, or `weak` when the word overlap is low. `weak` usually means a paraphrase, but it can also mean the claim says more than its source, so it is a signal for human review; it does not fail verification. Checks 1 and 2 guard against bugs and tampering, since the API already guarantees that cited text comes from the documents.

In practice `verified: true` means **no statement in the answer is missing a valid citation**. Set `DROP_UNSUPPORTED_CLAIMS=true` to remove unsupported sentences from the answer instead of only flagging them.

Claude answers in the language of the question, even when the documents are in another one. If the documents don't contain the answer, it says so ("I couldn't find this in the internal docs.") and the API returns `answerable: false`. If they cover only part of it, it ends with a line saying what is "Not covered in the docs:", which the verifier does not count as a claim. Claude marks both replies with a fixed tag, `[[NOT-FOUND]]` or `[[GAP]]`, so the verifier recognizes them in any language; the tag is removed from the answer.

When the answer and its source are in different languages, few words match, so correct translations often show up as `weak`.

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and Pinecone, Cohere and Anthropic accounts.

```bash
git clone https://github.com/<you>/hybrid-search-rag && cd hybrid-search-rag
uv sync
cp .env.example .env          # add PINECONE_API_KEY and COHERE_API_KEY
ant auth login                # or set ANTHROPIC_API_KEY in .env
```

On Windows, clone to a short path such as `C:\src\hybrid-search-rag`. Some dependencies ship DLLs deep inside the virtualenv, and a long project path can exceed the 260-character limit.

Put your docs (`.md`, `.txt`, `.rst`) in `data/docs/`. Five fictional sample documents are included so you can try it right away.

Ingest only embeds chunks that are new since the last run, so after changing `PINECONE_INDEX`, `PINECONE_NAMESPACE` or `EMBED_MODEL`, run `uv run hybrid-rag ingest --force`. Otherwise the new index stays empty and answers come from BM25 alone.

Versions before 2026-12-29 embedded the chunk text without its title and section. Chunk IDs changed with that, so the next plain `uv run hybrid-rag ingest` re-embeds every chunk and deletes the old vectors (it finds them through the existing `data/chunks.jsonl`, so keep that file). Until you run it, an existing index keeps working as before.

```bash
uv run hybrid-rag ingest                          # chunk, embed, upsert, build BM25
uv run hybrid-rag ask "What does ERR-4031 mean?"  # answer, sources and verification summary
uv run hybrid-rag serve                           # FastAPI on http://127.0.0.1:8000/docs
```

On `127.0.0.1` the service runs without an API key, since only this machine can reach it. To listen on another address (`--host 0.0.0.0`), set `RAG_API_KEY` first; without it, `serve` refuses to start.

## Docker

### Docker Compose

The quickest way to run the service is with [`compose.yaml`](compose.yaml):

```bash
cp .env.example .env                 # add API keys, including ANTHROPIC_API_KEY and RAG_API_KEY
docker compose up -d --build
docker compose exec api hybrid-rag ingest
docker compose exec api hybrid-rag ask "What does ERR-4031 mean?"
```

It mounts `./data/docs` read-only and keeps the chunk store in the `rag-data` volume. To index another folder, set `DOCS_PATH=/path/to/your/docs`; to use another port, set `API_PORT=9000`. Either can go in `.env` or the shell. `docker compose down` stops the service and keeps the volume; `docker compose down -v` also deletes the chunk store.

### Plain Docker

The image is a two-stage build: uv installs the locked dependencies, and the runtime stage is `python:3.12-slim`, running as a non-root user with no build tools.

```bash
docker build -t hybrid-search-rag .
docker run -d --name hybrid-rag -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/data/docs:/app/data/docs:ro" \
  -v hybrid-rag-data:/data \
  hybrid-search-rag
curl -X POST localhost:8000/ingest -H "X-API-Key: $RAG_API_KEY"
```

The container listens on every interface, so it **refuses to start without `RAG_API_KEY`** and logs why. Every client then sends that value in the `X-API-Key` header.

- **API keys** come from `--env-file .env`. Nothing secret is baked into the image, and `.env` is excluded from the build context. `ant auth login` profiles don't exist inside the container, so set `ANTHROPIC_API_KEY` in `.env`.
- **Your docs:** mount them read-only over `/app/data/docs`. Without the mount the container uses the sample docs.
- **The chunk store** (`/data/chunks.jsonl`, which BM25 is built from) lives in the `/data` volume, so it survives restarts. Vectors live in Pinecone.
- **Health:** the container's healthcheck calls `/health`, which returns 503 until the API keys are set, so a container without keys reports `unhealthy`.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | status and number of indexed chunks |
| POST | `/ingest` | `{"force": false}` | documents, chunks, upserted, deleted, seconds |
| POST | `/search` | `{"question": "...", "top_k": 6}` | reranked chunks and the full retrieval trace, without generation |
| POST | `/query` | `{"question": "...", "top_k": 6, "debug": false}` | answer with `[n]` markers, `verified`, per-claim checks, sources, and the trace when `debug` is true |

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Who approves Friday deploys?", "debug": true}'
```

Illustrative response (shortened; IDs and scores are made up):

```json
{
  "answer": "Friday deploys need written approval from the on-call engineering manager in #deploy-approvals.[1]",
  "answerable": true,
  "verified": true,
  "unsupported_claims": 0,
  "claims": [
    {"claim": "Friday deploys need written approval ...", "status": "supported", "overlap": 0.91,
     "citations": [{"source_number": 1, "chunk_id": "9c1e...", "valid": true, "reason": "exact span match",
                    "cited_text": "Friday deploys need written approval from the on-call engineering manager in the #deploy-approvals channel."}]}
  ],
  "sources": [{"number": 1, "source": "deploy-process.md", "section": "Deploy windows", "score": 0.97, "text": "..."}],
  "model": "claude-opus-5-5"
}
```

`/ingest` reads only the configured `DOCS_DIR`; the API never accepts a filesystem path. `/ingest`, `/search` and `/query` require an `X-API-Key` header that matches `RAG_API_KEY`; `/health` and `/docs` stay open. Without `RAG_API_KEY` the service refuses to start. It also refuses each protected request with 503, in case startup checks are bypassed. The exceptions are `hybrid-rag serve` on a loopback address, and `ALLOW_UNAUTHENTICATED=true`, which you should set only on a machine nobody else can reach. A blank `RAG_API_KEY=` counts as unset.

The same three routes share a request limit, because each one spends paid API calls (a `/query` is a Cohere embedding, a Cohere rerank and a Claude call). Past `RATE_LIMIT_PER_MINUTE` (default 30) or `RATE_LIMIT_PER_DAY` (default 0, off) they answer `429` with a `Retry-After` header in seconds. Requests with a wrong key are refused before they count. The count is kept in memory: it is shared by every caller of one process, resets on restart, and each Uvicorn worker keeps its own.

## Configuration

All settings come from environment variables or `.env`. See [`.env.example`](.env.example).

| Variable | Default | Notes |
|---|---|---|
| `EMBED_MODEL` / `EMBED_DIMENSION` | `embed-v4.0` / `1536` | The Pinecone index is created with this dimension; changing models needs a new index. |
| `PINECONE_INDEX`, `PINECONE_NAMESPACE` | `internal-docs`, `default` | Serverless index, created on first ingest (`PINECONE_CLOUD`, `PINECONE_REGION`). |
| `DENSE_K`, `SPARSE_K` | `25`, `25` | Results taken from each retriever. |
| `RRF_K`, `RERANK_CANDIDATES` | `60`, `30` | RRF constant, and how many fused results go to the reranker. |
| `RRF_DENSE_WEIGHT`, `RRF_SPARSE_WEIGHT` | `1.0`, `1.0` | Weight of each retriever's vote: `score = Σ weight / (k + rank)`. Only the ratio matters; `0` turns one retriever off (not both). Compare settings with `hybrid-rag fusion-sweep`. |
| `RERANK_MODEL`, `TOP_K`, `MIN_RERANK_SCORE` | `rerank-v4.0-pro`, `6`, `0.0` | Chunks kept after reranking and sent to Claude. |
| `CLAUDE_MODEL`, `CLAUDE_EFFORT` | `claude-opus-5-5`, `medium` | Effort: `low` to `max`. |
| `CLAUDE_FALLBACKS` | `default` | Server-side fallback if the model declines a request; empty disables it. |
| `MIN_SUPPORT_OVERLAP`, `DROP_UNSUPPORTED_CLAIMS` | `0.3`, `false` | Verifier settings. |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY` | `30`, `0` | Requests to `/ingest`, `/search` and `/query` together; `0` means no limit. With a trial Cohere key (about 1,000 calls a month per endpoint), set the daily limit to about `30`. |

## Evaluation

```bash
uv run hybrid-rag eval --retrieval-only          # Cohere + Pinecone calls only, no Claude cost
uv run hybrid-rag eval --out eval-report.json     # also answers every question with Claude
uv run hybrid-rag eval --repeats 3                # answer each question 3 times to see variance
```

`data/eval/questions.jsonl` holds labelled questions of four types: exact-token lookups (`ERR-5002`, `flagd`), paraphrases with little word overlap, multi-doc questions, and unanswerable ones, including near misses where the topic is in the docs but the fact is not. Each answerable question lists short **evidence phrases** copied from the docs; a chunk is relevant when it contains one, so labels survive a change of chunk size. Eval stops if a phrase is in no indexed chunk, and a test checks the set against `data/docs` on every CI run.

What it reports:

- **Retrieval**, for each stage (dense, sparse, fused, reranked): hit@k, recall@k (share of a question's evidence found, which matters for multi-doc questions) and MRR, plus a breakdown by question type. One `retrieve()` call per question feeds all four stages.
- **Rerank score separation**: the top rerank score of answerable versus unanswerable questions, and whether a `MIN_RERANK_SCORE` would separate them.
- **Answers**: whether Claude answered answerable questions and abstained (or flagged the gap) on unanswerable ones, the verified rate over answered questions, whether the expected facts appear, and claim counts. A "not found" answer has no claims and so is trivially verified, which is why abstention is scored separately.
- **Needs a look**: each question with a misranked chunk, a wrong abstention, or an unsupported claim.

`--min-hit1` and `--min-mrr` turn the eval into a check: it exits with code 3 when the reranked hit@1 or MRR falls below the given share (0 to 1), or when any question failed to retrieve, since the scores would then cover fewer questions. `--min STAGE:METRIC=VALUE` does the same for any stage and metric, and can be repeated. `--retrieval-only` never builds the Claude client, so it needs only the Cohere and Pinecone keys.

```bash
uv run hybrid-rag eval --retrieval-only --min-hit1 0.9 --min-mrr 0.9 --min fused:recall@30=0.9
```

The sample docs make only 11 chunks, which is too easy a test. `data/eval/posthog/questions.jsonl` has 24 questions on a real corpus, the [PostHog company handbook](https://github.com/PostHog/posthog.com/tree/786854773bd88019b6afeb19c881075ec708d7a1/contents/handbook) (about 1,850 chunks, MIT license). The handbook is not in this repo; a script downloads it at a fixed commit. To use it, give it its own namespace and chunk store:

```bash
scripts/fetch-posthog-handbook.sh                 # into .cache/posthog.com
export DOCS_DIR=.cache/posthog.com/contents/handbook
export PINECONE_NAMESPACE=posthog-handbook-titles CHUNK_STORE_PATH=.cache/posthog-chunks.jsonl
uv run hybrid-rag ingest                          # first time: embeds every chunk
uv run hybrid-rag ingest --no-embed               # later, or on another machine: see below
uv run hybrid-rag eval --retrieval-only --cases data/eval/posthog/questions.jsonl --k 1,3,5,30
```

`ingest --no-embed` rebuilds only the local chunk store and BM25, and checks that the namespace already holds every chunk. It writes nothing to Pinecone and exits with code 1 if a chunk is missing.

The **Retrieval check** workflow (`.github/workflows/retrieval-check.yml`) runs this eval every Monday and on demand from the Actions tab, against the real Cohere and Pinecone services, so a model or index change shows up without a code change. The minimum for each stage is in the workflow file. It only reads the `posthog-handbook-titles` namespace, which must already be filled, and keeps the JSON report as a run artifact for 30 days. Each run makes 48 Cohere calls. It needs the `COHERE_API_KEY` and `PINECONE_API_KEY` repository secrets; without them it logs a warning and stops.

`--out` saves per-question rankings for every stage, so RRF settings can be compared offline from the saved dense and sparse lists:

```bash
uv run hybrid-rag eval --retrieval-only --out eval-report.json
uv run hybrid-rag fusion-sweep --report eval-report.json                 # sparse weight 0 ... 2
uv run hybrid-rag fusion-sweep --report eval-report.json --sparse-weights 0.25,0.5,1 --rrf-k 20,60
```

The sweep makes no API calls. It holds the dense weight at 1, re-fuses each question's saved dense and sparse lists, and reports the fused stage: hit@k, MRR, recall within the rerank candidates, and MRR by question type. It does not re-run the reranker, so it shows which chunks would reach it and how high. Before printing anything, it checks that re-fusing at the report's own settings reproduces the saved fused ranking. If the index or a doc changed since the report was made, it stops and asks for a fresh report. It does not pick a "best" row: read the per-type columns, since lowering the sparse weight tends to help paraphrases and hurt exact-term lookups.

Baseline on the sample docs (24 questions, 2026-12-08; answers from `--repeats 3`). It predates embedding the title and section with each chunk, so the dense and fused rows may differ now:

| | hit@1 | hit@3 | MRR |
|---|---|---|---|
| dense | 17/19 | 19/19 | 0.95 |
| sparse (BM25) | 12/19 | 14/19 | 0.68 |
| fused (RRF) | 14/19 | 15/19 | 0.80 |
| reranked | 19/19 | 19/19 | 1.00 |

Answers (57 per metric: 19 answerable questions × 3 runs): 57/57 answered, all with the expected facts, and 55/57 fully verified. Unanswerable questions (15 runs): 9 abstained and 6 answered related facts with a "Not covered in the docs" line; none answered without one. 217 claims were supported, 0 weak and 2 unsupported; both unsupported claims are an uncited one-sentence summary of facts cited elsewhere in the answer ("So at 900 USD, your ticket needs approval from both ...").

How this got here, one run each unless noted: the first prompt scored 14/19 verified, and 3 of its 5 failures were headings and sentence openings the verifier wrongly counted as claims. After the verifier fix it scored 16/19, and every failure was a real uncited sentence: a restated conclusion or a bare "No, ..." direct answer. The prompt now names those cases and asks for a citation on every sentence, which gives 55/57 over 3 runs. The single-run and 3-run numbers are not a like-for-like comparison. All of these were measured before Claude was told to answer in the language of the question; English questions have not been scored again since.

How to read this:

- The sample corpus is 11 chunks, smaller than `DENSE_K` and the rerank candidates, so every stage sees every chunk. Only hit@1, hit@3 and MRR say anything; run the eval on your own docs before tuning.
- Equal-weight RRF ranks below dense alone here. On paraphrase questions BM25 matches stray words, and a chunk in both lists outscores the right chunk found only by dense search. The reranker recovers because it sees every candidate. On a large corpus only the top `RERANK_CANDIDATES` fused chunks reach it, so watch fused recall there.
- Near-miss unanswerable questions get rerank scores as high as answerable ones (up to 0.94 against a minimum of 0.72), so `MIN_RERANK_SCORE` cannot filter them; abstaining is left to Claude.
- With about 20 questions, one changed answer moves a rate by about 5 points. Generation varies between runs; use `--repeats` before reading much into a small difference.

## Tests

```bash
uv run pytest
```

The tests run offline. Pinecone, Cohere and Claude are replaced with fakes; the chunker, BM25, RRF, verifier, Claude request and response parsing, and the FastAPI routes run for real against the sample docs.

## Project layout

```
src/hybrid_search_rag/
  config.py        settings (pydantic-settings)
  chunking.py      01 load + split docs, stable chunk IDs
  dense.py         01 Cohere embeddings + Pinecone (LangChain)
  store.py         02 JSONL chunk store shared by both retrievers
  sparse.py        02 BM25 index
  fusion.py        03 reciprocal rank fusion
  rerank.py        04 Cohere rerank
  generation.py    05 Claude with the citations API
  verification.py  05 claim-to-source verification
  pipeline.py      orchestration
  evaluation.py    retrieval and answer-quality eval
  fusion_sweep.py  offline RRF weight sweep over a saved eval report
  api.py           FastAPI service
  cli.py           ingest / ask / serve / eval / fusion-sweep
data/docs/         sample corpus (fictional company)
data/eval/         labelled eval questions
tests/             offline test suite
```

## Notes and limits

- BM25 lives in memory and is rebuilt from `chunks.jsonl`. That is fine up to a few hundred thousand chunks; beyond that, move keyword search to a dedicated engine or Pinecone sparse vectors.
- The word-overlap check is a cheap lexical signal, not an entailment check. Treat `weak` claims as "review this", not as wrong.
- Uvicorn with several workers gives each worker its own BM25 copy. Run ingest from one place, then restart or call `/ingest` on each worker.
