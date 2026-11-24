# RAG Pipeline Evaluation with Ragas

This repository evaluates a Retrieval-Augmented Generation (RAG) API endpoint (**LiteratureExplorer**) using the [Ragas](https://www.ragas.io/) framework. It covers knowledge-graph-based test set generation, querying the target RAG endpoint to collect retrieved contexts and generated answers, and scoring the outputs across five Ragas metrics.

---

## Prerequisites

- **Python `3.13`** (the project virtual environment uses Python `3.13.0`)
- **Git**
- Access and API credentials for:
  - An OpenAI-compatible LLM & embedding provider (for Ragas test generation and LLM-as-a-Judge scoring; if using the university-hosted Lehmus AI models, ensure you are connected to the university network or VPN).
  - The target RAG endpoint (only required if you want to re-query the endpoint and regenerate `evalset/tests/`; pre-collected evaluation datasets are already included).

---

## Step-by-Step Guide to Run `evaluate.sh`

### 1. Clone the Repository

```bash
git clone https://github.com/dev-pa5an/rag-pipeline-evaluation-ragas.git
cd rag-pipeline-evaluation-ragas
```

### 2. Create a Python 3.13 Virtual Environment

Verify your Python 3.13 installation, then create and activate `.venv`:

```bash
python3.13 --version
python3.13 -m venv .venv
```

Activate the virtual environment:

- **macOS / Linux (`bash`/`zsh`):**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs `openai`, `ragas`, `python-dotenv`, `pypdf`, `rapidfuzz`, and `fontTools` (along with transitive dependencies such as `pandas` and `requests`).

### 4. Configure Environment Variables (`.env`)

Create a `.env` file in the project root (`config.py` loads it automatically via `python-dotenv`). Populate it with your endpoints, keys, and model IDs:

```dotenv
# OpenAI-compatible LLM & embedding service (for Ragas judge / test generation)
API_KEY=your_llm_api_key
BASE_URL=https://your-llm-provider-url/v1
MODEL=your_smaller_or_generator_model_id
MODEL_L=your_large_judge_model_id
EMBEDDINGS=your_embedding_model_id

# Target RAG endpoint under test (needed when regenerating evalsets)
RAG_API_KEY=your_rag_endpoint_api_key
RAG_BASE_URL=https://your-rag-endpoint-url
```

> **Note:** `clients.py` initializes `llm`, `embeddings`, and `llm_large` on import, so `API_KEY`, `BASE_URL`, `MODEL`, `EMBEDDINGS`, and `MODEL_L` must all be set before running `evaluate.py`. Keep `.env` private—it is excluded via `.gitignore`.

### 5. (Optional) Regenerate Evaluation Datasets

Pre-collected RAG responses and contexts are already stored in `evalset/tests/`. If you want to re-query the RAG endpoint before scoring, run:

```bash
python evalset/rag_result_and_evalset_generator.py --index 0
python evalset/rag_result_and_evalset_generator.py --index 1
python evalset/rag_result_and_evalset_generator.py --index 2
python evalset/rag_result_and_evalset_generator.py --index 3
```

### 6. Run `evaluate.sh`

Grant execute permission to `evaluate.sh` (if not already executable) and run it:

```bash
chmod +x evaluate.sh
./evaluate.sh
```

Alternatively, run it directly with `bash`:

```bash
bash evaluate.sh
```

`evaluate.sh` sequentially executes `python evaluate.py --index "$i"` for indices `0` through `3` (stopping immediately on error via `set -e`):

| Index | Input Dataset (`evalset/tests/`) | Output Results (`metrics/`) |
| :---: | :--- | :--- |
| `0` | `evaltest_singlehop_specific.csv` | `evaltest_singlehop_specific_results.csv` |
| `1` | `evaltest_multihop_specific.csv` | `evaltest_multihop_specific_results.csv` |
| `2` | `evaltest_multihop_abstract.csv` | `evaltest_multihop_abstract_results.csv` |
| `3` | `evalset_outofscope.csv` | `evalset_outofscope_results.csv` |

You can also evaluate a single dataset on its own:

```bash
python evaluate.py --index 0
```

### 7. Review the Results

During execution, `evaluate.py` prints per-sample scores and writes incremental progress after every sample to `metrics/<dataset_name>_results.csv`. At completion, it prints the average scores for:

- `factual_correctness`
- `context_precision`
- `context_recall`
- `answer_relevancy`
- `faithfulness`

---

## Folder Structure & `evalset` Overview

```text
.
├── evaluate.sh                # Batch script that runs evaluate.py across dataset indices 0..3
├── evaluate.py                # Main Ragas evaluation runner
├── config.py                  # Loads environment variables from .env
├── clients.py                 # Configures OpenAI/Ragas LLM and embedding clients
├── requirements.txt           # Python package dependencies
├── evaluation_results.csv     # Earlier standalone evaluation results snapshot
├── Evaluation-report.docx     # Report template / draft document
├── Evaluation_report.pdf      # Final PDF evaluation report
├── assignment-2.md            # Project specification and endpoint instructions
├── testset/                   # Source PDFs, knowledge graph, and synthetic test generation scripts
│   ├── papers/                # 14 AI-agent scientific PDFs used as source documents
│   ├── tests/                 # Generated & curated test CSVs (questions + references)
│   └── knowledge_graph.json   # Serialized Ragas KnowledgeGraph built from papers/
├── evalset/                   # RAG endpoint querying script and collected evaluation datasets
│   └── tests/                 # Collected RAG responses & retrieved contexts ready for Ragas scoring
└── metrics/                   # Output CSV files containing Ragas metric scores per dataset
```

### Folder Breakdown

- **`testset/`** — Holds the 14 research papers in `testset/papers/`, the serialized `knowledge_graph.json`, scripts for building the graph and generating synthetic Q&A test sets, and the resulting test CSVs in `testset/tests/`:
  - `test_singlehop_specific.csv` (10 rows): single-document factual/specific questions.
  - `test_multihop_specific.csv` (10 rows): multi-hop specific questions connecting shared keyphrases across chunks/papers.
  - `test_multihop_abstract.csv` (10 rows): multi-hop abstract/thematic questions across related summaries.
  - `quantitative-trading-qa.csv` (2 rows): out-of-scope questions unrelated to the AI engineering corpus.
- **`evalset/`** — Contains `rag_result_and_evalset_generator.py` and the `evalset/tests/` directory. Each file in `evalset/tests/` pairs the `testset/tests/` questions and ground-truth references with the live RAG endpoint's retrieved contexts and generated answers. Although saved with `.csv` filenames, the files are formatted as **JSON record arrays**, where each entry has four keys: `user_input`, `reference`, `retrieved_contexts`, and `response`:
  - `evaltest_singlehop_specific.csv` — 10 evaluated samples from `test_singlehop_specific.csv`
  - `evaltest_multihop_specific.csv` — 10 evaluated samples from `test_multihop_specific.csv`
  - `evaltest_multihop_abstract.csv` — 10 evaluated samples from `test_multihop_abstract.csv`
  - `evalset_outofscope.csv` — 2 out-of-scope evaluated samples from `quantitative-trading-qa.csv`
- **`metrics/`** — Stores the scored CSV outputs produced by `evaluate.py` (`*_results.csv`), containing `user_input`, `response`, `reference`, and the five Ragas metric columns (`factual_correctness`, `context_precision`, `context_recall`, `answer_relevancy`, `faithfulness`).

---

## Python Files & Their Tasks

### Root Directory

- **`config.py`** — Calls `load_dotenv()` and exposes environment variables (`API_KEY`, `BASE_URL`, `MODEL`, `EMBEDDINGS`, `MODEL_L`, `RAG_API_KEY`, `RAG_BASE_URL`) as module-level Python variables.
- **`clients.py`** — Creates synchronous (`OpenAI`) and asynchronous (`AsyncOpenAI`) clients from `config.py`, then initializes Ragas factories: `llm` (standard/smaller model), `llm_large` (judge model), and `embeddings`.
- **`evaluate.py`** — Accepts `--index <0..3>`, loads the corresponding JSON-formatted dataset from `evalset/tests/`, runs five async Ragas scorers (`FactualCorrectness`, `ContextPrecision`, `ContextRecall`, `AnswerRelevancy`, `Faithfulness`) using `llm_large` and `embeddings`, handles per-metric errors gracefully via `safe_score`, saves incremental CSV results to `metrics/<evalset_name>_results.csv`, and prints average metric scores.

### `evalset/`

- **`evalset/rag_result_and_evalset_generator.py`** — Accepts `--index <0..3>`, reads the matching CSV from `testset/tests/`, calls the RAG API's `POST /v1/context` endpoint to capture `retrieved_contexts` and `POST /v1/chat/completions` to capture `response`, and writes the combined JSON records (`user_input`, `reference`, `retrieved_contexts`, `response`) to `evalset/tests/`.

### `testset/`

- **`testset/__init__.py`** — Marks `testset/` as a Python package.
- **`testset/document_knowledge_graph_generator.py`** — Loads all PDFs from `testset/papers/` with `PyPDFLoader`, creates `DOCUMENT` nodes in a Ragas `KnowledgeGraph`, applies a transformation pipeline (`HeadlinesExtractor`, `HeadlineSplitter`, `SummaryExtractor`, `KeyphrasesExtractor`, `EmbeddingExtractor`, `CosineSimilarityBuilder`, `OverlapScoreBuilder`), and saves the graph to `testset/knowledge_graph.json`.
- **`testset/persona_generator.py`** — Defines three target user `Persona` objects for synthetic query generation: *Beginner AI Developer*, *Experienced AI Developer*, and *Research-Oriented AI Developer*.
- **`testset/query_distributions_generator.py`** — Configures separate Ragas query synthesizer distributions for `SingleHopSpecificQuerySynthesizer`, `MultiHopSpecificQuerySynthesizer`, and `MultiHopAbstractQuerySynthesizer`.
- **`testset/testset_generator_v1.py`** — CLI script (`--kg`, `--output`, `--size`, `--workers`) that loads `knowledge_graph.json`, generates a mixed test set (50% single-hop specific, 25% multi-hop abstract, 25% multi-hop specific), maps `reference_contexts` back to source PDF filenames, and exports the result to CSV.
- **`testset/testset_generator_v2.py`** — Generates individual category test sets using `personas` from `persona_generator.py` and the single-type query distributions from `query_distributions_generator.py`, writing them to `testset/tests/`.
