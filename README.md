# Financial Document Q&A — RAG Pipeline

A Retrieval-Augmented Generation (RAG) application that answers questions about RBC's 2025 Annual Report. Built with LangChain, ChromaDB, and OpenAI APIs.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![LangChain](https://img.shields.io/badge/LangChain-0.3-green) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)

## Overview

Standard LLMs can't answer questions about private or recent documents — they either hallucinate or say they don't know. This project solves that by implementing a RAG pipeline that:

1. Ingests a PDF, splits it into chunks, and embeds each chunk using OpenAI's `text-embedding-3-small` model
2. Stores the embeddings in a ChromaDB vector database
3. At query time, retrieves the most semantically relevant chunks using MMR (Maximal Marginal Relevance) search
4. Passes the retrieved context to GPT-4o-mini to generate a grounded answer

## Features

- **Semantic retrieval** — finds relevant content by meaning, not keyword matching
- **Multi-turn conversation** — remembers previous questions using query rewriting to resolve follow-ups like "how does RBC reduce *that* exposure?"
- **Source citations** — every answer links back to the source pages in the document
- **LLM-as-judge evaluation** — automated faithfulness and relevance scoring across a test set

## Architecture

```
ingest.py         — PDF → chunks → embeddings → ChromaDB (run once)
rag_chain.py      — query rewriting → retrieval → generation (LangChain LCEL)
app.py            — Streamlit chat UI with session memory and citations
evaluate.py       — LLM-as-judge evaluation harness
```

**Pipeline:**
```
PDF → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAIEmbeddings → ChromaDB
                                                                              ↓
question → rewriter (LLM) → standalone query → MMR retrieval → top-k chunks
                                                                        ↓
                                                    prompt + context → GPT-4o-mini → answer
```

## Tech Stack

| Component | Tool |
|---|---|
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | ChromaDB |
| Orchestration | LangChain (LCEL) |
| UI | Streamlit |
| PDF parsing | PyPDF |

## Setup

**1. Clone and install dependencies**
```bash
git clone https://github.com/pranav797/financial-rag.git
cd financial-rag
python -m venv venv
source venv/Scripts/activate  # Windows (Git Bash)
pip install -r requirements.txt
```

**2. Add your OpenAI API key**
```bash
cp .env.example .env
# Edit .env and add your key: OPENAI_API_KEY=sk-...
```

**3. Download the document**

Download [RBC's 2025 Annual Report](https://www.rbc.com/investor-relations/_assets-custom/pdf/ar_2025_e.pdf) and save it to `data/rbc_annual_report_2025.pdf`.

**4. Ingest the document** (one-time, ~30 seconds)
```bash
python ingest.py
```

**5. Run the app**
```bash
streamlit run app.py
```

## Evaluation

Run the evaluation harness against 5 domain-specific test questions:
```bash
python evaluate.py
```

Scores each answer on faithfulness (is every claim grounded in the retrieved context?) and relevance (does the answer address the question?) using GPT-4o-mini as a judge. Results are saved to `eval_results.json`.

## Key Design Decisions

**Query rewriting** — follow-up questions like "how does RBC reduce that exposure?" are rewritten into standalone queries before retrieval, so the vector search has enough context to find the right chunks.

**MMR over similarity search** — Maximal Marginal Relevance retrieves diverse chunks rather than 5 near-identical ones, giving the LLM broader context to synthesize from.

**k as a hyperparameter** — evaluation revealed that k=8 performs better for broad summary questions (e.g. listing all risk categories) but can hurt narrow factual questions by introducing noise. Tuning k is a tradeoff that depends on question type.

**Page-level chunking** — documents are split per page before chunking, keeping metadata (page numbers) clean for citations at the cost of losing context across page boundaries.
