# rag-exam-coach

A multi-agent **RAG** (Retrieval-Augmented Generation) study assistant. It reads your own
course notes (PDFs), **generates open-ended exam questions** from them, and **grades your
answers** against the notes — with a score, justification, and a list of gaps.

Two LLM agents cooperate over a shared retrieval tool:

1. **Question Generator** — a ReAct agent that searches the notes, then writes a question.
2. **Evaluator** — a second ReAct agent that searches the notes, then grades the answer.

> The engineering layer (code, identifiers, comments) is English. The assistant's
> output (questions, feedback) and the UI are Turkish, since this is a Turkish-language
> study tool. The retrieval is cross-lingual: Turkish queries match English notes.

## Architecture

```
PDF notes ──▶ chunking ──▶ embedding ──▶ ChromaDB (vector store)
                                              │
                                     search_notes (tool)
                                              │
                 ┌────────────────────────────┴───────────────────────────┐
                 │            Multi-agent core (LangChain / LangGraph)       │
                 │   ① Question Generator (ReAct)  ② Evaluator (ReAct)       │
                 └────────────────────────────┬───────────────────────────┘
                                              ▼
                                  Streamlit UI  /  Notebook
```

- **LLM:** Google Gemini 2.5 Flash · **Embeddings:** gemini-embedding-001 (3072-dim)
- **Vector store:** ChromaDB · **Chunking:** RecursiveCharacterTextSplitter (1000 / 150)

## Project structure

```
rag-exam-coach/
├── src/rag_exam_coach/
│   ├── config.py        # models, paths, chunking params
│   ├── ingest.py        # load PDFs -> chunk -> embed -> ChromaDB (resumable)
│   ├── retrieval.py     # vector store + search_notes tool
│   ├── agents.py        # question & evaluator agents
│   └── pipeline.py      # generate_question(), evaluate_answer()
├── app.py               # Streamlit UI
├── notebooks/
│   ├── walkthrough.ipynb   # self-contained, explained walkthrough (all code inline)
│   └── evaluation.ipynb    # LLM (Flash vs Pro) & chunking comparison
├── docs/                # architecture diagram
├── data/                # your PDFs go here (git-ignored)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv venv
# Windows:        venv\Scripts\activate
# macOS / Linux:  source venv/bin/activate

pip install -r requirements.txt          # installs the package (editable) + deps

cp .env.example .env                      # then put your Gemini API key in .env
```

## Usage

1. **Add notes.** Put your course PDFs in `data/`.
2. **Build the index** (one time; re-run anytime you change the notes):

   ```bash
   python -m rag_exam_coach.ingest            # resume / fill missing
   python -m rag_exam_coach.ingest --rebuild  # wipe and rebuild
   ```

3. **Run the app:**

   ```bash
   streamlit run app.py
   ```

   Or use it from Python:

   ```python
   import rag_exam_coach as coach
   q = coach.generate_question("word embeddings")
   print(coach.evaluate_answer(q, "my answer..."))
   ```

## Notes & privacy

Course PDFs are usually copyrighted, so `data/` and the generated `chroma_db/` are
git-ignored. Clone the repo, add your own notes, and build the index locally.

## Evaluation

`notebooks/evaluation.ipynb` compares two LLMs (Gemini 2.5 Flash vs Pro) and two chunk
sizes (500 vs 1000) with an LLM-as-judge over faithfulness, relevance, and latency. In our
tests Flash matched Pro's relevance while being more faithful and roughly twice as fast, and
a 1000-character chunk size slightly outperformed 500.

## Tech stack

Python · LangChain / LangGraph · Google Gemini · ChromaDB · Streamlit

## License

MIT — see [LICENSE](LICENSE).
