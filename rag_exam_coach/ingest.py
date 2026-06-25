"""Ingestion pipeline: load PDFs -> chunk -> embed -> store in ChromaDB.

Run:  python -m rag_exam_coach.ingest            (resume / fill missing)
      python -m rag_exam_coach.ingest --rebuild  (wipe and rebuild)

Resilient: skips already-stored chunks (resumable) and retries on rate-limit
(429) and transient network errors.
"""
import argparse
import json
import re
import sys
import time

import chromadb
import tiktoken
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from . import config

THROTTLE_SEC = 0.0          # paid tier: 0 | free tier: 0.7
_ENC = tiktoken.get_encoding("cl100k_base")


def load_documents():
    """Load every PDF in DATA_DIR, page by page, tagging each with its source file."""
    pdf_paths = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {config.DATA_DIR}")
    docs = []
    for path in pdf_paths:
        pages = PyPDFLoader(str(path)).load()
        for page in pages:
            page.metadata["source"] = path.name
        docs.extend(pages)
        print(f"  - {path.name}: {len(pages)} pages")
    print(f"\n{len(docs)} pages across {len(pdf_paths)} documents.")
    return docs, pdf_paths


def split_documents(docs):
    """Split into ~CHUNK_SIZE-char chunks and strip broken unicode (lone surrogates)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        chunk.page_content = chunk.page_content.encode("utf-8", "ignore").decode("utf-8")
    print(f"{len(chunks)} chunks created.")
    return chunks


def write_stats(docs, pdf_paths, chunks):
    """Write corpus statistics to data_stats.json (used in the report)."""
    full_text = "\n".join(d.page_content for d in docs)
    stats = {
        "documents": len(pdf_paths),
        "pages": len(docs),
        "words": len(full_text.split()),
        "tokens_approx": len(_ENC.encode(full_text)),
        "chunks": len(chunks),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "embedding_model": config.EMBED_MODEL,
    }
    (config.ROOT / "data_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for key, value in stats.items():
        print(f"  {key}: {value}")
    return stats


def embed_with_retry(embeddings, text, max_retry=8):
    """Embed one chunk, retrying on rate-limit (429) and transient network errors."""
    for attempt in range(max_retry):
        try:
            return embeddings.embed_query(text)
        except Exception as exc:  # noqa: BLE001 - we classify by message below
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                match = re.search(r"retry in ([\d.]+)s", msg)
                wait = (float(match.group(1)) + 2) if match else 60
            else:
                wait = min(2 ** attempt, 30)
            print(f"    ! error ({msg[:50]}...), waiting {wait:.0f}s (attempt {attempt + 1})")
            time.sleep(wait)
    raise RuntimeError("Embedding failed after retries.")


def main(force_rebuild: bool = False):
    config.require_api_key()
    docs, pdf_paths = load_documents()
    chunks = split_documents(docs)
    write_stats(docs, pdf_paths, chunks)

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if force_rebuild:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(config.COLLECTION)

    existing_ids = set(col.get(include=[])["ids"])  # for resuming
    print(f"{len(existing_ids)} chunks already stored; filling the rest.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=config.EMBED_MODEL, google_api_key=config.GOOGLE_API_KEY
    )
    start = time.time()
    added = 0
    for i, chunk in enumerate(chunks):
        cid = f"chunk-{i}"
        if cid in existing_ids:
            continue
        col.add(
            ids=[cid],
            embeddings=[embed_with_retry(embeddings, chunk.page_content)],
            documents=[chunk.page_content],
            metadatas=[{
                "source": chunk.metadata.get("source", "?"),
                "page": int(chunk.metadata.get("page", -1)),
            }],
        )
        added += 1
        if added % 25 == 0:
            print(f"  {len(existing_ids) + added}/{len(chunks)} stored...")
        time.sleep(THROTTLE_SEC)
    print(f"Done. Added {added} new chunks. Total: {col.count()} ({time.time() - start:.0f}s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest course PDFs into ChromaDB.")
    parser.add_argument("--rebuild", action="store_true", help="wipe and rebuild the collection")
    args = parser.parse_args()
    main(force_rebuild=args.rebuild)
