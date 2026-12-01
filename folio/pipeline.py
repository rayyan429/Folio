"""Connects the pipeline steps: PDFs in, proposed folders out.

How it works:
  1. build_document() runs step 1 (extract.py, slide text) and step 2
     (vision.py, image descriptions) on one PDF and returns one document:
         {"file": "kirchhoff.pdf", "chunks": [slide text..., image descriptions...],
          "warning": None, "slides": 13, "figures": 8, "cached": True}
     slides/figures/cached are only for the progress display.
  2. propose_folders() runs step 3 (embeddings.py), step 4 (cluster.py) and
     step 5 (name.py) on all the documents together and returns the folders:
         [{"name": "Retrieval & Embeddings", "files": [...], "keywords": [...]}, ...]
  3. analyze() does both for a list of files. Files are read in parallel, and
     anything unreadable goes on an "Unsorted" list instead of crashing. It
     reports progress as it goes, which the web app shows live.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from folio.cluster import cluster_documents
from folio.extract import UnreadableFile, extract_chunks
from folio.keywords import folder_keywords
from folio.name import name_clusters
from folio.vision import MissingAPIKey, describe_pdf

FILES_AT_ONCE = 4  # files read in parallel; Gemini requests are capped separately in vision.py


def build_document(path: Path, display_name: str = None) -> dict:  # raises UnreadableFile for files that go to Unsorted
    chunks = extract_chunks(path)
    warning, stats = None, {}
    try:
        descriptions = [r["description"] for r in describe_pdf(path, stats)]
    except MissingAPIKey as e:
        descriptions, warning = [], f"figures skipped: {e}"
    except Exception as e:  # network down, quota used up: keep going with the slide text alone
        descriptions, warning = [], f"figures skipped ({type(e).__name__})"
    return {
        "file": display_name or path.name,
        "chunks": chunks + descriptions,
        "warning": warning,
        "slides": len(chunks),
        "figures": len(descriptions),
        "cached": not warning and stats.get("new", 0) == 0,  # no new Gemini calls were needed
    }


def propose_folders(documents: list[dict]) -> list[dict]:  # steps 3-5
    if not documents:
        return []

    from folio.embeddings import embed_documents  # loading the model takes a few seconds, so only when needed

    clusters = cluster_documents(documents, embed_documents(documents))
    folders = [{"files": [doc["file"] for doc in cluster]} for cluster in clusters]
    keywords = folder_keywords(folders, documents)

    try:
        names = name_clusters(clusters, keywords)
    except Exception as e:
        print(f"  Folder naming failed ({type(e).__name__}); using placeholder names.", file=sys.stderr)
        names = [f"Folder {i}" for i in range(1, len(clusters) + 1)]

    for folder, name, words in zip(folders, names, keywords):
        folder.update(name=name, keywords=words)
    return folders


def analyze(files: list[tuple[Path, str]], progress=None) -> dict:  # files = [(path on disk, name shown to the user), ...]
    # progress, if given, is called with events the web app shows live:
    #   {"type": "file", "name": ..., "status": "reading" | "done" | "unsorted", ...details}
    #   {"type": "stage", "stage": "grouping"}
    report = progress or (lambda event: None)

    def read(file):
        path, name = file
        report({"type": "file", "name": name, "status": "reading"})
        try:
            doc = build_document(path, name)
        except UnreadableFile as e:
            reason = str(e).split(": ", 1)[-1]
            report({"type": "file", "name": name, "status": "unsorted", "reason": reason})
            return {"file": name, "reason": reason}
        report({"type": "file", "name": name, "status": "done",
                "slides": doc["slides"], "figures": doc["figures"], "cached": doc["cached"]})
        return doc

    with ThreadPoolExecutor(FILES_AT_ONCE) as pool:
        outcomes = list(pool.map(read, files))  # same order as the upload

    documents = [o for o in outcomes if "chunks" in o]
    unsorted = [o for o in outcomes if "reason" in o]
    warnings = sorted({doc["warning"] for doc in documents if doc["warning"]})  # one line per problem, not per file

    report({"type": "stage", "stage": "grouping"})
    return {
        "folders": propose_folders(documents),
        "unsorted": unsorted,
        "warnings": warnings,
        "method": "embeddings + clustering, folder names by Gemini",
    }
