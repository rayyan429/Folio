"""Step 1 of the pipeline: turn a PDF into a list of text chunks, one per slide (page).

This handles the text only. vision.py reads the same PDF for its images, and
pipeline.py combines the two before embedding.

It's also the gatekeeper: non-PDFs, broken PDFs, password-protected PDFs, and
scanned PDFs with no text raise UnreadableFile and go on the "Unsorted" list.

Uses PyMuPDF, which is written in C and reads a deck with handwritten notes in
well under a second (pypdf took 8 s on the same file).
"""
from pathlib import Path

import pymupdf


class UnreadableFile(Exception):
    """A file we can't pull text from. It goes on the "Unsorted" list."""


def extract_chunks(path: Path) -> list[str]:
    if path.suffix.lower() != ".pdf":
        raise UnreadableFile(f"{path.name}: not a PDF")

    try:
        doc = pymupdf.open(path)
    except Exception:  # named .pdf but isn't one (half-downloaded, renamed, corrupted)
        raise UnreadableFile(f"{path.name}: not a readable PDF")
    if doc.needs_pass:
        raise UnreadableFile(f"{path.name}: password-protected")

    pages = [" ".join(page.get_text().split()) for page in doc]

    # Lecture decks use "build" slides: the same slide repeated with one more
    # bullet each time. Keep only the last, most complete version, or that
    # slide gets counted several times.
    chunks = []
    for i, text in enumerate(pages):
        next_text = pages[i + 1] if i + 1 < len(pages) else ""
        if text and not next_text.startswith(text):
            chunks.append(text)

    if not chunks:
        raise UnreadableFile(f"{path.name}: no extractable text (scanned images?)")
    return chunks
