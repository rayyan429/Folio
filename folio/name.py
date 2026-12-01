"""Step 5 of the pipeline: give each cluster of PDFs a short folder name with an LLM.

How it works:
  name_clusters() takes every cluster at once and returns one folder name per
  cluster, in the same order. For each file the model sees its name and a
  short profile (slide titles and figure topics sampled across the whole
  deck), plus the keywords that set each group apart from the others.

Why all clusters in one request: two clusters about machine learning, one on
embeddings and one on agents, named separately could both come back as
"Machine Learning". Seen together, the model can name what sets each apart.

Why the keywords: they're the words that are common in this group and rare in
the others (keywords.py), which pushes the model toward a specific name
("Laplace Transforms") instead of the field ("Math").

A document looks like: {"file": "class19-retrieval.pdf", "chunks": ["slide text...", ...]}
"""
import json
import sys

from google.genai import errors

from folio.vision import MODEL as FALLBACK_MODEL
from folio.vision import call_gemini

PROFILE_CHARS = 2000  # max length of one document's profile, so one big deck can't crowd out the others
LINE_CHARS = 90       # max length of one line (slide text often has no periods)
NAME_CHARS = 40       # max length of a folder name
NAME_MODEL = "gemini-3.5-flash"  # bigger than the vision model; naming is one request, so it barely affects speed

PROMPT = """You are naming folders for someone's PDFs: lecture slides, homework, papers, forms, receipts, anything.
Each group below becomes one folder. Name each folder after the most specific topic that covers every file in it, the way a sharp student would label it.

Rules:
- 1 to 4 words and at most 40 characters, Title Case.
- Be specific. Name the concept, not the field it belongs to:
    "Electrical Engineering" -> "AC Power & Phasors"
    "Machine Learning" -> "Decision Trees"
    "Math" -> "Laplace Transforms"
    "Documents" -> "Tax Forms & Receipts"
  Use a broad name only when the files really span the whole field.
- Name the topic, not the format: no "Lecture", "Slides", "Notes", "Homework", "Lab", course codes, dates or numbers, unless the format is all the files share.
- Ignore boilerplate (title slides, instructor names, "Questions?").
- The keywords for each group are the words that set it apart from the other groups. Use them.
- Never guess a topic the text doesn't show. If a group has no readable text (handwriting), name it from its file names, e.g. "ECEN 214 Prelab".
- Every name must be different. If two groups are close, name what sets each apart.
"""


def looks_like_words(text: str) -> bool:  # False for handwriting junk like "8l mk %52it ~ 6 + 8£"
    letters = sum(c.isalpha() for c in text)
    return letters / max(len(text), 1) > 0.6


def profile_document(doc: dict) -> str:
    candidates = []
    for chunk in doc["chunks"]:
        first_sentence = chunk.split(". ")[0].strip()[:LINE_CHARS]  # slide titles and "Subject: topic" labels come first
        if first_sentence and looks_like_words(first_sentence) and first_sentence not in candidates:
            candidates.append(first_sentence)

    # Too many lines? Take every 2nd/3rd/... one so the whole deck is covered,
    # including the image descriptions at the end.
    max_lines = PROFILE_CHARS // (LINE_CHARS + 3)
    step = max(1, -(-len(candidates) // max_lines))  # ceiling division
    picked = candidates[::step] or ["(no readable text)"]

    return "\n".join([f"File: {doc['file']}"] + [f"- {line}" for line in picked])


def clean_name(name: str) -> str:  # '  "Graph Theory." ' -> "Graph Theory"
    name = " ".join(str(name).split()).strip("\"'.:").replace(" And ", " & ")
    if len(name) > NAME_CHARS:  # cut at the last whole word
        cut = name[:NAME_CHARS + 1]
        name = cut.rsplit(" ", 1)[0] if " " in cut else name[:NAME_CHARS]
        while name.split() and name.split()[-1].lower() in {"&", "and", "of", "for", "the", "with", "in", "-"}:
            name = name.rsplit(" ", 1)[0] if " " in name else ""  # "Retrieval-Augmented Generation &" -> "Retrieval-Augmented Generation"
    return name.strip()


def make_unique(names: list[str]) -> list[str]:  # ["Agents", "Agents"] -> ["Agents", "Agents 2"]
    seen, unique = {}, []
    for name in names:
        seen[name.lower()] = seen.get(name.lower(), 0) + 1
        unique.append(name if seen[name.lower()] == 1 else f"{name} {seen[name.lower()]}")
    return unique


def name_clusters(clusters: list[list[dict]], keywords: list[list[str]] = None) -> list[str]:
    if not clusters:
        return []
    keywords = keywords or [[] for _ in clusters]

    groups = []
    for i, (cluster, words) in enumerate(zip(clusters, keywords), 1):
        profiles = "\n\n".join(profile_document(doc) for doc in cluster)
        hint = f"Keywords: {', '.join(words)}\n" if words else ""
        groups.append(f"=== Group {i} ({len(cluster)} files) ===\n{hint}{profiles}")
    prompt = (PROMPT + "\n" + "\n\n".join(groups) +
              f"\n\nReturn a JSON array of exactly {len(clusters)} strings, one name per group, in order.")

    try:
        response = call_gemini([prompt], json_output=True, thinking="LOW", model=NAME_MODEL, tries=1)
    except errors.APIError:  # the bigger model is often overloaded on the free tier
        response = call_gemini([prompt], json_output=True, thinking="LOW", model=FALLBACK_MODEL)
    try:
        names = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        names = None
    if not isinstance(names, list) or len(names) != len(clusters):  # can't tell which name goes with which group
        print("  Naming answer didn't line up with the groups, using placeholder names.", file=sys.stderr)
        names = [""] * len(clusters)

    cleaned = [clean_name(n) or f"Folder {i}" for i, n in enumerate(names, 1)]
    return make_unique(cleaned)


if __name__ == "__main__":  # names the sample decks end to end: extract -> embed -> cluster -> name
    from pathlib import Path

    from folio.pipeline import analyze

    result = analyze([(p, p.name) for p in sorted(Path("data/sample").glob("*.pdf"))])
    for folder in result["folders"]:
        print(f"{folder['name']}:", ", ".join(folder["files"]))
