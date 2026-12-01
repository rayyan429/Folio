# Folio

**Turn a messy downloads folder into tidy topic folders.**

Drop in any PDFs: lecture slides, papers, notes, forms. Folio reads the text and figures, groups the files by topic, and names each folder. You check the result before anything is saved.

**Team:** Rayyan Arshad, Nayeel Suleman · CSCE 289, Fall 2026

## The problem

Most students have a downloads folder full of PDFs that piles up faster than anyone organizes it. Filenames like `6.3-6.4.pdf` or `Lecture_4_Feb_6.pdf` say nothing about what's inside, so search doesn't help either.

## Why GenAI

Sorting by topic means understanding what a file is about, and the files that belong together often share few words. A deck on backpropagation and one on gradient descent belong in the same folder. So do slides on AC power and a review of complex numbers.

- **Embeddings** turn each file's text into a vector that captures its meaning, so files about the same topic end up close together even when the wording differs.
- **A vision model** describes the figures on each slide. In engineering decks the circuit or graph is often the content, and plain text extraction misses it.
- **An LLM** looks at each group and writes a specific folder name a person would actually use, like "Laplace Transforms" instead of "Math".

None of these steps work well with keyword rules.

## How it works

```mermaid
flowchart LR
    PDF[/"PDFs"/]
    E["1. Extract<br/>slide text<br/><i>extract.py</i>"]
    V["2. Vision<br/>figure descriptions<br/><i>vision.py</i>"]
    EM["3. Embeddings<br/>text → vectors<br/><i>embeddings.py</i>"]
    C["4. Clustering<br/>group by topic<br/><i>cluster.py</i>"]
    N["5. Naming<br/>LLM names folders<br/><i>name.py</i>"]
    R["6. Review<br/>edit, approve, download<br/><i>app.py + web/</i>"]
    U[("Unsorted")]

    PDF --> E
    PDF --> V
    E --> EM
    V --> EM
    EM --> C --> N --> R
    E -. "unreadable files" .-> U
```

| Step | What it does | Module |
|---|---|---|
| 1 | Extract the text of each slide, skipping repeated "build" slides. Non-PDFs and broken, locked or scanned PDFs go to Unsorted | `folio/extract.py` |
| 2 | Send the figures on each slide, with that slide's text, to Gemini for a short description. Batched, run in parallel, and cached | `folio/vision.py` |
| 3 | Embed every slide and figure description with `all-MiniLM-L6-v2`, then average them into one vector per file | `folio/embeddings.py` |
| 4 | Group files with agglomerative clustering (cosine distance threshold 0.35), so the number of folders isn't fixed in advance | `folio/cluster.py` |
| 5 | Name every group in one Gemini request, using a profile of each file plus keywords that set each group apart | `folio/name.py`, `folio/keywords.py` |
| 6 | Show live progress, then let the user rename folders, move files, and download a sorted ZIP | `app.py`, `web/` |

`folio/pipeline.py` connects steps 1–5 for the app. It reads files in parallel, collects the Unsorted list, and reports progress as it goes.

### Example results

On 5 ECEN 214 decks with uninformative names:

| Folder | Files |
|---|---|
| Linear Differential Equations | `19.pdf`, `23_1.pdf` |
| Complex Numbers | `28.pdf` |
| AC Power & Load Transfer | `32.pdf`, `33.pdf` |

On the CSCE 289 sample decks in `data/sample`: "Autonomous Agent Workflows" (class 14), "Fine-Grained Complexity" (class 17), and "Vector Embeddings & Retrieval" (classes 19 and 20).

## Is it a website or an app?

It's a web app: a Python server that does the sorting, plus a web page you use in your browser. You can run it on your own computer (`python app.py`, then open `localhost:5000`) or use the hosted copy on Hugging Face (see [Deployment](#deployment)).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Get a free Gemini API key from [aistudio.google.com](https://aistudio.google.com). Then create a file named `.env` in the project folder containing:

```
GEMINI_API_KEY=your-key
```

`.env` is gitignored, so the key stays on your machine. Without a key, Folio still sorts by slide text, but it skips figures and uses placeholder folder names.

## Using the app

```bash
python app.py
```

Then open http://127.0.0.1:5000.

1. **Add files.** Drag PDFs onto the drop zone or click it to browse, then click **Sort files**.
2. **Watch it work.** Each file shows its slides and figures as it's read, then Folio groups them and sorts them into folders. Files seen before are marked *cached* and load instantly.
3. **Review.** Click a folder name to rename it. Drag a file onto another folder, or use its **Move to…** menu. **New folder** adds an empty one. The tags under each name are the words that set that folder apart.
4. **Approve.** **Approve & download ZIP** gives you a copy of your files sorted into those folders. Nothing on your disk is moved or changed.

## Running steps on their own

```bash
python -m folio.vision --demo    # one figure: prints the prompt, input and Gemini's output
python -m folio.vision deck.pdf  # describe every figure in a deck
python -m folio.embeddings       # similarity matrix between the sample decks
python -m folio.cluster          # which sample decks end up together
python -m folio.name             # steps 1-5 end to end on the sample decks
```

## Tools

**Models**
- Gemini 3.5 Flash-Lite: figure descriptions and folder names
- `all-MiniLM-L6-v2`: text embeddings; runs locally, no API needed

**APIs**
- Google Gemini API, through the `google-genai` SDK
- Folio's own REST API (Flask): `/api/analyze`, `/api/status/<job>`, `/api/approve`

**Libraries**
- PyMuPDF: reads PDF text and images
- sentence-transformers: runs the embedding model
- scikit-learn: clustering and TF-IDF keywords
- Flask: web server
- Plain HTML, CSS and JavaScript for the front end, with no framework

## Why only PDFs?

PDF is the one format that nearly everything ends up in (slides, papers, scans, forms), and it holds text and images per page, so one reader (PyMuPDF) covers both steps 1 and 2. Supporting other types would only mean adding a reader for each in `extract.py` and `vision.py` (for example `python-pptx` for PowerPoint, `python-docx` for Word, OCR for photos). Everything from embeddings onward only sees text chunks and wouldn't change.

## Speed

New decks take a few seconds each, nearly all of it spent waiting on Gemini to describe figures. Decks seen before take under a second. What already helps:

- Up to 6 figures per Gemini request, with up to 4 requests and 4 files in flight at once. That made 8 new files about 4× faster (12 s instead of 49 s).
- Every description is cached by image hash, so repeated logos and re-uploaded decks cost nothing.
- The embedding model (about 10 s to load) loads in the background when the server starts.

What could make it faster:

- **Skip figures on text-heavy slides.** When a slide already has plenty of text, its figure rarely changes the grouping. This would cut most requests.
- **A paid Gemini tier.** The free tier's per-minute limit is what caps parallel requests at 4.
- **A different vision model.** Flash-Lite is already Gemini's fastest. Other hosted models (Claude Haiku, OpenAI's mini models) are similar in speed. A small local model (such as Moondream or Qwen2.5-VL) needs no key or quota, but it's slower on a laptop CPU and weaker on technical diagrams. Sending fewer images helps more than switching models.

## What could go wrong and limitations

- **Too many or too few folders.** The clustering threshold (0.35) was tuned on a few dozen files. On 8 assorted homework files from 3 courses, every file got its own folder. Some pairs that belong together sit right on the edge: two AC power decks are 0.34 apart.
- **Related topics stay apart.** A complex numbers review doesn't join the AC power decks that use it (test case 2), because their text is about different things.
- **Names change between runs.** The same group might be "LLM Agents" one time and "Autonomous Agent Workflows" the next. The review screen exists for this: names are always editable.
- **Names can be wrong.** The LLM could invent a plausible name the files don't support. It's told not to guess when a file has no readable text, but a person should still check.
- **Handwritten and scanned files.** Scans with no text layer go to Unsorted. Diagrams drawn as vector graphics, rather than embedded images, aren't sent to the vision model.
- **No language check.** Non-English PDFs are sorted like any other (test cases 3 and 4 fail).
- **Shared templates.** Decks from one course share title slides and boilerplate, which can pull unrelated lectures together. Common boilerplate words are filtered from keywords but not from embeddings.
- **Gemini limits.** On the free tier a big upload can hit the per-minute quota, and Folio pauses and retries. Without a key, figures are skipped and folders get placeholder names.
- **Privacy.** Figures and slide titles are sent to Google's Gemini API. Text embedding runs locally.
- **Not built for many users.** Jobs are kept in one server process's memory, and everyone shares one Gemini quota, so a few people sorting at once will slow each other down. A restart loses in-progress jobs.
- **Scale.** Tested on up to about 10 files at a time. Hundreds of files would make the single naming request very long.

## Deployment

Folio runs on [Hugging Face Spaces](https://huggingface.co/spaces), which is free, builds the `Dockerfile`, and keeps the Gemini key as a secret. GitHub Pages wasn't an option: it only hosts static files, and Folio needs a Python server for PyMuPDF, the embedding model, and the key.

To deploy or update it:

```bash
hf auth login                              # once: paste a Hugging Face token with write access
python deploy.py <hf-username>/folio --set-key
```

`deploy.py` uploads the committed files (never `data/`, `.env` or test PDFs), creates the Space the first time, and stores `GEMINI_API_KEY` as a secret. The site builds in about 5 minutes at `https://<hf-username>-folio.hf.space`.

Online, Folio runs under gunicorn with debug mode off, accepts at most 30 files per upload, and deletes uploads after an hour.

## Test cases

See [`tests/READ_TESTS.md`](tests/READ_TESTS.md) for the test cases, how to run them, and which ones pass.
