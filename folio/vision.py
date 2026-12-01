"""Step 2 of the pipeline: describe the images in a PDF with a vision model.

How it works:
  1. extract_images() collects every embedded image in the PDF, along with the
     text of the slide it's on and a hash used to spot repeats.
  2. describe_pdf() skips repeats, checks the cache, and sends the rest to
     Gemini in batches of several images per request. Batches run in parallel.
     "DECORATIVE" answers (logos, photos of people) are dropped.

Why the slide text: on its own a circuit drawing is just "a circuit". With the
slide's text ("Use Ohm's Law and Kirchhoff's Law to find R") Gemini names what
is actually being taught.

Why batches: the free tier limits requests per minute, not images, so 6 images
in one request cost the same quota as 1. Results are cached in
data/vision_cache.json, so a deck that was seen before makes no requests.
Changing PROMPT or MODEL invalidates the cache.

Run it:  python -m folio.vision [path/to/deck.pdf]   (describes every image)
         python -m folio.vision --demo                (one image, prints prompt/input/output)
"""
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
from google import genai
from google.genai import errors, types

MODEL = "gemini-3.5-flash-lite"  # fastest Gemini model with vision; 3.8-flash kept returning 503 on the free tier
THINKING = types.ThinkingConfig(thinking_level="MINIMAL")
BATCH_SIZE = 6              # images per request; smaller batches give each image more attention
MAX_PARALLEL_REQUESTS = 4   # requests in flight at once, kept low so the free tier's per-minute quota isn't hit
SLIDE_TEXT_CHARS = 600      # how much of the slide's text to send along with its image
CACHE_PATH = Path("data/vision_cache.json")
MIME_TYPES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}

PROMPT = """This image comes from a lecture slide. The slide's own text is given with the image for context.
Describe what the image teaches in 2-3 sentences of plain text with no markdown, headings, or bullet points.
Begin with the subject area and the specific topic, for example: "Electrical engineering: Kirchhoff's Voltage Law." or "Machine learning: gradient descent."
Name the specific concepts, laws, methods, or techniques involved using their standard names, because these descriptions are used to group lecture files by topic.
If the image is a graph, say what is being measured and the main trend. If it is a diagram, say what process or system it illustrates.
Ignore handwriting you can't read. Don't mention colors, layout, or people's names.
If the image is only a logo, icon, photo of a person, or decoration with no teaching content, reply with exactly: DECORATIVE"""

PROMPT_VERSION = hashlib.sha1((MODEL + PROMPT).encode()).hexdigest()[:8]  # part of the cache key


class MissingAPIKey(RuntimeError):
    def __init__(self):
        super().__init__("no Gemini API key (set GEMINI_API_KEY)")


_client = None
_slots = threading.Semaphore(MAX_PARALLEL_REQUESTS)
_cache = None
_cache_lock = threading.Lock()  # several files are read at once, and they share one cache


def has_api_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def get_client() -> genai.Client:  # created on first use, so importing this file doesn't need a key
    global _client
    if _client is None:
        if not has_api_key():
            raise MissingAPIKey()
        _client = genai.Client()
    return _client


def extract_images(path: Path) -> list[dict]:
    doc = pymupdf.open(path)
    images = []
    for page_num, page in enumerate(doc):
        slide_text = " ".join(page.get_text().split())[:SLIDE_TEXT_CHARS]
        for info in page.get_images(full=True):
            xref = info[0]
            img = doc.extract_image(xref)
            data, ext = img["image"], img["ext"]
            if ext not in MIME_TYPES:  # unusual formats (jpx, tiff, ...) are converted to PNG
                pix = pymupdf.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:  # CMYK has to become RGB first
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                data, ext = pix.tobytes("png"), "png"
            images.append({
                "page": page_num + 1,
                "data": data,
                "mime": MIME_TYPES[ext],
                "hash": hashlib.sha1(data).hexdigest(),
                "slide_text": slide_text,
            })
    return images


def call_gemini(contents: list, json_output: bool = False, thinking: str = None, model: str = MODEL, tries: int = 5):
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=thinking) if thinking else THINKING,
        response_mime_type="application/json" if json_output else None,
    )
    for attempt in range(tries):
        try:
            with _slots:
                return get_client().models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == tries - 1:  # only quota and server errors are worth retrying
                raise
            wait = 15 * (attempt + 1)
            print(f"  Gemini returned {e.code}, retrying in {wait}s...", file=sys.stderr)
            time.sleep(wait)


def image_part(image: dict) -> types.Part:
    return types.Part.from_bytes(data=image["data"], mime_type=image["mime"])


def slide_context(image: dict) -> str:
    return f"Slide text: {image['slide_text'] or '(none)'}"


def describe_image(image: dict) -> str:
    return call_gemini([slide_context(image), image_part(image), PROMPT]).text.strip()


def describe_batch(images: list[dict]) -> list[str]:  # several images in ONE request, one description each
    parts = []
    for i, im in enumerate(images, 1):
        parts += [f"Image {i}. {slide_context(im)}", image_part(im)]
    parts.append(f"Apply these rules to EACH of the {len(images)} images separately:\n{PROMPT}\n\n"
                 f"Return a JSON array of exactly {len(images)} strings, one per image, in the same order.")
    response = call_gemini(parts, json_output=True)
    try:
        descriptions = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        descriptions = None
    if not isinstance(descriptions, list) or len(descriptions) != len(images):  # can't trust the order
        print("  Batch answer didn't line up with the images, describing them one at a time.", file=sys.stderr)
        return [describe_image(im) for im in images]
    return [str(d).strip() for d in descriptions]


def get_cache() -> dict:
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
        return _cache


def save_to_cache(entries: dict):
    with _cache_lock:
        _cache.update(entries)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(_cache, indent=1))


def describe_pdf(path: Path, stats: dict = None) -> list[dict]:  # -> [{"page": 4, "description": "..."}, ...]
    # stats, if given, is filled with {"images": unique images, "new": how many weren't cached}
    images = extract_images(path)
    cache = get_cache()

    def key(im):
        return f"{PROMPT_VERSION}:{im['hash']}"

    unique = {}
    for im in images:
        unique.setdefault(key(im), im)
    todo = [im for k, im in unique.items() if k not in cache]
    if stats is not None:
        stats.update(images=len(unique), new=len(todo))

    if todo:
        get_client()  # fail fast on a missing key instead of once per batch

    def run(batch):  # each batch is saved as soon as it's done, so a crash halfway loses nothing
        save_to_cache({key(im): desc for im, desc in zip(batch, describe_batch(batch))})

    batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL_REQUESTS) as pool:
        list(pool.map(run, batches))  # list() re-raises any error from a batch

    results, seen = [], set()
    for im in images:
        desc = cache[key(im)]
        if im["hash"] in seen or desc.upper().startswith("DECORATIVE"):
            continue
        seen.add(im["hash"])
        results.append({"page": im["page"], "description": desc})
    return results


def demo():  # one image with its prompt, input and output printed
    pdf = Path("data/sample/class17-images.pdf")
    image = extract_images(pdf)[0]
    out = Path("data/demo_input.png")
    out.write_bytes(image["data"])
    print("PROMPT:\n", PROMPT)
    print(f"\nINPUT: {pdf.name}, page {image['page']} (saved to {out})")
    print("\nOUTPUT:\n", describe_image(image))


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sample/class19-retrieval.pdf")
        start = time.time()
        results = describe_pdf(pdf)
        for r in results:
            print(f"page {r['page']}: {r['description']}\n")
        print(f"{len(results)} useful image descriptions from {pdf.name} in {time.time() - start:.1f}s")
