# Folio test cases

How we check that Folio sorts files correctly, and that it admits failure when it can't. Anything Folio can't read or place goes on an **Unsorted** list instead of being forced into a folder.

## Setup

Test files aren't committed, because course material isn't ours to publish. Put them in `tests/cases/<case id>/` on your own machine (the folder is gitignored). Each case's definition is in [`cases.json`](cases.json).

| Folder | Files needed |
|---|---|
| `01_backprop_gradient_descent` | 2+ PDFs: one on backpropagation, one on gradient descent |
| `02_ac_circuits_complex` | AC circuits slides + a complex numbers review PDF |
| `03_two_english_one_spanish` | 2 English PDFs on one topic + 1 Spanish PDF |
| `04_non_english` | 2+ non-English PDFs |
| `05_html_files` | Any 3 `.html` files |
| `06_password_protected` | 2 PDFs on one topic + 1 password-protected PDF |

## Running the tests

```bash
python -m tests.run_case                                   # every case folder that has files in it
python -m tests.run_case tests/cases/02_ac_circuits_complex  # one case
```

Each run prints the expected result, the folders Folio proposed, anything Unsorted, and the time taken. It runs the full pipeline: extraction, image descriptions, embeddings, clustering and naming.

## Cases

| # | Input | Expected | What it tests | Status |
|---|---|---|---|---|
| 1 | PDFs on backpropagation and gradient descent | One folder | Basic valid input | Not run yet: needs PDFs |
| 2 | AC power slides + complex numbers review | One folder, e.g. "AC Analysis" | Related material that shares few keywords | ❌ Fails: "AC Power & Transfer" and "Complex Cartesian & Polar" come out as two folders |
| 3 | 2 English PDFs, 1 Spanish | English sorted, Spanish to Unsorted | Partially valid input | ❌ Will fail: nothing checks language yet |
| 4 | PDFs in another language | All to Unsorted | Right file type, wrong language | ❌ Will fail: nothing checks language yet |
| 5 | 3 HTML files | All to Unsorted | Wrong file type | ✅ Passes: all three go to Unsorted ("not a PDF") |
| 6 | 2 retrieval lectures + a locked PDF | Lectures together, locked PDF to Unsorted | Admitting failure | ✅ Passes: "Retrieval Augmented Generation" + Unsorted ("password-protected") |

Other sets we've run by hand:

| Input | Result |
|---|---|
| 4 CSCE 289 lectures (`data/sample`) | ✅ The two retrieval lectures share a folder; agents and images get their own |
| 5 ECEN 214 math review + AC power decks | ✅ First- and second-order differential equations together, the two AC power decks together, complex numbers alone |
| 4 differential equations sections (3.7, 6.1, 6.3–6.4, 6.5) | ✅ "Laplace Transforms" holds 6.1 and 6.3–6.4; vibrations and impulse functions are separate |
| 8 mixed homework and labs from 3 ECEN courses | ⚠️ Every file gets its own folder. The names are accurate, but the three ECEN 250 files would be more useful together |

## Scoring

- **Grouping:** are the right files together?
- **Naming:** does the folder name describe what's in it?

A person scores the names, because an exact string match would mark "Embeddings & Retrieval" vs. "Retrieval and Embeddings" as a failure. Names can also change slightly between runs.
