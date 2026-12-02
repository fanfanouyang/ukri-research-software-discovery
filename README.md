# UKRI Research Software Discovery

A reproducible dissertation baseline for identifying research-software entities
from semi-structured UKRI Gateway to Research outcome records.

The project combines URL-based extraction, title-based extraction, and a
confidence-aware fusion step. It is designed as an auditable baseline for a
future comparison with LLM-assisted extraction, not as a claim of
production-grade entity recognition.

## What this repository demonstrates

- rule-based entity extraction from URLs and titles;
- candidate normalisation, confidence scoring, and URL-title fusion;
- evaluation against a manually annotated 100-record dissertation sample;
- error-aware, reproducible experiment structure.

## Baseline results

The following strict results are reproduced by the included sample and
evaluation script.

| Method | Mention Precision | Mention Recall | Mention F1 | Entity F1 |
| --- | ---: | ---: | ---: | ---: |
| URL only | 0.4151 | 0.3188 | 0.3607 | 0.0000 |
| Title only | 0.4239 | 0.8298 | 0.5612 | 0.4615 |
| URL + Title merge | 0.4375 | 0.9130 | **0.5915** | 0.4615 |

Mention-level matching assesses the software name. Entity-level matching
requires a matching version when the gold annotation contains one.

The small gold set was also used during dissertation development, so these
numbers are preliminary baseline evidence rather than a final held-out result.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

pytest -q
python -m src.pipeline --input data/thesis_sample_input.csv --output-dir results/candidates
python -m src.merge results/candidates/title_candidates.csv results/candidates/url_candidates.csv results/candidates/merged_candidates.csv
python -m src.evaluate --gold data/thesis_gold_v0.csv --pred results/candidates/merged_candidates.csv --out results/merge_evaluation.csv
```

## Data and scope

The repository includes a reviewed, frozen 100-record sample and its matching
manual annotations. It does not include the full dissertation dataset, user
accounts, API keys, historical browser data, or third-party credentials.

The source dataset is derived from UKRI Gateway to Research. See
[`data/README.md`](data/README.md) and the current
[UKRI Gateway to Research data guidance](https://gtr.ukri.org/find-research-and-innovation/using-data-from-gtr)
before reusing GTR data.

## Limitations and next steps

- Rules struggle with aliases, generic terms, and implicit versions.
- The annotation set is small and not a locked held-out test set.
- A future version will add a separately annotated held-out set and compare
  rule-based, LLM-only, and hybrid verification approaches on identical data.

## License

The source code is available under the MIT License. The sample data retains its
UKRI source attribution and is provided only to reproduce this baseline.
