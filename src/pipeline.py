"""Run the dissertation baseline on a UKRI-style CSV input.

Required input columns: outcomeid, title, supportingUrl, desc_urls.
The optional impact column is used as a title-extraction fallback.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from src.title_parser import extract_title_candidates
from src.url_parser import parse_urls_for_record


OUTPUT_COLUMNS = [
    "outcomeid",
    "name",
    "version",
    "publisher",
    "host",
    "method",
    "confidence",
    "context_snippet",
    "url_used",
]


def text(value: object) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def run(input_path: Path, output_dir: Path, top_k: int = 2) -> tuple[Path, Path]:
    data = pd.read_csv(input_path, dtype=str).fillna("")
    required = {"outcomeid", "title", "supportingUrl", "desc_urls"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(sorted(missing))}")

    output_dir.mkdir(parents=True, exist_ok=True)
    title_rows: list[dict[str, str]] = []
    url_rows: list[dict[str, str]] = []

    for _, record in data.iterrows():
        outcome_id = text(record["outcomeid"])
        title = text(record["title"])
        impact = text(record.get("impact", ""))
        title_candidates = extract_title_candidates(title, top_k=top_k, impact=impact)
        if not title_candidates:
            title_candidates = [{}]
        for candidate in title_candidates:
            title_rows.append({
                "outcomeid": outcome_id,
                "name": text(candidate.get("name", "")),
                "version": text(candidate.get("version", "")),
                "publisher": "",
                "host": "",
                "method": text(candidate.get("method", "rule_title")) or "rule_title",
                "confidence": text(candidate.get("confidence", "")),
                "context_snippet": text(candidate.get("context_snippet", "")) or title or impact,
                "url_used": "",
            })

        url_candidates = parse_urls_for_record(
            text(record["supportingUrl"]), text(record["desc_urls"])
        )
        if not url_candidates:
            url_candidates = [{}]
        for candidate in url_candidates:
            url_rows.append({
                "outcomeid": outcome_id,
                "name": text(candidate.get("name", "")),
                "version": text(candidate.get("version", "")),
                "publisher": text(candidate.get("publisher", "")),
                "host": text(candidate.get("host", "")),
                "method": text(candidate.get("method", "rule_url")),
                "confidence": text(candidate.get("confidence", "")),
                "context_snippet": text(candidate.get("context_snippet", "")),
                "url_used": text(candidate.get("url_used", "")),
            })

    title_path = output_dir / "title_candidates.csv"
    url_path = output_dir / "url_candidates.csv"
    pd.DataFrame(title_rows, columns=OUTPUT_COLUMNS).to_csv(
        title_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL
    )
    pd.DataFrame(url_rows, columns=OUTPUT_COLUMNS).to_csv(
        url_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL
    )
    return title_path, url_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()
    title_path, url_path = run(args.input, args.output_dir, args.top_k)
    print(f"Saved title candidates: {title_path}")
    print(f"Saved URL candidates: {url_path}")


if __name__ == "__main__":
    main()
