from pathlib import Path

import pandas as pd

from src.pipeline import run
from src.title_parser import extract_title_candidates
from src.url_parser import parse_single_url


def test_github_url_extracts_repository_and_version():
    result = parse_single_url(
        "https://github.com/example-org/example-tool/releases/v1.2.3"
    )

    assert result["name"] == "example-tool"
    assert result["publisher"] == "example-org"
    assert result["version"] == "1.2.3"


def test_title_extractor_recovers_name_and_version():
    candidates = extract_title_candidates("ExampleTool version 1.2.3")

    assert any(candidate["name"] == "ExampleTool" for candidate in candidates)
    assert any(candidate["version"] == "1.2.3" for candidate in candidates)


def test_pipeline_writes_one_or_more_candidates_for_every_input_record(tmp_path):
    input_path = Path("data/thesis_sample_input.csv")
    title_path, url_path = run(input_path, tmp_path)

    expected_records = pd.read_csv(input_path, dtype=str)["outcomeid"].nunique()
    assert pd.read_csv(title_path, dtype=str)["outcomeid"].nunique() == expected_records
    assert pd.read_csv(url_path, dtype=str)["outcomeid"].nunique() == expected_records
