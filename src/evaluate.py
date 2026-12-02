#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate URL (or any system output) matching effectiveness against manual annotation set (gold):
- Mention level (only check if software name is correct)
- Entity level (both software name + version are correct)

Features:
1) Calculate Precision / Recall / F1 (consistent with original script criteria)
2) Export detailed comparison table (for error analysis and case tables)
3) New: Export misses.csv (missed samples + error types)
4) New: Export summary.txt (TP/FP/FN, P/R/F1, error distribution, etc.)
5) Prediction side first selects best candidate by confidence for each outcomeid, avoiding 1→N expansion

Usage example:
python "/Users/hzh/New Dissertation/Demo/Experiment/compare_v2.py" \
  --gold "/Users/hzh/New Dissertation/processed_data/gold_datasets/form_output/gold_soft_page02.csv" \
  --pred "/Users/hzh/New Dissertation/Demo/software_mention/url_parser_py/url_output/url_candidates03.csv" \
  --out  "/Users/hzh/New Dissertation/Demo/Experiment/url_compare/gold_compare_url_v2.csv"
"""

import argparse
import os
import re
import pandas as pd
from difflib import SequenceMatcher

YEAR_PATTERN = re.compile(r'^(19|20)\d{2}$')

def canonicalize_name(s: str) -> str:
    """Name normalization: lowercase, remove brackets, remove some punctuation, merge whitespace."""
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    # Remove surrounding brackets
    s = re.sub(r'^[\(\[\{]+|[\)\]\}]+$', '', s)
    # Replace common separators with spaces
    s = re.sub(r'[-_\.]+', ' ', s)
    # Compress extra spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def normalize_version(v: str) -> str:
    """Version normalization: treat 1.2 and 1.2.0 as equivalent; keep max 4 segments; remove prefix v."""
    if not isinstance(v, str):
        return ""
    v = v.strip().lower()
    if v.startswith('v'):
        v = v[1:]
    # Extract at most four-segment numeric version
    m = re.match(r'^(\d+(?:\.\d+){0,3})', v)
    if not m:
        return ""
    parts = m.group(1).split('.')
    # Remove trailing all-zero segments (1.2.0 -> 1.2)
    while len(parts) > 1 and parts[-1] == '0':
        parts.pop()
    return '.'.join(parts)

def is_year_like(v: str) -> bool:
    return bool(YEAR_PATTERN.match(v.strip())) if isinstance(v, str) else False

def safe_str(x):
    return "" if pd.isna(x) else str(x)

def compute_prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2*p*r / (p + r) if (p + r) else 0.0
    return p, r, f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="Gold annotation CSV path")
    ap.add_argument("--pred", required=True, help="Prediction result CSV path (URL-only or any system output)")
    ap.add_argument("--id-col", default="outcomeid", help="Common ID column name on both sides")
    ap.add_argument("--gold-name-col", default="gold_name", help="Gold name column name")
    ap.add_argument("--gold-version-col", default="gold_version", help="Gold version column name")
    ap.add_argument("--pred-name-col", default="name", help="Prediction name column name")
    ap.add_argument("--pred-version-col", default="version", help="Prediction version column name")
    ap.add_argument("--treat-year-as-version", action="store_true",
                   help="Whether to treat years as valid versions (default no, i.e., ignore year-type versions)")
    ap.add_argument("--similarity-threshold", type=float, default=1.0,
                   help="Name similarity matching threshold (default 1.0=exact; for slight differences tolerance, set to 0.9)")
    ap.add_argument("--out", default="detailed_compare.csv", help="Detailed comparison output CSV path (will be used as prefix for generating misses/summary)")
    args = ap.parse_args()

    # Read data
    gold = pd.read_csv(args.gold)
    pred = pd.read_csv(args.pred)

    # —— Keep only one prediction per outcomeid (prioritize highest confidence), avoid 1→N expansion ——
    pred[args.id_col] = pred[args.id_col].astype(str)
    if "confidence" in pred.columns:
        pred = (
            pred.sort_values(by=["confidence"], ascending=False, na_position="last")
                .drop_duplicates(subset=[args.id_col], keep="first")
                .copy()
        )
    else:
        pred = pred.drop_duplicates(subset=[args.id_col], keep="first").copy()
    print("[DEBUG] pred unique outcomeid:", pred[args.id_col].nunique(), "rows:", len(pred))

    # Keep only evaluation required columns
    gcols = [args.id_col, args.gold_name_col, args.gold_version_col]
    pcols = [args.id_col, args.pred_name_col, args.pred_version_col]
    for c in gcols:
        if c not in gold.columns:
            raise ValueError(f"Gold missing column: {c}")
    for c in pcols:
        if c not in pred.columns:
            raise ValueError(f"Pred missing column: {c}")

    g = gold[gcols].copy()
    p = pred[pcols].copy()

    # Unify outcomeid as string to avoid type inconsistency causing merge failure
    g[args.id_col] = g[args.id_col].astype(str)
    p[args.id_col] = p[args.id_col].astype(str)

    # Merge (gold as primary)
    df = pd.merge(g, p, on=args.id_col, how="left", suffixes=("_gold", "_pred"))

    # Normalize fields
    df["name_gold_raw"] = df[args.gold_name_col]
    df["name_pred_raw"] = df[args.pred_name_col]
    df["ver_gold_raw"]  = df[args.gold_version_col]
    df["ver_pred_raw"]  = df[args.pred_version_col]

    df["name_gold"] = df[args.gold_name_col].map(safe_str).map(canonicalize_name)
    df["name_pred"] = df[args.pred_name_col].map(safe_str).map(canonicalize_name)

    # Version: year handling and normalization
    def norm_gold_version(v):
        v = safe_str(v)
        if not args.treat_year_as_version and is_year_like(v):
            return ""   # Don't treat years as versions
        return normalize_version(v)

    def norm_pred_version(v):
        v = safe_str(v)
        if not args.treat_year_as_version and is_year_like(v):
            return ""   # Don't treat years as versions
        return normalize_version(v)

    df["ver_gold"] = df[args.gold_version_col].map(norm_gold_version)
    df["ver_pred"] = df[args.pred_version_col].map(norm_pred_version)

    # Mention level matching: name matching (supports similarity threshold)
    def name_match(a, b):
        if not a or not b:
            return False
        if a == b:
            return True
        # Similarity matching (e.g., nmrpipe vs nmr pipe)
        sim = SequenceMatcher(None, a, b).ratio()
        return sim >= args.similarity_threshold

    df["mention_match"] = df.apply(lambda r: name_match(r["name_gold"], r["name_pred"]), axis=1)

    # Entity level matching: name matching & version matching (only require version consistency when gold has version)
    def entity_match(r):
        if not r["mention_match"]:
            return False
        vg, vp = r["ver_gold"], r["ver_pred"]
        if vg:  # Only require matching when gold has version
            return vg == vp and vg != ""
        else:
            return False  # Don't count entity hit when gold has no version

    df["entity_match"] = df.apply(entity_match, axis=1)

    # Calculate PRF (gold as primary)
    df["pred_non_empty_name"] = df["name_pred"].map(lambda x: bool(x))
    df["pred_non_empty_entity"] = df.apply(lambda r: bool(r["name_pred"]) and bool(r["ver_pred"]), axis=1)

    # Mention level
    tp_m = int(((df["mention_match"] == True) & (df["pred_non_empty_name"] == True)).sum())
    fp_m = int(((df["mention_match"] == False) & (df["pred_non_empty_name"] == True)).sum())
    fn_m = int(((df["mention_match"] == False) & (df["pred_non_empty_name"] == False)).sum())
    p_m, r_m, f1_m = compute_prf(tp_m, fp_m, fn_m)

    # Entity level
    tp_e = int(((df["entity_match"] == True) & (df["pred_non_empty_entity"] == True)).sum())
    fp_e = int(((df["entity_match"] == False) & (df["pred_non_empty_entity"] == True)).sum())
    gold_need_entity = int((df["ver_gold"] != "").sum())  # Number of samples with "version targets" in gold
    fn_e = int(gold_need_entity - tp_e)
    p_e, r_e, f1_e = compute_prf(tp_e, fp_e, fn_e)

    # Console output (style consistent with your screenshot)
    print("=== Mention-level ===")
    print(f"TP={tp_m}  FP={fp_m}  FN={fn_m}")
    print(f"Precision={p_m:.4f}  Recall={r_m:.4f}  F1={f1_m:.4f}\n")

    print("=== Entity-level ===")
    print(f"TP={tp_e}  FP={fp_e}  FN={fn_e}")
    print(f"Precision={p_e:.4f}  Recall={r_e:.4f}  F1={f1_e:.4f}\n")

    # Export detailed comparison (for error analysis and case tables)
    out_csv = args.out
    out_prefix, _ = os.path.splitext(out_csv)
    out_cols = [
        args.id_col,
        "name_gold_raw", "ver_gold_raw",
        "name_pred_raw", "ver_pred_raw",
        "name_gold", "ver_gold",
        "name_pred", "ver_pred",
        "mention_match", "entity_match"
    ]
    df[out_cols].to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[OK] Detailed comparison results exported to: {out_csv}")

    # === New: Export misses.csv (only missed samples) and summary.txt ===

    # Generate basic flags (for error classification convenience)
    df["gold_has_name"]    = df["name_gold"].str.strip() != ""
    df["pred_has_name"]    = df["name_pred"].str.strip() != ""
    df["gold_has_version"] = df["ver_gold"].str.strip()  != ""
    df["pred_has_version"] = df["ver_pred"].str.strip()  != ""

    # Mention level error types (only count when gold has name)
    def mention_error_type(r):
        if not r["gold_has_name"]:
            return "GoldNameMissing"          # Not included in scoring, but kept for diagnosis
        if not r["pred_has_name"]:
            return "FN_name_missing"          # Gold has name, but system didn't provide name
        if not r["mention_match"]:
            return "FP_name_mismatch"         # System provided name, but different from gold
        return "OK"

    # Entity level error types (only judge when gold has version)
    def entity_error_type(r):
        if not r["gold_has_version"]:
            return "GoldNoVersion"            # Not included in entity scoring
        if not r["pred_has_version"]:
            return "FN_version_missing"       # Gold has version, but system has no version
        if r["mention_match"] and not r["entity_match"]:
            return "FP_version_mismatch"      # Name correct, but version inconsistent
        if not r["mention_match"]:
            return "Name_mismatch_entity_fail" # Name wrong, so entity naturally fails
        return "OK"

    df["mention_error"] = df.apply(mention_error_type, axis=1)
    df["entity_error"]  = df.apply(entity_error_type, axis=1)

    # Only export "missed" samples (either level not OK)
    misses = df[(df["mention_error"] != "OK") | (df["entity_error"] != "OK")].copy()

    miss_cols = out_cols + [
        "gold_has_name","pred_has_name","gold_has_version","pred_has_version",
        "mention_error","entity_error"
    ]
    misses_path = f"{out_prefix}_misses.csv"
    misses[miss_cols].to_csv(misses_path, index=False, encoding="utf-8")
    print(f"[OK] Missed samples exported to: {misses_path}")

    # Error distribution statistics (for Chapter 4 use)
    def dist(series, base=None):
        c = series.value_counts(dropna=False)
        total = base if base is not None else int(c.sum())
        lines = []
        for k, v in c.items():
            pct = (100.0 * v / total) if total else 0.0
            lines.append(f"- {k}: {v} ({pct:.1f}%)")
        return "\n".join(lines), total

    # Only count mention errors within the scope where gold has names
    mention_scope = df[df["gold_has_name"]]
    mention_dist_txt, mention_total = dist(mention_scope["mention_error"], base=len(mention_scope))

    # Only count entity errors within the scope where gold has versions
    entity_scope = df[df["gold_has_version"]]
    entity_dist_txt, entity_total = dist(entity_scope["entity_error"], base=len(entity_scope))

    # Write summary.txt (also include console results)
    summary_path = f"{out_prefix}_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(
            "=== EVALUATION SUMMARY ===\n"
            f"ID column: {args.id_col}\n"
            f"Gold file: {args.gold}\n"
            f"Pred file: {args.pred}\n"
            f"Output CSV: {out_csv}\n"
            f"Similarity threshold: {args.similarity_threshold}\n"
            f"Treat year as version: {args.treat_year_as_version}\n\n"
            "=== Mention-level ===\n"
            f"TP={tp_m}  FP={fp_m}  FN={fn_m}\n"
            f"Precision={p_m:.4f}  Recall={r_m:.4f}  F1={f1_m:.4f}\n\n"
            "=== Entity-level ===\n"
            f"TP={tp_e}  FP={fp_e}  FN={fn_e}  (gold_with_version={gold_need_entity})\n"
            f"Precision={p_e:.4f}  Recall={r_e:.4f}  F1={f1_e:.4f}\n\n"
            "=== Error distribution (mention scope: gold_has_name==True) ===\n"
            f"Total={mention_total}\n{mention_dist_txt}\n\n"
            "=== Error distribution (entity scope: gold_has_version==True) ===\n"
            f"Total={entity_total}\n{entity_dist_txt}\n"
        )
    print(f"[OK] Evaluation summary exported to: {summary_path}")

if __name__ == "__main__":
    main()