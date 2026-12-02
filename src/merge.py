# -*- coding: utf-8 -*-
"""
url_title_merge.py (v3.0 - Improved)
Enhanced fusion of title_candidates.csv and url_candidates.csv.

Major improvements:
- Better confidence calculation based on data quality analysis
- Enhanced version selection logic (prefer title versions due to better validation)
- Smarter publisher/host integration
- More conservative confidence bonuses
- Better handling of edge cases

Usage:
  python url_title_merge.py [title_csv] [url_csv] [output_csv]
"""

from pathlib import Path
import sys
import csv
import re
from difflib import SequenceMatcher
import pandas as pd

# Paths are supplied by the caller.  The original dissertation scripts used
# machine-specific defaults; keeping this module path-free makes it reusable.

OUT_COLS = [
    "outcomeid","name","version","publisher","host",
    "method","confidence","context_snippet","url_used"
]

# ---------- Enhanced Helpers ----------
def s(x) -> str:
    """Safe string conversion"""
    try:
        if x is None or pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()

def to_num(x, default=0.0) -> float:
    try:
        if pd.isna(x):
            return float(default)
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return float(default)

def canonical(name: str) -> str:
    """Normalize name for comparison"""
    n = s(name).lower()
    n = re.sub(r"[\-_.]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip(" ()[]{}").strip()
    return n

def is_valid_version(version_str: str) -> bool:
    """Enhanced version validation"""
    if not version_str or not isinstance(version_str, str):
        return False
    
    v = version_str.strip()
    if not v:
        return False
    
    # Remove v prefix
    v = re.sub(r"^[vV]\s*", "", v)
    
    # Must contain at least one dot or be complex enough
    if not re.search(r"\.|\d+[a-zA-Z]|\d+-", v):
        # Single numbers are suspicious unless they're reasonable versions
        if re.fullmatch(r"\d{1,2}$", v) and int(v) <= 20:
            return True  # Allow simple versions like "2", "3" for major versions
        elif re.fullmatch(r"\d{3,}$", v):
            return False  # Reject large numbers
    
    # Basic version pattern
    if not re.match(r"\d+", v):
        return False
    
    # Reject years and obvious non-versions
    if re.fullmatch(r"(19|20)\d{2}$", v):
        return False
        
    return True

def calculate_merge_confidence(title_conf: float, url_conf: float, merge_type: str, 
                              has_valid_version: bool = False, 
                              has_publisher: bool = False) -> float:
    """Enhanced confidence calculation"""
    base_conf = max(title_conf, url_conf)
    
    # Conservative bonuses based on merge type
    bonus = 0.0
    if merge_type == "exact_match":
        bonus = 0.08  # Reduced from 0.10
    elif merge_type == "near_match":
        bonus = 0.05  # Reduced from 0.06
    elif merge_type == "title_priority":
        bonus = 0.02  # Small bonus for title selection
    elif merge_type == "url_only":
        bonus = 0.0   # No bonus for URL-only
    
    # Additional bonuses
    if has_valid_version:
        bonus += 0.03
    if has_publisher:
        bonus += 0.02
    
    # Apply bonus and cap
    final_conf = base_conf + bonus
    
    # More conservative caps based on merge type
    if merge_type == "exact_match":
        return min(final_conf, 0.96)
    elif merge_type == "near_match":
        return min(final_conf, 0.93)
    elif merge_type == "title_priority":
        return min(final_conf, 0.90)
    else:
        return min(final_conf, 0.85)

def select_best_version(title_version: str, url_version: str) -> str:
    """Smart version selection - prefer title versions due to better validation"""
    t_ver = s(title_version)
    u_ver = s(url_version)
    
    # If only one has version, use it (with validation)
    if t_ver and not u_ver:
        return t_ver if is_valid_version(t_ver) else ""
    if u_ver and not t_ver:
        return u_ver if is_valid_version(u_ver) else ""
    
    # If both have versions, prefer title (better validation) but check both
    if t_ver and u_ver:
        t_valid = is_valid_version(t_ver)
        u_valid = is_valid_version(u_ver)
        
        if t_valid and u_valid:
            # Both valid - prefer more detailed version
            if len(t_ver) >= len(u_ver):
                return t_ver
            else:
                return u_ver
        elif t_valid:
            return t_ver
        elif u_valid:
            return u_ver
    
    return ""

def best_row(df: pd.DataFrame, sort_col="confidence") -> dict:
    """Return the row with max confidence"""
    if df is None or len(df) == 0:
        return {}
    d = df.copy()
    d["_conf"] = pd.to_numeric(d.get(sort_col, 0), errors="coerce").fillna(0.0)
    return d.sort_values("_conf", ascending=False).iloc[0].to_dict()

def sim_ratio(a: str, b: str) -> float:
    """Calculate similarity ratio"""
    return SequenceMatcher(None, s(a), s(b)).ratio()

# ---------- Enhanced Fusion Logic ----------
def fuse_for_one(oid: str, tdf: pd.DataFrame, udf: pd.DataFrame) -> dict:
    """Enhanced fusion logic for a single outcomeid"""
    
    # Filter for non-empty names
    t_has = tdf[tdf["name"].apply(lambda x: s(x) != "")]
    u_has = udf[udf["name"].apply(lambda x: s(x) != "")]
    
    # Handle empty case
    if t_has.empty and u_has.empty:
        title_snip = s(tdf["context_snippet"].iloc[0]) if len(tdf) else ""
        return {
            "outcomeid": s(oid), "name": "", "version": "", "publisher": "", "host": "",
            "method": "fusion_title_url", "confidence": "0.0",
            "context_snippet": title_snip, "url_used": "",
        }
    
    # Add canonical names
    if not t_has.empty:
        t_has = t_has.assign(_canon=t_has["name"].apply(canonical))
    if not u_has.empty:
        u_has = u_has.assign(_canon=u_has["name"].apply(canonical))
    
    def get_best_row_by_canon(df: pd.DataFrame, cname: str) -> dict:
        if df is None or len(df) == 0:
            return {}
        matching = df[df["_canon"] == cname].copy()
        if matching.empty:
            return {}
        matching["_conf"] = pd.to_numeric(matching["confidence"], errors="coerce").fillna(0.0)
        return matching.sort_values("_conf", ascending=False).iloc[0].to_dict()
    
    # 1) Exact canonical match
    tset = set(t_has["_canon"].tolist()) if not t_has.empty else set()
    uset = set(u_has["_canon"].tolist()) if not u_has.empty else set()
    overlap = list(tset & uset)
    
    if overlap:
        cname = overlap[0]  # Take first match
        trow = get_best_row_by_canon(t_has, cname)
        urow = get_best_row_by_canon(u_has, cname)
        
        title_conf = to_num(trow.get("confidence", 0))
        url_conf = to_num(urow.get("confidence", 0))
        
        # Smart version selection
        version = select_best_version(
            trow.get("version", ""), 
            urow.get("version", "")
        )
        
        confidence = calculate_merge_confidence(
            title_conf, url_conf, "exact_match",
            has_valid_version=bool(version),
            has_publisher=bool(s(urow.get("publisher")))
        )
        
        return {
            "outcomeid": s(oid),
            "name": s(trow.get("name")) or s(urow.get("name")),
            "version": version,
            "publisher": s(urow.get("publisher")),
            "host": s(urow.get("host")),
            "method": "fusion_exact_match",
            "confidence": f"{confidence:.2f}",
            "context_snippet": s(trow.get("context_snippet")),
            "url_used": s(urow.get("url_used")),
        }
    
    # 2) Near match (similarity >= 0.85, slightly lowered threshold)
    best_pair = None
    best_score = 0.0
    
    for _, tr in t_has.iterrows():
        for _, ur in u_has.iterrows():
            ratio = sim_ratio(tr["_canon"], ur["_canon"])
            if ratio > best_score:
                best_score = ratio
                best_pair = (tr.to_dict(), ur.to_dict(), ratio)
    
    if best_pair and best_score >= 0.85:  # Slightly lowered from 0.88
        tr, ur, _ = best_pair
        title_conf = to_num(tr.get("confidence", 0))
        url_conf = to_num(ur.get("confidence", 0))
        
        version = select_best_version(
            tr.get("version", ""), 
            ur.get("version", "")
        )
        
        confidence = calculate_merge_confidence(
            title_conf, url_conf, "near_match",
            has_valid_version=bool(version),
            has_publisher=bool(s(ur.get("publisher")))
        )
        
        return {
            "outcomeid": s(oid),
            "name": s(tr.get("name")) or s(ur.get("name")),
            "version": version,
            "publisher": s(ur.get("publisher")),
            "host": s(ur.get("host")),
            "method": "fusion_near_match",
            "confidence": f"{confidence:.2f}",
            "context_snippet": s(tr.get("context_snippet")),
            "url_used": s(ur.get("url_used")),
        }
    
    # 3) Fallback selection - enhanced logic
    best_t = best_row(t_has) if not t_has.empty else {}
    best_u = best_row(u_has) if not u_has.empty else {}
    
    title_conf = to_num(best_t.get("confidence", 0))
    url_conf = to_num(best_u.get("confidence", 0))
    
    # Priority decision based on confidence and data quality
    prefer_title = False
    
    if title_conf >= 0.80:  # Lowered from 0.75, title quality is good
        prefer_title = True
    elif title_conf >= 0.70 and url_conf < 0.65:  # Title clearly better
        prefer_title = True
    elif best_t and not best_u:  # Only title available
        prefer_title = True
    
    if prefer_title and best_t:
        version = select_best_version(
            best_t.get("version", ""), 
            best_u.get("version", "") if best_u else ""
        )
        
        confidence = calculate_merge_confidence(
            title_conf, url_conf, "title_priority",
            has_valid_version=bool(version),
            has_publisher=bool(s(best_u.get("publisher", ""))) if best_u else False
        )
        
        return {
            "outcomeid": s(oid),
            "name": s(best_t.get("name")),
            "version": version,
            "publisher": s(best_u.get("publisher", "")) if best_u else "",
            "host": s(best_u.get("host", "")) if best_u else "",
            "method": "fusion_title_priority",
            "confidence": f"{confidence:.2f}",
            "context_snippet": s(best_t.get("context_snippet")),
            "url_used": s(best_u.get("url_used", "")) if best_u else "",
        }
    
    # URL fallback
    if best_u:
        version = select_best_version("", best_u.get("version", ""))
        confidence = calculate_merge_confidence(
            0.0, url_conf, "url_only",
            has_valid_version=bool(version),
            has_publisher=bool(s(best_u.get("publisher")))
        )
        
        return {
            "outcomeid": s(oid),
            "name": s(best_u.get("name")),
            "version": version,
            "publisher": s(best_u.get("publisher")),
            "host": s(best_u.get("host")),
            "method": "fusion_url_only",
            "confidence": f"{confidence:.2f}",
            "context_snippet": s(best_t.get("context_snippet", "")) if best_t else "",
            "url_used": s(best_u.get("url_used")),
        }
    
    # Final fallback: title only
    if best_t:
        version = select_best_version(best_t.get("version", ""), "")
        confidence = calculate_merge_confidence(
            title_conf, 0.0, "title_only",
            has_valid_version=bool(version),
            has_publisher=False
        )
        
        return {
            "outcomeid": s(oid),
            "name": s(best_t.get("name")),
            "version": version,
            "publisher": "",
            "host": "",
            "method": "fusion_title_only",
            "confidence": f"{confidence:.2f}",
            "context_snippet": s(best_t.get("context_snippet")),
            "url_used": "",
        }
    
    # Nothing useful found
    return {
        "outcomeid": s(oid), "name": "", "version": "", "publisher": "", "host": "",
        "method": "fusion_empty", "confidence": "0.0",
        "context_snippet": "", "url_used": "",
    }

# ---------- Main Function ----------
def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: python -m src.merge TITLE_CANDIDATES URL_CANDIDATES OUTPUT"
        )

    t_path = Path(sys.argv[1])
    u_path = Path(sys.argv[2])
    o_path = Path(sys.argv[3])
    o_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df_t = pd.read_csv(t_path, encoding="utf-8")
    df_u = pd.read_csv(u_path, encoding="utf-8")
    
    # Ensure required columns
    for df, tag in ((df_t, "title"), (df_u, "url")):
        if "outcomeid" not in df.columns:
            raise KeyError(f"[{tag}] Missing 'outcomeid' column")
        df["outcomeid"] = df["outcomeid"].astype(str)
        
        # Ensure confidence is numeric
        df["confidence"] = pd.to_numeric(df.get("confidence", 0.0), errors="coerce").fillna(0.0)
        
        # Ensure all text columns exist
        for col in ["name","version","publisher","host","context_snippet","url_used","method"]:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].apply(s)
    
    # Perform fusion
    out_rows = []
    all_ids = sorted(set(df_t["outcomeid"]) | set(df_u["outcomeid"]))
    
    for oid in all_ids:
        tdf = df_t[df_t["outcomeid"] == oid].copy()
        udf = df_u[df_u["outcomeid"] == oid].copy()
        fused = fuse_for_one(oid, tdf, udf)
        out_rows.append(fused)
    
    # Create output dataframe
    out_df = pd.DataFrame(out_rows, columns=OUT_COLS)
    out_df.to_csv(o_path, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    
    # Generate report
    non_empty = int((out_df["name"].fillna("") != "").sum())
    with_ver = int((out_df["version"].fillna("") != "").sum())
    with_pub = int((out_df["publisher"].fillna("") != "").sum())
    mean_conf = pd.to_numeric(out_df["confidence"], errors="coerce").mean()
    
    print(f"✅ Saved enhanced merge to: {o_path}")
    print(f"ℹ️ Total records: {len(out_df)}")
    print(f"📊 Success rates:")
    print(f"   - Names: {non_empty}/{len(out_df)} ({non_empty/len(out_df)*100:.1f}%)")
    print(f"   - Versions: {with_ver}/{len(out_df)} ({with_ver/len(out_df)*100:.1f}%)")
    print(f"   - Publishers: {with_pub}/{len(out_df)} ({with_pub/len(out_df)*100:.1f}%)")
    print(f"   - Mean confidence: {mean_conf:.3f}")
    
    # Method breakdown
    method_counts = out_df["method"].value_counts()
    print(f"🔧 Merge methods:")
    for method, count in method_counts.items():
        print(f"   - {method}: {count}")

if __name__ == "__main__":
    main()
