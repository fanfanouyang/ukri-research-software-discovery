# -*- coding: utf-8 -*-
"""
title_parser.py (v3.0 - Improved)
- Enhanced rule-based extraction with better validation
- Improved version number detection and validation
- Better software name filtering
- Multiple extraction strategies with proper method tracking
- Enhanced confidence calculation
"""

import re
from typing import List, Dict, Optional

# ---------- regex ----------
SEP_SPLIT = re.compile(r"[:\-\|\u2013\u2014/]+")
RE_QUOTED  = re.compile(r"[\"'""'']([A-Z][^\"'""'']{1,80})[\"'""'']")
RE_PAREN_ACR = re.compile(r"\(([A-Z][A-Z0-9\-]{2,})\)")
RE_ACRONYM = re.compile(r"\b([A-Z][A-Z0-9]{1,11})\b")

# Enhanced capitalized phrase pattern
CAP_PHRASE = re.compile(
    r"([A-Z][\w\-]+(?:\s+(?:and|of|for|the|in|to|with|&)\s+[A-Z][\w\-]+)*"
    r"(?:\s+[A-Z][\w\-]+){0,5})"
)

# ---- Enhanced filtering ----
TAIL_DECOR = {
    "system","model","models","tool","application","package","software",
    "webtool","code","app","apps","robot","robots","viewer","viewers",
    "solver","solvers","platform","platforms","framework","frameworks"
}

# Expanded bad single words (common false positives from analysis)
BAD_SINGLE = {
    "band","automated","webtool","micro","web","statistics","landscape","code",
    "two","enhancement","prototype","redesign","aggregation","making","system",
    "model","models","tool","application","apps","software","package","platform",
    "key","the","van","museum","absorbance","multiple","three","high","proton",
    "googles","scholar","eddp","beta1"  # From analysis results
}

# Common academic/generic words that shouldn't be software names
ACADEMIC_WORDS = {
    "analysis","data","results","study","research","paper","article","journal",
    "proceedings","conference","workshop","symposium","abstract","introduction",
    "conclusion","discussion","method","methods","approach","technique","algorithm"
}

STRIP_EXTS = ("m","py","mat","txt","csv","pdf","rar","zip","tar","gz")

# Enhanced version regex with better validation
RE_VER_TOKEN = re.compile(r"""
(?<![A-Za-z0-9_])                # not preceded by word char
v?\s*                            # optional v
(\d+(?:\.\d+){0,3}               # 1-4 numeric segments
(?:\s*-\s*\d+)?                  # optional -11 build
(?:[\s\.-]?(?:alpha|beta|rc|pre|preview|dev)\d*)?  # optional pre-release tag
)
(?![A-Za-z0-9_])                 # not followed by word char
""", re.IGNORECASE | re.VERBOSE)

def _norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()

def _tokens(s: str) -> List[str]:
    return [t for t in re.split(r"\s+", s.strip()) if t]

def _is_camel_or_cap(w: str) -> bool:
    return bool(re.match(r"[A-Z][a-z0-9]+", w)) or bool(re.search(r"[a-z][A-Z]", w))

def _has_alnum_mix(w: str) -> bool:
    return bool(re.search(r"[A-Za-z].*\d|\d.*[A-Za-z]", w))

def _is_kebab_lower(w: str) -> bool:
    return bool(re.fullmatch(r"[a-z][a-z0-9]+(?:-[a-z0-9]+)+", w))

def _is_all_lower(s: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9\-\s_\.]+", s))

def _strip_ext(name: str) -> str:
    n = _norm(name)
    for ext in STRIP_EXTS:
        n = re.sub(rf"\.{ext}$", "", n, flags=re.I)
    return n

def _trim_tail_decor(text: str) -> str:
    w = _tokens(text)
    while w and w[-1].lower() in TAIL_DECOR:
        w = w[:-1]
    return " ".join(w)

def _clean_phrase(p: str) -> str:
    p = _strip_ext(_norm(p))
    p = p.replace("_", " ")
    p = re.sub(r"[——–]+", "-", p)
    p = re.sub(r"\s+", " ", p).strip()
    return _trim_tail_decor(p)

def _is_valid_version(version_str: str) -> bool:
    """Enhanced version validation to avoid false positives"""
    if not version_str:
        return False
    
    # Remove v prefix for checking
    v = re.sub(r"^[vV]\s*", "", version_str.strip())
    
    # Must contain at least one dot or be a single digit followed by additional info
    if not re.search(r"\.|\d+[a-zA-Z]|\d+-", v):
        # Single numbers like "90", "26", "140" are likely NOT versions
        if re.fullmatch(r"\d{1,3}$", v):
            return False
    
    # Must start with a digit
    if not re.match(r"\d", v):
        return False
    
    # Should not be a year (1900-2099)
    if re.fullmatch(r"19\d{2}|20\d{2}", v):
        return False
    
    # Should not be just a large number (likely page numbers, etc.)
    if re.fullmatch(r"\d{3,}$", v):
        return False
        
    return True

def _is_good_single(tok: str) -> bool:
    """Enhanced single token validation"""
    t = _norm(tok)
    tl = t.lower()
    
    if len(t) < 3:
        return False
    
    # Check against expanded bad words
    if tl in BAD_SINGLE or tl in ACADEMIC_WORDS:
        return False
    
    # Don't accept common adjectives or articles
    if tl in {"van", "the", "key", "high", "low", "new", "old", "big", "small"}:
        return False
    
    # Don't accept file extensions or partial filenames
    if tl.endswith((".rar", ".zip", ".tar", ".exe", ".dmg")):
        return False
    
    if _is_kebab_lower(tl):
        return True
    if _is_camel_or_cap(t) or _has_alnum_mix(t):
        return True
    if re.fullmatch(r"[0-9\-_.]+", tl):
        return False
    return False

def _is_name_like(span: str) -> bool:
    """Enhanced name validation with better filtering"""
    span = _clean_phrase(span)
    if not span:
        return False
    
    words = _tokens(span)
    if len(words) == 0 or len(words) > 8:
        return False
    
    # Check for academic/generic terms
    if any(w.lower() in ACADEMIC_WORDS for w in words):
        return False
    
    if len(words) == 1:
        return _is_good_single(words[0])
    
    # Multi-word validation
    if not any(_is_camel_or_cap(w) or _has_alnum_mix(w) or RE_ACRONYM.fullmatch(w) for w in words):
        if not CAP_PHRASE.fullmatch(span):
            return False
    
    if _is_all_lower(span) and not any(ch.isdigit() for ch in span):
        return False
    
    return True

def _canonical(name: str) -> str:
    n = name.lower()
    n = re.sub(r"[\-_.]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n.strip("()[]{}")

# ---------- Enhanced version helpers ----------
def _norm_version_token(tok: str) -> str:
    t = _norm(tok)
    t = re.sub(r"^[vV]\s*", "", t)
    t = re.sub(r"\s+(alpha|beta|rc|pre|preview|dev)", r"-\1", t, flags=re.I)
    t = re.sub(r"[;:,]+$", "", t)
    t = re.sub(r"\s+", "", t)
    return t

def _parse_versions(text: str) -> list:
    """Enhanced version parsing with validation"""
    out, seen = [], set()
    for m in RE_VER_TOKEN.finditer(_norm(text)):
        v = _norm_version_token(m.group(1))
        if v and v not in seen and _is_valid_version(v):
            seen.add(v)
            out.append(v)
    return out

def _ver_sort_key(v: str):
    core = re.split(r"[-a-z]", v, flags=re.I)[0]
    nums = [int(x) for x in core.split(".") if x.isdigit()]
    while len(nums) < 4:
        nums.append(-1)
    return (nums[0], nums[1], nums[2], nums[3], len(v))

def _pick_version_from_text(text: str) -> Optional[str]:
    vs = _parse_versions(text)
    if not vs:
        return None
    return sorted(vs, key=_ver_sort_key)[-1]

# ---------- Enhanced scoring ----------
def _score_base(kind: str) -> float:
    return {
        "full_before_paren": 0.90,
        "sep_right": 0.87,
        "leftmost": 0.80,
        "quoted": 0.80,
        "paren": 0.78,
        "keyword": 0.72,
        "called": 0.68,
        "acronym": 0.64,
        "context_analysis": 0.85,  # New method
        "description_extract": 0.75,  # New method
    }.get(kind, 0.60)

def _score_bonuses(name: str, in_leftmost: bool, has_version: bool, context: str = "") -> float:
    bonus = 0.0
    if in_leftmost: 
        bonus += 0.06
    
    # Enhanced pattern bonuses
    if any(_is_camel_or_cap(w) or _has_alnum_mix(w) or RE_ACRONYM.fullmatch(w) for w in _tokens(name)): 
        bonus += 0.05
    
    if has_version: 
        bonus += 0.10  # Increased because valid versions are now more reliable
    
    # Context-based bonus
    if context and name.lower() in context.lower():
        bonus += 0.03
    
    return min(bonus, 0.20)

def _mk_row(name: str, version: Optional[str], score: float, snippet: str, method: str = "rule_title") -> Dict[str, Optional[str]]:
    return {
        "name": _clean_phrase(name),
        "version": version or "",
        "publisher": "",
        "host": "",
        "method": method,
        "confidence": f"{min(max(score, 0.0), 0.95):.2f}",
        "context_snippet": snippet,
        "url_used": "",
    }

# ---------- Enhanced extraction methods ----------
def _extract_from_context_analysis(text: str) -> List[tuple]:
    """New method: analyze context for software indicators"""
    candidates = []
    
    # Look for "X is a/an [software type]" patterns
    software_patterns = [
        r"(\w+(?:\s+\w+){0,3})\s+is\s+an?\s+(?:API|tool|software|application|package|library|framework)",
        r"(\w+(?:\s+\w+){0,3})\s+provides\s+(?:access|functionality)",
        r"using\s+(\w+(?:\s+\w+){0,3})\s+(?:version|v\d)",
    ]
    
    for pattern in software_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            candidate = match.group(1).strip()
            if _is_name_like(candidate):
                candidates.append((candidate, "context_analysis"))
    
    return candidates

def _extract_from_description(text: str) -> List[tuple]:
    """New method: extract from descriptive text"""
    candidates = []
    
    # Look for software mentioned in descriptions
    desc_patterns = [
        r"codes?\s+(?:of|for)\s+([A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)*)",
        r"implementation\s+of\s+([A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)*)",
        r"([A-Z][a-zA-Z0-9\-]+)\s+(?:web\s+)?application",
    ]
    
    for pattern in desc_patterns:
        for match in re.finditer(pattern, text):
            candidate = match.group(1).strip()
            if _is_name_like(candidate) and candidate.lower() not in BAD_SINGLE:
                candidates.append((candidate, "description_extract"))
    
    return candidates

def _full_name_before_paren(text: str) -> Optional[str]:
    text = _norm(text)
    for m in RE_PAREN_ACR.finditer(text):
        start = m.start()
        left = text[:start].rstrip(" -——:;,.")
        matches = list(CAP_PHRASE.finditer(left))
        if matches:
            cand = _clean_phrase(matches[-1].group(1))
            if 2 <= len(_tokens(cand)) <= 8 and _is_name_like(cand):
                return cand
    return None

# ---- Enhanced core extraction ----
def _extract_on_text(text: str, top_k: int) -> List[Dict[str, Optional[str]]]:
    version = _pick_version_from_text(text)
    cands: List[Dict[str, Optional[str]]] = []
    seen = set()

    def _push(span: str, kind: str, in_leftmost: bool=False):
        span = _clean_phrase(span)
        if not _is_name_like(span): 
            return
        canon = _canonical(span)
        if canon in seen: 
            return
        seen.add(canon)
        base = _score_base(kind)
        score = base + _score_bonuses(span, in_leftmost, bool(version), text)
        cands.append(_mk_row(span, version, score, text, kind))

    # New methods first (highest confidence for context-based)
    context_candidates = _extract_from_context_analysis(text)
    for candidate, method in context_candidates:
        _push(candidate, method, text.startswith(candidate))
    
    desc_candidates = _extract_from_description(text)
    for candidate, method in desc_candidates:
        _push(candidate, method, text.startswith(candidate))

    # A) full name before (ACR)
    full_before = _full_name_before_paren(text)
    if full_before:
        _push(full_before, "full_before_paren", False)
    for m in RE_PAREN_ACR.finditer(text):
        _push(m.group(1), "paren", text.startswith(m.group(1)))

    # B) quoted
    for m in RE_QUOTED.finditer(text):
        _push(m.group(1), "quoted", text.startswith(m.group(1)))

    # C) sep-right
    chunks = [ch.strip() for ch in SEP_SPLIT.split(text) if ch.strip()]
    if len(chunks) >= 2:
        right = _clean_phrase(chunks[1])
        words = _tokens(right)
        if 2 <= len(words) <= 8:
            _push(right, "sep_right", False)
        elif len(words) == 1 and _is_good_single(words[0]):
            _push(words[0], "sep_right", False)

    # D) leftmost
    if chunks:
        m_cap = CAP_PHRASE.match(chunks[0])
        if m_cap:
            _push(m_cap.group(1), "leftmost", True)
        else:
            m_simple = re.match(r"([A-Z][\w\-]+(?:\s+[A-Z0-9][\w\-]+){0,5})", chunks[0])
            if m_simple:
                _push(m_simple.group(1), "leftmost", True)
            else:
                m2 = RE_ACRONYM.match(chunks[0])
                if m2:
                    _push(m2.group(1), "acronym", True)

    # E) keyword windows
    KEYWORDS = re.compile(
        r"\b(tool|tools|software|package|library|suite|workflow|pipeline|framework|application|system|model|models|viewer|API)\b",
        re.IGNORECASE
    )
    toks = _tokens(text)
    for i, tok in enumerate(toks):
        if KEYWORDS.match(tok):
            win_b = " ".join(toks[max(0, i-5):i])
            if win_b:
                m = CAP_PHRASE.search(win_b) or re.search(r"([A-Z][\w\-]+(?:\s+[A-Z0-9][\w\-]+){0,5})$", win_b)
                if m: 
                    _push(m.group(1), "keyword", text.startswith(m.group(1)))
            win_a = " ".join(toks[i+1:min(len(toks), i+1+8)])
            if win_a:
                m = CAP_PHRASE.match(win_a) or re.match(r"([A-Z][\w\-]+(?:\s+[A-Z0-9][\w\-]+){0,5})", win_a)
                if m: 
                    _push(m.group(1), "keyword", False)

    # F) single-token fallback (more restrictive)
    if not cands:
        for t in toks:
            if _is_good_single(t) and len(t) >= 4:  # Require longer tokens for fallback
                _push(t, "acronym", text.startswith(t))
                break

    # Enhanced deduplication and sorting
    cands.sort(key=lambda x: float(x.get("confidence", "0") or 0), reverse=True)
    return cands[:top_k]

# ---------- public API ----------
def extract_title_candidates(title: Optional[str], top_k: int = 2, impact: Optional[str] = None) -> List[Dict[str, Optional[str]]]:
    """Enhanced extraction with better validation and multiple strategies"""
    title = _norm(title)
    impact = _norm(impact)
    
    if not title and not impact:
        return []
    
    # 1) try title
    if title:
        cands = _extract_on_text(title, top_k)
        if cands:
            return cands
    
    # 2) fallback to impact (with method adjustment)
    if impact:
        cands2 = _extract_on_text(impact, top_k)
        for c in cands2:
            try:
                # Less penalty for impact extraction since we improved validation
                c["confidence"] = f"{max(0.0, float(c.get('confidence','0') or 0) - 0.03):.2f}"
            except Exception:
                pass
            c["context_snippet"] = impact
            # Update method to indicate impact source
            c["method"] = c["method"] + "_impact"
        return cands2
    
    return []