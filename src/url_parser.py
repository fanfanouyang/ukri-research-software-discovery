# -*- coding: utf-8 -*-
"""
url_parser.py (v2.0 - Improved)
Enhanced URL-only parsing for software name/version/publisher/host.
- Better version validation to avoid false positives
- Enhanced confidence scoring
- Improved generic parsing
- Better name filtering
- Additional platform support
"""

import re
from urllib.parse import urlparse, unquote
from typing import Dict, Optional, List

# ------------ Enhanced Regexes ------------
RE_VERSION = re.compile(r"(?i)\b(?:v(?:ersion)?\s*)?(\d+(?:\.\d+){1,3}(?:[-_][a-zA-Z0-9]+)?)\b")
RE_FILE_VERSION = re.compile(
    r"[_-]v?(\d+(?:\.\d+){1,3})(?:[-_.][a-zA-Z0-9]+)?\.(?:tar\.gz|zip|whl|tgz|deb|rpm)\b",
    re.IGNORECASE,
)

# Enhanced version validation regex
RE_VALID_VERSION = re.compile(r"^\d+(?:\.\d+){1,3}(?:[-_.][a-zA-Z0-9]+)*$")

# Path tail stopwords (expanded)
TAIL_STOPWORDS = {
    "view","search","admin","item","news","document","record","page","welcome",
    "node","revisions","files","download","articles","software","code","codes",
    "s","all","doi","index","home","main","about","contact","help","docs",
    "documentation","readme","license","changelog","releases","tags","issues",
    "wiki","blob","tree","commit","compare","pull","discussions"
}

# Bad name patterns (things that shouldn't be software names)
BAD_NAME_PATTERNS = {
    # Academic/document identifiers
    r"^S\d{10,}$",  # Like "S002211202400964"
    r"^[A-Z]+\d{6,}$",  # Generic ID patterns
    r"^\d+$",  # Pure numbers
    r"^v?\d+(\.\d+)*$",  # Version-like strings
    # Common non-software terms
    r"^(the|and|or|of|for|in|on|at|to|from|with|by)$",
    r"^(sol|meta|key|data|info|test|demo|example)$",
    # File/path fragments
    r"^(www|http|https|ftp)$",
    r"^\d{4}$",  # Years
}

# Compile bad name patterns
BAD_NAME_REGEXES = [re.compile(pattern, re.IGNORECASE) for pattern in BAD_NAME_PATTERNS]

# Strip-able file extensions
STRIP_EXTS = ("html","htm","php","aspx","ipynb","pdf","csv","txt","md","rst","docx","json","xml","yml","yaml")
ATTACHMENT_EXTS = (
    "png","jpg","jpeg","gif","webp","svg",
    "pdf","zip","tar","tar.gz","tgz","whl","deb","rpm","7z","rar","dmg","exe","msi"
)

def _is_valid_version(version_str: str) -> bool:
    """Enhanced version validation to avoid false positives"""
    if not version_str or not isinstance(version_str, str):
        return False
    
    # Remove any v prefix
    v = re.sub(r"^[vV]\s*", "", version_str.strip())
    
    # Must match basic version pattern
    if not RE_VALID_VERSION.match(v):
        return False
    
    # Reject pure numbers that are too large (likely not versions)
    if re.match(r"^\d{3,}$", v):
        return False
        
    # Reject years
    if re.match(r"^(19|20)\d{2}$", v):
        return False
    
    # Reject obvious non-versions
    if v in {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}:
        return False
    
    return True

def _is_valid_name(name: str) -> bool:
    """Enhanced name validation to avoid false positives"""
    if not name or not isinstance(name, str):
        return False
    
    name = name.strip()
    if len(name) < 2:
        return False
    
    # Check against bad patterns
    for regex in BAD_NAME_REGEXES:
        if regex.match(name):
            return False
    
    # Must contain at least one letter
    if not re.search(r"[a-zA-Z]", name):
        return False
    
    # Reject if it's just a file extension
    if name.lower() in STRIP_EXTS:
        return False
        
    return True

def _strip_ext(seg: str) -> str:
    s = seg
    for ext in STRIP_EXTS:
        s = re.sub(rf"\.{ext}$", "", s, flags=re.I)
    return s

def _clean_tail(seg: str) -> str:
    return _strip_ext(seg.strip().strip(".,;"))

def _last_meaningful(parts: List[str]) -> Optional[str]:
    """Pick the last non-numeric, non-stopword, cleaned path segment with validation."""
    for seg in reversed(parts):
        seg = _clean_tail(seg)
        if not seg:
            continue
        if seg.isdigit():
            continue
        if seg.lower() in TAIL_STOPWORDS:
            continue
        if _is_valid_name(seg):
            return seg
    return None

def _has_attachment_suffix(path: str) -> bool:
    low = path.lower()
    for ext in ATTACHMENT_EXTS:
        if low.endswith("." + ext) or low.endswith(ext):
            return True
    return False

def _calculate_confidence_bonus(name: str, version: str, publisher: str, host: str) -> float:
    """Calculate confidence bonuses based on various factors"""
    bonus = 0.0
    
    # Name quality bonus
    if name:
        # CamelCase or mixed alphanumeric suggests real software name
        if re.search(r"[a-z][A-Z]|[A-Za-z]\d|\d[A-Za-z]", name):
            bonus += 0.05
        # Reasonable length
        if 3 <= len(name) <= 20:
            bonus += 0.03
        # Contains common software naming patterns
        if re.search(r"(lib|py|js|cpp|plus|pro|tool|kit|box)$", name, re.IGNORECASE):
            bonus += 0.02
    
    # Version quality bonus
    if version and _is_valid_version(version):
        # Semantic versioning pattern
        if re.match(r"\d+\.\d+\.\d+", version):
            bonus += 0.08
        # Pre-release versions
        elif re.search(r"(alpha|beta|rc|pre)", version, re.IGNORECASE):
            bonus += 0.05
        else:
            bonus += 0.03
    
    # Publisher/platform bonus
    trusted_publishers = {
        "github.com", "gitlab.com", "pypi", "cran", "bioconductor", 
        "sourceforge", "readthedocs", "npm", "maven", "nuget"
    }
    if any(trusted in publisher.lower() for trusted in trusted_publishers):
        bonus += 0.05
    
    return min(bonus, 0.25)  # Cap bonus at 0.25

# ------------ Enhanced Parsers ------------

def parse_single_url(url: str) -> Dict[str, Optional[str]]:
    """
    Enhanced parsing with better validation and confidence scoring
    """
    out: Dict[str, Optional[str]] = {
        "name": None,
        "version": None,
        "publisher": None,
        "host": None,
        "method": "rule_url",
        "confidence": "0.0",
        "context_snippet": url,
        "url_used": url,
    }
    
    if not url or not isinstance(url, str):
        return out

    score = 0.0

    try:
        u = url.strip().strip(".,;")
        p = urlparse(u)
        scheme = (p.scheme or "").lower()
        host = (p.netloc or "").lower()
        path = unquote(p.path or "")
        out["host"] = host

        # Quick filters
        if scheme not in {"http", "https"} or not host:
            return out

        parts = [x for x in path.split("/") if x]

        # Host-specific rules (enhanced)

        # GitHub (improved)
        if host == "github.com":
            if len(parts) >= 2:
                owner, repo = parts[0], parts[1]
                if _is_valid_name(repo):
                    out["name"] = repo
                    out["publisher"] = owner
                    score = max(score, 0.65)  # Increased base score
                    
                    # Better version detection
                    if len(parts) >= 4 and parts[2] in {"releases", "tags", "tree", "blob"}:
                        version_candidate = parts[3]
                        # Remove 'v' prefix and validate
                        clean_version = re.sub(r"^v", "", version_candidate)
                        if _is_valid_version(clean_version):
                            out["version"] = clean_version
                            score = max(score, 0.80)

        # GitHub Pages (enhanced)
        elif host.endswith(".github.io"):
            org = host.split(".")[0]
            if org and org != "www":
                out["publisher"] = org
                score = max(score, 0.55)
            name = _last_meaningful(parts)
            if name and _is_valid_name(name):
                out["name"] = name
                score = max(score, 0.65)

        # GitLab (enhanced)
        elif host == "gitlab.com":
            if len(parts) >= 2:
                owner, repo = parts[0], parts[1]
                if _is_valid_name(repo):
                    out["publisher"] = owner
                    out["name"] = repo
                    score = max(score, 0.65)

        # PyPI (enhanced)
        elif host == "pypi.org":
            m = re.search(r"/project/([^/]+)/?(.*)$", path)
            if m and _is_valid_name(m.group(1)):
                out["name"] = m.group(1)
                score = max(score, 0.75)  # Increased for trusted platform
                version_part = m.group(2) or ""
                mv = re.search(r"^/?(\d+(?:\.\d+){1,3}(?:[-_][A-Za-z0-9]+)?)", version_part)
                if mv and _is_valid_version(mv.group(1)):
                    out["version"] = mv.group(1)
                    score = max(score, 0.85)
            out["publisher"] = out["publisher"] or "PyPI"

        # CRAN (enhanced)
        elif host == "cran.r-project.org":
            m = re.search(r"(?:/package=|/package/)([^/\?&]+)", path)
            if m and _is_valid_name(m.group(1)):
                out["name"] = m.group(1)
                score = max(score, 0.70)
            m2 = RE_FILE_VERSION.search(path)
            if m2 and _is_valid_version(m2.group(1)):
                out["version"] = m2.group(1)
                score = max(score, 0.80)
            out["publisher"] = out["publisher"] or "CRAN"

        # Bioconductor (enhanced)
        elif "bioconductor.org" in host:
            m = re.search(r"/packages/([^/]+)/?", path)
            if m and _is_valid_name(m.group(1)):
                out["name"] = m.group(1)
                score = max(score, 0.70)
            out["publisher"] = out["publisher"] or "Bioconductor"

        # SourceForge (enhanced)
        elif host == "sourceforge.net" or host.endswith(".sourceforge.net"):
            if host.endswith(".sourceforge.net"):
                sub = host.rsplit(".sourceforge.net", 1)[0]
                if sub and sub != "www" and _is_valid_name(sub):
                    out["name"] = out["name"] or sub
                    out["publisher"] = "SourceForge"
                    score = max(score, 0.60)
            m = re.search(r"/projects/([^/]+)/?", path)
            if m and _is_valid_name(m.group(1)):
                out["name"] = m.group(1)
                out["publisher"] = "SourceForge"
                score = max(score, 0.65)

        # ReadTheDocs (enhanced)
        elif host.endswith("readthedocs.io"):
            sub = host.split(".")[0]
            if sub and sub not in {"www", "readthedocs"} and _is_valid_name(sub):
                out["name"] = sub
                score = max(score, 0.55)
                out["publisher"] = "ReadTheDocs"

        # Additional platforms
        elif host == "pypi.python.org":
            # Old PyPI URL format
            m = re.search(r"/pypi/([^/]+)/?", path)
            if m and _is_valid_name(m.group(1)):
                out["name"] = m.group(1)
                out["publisher"] = "PyPI"
                score = max(score, 0.70)

        # Zenodo (improved)
        elif host == "zenodo.org":
            # Look for DOI or record patterns
            m = re.search(r"/record/(\d+)", path)
            if m:
                out["publisher"] = "Zenodo"
                score = max(score, 0.25)  # Low confidence, no name extraction

        # DOI
        elif host in {"doi.org", "dx.doi.org"}:
            out["publisher"] = "DOI"
            score = max(score, 0.20)

        # Generic fallback (enhanced)
        else:
            _parse_generic_url(path, out)
            if out.get("name") and _is_valid_name(out["name"]):
                score = max(score, 0.50)  # Increased generic score

        # Enhanced version extraction from path
        if not out.get("version"):
            for part in parts:
                m3 = RE_FILE_VERSION.search(part)
                if m3 and _is_valid_version(m3.group(1)):
                    out["version"] = m3.group(1)
                    score = max(score, 0.70)
                    break

        # Attachment penalty
        if _has_attachment_suffix(path):
            score = min(score, 0.45)  # Slightly less harsh penalty

        # Fallback name extraction with validation
        if not out.get("name"):
            name = _last_meaningful(parts)
            if name and _is_valid_name(name):
                out["name"] = name
                score = max(score, 0.45)

        # Publisher fallback
        if not out.get("publisher") and host:
            out["publisher"] = host

        # Apply confidence bonuses
        bonus = _calculate_confidence_bonus(
            out.get("name", ""),
            out.get("version", ""),
            out.get("publisher", ""),
            host
        )
        score += bonus

        # Finalize score (cap at 0.95 to leave room for title extraction to be higher)
        out["confidence"] = f"{min(score, 0.95):.2f}"
        return out

    except Exception:
        out["confidence"] = "0.0"
        return out

def _parse_generic_url(path: str, out: Dict[str, Optional[str]]) -> None:
    """Enhanced generic extraction with better validation"""
    parts = [p for p in path.split("/") if p]
    
    # Enhanced patterns
    patterns = [
        r'([A-Za-z][A-Za-z0-9_-]+)-v?(\d+(?:\.\d+){1,3}(?:[-_][a-zA-Z0-9]+)?)',  # name-version
        r'([A-Za-z][A-Za-z0-9_-]+)_v?(\d+(?:\.\d+){1,3}(?:[-_][a-zA-Z0-9]+)?)',   # name_version
        r'([A-Za-z][A-Za-z0-9_-]+)\.(\d+(?:\.\d+){1,3}(?:[-_][a-zA-Z0-9]+)?)',    # name.version
        r'([A-Za-z][A-Za-z0-9_-]+)(?:[-_]|\s+)(\d+(?:\.\d+){1,3})',  # name version (with space)
    ]
    
    for part in parts:
        for pat in patterns:
            m = re.search(pat, part, re.IGNORECASE)
            if m:
                name_candidate = m.group(1)
                version_candidate = m.group(2)
                if _is_valid_name(name_candidate) and _is_valid_version(version_candidate):
                    out["name"] = name_candidate
                    out["version"] = version_candidate
                    return
    
    # If no version found, try to pick a plausible name
    name = _last_meaningful(parts)
    if name and _is_valid_name(name):
        out["name"] = name

def parse_urls_for_record(supporting_url: Optional[str], desc_urls_joined: Optional[str]):
    """
    Enhanced URL collection and parsing with better deduplication and filtering
    """
    urls: List[str] = []

    # supportingUrl
    if isinstance(supporting_url, str) and supporting_url.strip():
        urls.append(supporting_url.strip())

    # desc_urls split + enhanced de-dup
    if isinstance(desc_urls_joined, str) and desc_urls_joined.strip():
        raw = [u.strip() for u in desc_urls_joined.split("|") if u.strip()]
        seen = set()
        for u in raw:
            # Better normalization for dedup
            key = u.strip().strip(".,;").rstrip("/")
            if key and key not in seen:
                seen.add(key)
                urls.append(u.strip())

    # Parse and filter results more strictly
    results = []
    for u in urls:
        parsed = parse_single_url(u)
        
        # Enhanced filtering: require either a valid name OR a trusted publisher
        has_valid_name = parsed.get("name") and _is_valid_name(parsed["name"])
        has_trusted_publisher = parsed.get("publisher") and any(
            trusted in parsed["publisher"].lower() 
            for trusted in {"github", "gitlab", "pypi", "cran", "bioconductor", "sourceforge"}
        )
        
        # Only keep if confidence > 0 AND (valid name OR trusted publisher)
        if float(parsed.get("confidence", "0")) > 0 and (has_valid_name or has_trusted_publisher):
            results.append(parsed)
    
    return results