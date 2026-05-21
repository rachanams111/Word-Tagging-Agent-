from __future__ import annotations
import re
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional
from nltk.corpus import stopwords as _nltk_sw  # type: ignore[import-untyped]

VALID_COMPANY_CODES = {"2802", "38F0", "6520"}

def norm(token: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", (token or "").lower()).split())

def tok(token: str) -> list[str]:
    return [word for word in norm(token).split() if word]

def build_vocab(items: list[str]) -> tuple[set[str], list[str]]:
    vocab_set: set[str] = set()
    for item in items:
        for word in re.sub(r"[^a-z0-9\s]", " ", item.lower()).split():
            vocab_set.add(word)
    return vocab_set, sorted(vocab_set)

def vocab_score(token: str, vocab_set: set[str], vocab_list: list[str], cfg: dict) -> float:
    if token in vocab_set:
        return 1.0
    if any(v.startswith(token) for v in vocab_set):
        return cfg["score_short_prefix_match"] if len(token) <= 2 else cfg["score_long_prefix_match"]
    return max((SequenceMatcher(None, token, v).ratio() for v in vocab_list), default=0.0)

def rejoin(tokens: list[str], vocab_set: set[str], vocab_list: list[str], cfg: dict) -> list[str]:
    min_merge_score = cfg["min_score_to_merge_tokens"]

    def score(t: str) -> float:
        return vocab_score(t, vocab_set, vocab_list, cfg)

    changed = True
    tokens = list(tokens)
    while changed:
        changed = False
        out: list[str] = []
        idx = 0
        while idx < len(tokens):
            if idx + 1 < len(tokens):
                tok0, tok1 = tokens[idx], tokens[idx + 1]
                cand = tok0 + tok1
                cand_score, s0, s1 = score(cand), score(tok0), score(tok1)
                short = len(tok0) <= 2 or len(tok1) <= 2
                if (cand_score >= min_merge_score and cand_score > s0 and cand_score > s1) or (
                    short and cand_score >= min_merge_score and cand_score >= max(s0, s1)
                ):
                    out.append(cand)
                    idx += 2
                    changed = True
                    continue
            out.append(tokens[idx])
            idx += 1
        tokens = out
    return tokens

def _frag_ok(token: str, vocab_set: set[str], vocab_list: list[str], cfg: dict) -> bool:
    return token in vocab_set or (
        len(token) > cfg["min_fragment_length"]
        and vocab_score(token, vocab_set, vocab_list, cfg) >= cfg["min_score_valid_fragment"]
    )

def split_concat(token: str, vocab_set: set[str], vocab_list: list[str], cfg: dict) -> list[str]:
    frag_min = cfg["min_score_valid_fragment"]
    if vocab_score(token, vocab_set, vocab_list, cfg) >= frag_min:
        return [token]
    for i in range(2, len(token) - 3):
        for j in range(i + 2, len(token) - 1):
            a, b, c = token[:i], token[i:j], token[j:]
            if all(_frag_ok(p, vocab_set, vocab_list, cfg) for p in (a, b, c)):
                return [a, b, c]
    for i in range(2, len(token) - 1):
        left, right = token[:i], token[i:]
        gain = (
            vocab_score(left, vocab_set, vocab_list, cfg)
            + vocab_score(right, vocab_set, vocab_list, cfg)
            - vocab_score(token, vocab_set, vocab_list, cfg)
        )
        if (
            _frag_ok(left, vocab_set, vocab_list, cfg)
            and _frag_ok(right, vocab_set, vocab_list, cfg)
            and gain > cfg["min_gain_to_split_token"]
        ):
            return [left, right]
    return [token]

def should_split(token: str, vocab_set: set[str], vocab_list: list[str], cfg: dict) -> bool:
    frag_min = cfg["min_score_valid_fragment"]
    if vocab_score(token, vocab_set, vocab_list, cfg) >= frag_min:
        return False
    parts = split_concat(token, vocab_set, vocab_list, cfg)
    return len(parts) > 1 and (
        sum(vocab_score(p, vocab_set, vocab_list, cfg) for p in parts)
        > vocab_score(token, vocab_set, vocab_list, cfg) + cfg["min_score_sum_after_split"]
    )

_stopwords_cache: set | None = None

def get_stopwords() -> set:
    global _stopwords_cache
    if _stopwords_cache is None:
        _stopwords_cache = set(_nltk_sw.words("english"))
    return _stopwords_cache

def extract_emails(query: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", query)

def extract_user_ids(query: str, pattern: Optional[str] = None) -> list[str]:
    active = pattern or r"\b(?:[A-Za-z]{3}\d[A-Za-z]{3}|[A-Za-z]{4}\d[A-Za-z]{3}|[A-Za-z]{3}\d[A-Za-z]{2})\b"
    try:
        return re.findall(active, query, re.IGNORECASE)
    except re.error:
        return []

def extract_all_quoted(query: str) -> list[str]:
    return re.findall(r'["\u201c\u201d\u2018\u2019\'](.*?)["\u201c\u201d\u2018\u2019\']', query)

def _valid_years() -> set[int]:
    current = datetime.now().year
    return set(range(current - 4, current + 1))

def extract_signoff_id(query: str) -> dict:
    pattern = r'\bSOW_JD_([A-Z0-9]{4})_(\d{4})_(\d+)_(\d+)\b'
    matches = re.findall(pattern, query, re.IGNORECASE)
    valid_ids = []
    for company_code, year, num, version in matches:
        company_code = company_code.upper()
        if company_code not in VALID_COMPANY_CODES:
            continue
        if int(year) not in _valid_years():
            continue
        valid_ids.append(f"SOW_JD_{company_code}_{year}_{num}_{version}")
    if valid_ids:
        return {"type": "signoff_id", "value": valid_ids}
    return {}

def is_signoff_id(text: str) -> bool:
    return bool(re.search(r'\bSOW_JD_[A-Z0-9]{4}_\d{4}_\d+_\d+\b', text, re.IGNORECASE))

def extract_sowjd_id(query: str) -> dict:
    pattern = r'\bS[O0]W_JD_([A-Z0-9]{4})_(\d{4})_(\d+)\b'
    draft_pattern = r'\bSOW_JD_Draft\b'
    matches = re.findall(pattern, query, re.IGNORECASE)
    valid_ids = []
    for company_code, year, num in matches:
        company_code = company_code.upper()
        if company_code not in VALID_COMPANY_CODES:
            continue
        if int(year) not in _valid_years():
            continue
        valid_ids.append(f"SOW_JD_{company_code}_{year}_{num}")
    if valid_ids:
        return {"type": "sowjd_id", "value": valid_ids}
    drafts = re.findall(draft_pattern, query, re.IGNORECASE)
    if drafts:
        return {"type": "sowjd_draft", "value": drafts}
    return {}

def extract_rfq_ids(query: str) -> list[str]:
    return re.findall(r'\b(?:RFQ|RFP)_SOW_JD_\d+\b', query, re.IGNORECASE)

def is_rfq_id(text: str) -> bool:
    return bool(re.search(r'\b(?:RFQ|RFP)_SOW_JD_\d+\b', text, re.IGNORECASE))

def extract_sowcr_id(query: str) -> dict:
    pattern = r'\bSOW_CR_([A-Z0-9]{4})_(\d+)\b'
    matches = re.findall(pattern, query, re.IGNORECASE)
    valid_ids = []
    for company_code, num in matches:
        company_code = company_code.upper()
        if company_code not in VALID_COMPANY_CODES:
            continue
        valid_ids.append(f"SOW_CR_{company_code}_{num}")
    if valid_ids:
        return {"type": "sowcr_id", "value": valid_ids}
    return {}

def is_sowcr_id(text: str) -> bool:
    return bool(re.search(r'\bSOW_CR_[A-Z0-9]{4}_\d+\b', text, re.IGNORECASE))

def is_feature_id(text: str) -> bool:
    if is_signoff_id(text):
        return True
    if extract_sowjd_id(text):
        return True
    if is_rfq_id(text):
        return True
    if is_sowcr_id(text):
        return True
    return False

def extract_any_feature_id(query: str) -> dict:
    res = extract_signoff_id(query)
    if res:
        return res
    res = extract_sowjd_id(query)
    if res:
        return res
    rfq = extract_rfq_ids(query)
    if rfq:
        return {"type": "rfq_id", "value": rfq}
    res = extract_sowcr_id(query)
    if res:
        return res
    return {}