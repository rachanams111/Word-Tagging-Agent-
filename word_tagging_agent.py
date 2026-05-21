from __future__ import annotations
import json
import os
import re
from difflib import SequenceMatcher
from typing import Optional
import pandas as pd  # type: ignore[import-untyped]
from orchestration.word_tagging_agent.wordtag_fuzzymatch import all_fuzzy_matches, build_action_sets, build_feature_forms, fuzzy_match, normalize, tag_span
import orchestration.word_tagging_agent.wordtagging_utils as wordtagging_utils

# Constants for duplicate literals
SIGN_OFF_LITERAL = "Technical Sign Off"
SOW_JD_LITERAL = "SOWJD"
REQUEST_FOR_QUOTE_LITERAL = "Request For Quote"
CHANGE_MANAGEMENT_LITERAL = "Change Management"

_EMPTY_IDS = {
    "sow_jd_number": [],
    "sign_off_number": [],
    "rfp_number": [],
    "sow_jd_cr_number": [],
    "resource_plan_id": [],
    "resource_onboarding_id": [],
    "resource_deboarding_id": [],
    "resource_master_employee_number": [],
    "resource_change_request_id": [],
    "service_receipt_note_number": [],
}

_ID_TYPE_TO_SUMMARY_KEY = {
    "sowjd_id":    "sow_jd_number",
    "sowjd_draft": "sow_jd_number",
    "signoff_id":  "sign_off_number",
    "rfq_id":      "rfp_number",
    "sowcr_id":    "sow_jd_cr_number",
}

_ID_TYPE_TO_WORD_TAG = {
    "sowjd_id":    "sow_jd_number",
    "sowjd_draft": "sow_jd_number",
    "signoff_id":  "sign_off_number",
    "rfq_id":      "rfp_number",
    "sowcr_id":    "sow_jd_cr_number",
}

_SIGN_OFF_PATTERN = re.compile("sign off|signoff", re.IGNORECASE)
_WBS_ELEMENT_PATTERN = re.compile(r"\bMS-\d{6}(?:-\d{2})?\b", re.IGNORECASE)



def load_config(path: str = "orchestration/word_tagging_node/wordtagging_thresholds.json") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Thresholds config file not found: '{path}'.")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_feature_aliases(path: str = "orchestration/word_tagging_agent/feature_aliases.json") -> dict[str, str]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    with open(path, encoding="utf-8") as fh:
        loaded = json.load(fh)
    aliases = loaded.get("features", {}) if isinstance(loaded, dict) else {}
    if not isinstance(aliases, dict):
        raise ValueError(f"Feature aliases file '{path}' must contain a 'features' object.")
    return {
        str(alias).strip(): str(canonical).strip()
        for alias, canonical in aliases.items()
        if str(alias).strip() and str(canonical).strip()
    }


def _category_values(raw_value) -> list[str]:
    if isinstance(raw_value, str):
        return [raw_value.strip()] if raw_value.strip() else []
    if isinstance(raw_value, list):
        return [str(value).strip() for value in raw_value if str(value).strip()]
    return []


def load_data(filepath: str) -> tuple[list[str], list[str], dict[str, list[str]]]:
    ext = filepath.rsplit(".", 1)[-1].lower()
    if ext == "json":
        with open(filepath, encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict) and all(_category_values(v) for v in raw.values()):
            actions = [k for k, v in raw.items() if any(cat.lower() == "action" for cat in _category_values(v))]
            features = [k for k, v in raw.items() if any(cat.lower() == "feature" for cat in _category_values(v))]
            extra: dict[str, list[str]] = {}
            for k, v in raw.items():
                for cat in _category_values(v):
                    if cat.lower() in ("action", "feature"):
                        continue
                    extra.setdefault(cat, []).append(k)
            return actions, features, extra
        else:
            df = pd.DataFrame(raw)
            df = _normalise_columns(df)
            df = df[["action", "feature"]].dropna()
            df["action"] = df["action"].astype(str).str.strip()
            df["feature"] = df["feature"].astype(str).str.strip()
            return df["action"].unique().tolist(), df["feature"].unique().tolist(), {}
    elif ext in ("xlsx", "xls"):
        df = pd.read_excel(filepath)
        df = _normalise_columns(df)
        df = df[["action", "feature"]].dropna()
        df["action"] = df["action"].astype(str).str.strip()
        df["feature"] = df["feature"].astype(str).str.strip()
        return df["action"].unique().tolist(), df["feature"].unique().tolist(), {}
    else:
        raise ValueError("Unsupported file format. Only xlsx and json are supported.")


def load_feature_actions(path: str = "orchestration/word_tagging_agent/feature_action.json") -> dict[str, list[str]]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Feature actions file '{path}' must contain a JSON object.")

    feature_actions: dict[str, list[str]] = {}
    for feature_name, actions in raw.items():
        if not isinstance(actions, dict):
            continue
        feature_actions[str(feature_name).strip()] = [
            str(action).strip()
            for action, tag in actions.items()
            if str(action).strip() and str(tag).strip().lower() == "action"
        ]
    return feature_actions


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [col.strip() for col in df.columns]
    col_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if "action" in col_lower or "button" in col_lower or "icon" in col_lower:
            col_map[col] = "action"
        elif "feature" in col_lower and "id" not in col_lower:
            col_map[col] = "feature"
    df = df.rename(columns=col_map)
    df.columns = [col.lower() for col in df.columns]
    if "action" not in df.columns or "feature" not in df.columns:
        raise ValueError(f"Could not find 'action'/'feature' columns. Found: {list(df.columns)}")
    return df


def _exact_match_single(item, query_lower, consumed_words, matched, exact_matched_items):
    item_lower = item.lower()
    if item_lower in consumed_words:
        return
    if re.search(r'\b' + re.escape(item_lower) + r'\b', query_lower):
        matched.append((item, 1.0))
        exact_matched_items.add(item_lower)


def _exact_match_multi(item, item_toks, query_lower, matched, exact_matched_items, consumed_words):
    pattern = r'\b' + r'\s+'.join(re.escape(t) for t in item_toks) + r'\b'
    if re.search(pattern, query_lower):
        matched.append((item, 1.0))
        exact_matched_items.add(item.lower())
        for t in item_toks:
            consumed_words.add(t.lower())


def _fuzzy_match_remaining(query, items, cfg, exact_matched_items, consumed_words, matched):
    query_toks = wordtagging_utils.tok(query)
    threshold = cfg.get("min_score_feature_in_query", 0.50)
    single_word_items = [
        i for i in items
        if len(wordtagging_utils.tok(i)) == 1
        and i.lower() not in exact_matched_items
        and i.lower() not in consumed_words
    ]
    if not single_word_items or not query_toks:
        return
    res = fuzzy_match(query_toks, single_word_items, threshold, cfg)
    if res:
        item_name, conf = res
        if item_name.lower() not in exact_matched_items:
            matched.append((item_name, round(conf, 4)))


def _match_category(query, items, cfg, exact_only=False):
    matched: list[tuple[str, float]] = []
    query_lower = query.lower()
    consumed_words: set[str] = set()
    exact_matched_items: set[str] = set()
    for item in sorted(items, key=lambda m: len(wordtagging_utils.tok(m)), reverse=True):
        item_toks = wordtagging_utils.tok(item)
        if len(item_toks) == 1:
            _exact_match_single(item, query_lower, consumed_words, matched, exact_matched_items)
        else:
            _exact_match_multi(item, item_toks, query_lower, matched, exact_matched_items, consumed_words)
    if exact_only:
        return matched
    _fuzzy_match_remaining(query, items, cfg, exact_matched_items, consumed_words, matched)
    return matched


def _extract_signoff_ids(query, valid_years):
    pattern = r'\bSOW_JD_([A-Z0-9]{4})_(\d{4})_(\d+)_(\d+)\b'
    ids = []
    for cc, yr, num, ver in re.findall(pattern, query, re.IGNORECASE):
        cc = cc.upper()
        if cc in wordtagging_utils.VALID_COMPANY_CODES and int(yr) in valid_years:
            ids.append(f"SOW_JD_{cc}_{yr}_{num}_{ver}")
    return ids


def _extract_sowjd_ids(query, valid_years, signoff_vals):
    pattern = r'\bS[O0]W_JD_([A-Z0-9]{4})_(\d{4})_(\d+)\b'
    ids = []
    for cc, yr, num in re.findall(pattern, query, re.IGNORECASE):
        cc = cc.upper()
        if cc in wordtagging_utils.VALID_COMPANY_CODES and int(yr) in valid_years:
            val = f"SOW_JD_{cc}_{yr}_{num}"
            if not any(s.startswith(val) for s in signoff_vals):
                ids.append(val)
    return ids


def _extract_sowjd_draft_ids(query):
    return ["SOW_JD_Draft"] if re.search(r'\bSOW_JD_Draft\b', query, re.IGNORECASE) else []


def _extract_rfq_ids(query):
    return re.findall(r'\b(?:RFQ|RFP)_SOW_JD_\d+\b', query, re.IGNORECASE)


def _extract_sowcr_ids(query):
    ids = []
    for cc, num in re.findall(r'\bSOW_CR_([A-Z0-9]{4})_(\d+)\b', query, re.IGNORECASE):
        cc = cc.upper()
        if cc in wordtagging_utils.VALID_COMPANY_CODES:
            ids.append(f"SOW_CR_{cc}_{num}")
    return ids


def _extract_all_ids(query):
    from datetime import datetime
    valid_years = set(range(datetime.now().year - 4, datetime.now().year + 1))
    result: dict[str, list[str]] = {}
    signoff_ids = _extract_signoff_ids(query, valid_years)
    if signoff_ids:
        result["signoff_id"] = signoff_ids
    sowjd_ids = _extract_sowjd_ids(query, valid_years, set(result.get("signoff_id", [])))
    if sowjd_ids:
        result["sowjd_id"] = sowjd_ids
    sowjd_draft_ids = _extract_sowjd_draft_ids(query)
    if sowjd_draft_ids:
        result["sowjd_draft"] = sowjd_draft_ids
    rfq_ids = _extract_rfq_ids(query)
    if rfq_ids:
        result["rfq_id"] = rfq_ids
    sowcr_ids = _extract_sowcr_ids(query)
    if sowcr_ids:
        result["sowcr_id"] = sowcr_ids
    return result


def _extract_wbs_elements(query):
    return [match.upper() for match in _WBS_ELEMENT_PATTERN.findall(query)]


def _canonical_feature_name(feature_name, features, feature_aliases):
    canonical = feature_aliases.get(feature_name, feature_name)
    feature_norm = {normalize(feature): feature for feature in features}
    return feature_norm.get(normalize(canonical), canonical)


def _feature_match_candidates(features, feature_aliases):
    feature_norms = {normalize(feature) for feature in features}
    candidates = list(features)
    for alias, canonical in feature_aliases.items():
        if normalize(canonical) in feature_norms and alias not in candidates:
            candidates.append(alias)
    return candidates


def _resolve_project_feature_key(project_name: Optional[str], feature_actions: dict[str, list[str]], feature_aliases: dict[str, str]) -> Optional[str]:
    if not project_name:
        return None
    project_norm = normalize(project_name)
    action_feature_norms = {normalize(feature): feature for feature in feature_actions}
    if project_norm in action_feature_norms:
        return action_feature_norms[project_norm]

    alias_target = feature_aliases.get(project_name.strip())
    if alias_target and normalize(alias_target) in action_feature_norms:
        return action_feature_norms[normalize(alias_target)]

    for alias, canonical in feature_aliases.items():
        if normalize(alias) == project_norm and normalize(canonical) in action_feature_norms:
            return action_feature_norms[normalize(canonical)]
        if normalize(canonical) == project_norm and normalize(alias) in action_feature_norms:
            return action_feature_norms[normalize(alias)]

    for feature_key in feature_actions:
        feature_key_norm = normalize(feature_key)
        if feature_key_norm in project_norm or project_norm in feature_key_norm:
            return feature_key
    return None


def _actions_for_project(project_name: Optional[str], feature_actions: dict[str, list[str]], fallback_actions: list[str], feature_aliases: dict[str, str]) -> list[str]:
    if not feature_actions:
        return fallback_actions
    feature_key = _resolve_project_feature_key(project_name, feature_actions, feature_aliases)
    if feature_key:
        return feature_actions.get(feature_key, [])
    return []


def _add_matched_feature(match_name, confidence, features, feature_aliases, already_matched, matched_features):
    canonical = _canonical_feature_name(match_name, features, feature_aliases)
    if canonical not in already_matched:
        matched_features.append({"matched": canonical, "confidence": confidence})
        already_matched.add(canonical)


def _feature_forms_for_matches(matched_features, feature_aliases):
    forms = []
    for mf in matched_features:
        canonical = mf["matched"]
        forms.append(build_feature_forms(canonical))
        for alias, alias_canonical in feature_aliases.items():
            if normalize(alias_canonical) == normalize(canonical):
                forms.append(build_feature_forms(alias))
    return forms


def _resolve_feature_conf(token_lower, feature_conf, cfg, feature_aliases):
    if token_lower in feature_conf:
        return feature_conf[token_lower]
    token_norm = normalize(token_lower)
    for feat_key, conf in feature_conf.items():
        if normalize(feat_key) == token_norm:
            return conf
    for alias, canonical in feature_aliases.items():
        if normalize(alias) == token_norm:
            canonical_norm = normalize(canonical)
            for feat_key, conf in feature_conf.items():
                if normalize(feat_key) == canonical_norm:
                    return conf
    return cfg.get("min_score_feature_in_query", 0.5)


def _tag_single_entry(tag, token_lower, feature_conf, action_conf, extra_item_conf, cfg, feature_aliases):
    entries: list = []
    if tag == "feature":
        conf = _resolve_feature_conf(token_lower, feature_conf, cfg, feature_aliases)
        entries.append({"value": "feature", "confidence": round(conf, 4)})
    elif tag == "action":
        conf = action_conf.get(token_lower, cfg.get("min_score_action", 0.75))
        entries.append({"value": "action", "confidence": round(conf, 4)})
    else:
        entries.append(tag)
    for cat_name, mconf in extra_item_conf.get(token_lower, []):
        cat_entry = {"value": cat_name.lower(), "confidence": round(mconf, 4)}
        if cat_entry not in entries:
            entries.append(cat_entry)
    return entries


def _strip_lower_priority_tags(entries):
    has_extra = any(isinstance(e, dict) and e.get("value") not in ("feature", "action") for e in entries)
    if not has_extra:
        return entries
    return [e for e in entries if e not in ("noise", "stopword") and not (isinstance(e, dict) and e.get("value") == "action")]


def _should_remove_tag(tag):
    return tag in ("noise", "stopword") or (isinstance(tag, dict) and tag.get("value") == "action")


def _clean_existing_tokens(word_tags, tokens):
    for token in tokens:
        if token not in word_tags:
            continue
        word_tags[token] = [e for e in word_tags[token] if not _should_remove_tag(e)]
        if not word_tags[token]:
            del word_tags[token]


def _add_phrase_tag(word_tags, phrase, category, confidence):
    cat_entry = {"value": category.lower(), "confidence": round(confidence, 4)}
    word_tags.setdefault(phrase, [])
    if cat_entry not in word_tags[phrase]:
        word_tags[phrase].append(cat_entry)


def _apply_multiword_extra_tags(word_tags, matched_extra):
    for cat_name, items in matched_extra.items():
        for item_name, mconf in items:
            item_toks = wordtagging_utils.tok(item_name)
            if len(item_toks) <= 1:
                continue
            _clean_existing_tokens(word_tags, item_toks)
            _add_phrase_tag(word_tags, item_name, cat_name, mconf)


def _build_word_tags(tagged, matched_features, matched_actions, matched_extra, detected_ids, detected_wbs_elements, cfg, feature_aliases):
    feature_conf = {mf["matched"].lower(): mf["confidence"] for mf in matched_features}
    action_conf = {act.lower(): conf for act, conf in matched_actions}
    extra_item_conf: dict[str, list[tuple[str, float]]] = {}
    for cat_name, items in matched_extra.items():
        for item_name, conf in items:
            extra_item_conf.setdefault(item_name.lower(), []).append((cat_name, conf))
    all_id_values_lower = {v.lower() for vals in detected_ids.values() for v in vals}
    all_id_values_lower.update(v.lower() for v in detected_wbs_elements)
    word_tags: dict[str, list] = {}
    for entry in tagged:
        token = entry["token"]
        token_lower = token.lower()
        if any(token_lower in id_val or id_val in token_lower for id_val in all_id_values_lower):
            continue
        entries = _tag_single_entry(entry["tag"], token_lower, feature_conf, action_conf, extra_item_conf, cfg, feature_aliases)
        word_tags[token] = _strip_lower_priority_tags(entries)
    for id_type, id_values in detected_ids.items():
        tag_label = _ID_TYPE_TO_WORD_TAG.get(id_type, id_type)
        for id_value in id_values:
            word_tags[id_value] = [tag_label]
    for wbs_element in detected_wbs_elements:
        word_tags[wbs_element] = [{"value": "wbs_element", "confidence": 1.0}]
    _apply_multiword_extra_tags(word_tags, matched_extra)
    return word_tags


def _matches_known_category(segment, actions, extra_categories, cfg):
    segment_toks = wordtagging_utils.tok(segment)
    if actions and fuzzy_match(segment_toks, actions, cfg["min_score_action"], cfg):
        return True
    return any(
        _match_category(segment, items, cfg, _is_exact_only_extra_category(cat_name))
        for cat_name, items in extra_categories.items()
    )


def _process_quoted_segments(all_quoted_segments, features, actions, extra_categories, feature_aliases, cfg, feature_vocab_set, feature_vocab_list, already_matched, matched_features, search_values):
    feature_candidates = _feature_match_candidates(features, feature_aliases)
    for segment in all_quoted_segments:
        if _extract_all_ids(segment):
            continue
        query_feat = wordtagging_utils.tok(segment)
        query_feat = wordtagging_utils.rejoin(query_feat, feature_vocab_set, feature_vocab_list, cfg)
        res = fuzzy_match(query_feat, feature_candidates, cfg["min_score_feature_in_quotes"], cfg)
        if res:
            _add_matched_feature(res[0], res[1], features, feature_aliases, already_matched, matched_features)
            continue
        if _matches_known_category(segment, actions, extra_categories, cfg):
            continue
        search_values.append(segment)


def _extract_ids_from_quoted(all_quoted_segments, detected_ids):
    for segment in all_quoted_segments:
        for id_type, id_vals in _extract_all_ids(segment).items():
            for v in id_vals:
                if v not in detected_ids.get(id_type, []):
                    detected_ids.setdefault(id_type, []).append(v)


def _is_exact_only_extra_category(cat_name):
    return cat_name.strip().lower() in {"company code", "master"}


def _is_vendor_category(cat_name):
    return cat_name.strip().lower() == "vendorname"


def _process_extra_categories(clean_query, extra_categories, cfg):
    matched_extra = {}
    for cat_name, items in extra_categories.items():
        exact_hits = _match_exact_extra_items(clean_query, items)
        if _is_vendor_category(cat_name):
            fuzzy_hits = _match_vendor_names(clean_query, items, cfg)
        else:
            fuzzy_hits = _match_category(clean_query, items, cfg, _is_exact_only_extra_category(cat_name))
        merged_hits = _merge_extra_hits(exact_hits, fuzzy_hits)
        if merged_hits:
            matched_extra[cat_name] = merged_hits
    return matched_extra


def _vendor_tokens(text):
    return [
        token
        for token in wordtagging_utils.tok(text)
    ]


def _vendor_token_score(query_token, vendor_token):
    if query_token == vendor_token:
        return 1.0
    if any(ch.isdigit() for ch in query_token):
        return 0.0
    if vendor_token.startswith(query_token) or query_token.startswith(vendor_token):
        return 0.92
    return SequenceMatcher(None, query_token, vendor_token).ratio()


def _vendor_match_score(query_tokens, vendor_name):
    vendor_tokens = _vendor_tokens(vendor_name)
    if not query_tokens or not vendor_tokens:
        return 0.0

    query_scores = [max(_vendor_token_score(qt, vt) for vt in vendor_tokens) for qt in query_tokens]
    strong_query_scores = [score for score in query_scores if score >= 0.65]
    if len(strong_query_scores) != len(query_tokens):
        return 0.0

    vendor_scores = [max(_vendor_token_score(qt, vt) for qt in query_tokens) for vt in vendor_tokens]
    query_coverage = len(strong_query_scores) / len(query_tokens)
    vendor_coverage = sum(1 for score in vendor_scores if score >= 0.65) / len(vendor_tokens)
    avg_score = sum(strong_query_scores) / len(strong_query_scores)
    return (avg_score * 0.55) + (query_coverage * 0.25) + (vendor_coverage * 0.20)


def _match_vendor_names(clean_query, vendor_names, cfg):
    threshold = cfg.get("min_score_vendor_name", 0.65)
    query_tokens = _vendor_tokens(clean_query)
    matches = []
    for vendor_name in vendor_names:
        score = _vendor_match_score(query_tokens, vendor_name)
        if score >= threshold:
            matches.append((vendor_name, round(min(score, 1.0), 4)))
    return sorted(matches, key=lambda item: (-item[1], item[0].lower()))


def _match_exact_extra_items(clean_query, items):
    matches = []
    for item in items:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(item) + r"(?![A-Za-z0-9])"
        if re.search(pattern, clean_query, re.IGNORECASE):
            matches.append((item, 1.0))
    return matches


def _merge_extra_hits(exact_hits, fuzzy_hits):
    if exact_hits:
        exact_norms = {normalize(item) for item, _ in exact_hits}
        return [(item, conf) for item, conf in exact_hits if normalize(item) in exact_norms]

    seen = set()
    merged = []
    for item, conf in fuzzy_hits:
        item_norm = normalize(item)
        if item_norm in seen:
            continue
        seen.add(item_norm)
        merged.append((item, conf))
    return merged


def _match_features_from_text(query_toks, features, feature_aliases, cfg, feature_vocab_set, feature_vocab_list, already_matched, matched_features):
    feature_candidates = _feature_match_candidates(features, feature_aliases)
    res = fuzzy_match(wordtagging_utils.rejoin(query_toks, feature_vocab_set, feature_vocab_list, cfg), feature_candidates, cfg["min_score_feature_in_query"], cfg)
    if res:
        _add_matched_feature(res[0], res[1], features, feature_aliases, already_matched, matched_features)


def _build_id_tok_set(detected_ids):
    id_toks: set[str] = set()
    for id_vals in detected_ids.values():
        for id_val in id_vals:
            toks = [t.lower() for t in wordtagging_utils.tok(id_val)]
            id_toks.update(toks)
            id_toks.add("".join(toks))
            id_toks.update(toks[idx] + toks[idx + 1] for idx in range(len(toks) - 1))
    return id_toks


def _build_pre_extra_toks(clean_query, extra_categories, cfg):
    return {
        t.lower()
        for cat_name, items in extra_categories.items()
        for item_name, _ in _match_category(clean_query, items, cfg, _is_exact_only_extra_category(cat_name))
        for t in wordtagging_utils.tok(item_name)
    }


def _apply_signoff_logic(clean_query, detected_ids, matched_features):
    if _SIGN_OFF_PATTERN.search(clean_query) and "sowjd_id" in detected_ids:
        for i, mf in enumerate(matched_features):
            if mf["matched"] == SOW_JD_LITERAL:
                matched_features.pop(i)
                break
        if not any(mf["matched"] == SIGN_OFF_LITERAL for mf in matched_features):
            matched_features.insert(0, {"matched": SIGN_OFF_LITERAL, "confidence": 1.0})


def _build_extra_toks_set(matched_extra):
    return {t.lower() for items in matched_extra.values() for item_name, _ in items for t in wordtagging_utils.tok(item_name)}


def _match_actions(query_toks_no_extra, actions, cfg, action_vocab_set, action_vocab_list, matched_features):
    all_feat_toks = list({t for mf in matched_features for t in wordtagging_utils.tok(mf["matched"])})
    # FIX: also add normalized/concatenated form of each feature
    # so "sowjd" in query boosts "Create SOWJD" over "Create SRN"
    for mf in matched_features:
        all_feat_toks.append(normalize(mf["matched"]))
    all_feat_toks = list(set(all_feat_toks))

    query_act_aug = (
        list(set(wordtagging_utils.rejoin(query_toks_no_extra, action_vocab_set, action_vocab_list, cfg) + all_feat_toks))
        if all_feat_toks
        else wordtagging_utils.rejoin(query_toks_no_extra, action_vocab_set, action_vocab_list, cfg)
    )
    seen_norm: dict = {}
    for act, score in all_fuzzy_matches(query_act_aug, actions, cfg["min_score_action"], cfg, all_feat_toks or None):
        norm_key = act.lower().strip()
        if norm_key not in seen_norm or score > seen_norm[norm_key][1]:
            seen_norm[norm_key] = (act, score)
    result = sorted(seen_norm.values(), key=lambda x: -x[1])
    exact = [act for act, conf in result if conf >= cfg["min_score_exact_match"]]
    if exact:
        result = [(act, conf) for act, conf in result if conf >= cfg["min_score_exact_match"]]
    return result


def _build_id_summary(detected_ids, clean_query):
    id_summary = {key: list(values) for key, values in _EMPTY_IDS.items()}
    for id_type, id_values in detected_ids.items():
        summary_key = _ID_TYPE_TO_SUMMARY_KEY.get(id_type)
        if summary_key:
            existing = id_summary.get(summary_key, [])
            for v in id_values:
                if v not in existing:
                    existing.append(v)
            id_summary[summary_key] = existing
    if _SIGN_OFF_PATTERN.search(clean_query) and "sowjd_id" in detected_ids:
        id_summary["sign_off_number"] = [f"{v}_%" for v in detected_ids["sowjd_id"]]
    return id_summary


def _canonical_extra_lookup(matched_extra):
    return {
        (cat_name.lower(), normalize(item_name)): item_name
        for cat_name, items in matched_extra.items()
        for item_name, _ in items
    }


def _append_unique(values, value):
    if value not in values:
        values.append(value)


def _build_workflow_tags(matched_features, matched_actions, matched_extra, word_tags):
    workflow_tags: dict = {
        "feature": [mf["matched"] for mf in matched_features],
        "action": [act for act, _ in matched_actions],
        "master":[]
    }
    extra_lookup = _canonical_extra_lookup(matched_extra)
    for token, entries in word_tags.items():
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            category = entry.get("value")
            if category != "master":
                continue
            canonical_value = extra_lookup.get((category.lower(), normalize(token)), token)
            _append_unique(workflow_tags["master"], canonical_value)
    return workflow_tags


def _build_extra_parameters(word_tags, matched_extra):
    parameters = {}
    extra_lookup = _canonical_extra_lookup(matched_extra)
    for token, entries in word_tags.items():
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            category = entry.get("value")
            if not category or category in {"feature", "action", "master"}:
                continue
            key = category.lower().replace(" ", "_")
            parameters.setdefault(key, [])
            canonical_value = extra_lookup.get((category.lower(), normalize(token)), token)
            _append_unique(parameters[key], canonical_value)
    return parameters


class TaggedEntriesBuilder:
    def __init__(self, cfg, all_vocab_set, all_vocab_list, feature_vocab_set, feature_vocab_list, feature_aliases):
        self.cfg = cfg
        self.all_vocab_set = all_vocab_set
        self.all_vocab_list = all_vocab_list
        self.feature_vocab_set = feature_vocab_set
        self.feature_vocab_list = feature_vocab_list
        self.feature_aliases = feature_aliases

    def build(self, clean_query, all_quoted_segments, features, matched_features, matched_actions, matched_extra, detected_emails, detected_user_ids, detected_ids, stopwords, search_val_toks):
        query_toks = wordtagging_utils.tok(clean_query)
        all_action_toks, all_action_tok_lists, fuzzy_action_words = build_action_sets(matched_actions, query_toks, self.cfg)
        quoted_feature_toks = self._get_quoted_feature_toks(all_quoted_segments, features)
        id_tok_set = _build_id_tok_set(detected_ids)
        tagged: list[dict] = []
        parts = re.split(r'["\u201c\u201d\u2018\u2019\']+', clean_query)
        seg_idx = 0
        for part_idx, part in enumerate(parts):
            is_outside_quotes = part_idx % 2 == 0
            if is_outside_quotes and part.strip():
                self._process_part(part, id_tok_set, features, matched_features, all_action_toks, all_action_tok_lists, fuzzy_action_words, quoted_feature_toks, stopwords, search_val_toks, tagged)
            if is_outside_quotes and part_idx < len(parts) - 1 and seg_idx < len(all_quoted_segments):
                self._process_segment(all_quoted_segments[seg_idx], features, matched_features, matched_actions, matched_extra, tagged)
                seg_idx += 1
        for email in detected_emails:
            tagged.append({"token": email, "tag": "email"})
        for uid in detected_user_ids:
            tagged.append({"token": uid, "tag": "ntid"})
        return tagged

    def _get_quoted_feature_toks(self, all_quoted_segments, features):
        quoted_feature_toks: set[str] = set()
        feature_candidates = _feature_match_candidates(features, self.feature_aliases)
        for seg in all_quoted_segments:
            if fuzzy_match(wordtagging_utils.rejoin(wordtagging_utils.tok(seg), self.feature_vocab_set, self.feature_vocab_list, self.cfg), feature_candidates, self.cfg["min_score_feature_in_quotes"], self.cfg):
                quoted_feature_toks.update(wordtagging_utils.tok(seg))
        return quoted_feature_toks

    def _process_part(self, part, id_tok_set, features, matched_features, all_action_toks, all_action_tok_lists, fuzzy_action_words, quoted_feature_toks, stopwords, search_val_toks, tagged):
        raw_toks = [t for t in wordtagging_utils.tok(part) if t.lower() not in id_tok_set]
        part_toks = wordtagging_utils.rejoin(raw_toks, self.all_vocab_set, self.all_vocab_list, self.cfg)
        all_feature_forms = _feature_forms_for_matches(matched_features, self.feature_aliases)
        all_known_feature_forms = [build_feature_forms(f) for f in _feature_match_candidates(features, self.feature_aliases)]
        span_tagged = tag_span(part_toks, all_feature_forms, all_action_tok_lists, all_action_toks, fuzzy_action_words, search_val_toks, stopwords, self.cfg, all_known_feature_forms)
        for entry in span_tagged:
            if entry["token"].lower() not in quoted_feature_toks:
                tagged.append(entry)

    def _process_segment(self, seg, features, matched_features, matched_actions, matched_extra, tagged):
        seg_id_map = _extract_all_ids(seg)
        if seg_id_map:
            first_type = next(iter(seg_id_map))
            tagged.append({"token": seg, "tag": _ID_TYPE_TO_WORD_TAG.get(first_type, first_type)})
        elif any(normalize(seg) == normalize(mf["matched"]) for mf in matched_features):
            tagged.append({"token": seg, "tag": "feature"})
        elif any(normalize(seg) == normalize(act) for act, _ in matched_actions):
            tagged.append({"token": seg, "tag": "action"})
        elif any(normalize(seg) == normalize(item_name) for items in matched_extra.values() for item_name, _ in items):
            tagged.append({"token": seg, "tag": "noise"})
        else:
            tagged.append({"token": seg, "tag": "search_value"})


def word_tagging_agent(
    query: str,
    filepath: str,
    user_id_pattern: Optional[str] = None,
    project_name: Optional[str] = None,
    features: Optional[str] = None,
    config_path: str = "orchestration/word_tagging_agent/wordtagging_thresholds.json",
    feature_aliases_path: str = "orchestration/word_tagging_agent/feature_aliases.json",
    feature_action_path: str = "orchestration/word_tagging_agent/feature_action.json",
) -> dict:
    cfg = load_config(config_path)
    feature_aliases = load_feature_aliases(feature_aliases_path)
    fallback_actions, feature_items, extra_categories = load_data(filepath)
    feature_actions = load_feature_actions(feature_action_path)
    selected_feature = project_name or features or os.getenv("PROJECT_NAME") or os.getenv("project_name")
    actions = _actions_for_project(selected_feature, feature_actions, fallback_actions, feature_aliases)

    action_vocab_set, action_vocab_list = wordtagging_utils.build_vocab(actions)
    feature_vocab_set, feature_vocab_list = wordtagging_utils.build_vocab(feature_items)
    extra_vocab_set: set[str] = set()
    for items in extra_categories.values():
        vs, _ = wordtagging_utils.build_vocab(items)
        extra_vocab_set.update(vs)
    all_vocab_set = action_vocab_set | feature_vocab_set | extra_vocab_set
    all_vocab_list = sorted(all_vocab_set)

    detected_emails = wordtagging_utils.extract_emails(query)
    detected_user_ids = wordtagging_utils.extract_user_ids(query, user_id_pattern)
    all_quoted_segments = wordtagging_utils.extract_all_quoted(query)

    clean_query = query
    for item in detected_emails + detected_user_ids:
        clean_query = clean_query.replace(item, " ")
    clean_query = " ".join(clean_query.split())

    query_toks = wordtagging_utils.tok(clean_query)
    query_toks = wordtagging_utils.rejoin(query_toks, all_vocab_set, all_vocab_list, cfg)
    query_toks = sum(
        (wordtagging_utils.split_concat(t, all_vocab_set, all_vocab_list, cfg)
         if wordtagging_utils.should_split(t, all_vocab_set, all_vocab_list, cfg) else [t]
         for t in query_toks), [],
    )

    matched_features: list[dict] = []
    search_values: list[str] = []
    already_matched: set[str] = set()

    detected_ids: dict[str, list[str]] = _extract_all_ids(clean_query)
    _extract_ids_from_quoted(all_quoted_segments, detected_ids)
    detected_wbs_elements = _extract_wbs_elements(clean_query)

    _process_quoted_segments(all_quoted_segments, feature_items, actions, extra_categories, feature_aliases, cfg, feature_vocab_set, feature_vocab_list, already_matched, matched_features, search_values)

    id_tok_set = _build_id_tok_set(detected_ids)
    query_toks_no_id = [t for t in query_toks if t.lower() not in id_tok_set]
    pre_extra_toks = _build_pre_extra_toks(clean_query, extra_categories, cfg)
    query_toks_no_id_no_extra = [t for t in query_toks_no_id if t.lower() not in pre_extra_toks]

    # Project context scopes actions only; explicit feature mentions in the query are still tagged.
    _match_features_from_text(query_toks_no_id_no_extra, feature_items, feature_aliases, cfg, feature_vocab_set, feature_vocab_list, already_matched, matched_features)
    _apply_signoff_logic(clean_query, detected_ids, matched_features)

    matched_extra = _process_extra_categories(clean_query, extra_categories, cfg)
    extra_toks_set = _build_extra_toks_set(matched_extra)
    query_toks_no_extra = [t for t in query_toks if t.lower() not in extra_toks_set]

    matched_actions = _match_actions(query_toks_no_extra, actions, cfg, action_vocab_set, action_vocab_list, matched_features)

    stopwords = wordtagging_utils.get_stopwords()
    search_val_toks: set[str] = set()
    for sv in search_values:
        search_val_toks.update(wordtagging_utils.tok(sv))

    builder = TaggedEntriesBuilder(cfg, all_vocab_set, all_vocab_list, feature_vocab_set, feature_vocab_list, feature_aliases)
    tagged = builder.build(clean_query, all_quoted_segments, feature_items, matched_features, matched_actions, matched_extra, detected_emails, detected_user_ids, detected_ids, stopwords, search_val_toks)

    id_summary = _build_id_summary(detected_ids, clean_query)
    word_tags = _build_word_tags(tagged, matched_features, matched_actions, matched_extra, detected_ids, detected_wbs_elements, cfg, feature_aliases)
    workflow_tags = _build_workflow_tags(matched_features, matched_actions, matched_extra, word_tags)
    extra_parameters = _build_extra_parameters(word_tags, matched_extra)
    parameters = {
        **extra_parameters,
        "ntid": detected_user_ids if detected_user_ids else [],
        **id_summary,
    }
    parameters.setdefault("wbs_element", [])

    return {
        "summary": {
            "query": [query],
            "workflow_tags": workflow_tags,
            "parameters": parameters,
            "unclassified": {
                "search_value": search_values if search_values else [],
                "question_type": [],
                "emails": detected_emails if detected_emails else [],
            },
        },
        "word_tags": word_tags,
    }
