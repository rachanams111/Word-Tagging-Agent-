from __future__ import annotations
import re
from difflib import SequenceMatcher
from typing import List, Optional
from orchestration.word_tagging_agent.wordtagging_utils import tok


def normalize(text: str) -> str:
    return re.sub(r"[\s_]+", "", text.lower())


def is_abbrev(token: str, phrase_toks: list[str]) -> bool:
    return len(token) == len(phrase_toks) and all(
        token[i] == phrase_toks[i][0] for i in range(len(token))
    )


def build_feature_forms(matched_feature) -> dict:
    if not matched_feature:
        return {}
    toks = tok(matched_feature)
    return {
        "tokens": toks,
        "joined": "".join(toks),
        "normalized": normalize(matched_feature),
    }


def is_feature_token(token: str, feature_forms: dict, config: dict) -> bool:
    if not feature_forms:
        return False
    token_norm = normalize(token)
    feature_norm = feature_forms["joined"]
    if token_norm == feature_norm:
        return True
    ratio = SequenceMatcher(None, token_norm, feature_norm).ratio()
    return ratio >= config.get("feature_fuzzy_threshold", 0.85)


def match_quality(candidate: str, query_tokens: list[str], config: dict) -> float:
    best = 0.0
    norm_cand = normalize(candidate)

    query_joined = normalize("".join(query_tokens))
    if query_joined == norm_cand:
        return 1.0

    for query_token in query_tokens:
        norm_query = normalize(query_token)
        if norm_cand == norm_query:
            best = max(best, 1.0)
        elif norm_query.startswith(norm_cand):
            best = max(best, 0.95)
        else:
            ratio = SequenceMatcher(None, norm_query, norm_cand).ratio()
            is_abbrev_near_match = (
                len(norm_query) <= 4
                and len(norm_cand) <= 4
                and len(norm_query) == len(norm_cand)
                and sum(a != b for a, b in zip(norm_query, norm_cand)) <= 1
            )
            effective_threshold = 0.60 if is_abbrev_near_match else config["min_fuzzy_char_similarity"]
            if ratio >= effective_threshold:
                best = max(best, ratio)
    return best


def _compute_candidate_score(
    cand: str,
    cand_toks: list[str],
    query_tokens: list[str],
    query_str: str,
    query_joined: str,
    config: dict,
    feat_toks,
    threshold: float,
) -> float:
    """Compute match score for a single candidate."""
    qualities = [
        max(
            match_quality(ct, query_tokens, config),
            1.0 if (feat_toks and is_abbrev(ct, feat_toks)) else 0.0,
        )
        for ct in cand_toks
    ]
    score = sum(qualities) / len(cand_toks) + len(cand_toks) * 0.001

    if query_joined == normalize(cand):
        score = max(score, 1.0)

    if score < threshold:
        whole_match = SequenceMatcher(None, query_str, cand.lower()).ratio()
        score = max(score, whole_match)

    return score


def fuzzy_match(
    query_tokens: list[str],
    candidates: list[str],
    threshold: float,
    config: dict,
    feat_toks=None,
):
    best_match = None
    best_score = 0.0
    query_str = " ".join(query_tokens).lower()
    query_joined = normalize("".join(query_tokens))

    for cand in candidates:
        cand_toks = tok(cand)
        if not cand_toks:
            continue

        score = _compute_candidate_score(
            cand, cand_toks, query_tokens, query_str, query_joined,
            config, feat_toks, threshold,
        )

        if score > best_score:
            best_score = score
            best_match = cand

    if best_score >= threshold:
        return best_match, round(min(best_score, 1.0), 4)
    return None


def all_fuzzy_matches(
    query_tokens: list[str],
    candidates: list[str],
    threshold: float,
    config: dict,
    feat_toks=None,
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    query_joined = normalize("".join(query_tokens))

    for cand in candidates:
        cand_toks = tok(cand)
        if not cand_toks:
            continue
        qualities = [
            max(
                match_quality(ct, query_tokens, config),
                1.0 if (feat_toks and is_abbrev(ct, feat_toks)) else 0.0,
            )
            for ct in cand_toks
        ]
        score = sum(qualities) / len(cand_toks) + len(cand_toks) * 0.001
        cand_norm = normalize(cand)

        if query_joined == cand_norm:
            score = max(score, 1.0)

        for query_token in query_tokens:
            whole_score = SequenceMatcher(None, normalize(query_token), cand_norm).ratio()
            if whole_score > score:
                score = whole_score

        if score >= threshold:
            scored.append((cand, round(min(score, 1.0), 4)))

    return sorted(scored, key=lambda item: -item[1])


def tag_token(
    token: str,
    all_action_toks: set[str],
    fuzzy_action_words: set[str],
    search_val_toks: set[str],
    stopwords: set[str],
    all_feature_forms: list,
    config: dict,
) -> str:
    if any(is_feature_token(token, ff, config) for ff in all_feature_forms):
        return "feature"
    if len(token) == 1 and token not in all_action_toks:
        return "noise"
    if token in all_action_toks or token in fuzzy_action_words:
        return "action"
    if token in search_val_toks:
        return "search_value"
    if token in stopwords:
        return "stopword"
    return "noise"


def _try_match_feature_span(tokens, idx, all_feature_forms, tagged_result):
    for feature_forms in all_feature_forms:
        if not feature_forms:
            continue
        span_len = len(feature_forms["tokens"])
        span = tokens[idx: idx + span_len]
        if span and normalize(" ".join(span)) == feature_forms["joined"]:
            tagged_result.append({"token": " ".join(span), "tag": "feature"})
            return idx + span_len
    return -1


def _try_match_noise_span(tokens, idx, all_feature_forms, all_known_feature_forms, tagged_result):
    if not all_known_feature_forms:
        return -1
    for ff in all_known_feature_forms:
        if not ff or ff in all_feature_forms:
            continue
        span_len = len(ff["tokens"])
        span = tokens[idx: idx + span_len]
        if span and normalize(" ".join(span)) == ff["joined"]:
            tagged_result.append({"token": " ".join(span), "tag": "noise"})
            return idx + span_len
    return -1


def _try_match_action_span(tokens, idx, all_action_tok_lists, tagged_result):
    for act_tok_list in sorted(all_action_tok_lists, key=len, reverse=True):
        if not act_tok_list:
            continue
        span_len = len(act_tok_list)
        act_norm = normalize("".join(act_tok_list))
        matched_end = None
        if tokens[idx: idx + span_len] == act_tok_list:
            matched_end = span_len
        else:
            for end in range(1, min(span_len + 2, len(tokens) - idx + 1)):
                if normalize("".join(tokens[idx: idx + end])) == act_norm:
                    matched_end = end
                    break
        if matched_end is not None:
            tagged_result.append({"token": " ".join(tokens[idx: idx + matched_end]), "tag": "action"})
            return idx + matched_end
    return -1


def tag_span(
    tokens: list[str],
    all_feature_forms: list,
    all_action_tok_lists: List[List[str]],
    all_action_toks: set[str],
    fuzzy_action_words: set[str],
    search_val_toks: set[str],
    stopwords: set[str],
    config: dict,
    all_known_feature_forms: list = None,
) -> list[dict]:
    tagged_result: list[dict] = []
    idx = 0
    while idx < len(tokens):
        new_idx = _try_match_feature_span(tokens, idx, all_feature_forms, tagged_result)
        if new_idx >= 0:
            idx = new_idx
            continue
        new_idx = _try_match_noise_span(tokens, idx, all_feature_forms, all_known_feature_forms, tagged_result)
        if new_idx >= 0:
            idx = new_idx
            continue
        new_idx = _try_match_action_span(tokens, idx, all_action_tok_lists, tagged_result)
        if new_idx >= 0:
            idx = new_idx
            continue
        tagged_result.append({
            "token": tokens[idx],
            "tag": tag_token(tokens[idx], all_action_toks, fuzzy_action_words, search_val_toks, stopwords, all_feature_forms, config),
        })
        idx += 1
    return tagged_result


def build_action_sets(
    matched_actions: list[tuple[str, float]],
    query_tokens: list[str],
    config: dict,
) -> tuple[set[str], List[List[str]], set[str]]:
    all_action_toks: set[str] = set()
    all_action_tok_lists: List[List[str]] = []
    fuzzy_action_words: set[str] = set()
    for act_name, _ in matched_actions:
        act_tok_list = tok(act_name)
        all_action_toks.update(act_tok_list)
        all_action_tok_lists.append(act_tok_list)
        if len(act_tok_list) > 1:
            all_action_toks.add("".join(act_tok_list))
        for query_token in query_tokens:
            if match_quality(query_token, list(act_tok_list), config) >= config["min_score_tag_as_action"]:
                fuzzy_action_words.add(query_token)
            if query_token == "".join(act_tok_list):
                fuzzy_action_words.add(query_token)
    return all_action_toks, all_action_tok_lists, fuzzy_action_words
