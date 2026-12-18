"""Deterministic, verifiable multi-skill reward functions for DPO v2 filtering and GRPO.

Designed for Mini Kimi K3 EN+ZH multi-turn post-training without a small-model
learned Reward Model (avoiding reward hacking on 75.5M active capacity):
1. Clean EOS termination (including SFT ``\\n + EOS`` alignment).
2. Anti-repetition & anti-copy-paste (4-gram diversity, repeated lines/chars,
   and explicit penalty for copying the previous assistant turn verbatim).
3. Language consistency (prevents mixed-script leakage on Chinese/English turns).
4. Verifiable instruction constraints: exact list counts ("3种"/"3 ideas"),
   step counts ("2步"/"2 steps"), sentence limits ("一句话"/"两句话"/"one sentence"),
   concise/no-explanation rules ("不要额外解释"/"只写名称"), and Python code
   AST syntax + requested function/print checks.
"""

from __future__ import annotations

import ast
from collections import Counter
import re
from typing import Dict, List, Optional, Sequence, Tuple

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
CHAR_RUN_RE = re.compile(r"([^\s\W_])\1{11,}")
NUMBERED_ITEM_RE = re.compile(r"(?m)^\s*(?:\d{1,2}[\.\)、\):]|[-*•])\s+\S")
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", re.IGNORECASE)

ZH_NUM_MAP = {
    "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

# Patterns extracting requested list / step / sentence counts from the latest user prompt
LIST_COUNT_ZH_RE = re.compile(r"(?:列出|举出|提供|给出|推荐|写出|列举)[^\n。！？]{0,8}?([1-9]\d?|[一两二三四五六七八九十])[种个条项点名款道首]")
LIST_COUNT_EN_RE = re.compile(r"\b(?:give(?:\s+me)?|list|provide|name|suggest|write)\s+([1-9]\d?)\s+(?:\w+\s+){0,3}(?:ideas?|items?|examples?|ways?|tips?|steps?|things?|options?|reasons?|vegetables?|foods?|facts?)\b", re.IGNORECASE)
STEP_COUNT_ZH_RE = re.compile(r"(?:分|用|分为|分成)\s*([1-9]|[一两二三四五六])\s*步")
STEP_COUNT_EN_RE = re.compile(r"\bin\s+([1-9])\s+steps?\b", re.IGNORECASE)
SENT_COUNT_ZH_RE = re.compile(r"([一两二三123])\s*句话")
SENT_COUNT_EN_RE = re.compile(r"\bin\s+(one|two|three|1|2|3)\s+sentences?\b", re.IGNORECASE)
NO_EXTRA_RE = re.compile(r"(?:不要额外解释|只写名称|仅写名称|无需解释|简短|只需回答|only the names?|no explanation|briefly|concise)", re.IGNORECASE)
TRANSLATE_TO_EN_RE = re.compile(r"(?:翻译成英文|译成英文|translate.{0,20}english|英文翻译)", re.IGNORECASE)
TRANSLATE_TO_ZH_RE = re.compile(r"(?:翻译成中文|译成中文|translate.{0,20}chinese)", re.IGNORECASE)
PYTHON_PROMPT_RE = re.compile(r"\b(?:python|def\s+\w+|for-?loop|list comprehension)\b", re.IGNORECASE)
FUNC_NAME_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_]*)\s*\([^)]*\)`|function\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?", re.IGNORECASE)
PRINT_REQ_RE = re.compile(r"\bprints?\b|打印", re.IGNORECASE)
EDIT_FOLLOWUP_RE = re.compile(r"(?:改写|修改|重写|调整|润色|rewrite|modify|revise|change|update|make it)", re.IGNORECASE)


def _parse_count(raw: str) -> Optional[int]:
    raw = raw.strip().lower()
    en_map = {"one": 1, "two": 2, "three": 3}
    if raw in en_map:
        return en_map[raw]
    if raw in ZH_NUM_MAP:
        return ZH_NUM_MAP[raw]
    if raw.isdigit():
        return int(raw)
    return None


def _tokens_for_ngrams(text: str) -> List[str]:
    return re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", text.lower())


def ngram_repetition_ratio(text: str, n: int = 4) -> float:
    """Return fraction of n-grams that are repeats (0.0 = all unique, 1.0 = total loop)."""
    toks = _tokens_for_ngrams(text)
    if len(toks) < n + 4:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    unique = len(set(grams))
    return max(0.0, 1.0 - unique / len(grams))


def max_repeated_line_count(text: str) -> int:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    if not lines:
        return 0
    return Counter(lines).most_common(1)[0][1]


def phrase_copy_overlap(text: str, prev_assistant: str, n: int = 5) -> float:
    """Fraction of 5-grams in ``text`` copied verbatim from ``prev_assistant``."""
    if not prev_assistant:
        return 0.0
    t1 = _tokens_for_ngrams(text)
    t2 = _tokens_for_ngrams(prev_assistant)
    if len(t1) < n or len(t2) < n:
        return 0.0
    g1 = [tuple(t1[i:i + n]) for i in range(len(t1) - n + 1)]
    g2 = set(tuple(t2[i:i + n]) for i in range(len(t2) - n + 1))
    hits = sum(1 for g in g1 if g in g2)
    return hits / max(1, len(g1))


def has_severe_repetition(text: str) -> bool:
    if CHAR_RUN_RE.search(text):
        return True
    if max_repeated_line_count(text) >= 4:
        return True
    if ngram_repetition_ratio(text, n=4) >= 0.42:
        return True
    return False


def count_sentences(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    parts = [p.strip() for p in re.split(r"[。！？!?\.]+(?:\s+|$)|\n+", cleaned) if p.strip()]
    return len(parts)


def extract_prompt_constraints(user_prompt: str, prev_assistant: str = "") -> dict:
    """Parse verifiable constraints directly from the latest user prompt."""
    cjk_n = len(CJK_RE.findall(user_prompt))
    latin_n = len(LATIN_WORD_RE.findall(user_prompt))
    if TRANSLATE_TO_EN_RE.search(user_prompt):
        expected_lang = "en"
    elif TRANSLATE_TO_ZH_RE.search(user_prompt):
        expected_lang = "zh"
    elif cjk_n >= 4:
        expected_lang = "zh"
    elif latin_n >= 3:
        expected_lang = "en"
    else:
        expected_lang = "any"

    req_list = None
    m = LIST_COUNT_ZH_RE.search(user_prompt) or LIST_COUNT_EN_RE.search(user_prompt)
    if m:
        req_list = _parse_count(m.group(1))

    req_steps = None
    m = STEP_COUNT_ZH_RE.search(user_prompt) or STEP_COUNT_EN_RE.search(user_prompt)
    if m:
        req_steps = _parse_count(m.group(1))

    req_sents = None
    m = SENT_COUNT_ZH_RE.search(user_prompt) or SENT_COUNT_EN_RE.search(user_prompt)
    if m:
        req_sents = _parse_count(m.group(1))

    is_concise = bool(NO_EXTRA_RE.search(user_prompt))
    is_python = bool(PYTHON_PROMPT_RE.search(user_prompt))
    req_func = None
    if is_python:
        mf = FUNC_NAME_RE.search(user_prompt)
        if mf:
            req_func = mf.group(1) or mf.group(2)
    req_print = bool(is_python and PRINT_REQ_RE.search(user_prompt))
    is_edit = bool(prev_assistant and EDIT_FOLLOWUP_RE.search(user_prompt))

    return {
        "expected_lang": expected_lang,
        "req_list_count": req_list,
        "req_step_count": req_steps,
        "req_sentence_count": req_sents,
        "is_concise": is_concise,
        "is_python": is_python,
        "req_func_name": req_func,
        "req_print": req_print,
        "is_edit_followup": is_edit,
    }


def _content_units(text: str) -> set:
    """Extract lightweight topical units (CJK bigrams + Latin/numeric words >=3 chars)."""
    units = set()
    for w in re.findall(r"[a-z0-9_]{3,}", text.lower()):
        if w not in {
            "the", "and", "for", "that", "this", "with", "from", "are", "you", "your",
            "have", "can", "will", "not", "but", "was", "were", "has", "had", "into",
            "about", "more", "some", "also", "just", "like", "very", "here", "there",
        }:
            units.add(w)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    for run in cjk_runs:
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in {"可以", "一个", "我们", "你们", "他们", "这个", "那个", "如果", "因为", "所以", "但是", "以及", "或者", "没有", "不是", "非常", "进行", "通过", "使用", "问题", "回答"}:
                units.add(bg)
    return units


def score_response(
    response_text: str,
    user_prompt: str,
    hit_eos: bool,
    prev_assistant: str = "",
    reference_len_chars: Optional[int] = None,
    reference_text: str = "",
) -> Tuple[float, Dict[str, float]]:
    """Compute bounded deterministic composite reward in ``[-1.5, +1.5]`` and breakdown.

    Components:
    - ``r_eos``: clean termination vs truncation/empty
    - ``r_norep``: 4-gram diversity, zero line/char loops, no verbatim copy of prior turn / user prompt
    - ``r_lang``: prompt-matched language purity (catches ZH->EN garbage leakage)
    - ``r_constraint``: exact verifiable list/step/sentence/brevity/Python AST checks + length band
    - ``r_rel``: anti-collapse topical overlap against audited reference answer (when provided)
    """
    text = response_text.strip()
    if not text:
        return -1.2, {
            "r_eos": -0.5, "r_norep": -0.5, "r_lang": -0.2, "r_constraint": 0.0, "r_rel": 0.0,
            "rep_ratio": 1.0, "copy_overlap": 0.0, "constraint_hit": 0.0, "has_constraint": 0.0,
        }

    # 1. EOS termination reward
    r_eos = 0.30 if hit_eos else -0.45

    # 2. Anti-repetition & anti-verbatim-copy reward
    rep_ratio = ngram_repetition_ratio(text, n=4)
    max_line_rep = max_repeated_line_count(text)
    char_run = bool(CHAR_RUN_RE.search(text))
    copy_ov = phrase_copy_overlap(text, prev_assistant, n=5) if prev_assistant else 0.0
    prompt_echo = phrase_copy_overlap(text, user_prompt, n=5) if len(user_prompt) >= 24 else 0.0

    if char_run or max_line_rep >= 4 or rep_ratio >= 0.42:
        r_norep = -0.55
    elif rep_ratio >= 0.25 or max_line_rep >= 3:
        r_norep = -0.20
    else:
        r_norep = 0.25

    constraints = extract_prompt_constraints(user_prompt, prev_assistant=prev_assistant)
    if prev_assistant:
        # Strongly penalize copying the previous assistant turn verbatim, especially on edit follow-ups
        if constraints["is_edit_followup"] and copy_ov >= 0.65:
            r_norep -= 0.50
        elif copy_ov >= 0.80:
            r_norep -= 0.35
    if prompt_echo >= 0.70 and len(text) <= max(60, int(len(user_prompt) * 1.4)):
        r_norep -= 0.35

    # 3. Language consistency reward
    cjk_n = len(CJK_RE.findall(text))
    latin_words = LATIN_WORD_RE.findall(text)
    r_lang = 0.10
    if constraints["expected_lang"] == "zh":
        if cjk_n < 2:
            r_lang = -0.35
        elif not constraints["is_python"] and len(latin_words) > max(6, cjk_n // 5):
            # Penalize stray English word injection inside pure Chinese responses
            r_lang = -0.20
        else:
            r_lang = 0.15
    elif constraints["expected_lang"] == "en":
        if len(latin_words) < 2 and not constraints["is_python"]:
            r_lang = -0.25
        elif cjk_n > 6:
            r_lang = -0.20
        else:
            r_lang = 0.15

    # 4. Verifiable task & constraint accuracy
    r_con = 0.0
    checks = 0
    passed = 0

    if constraints["req_list_count"] is not None:
        checks += 1
        target_n = constraints["req_list_count"]
        items = NUMBERED_ITEM_RE.findall(text)
        n_items = len(items)
        if n_items == target_n:
            r_con += 0.45
            passed += 1
        elif n_items > target_n:
            # Penalize runaway list over-generation (e.g. listing 10 when asked for 3)
            r_con -= min(0.45, 0.12 * (n_items - target_n))
        elif n_items == 0:
            r_con -= 0.25
        else:
            r_con -= 0.15

    if constraints["req_step_count"] is not None:
        checks += 1
        target_s = constraints["req_step_count"]
        items = NUMBERED_ITEM_RE.findall(text)
        n_items = len(items)
        if n_items == target_s:
            r_con += 0.40
            passed += 1
        elif n_items > target_s:
            r_con -= min(0.40, 0.12 * (n_items - target_s))
        else:
            r_con -= 0.15

    if constraints["req_sentence_count"] is not None:
        checks += 1
        target_sent = constraints["req_sentence_count"]
        n_sent = count_sentences(text)
        if n_sent <= target_sent and n_sent >= 1:
            r_con += 0.35
            passed += 1
        elif n_sent > target_sent + 1:
            r_con -= min(0.35, 0.08 * (n_sent - target_sent))

    if constraints["is_concise"]:
        checks += 1
        # Concise / no-extra-explanation prompt should stay compact
        cap_chars = 160 if constraints["expected_lang"] == "zh" else 420
        if reference_len_chars is not None:
            cap_chars = max(80, int(reference_len_chars * 1.6))
        if len(text) <= cap_chars:
            r_con += 0.25
            passed += 1
        else:
            r_con -= min(0.35, 0.15 * (len(text) / max(1, cap_chars) - 1.0))

    if constraints["is_python"]:
        blocks = CODE_BLOCK_RE.findall(text)
        if blocks:
            checks += 1
            valid_ast = None
            for blk in blocks:
                try:
                    valid_ast = ast.parse(blk)
                    break
                except SyntaxError:
                    continue
            if valid_ast is not None:
                r_con += 0.30
                passed += 1
                if constraints["req_func_name"]:
                    fn_nodes = [n for n in ast.walk(valid_ast) if isinstance(n, ast.FunctionDef) and n.name == constraints["req_func_name"]]
                    if fn_nodes:
                        r_con += 0.15
                        if constraints["req_print"]:
                            # Verify print() appears INSIDE the requested function body!
                            has_inner_print = any(
                                isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Name)
                                and call.func.id == "print"
                                for call in ast.walk(fn_nodes[0])
                            )
                            r_con += 0.20 if has_inner_print else -0.15
                    else:
                        r_con -= 0.15
            else:
                r_con -= 0.25

    # Length band regularization when a reference length is available:
    # prevents BOTH verbosity explosion AND ultra-short "好的。/Sure." reward hacking!
    ref_len = reference_len_chars if reference_len_chars is not None else (len(reference_text.strip()) if reference_text else None)
    if ref_len is not None and ref_len >= 20:
        ratio = len(text) / float(ref_len)
        if ratio > 2.2:
            r_con -= min(0.30, 0.12 * (ratio - 2.2))
        if (
            ref_len >= 40
            and not constraints["is_concise"]
            and constraints["req_sentence_count"] is None
            and constraints["req_list_count"] is None
        ):
            if len(text) < max(16, int(ref_len * 0.18)):
                r_con -= 0.45
            elif len(text) < max(28, int(ref_len * 0.30)):
                r_con -= 0.15

    # 5. Anti-collapse topical relevance against audited reference answer
    r_rel = 0.0
    if reference_text:
        ref_units = _content_units(reference_text)
        if len(ref_units) >= 6:
            resp_units = _content_units(text)
            denom = float(min(len(ref_units), 40))
            cov = len(resp_units & ref_units) / max(1.0, denom)
            if cov >= 0.12:
                r_rel = min(0.25, 0.25 * (cov / 0.32))
            elif cov < 0.04:
                r_rel = -0.20

    total = max(-1.5, min(1.5, r_eos + r_norep + r_lang + r_con + r_rel))
    return total, {
        "r_eos": r_eos,
        "r_norep": r_norep,
        "r_lang": r_lang,
        "r_constraint": r_con,
        "r_rel": r_rel,
        "rep_ratio": rep_ratio,
        "copy_overlap": copy_ov,
        "constraint_hit": (passed / checks) if checks > 0 else 0.0,
        "has_constraint": 1.0 if checks > 0 else 0.0,
    }
