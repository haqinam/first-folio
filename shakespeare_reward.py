#!/usr/bin/env python3
"""v5 Deterministic First Folio Verifier:
- 5-gram anti-plagiarism gate against all 154 Shakespeare Sonnets
- Strict CMUdict vowel+coda rhymes blocking identical & shared-root rhymes (rise/arise)
- Multi-pronunciation CMUdict 10-syllable iambic pentameter (11 only for unstressed feminine endings)
- Smooth <0.48 structural gradient; 7/7 rhymes + 14 lines unlocks 0.55..1.00 band + 1609 inverse-freq vocab
- Hard anachronism ban + same-line root-word echo penalty
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pronouncing

WORD_RE = re.compile(r"[A-Za-z']+")
RHYME_PAIRS = [
    (0, 2), (1, 3),      # ABAB
    (4, 6), (5, 7),      # CDCD
    (8, 10), (9, 11),    # EFEF
    (12, 13),            # GG
]

_CORPUS_5GRAMS: set[tuple[str, ...]] | None = None
_RARE_1609_WEIGHTS: dict[str, float] | None = None


def _load_corpus() -> tuple[set[tuple[str, ...]], dict[str, float]]:
    global _CORPUS_5GRAMS, _RARE_1609_WEIGHTS
    if _CORPUS_5GRAMS is not None and _RARE_1609_WEIGHTS is not None:
        return _CORPUS_5GRAMS, _RARE_1609_WEIGHTS

    grams: set[tuple[str, ...]] = set()
    counts: Counter[str] = Counter()
    p = Path("/Volumes/Extreme/bard-atelier/datasets/shakespeare_sonnets.json")
    if p.exists():
        for s in json.loads(p.read_text(encoding="utf-8")):
            ws = [w.lower().strip("'") for w in WORD_RE.findall(s.get("text", ""))]
            for i in range(len(ws) - 4):
                grams.add(tuple(ws[i : i + 5]))
            for w in ws:
                if len(w) >= 4:
                    counts[w] += 1

    # Strip the top 50 generic sonnet words so the policy can't farm "love/time/heart/sweet/fair"
    top_generic = {w for w, _ in counts.most_common(50)}
    rare_weights = {
        w: 1.0 / math.log(2.0 + c)
        for w, c in counts.items()
        if w not in top_generic and c >= 1
    }
    _CORPUS_5GRAMS = grams
    _RARE_1609_WEIGHTS = rare_weights
    return grams, rare_weights


def _is_plagiarized_shakespeare(text: str) -> bool:
    grams, _ = _load_corpus()
    if not grams:
        return False
    ws = [w.lower().strip("'") for w in WORD_RE.findall(text)]
    hits = sum(1 for i in range(len(ws) - 4) if tuple(ws[i : i + 5]) in grams)
    return hits >= 2


@dataclass
class SonnetScore:
    total: float
    line_score: float
    rhyme_score: float
    meter_score: float
    freshness_score: float
    line_count: int
    rhymes_hit: int


def _clean_lines(text: str) -> list[str]:
    lines = []
    for raw in text.strip().splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("```"):
            continue
        lines.append(s)
    return lines


def _last_word(line: str) -> str:
    words = WORD_RE.findall(line)
    return words[-1].lower().strip("'") if words else ""


def _is_shared_root(w1: str, w2: str) -> bool:
    if w1 == w2:
        return True
    short, long = (w1, w2) if len(w1) <= len(w2) else (w2, w1)
    # Blocks rise/arise, mind/remind, place/replace, light/delight, part/depart
    if len(short) >= 4 and long.endswith(short):
        return True
    if len(short) >= 4 and w1[:4] == w2[:4]:
        return True
    return False


def _words_rhyme(w1: str, w2: str) -> bool:
    if not w1 or not w2 or _is_shared_root(w1, w2):
        return False
    p1 = pronouncing.phones_for_word(w1)
    p2 = pronouncing.phones_for_word(w2)
    if p1 and p2:
        r1 = {pronouncing.rhyming_part(p) for p in p1}
        r2 = {pronouncing.rhyming_part(p) for p in p2}
        return bool(r1 & r2)
    # Rare archaic word absent from CMUdict
    return len(w1) >= 4 and len(w2) >= 4 and w1[-3:] == w2[-3:]


def _line_syllables_and_iambic(line: str) -> tuple[int, float]:
    """Use multi-pronunciation CMUdict lookup to pick the reading closest to natural 10-syl iambic flow."""
    words = WORD_RE.findall(line)
    # Collect possible (syllable_count, stress_str) per word (up to 2 distinct syllable lengths)
    word_opts: list[list[tuple[int, str]]] = []
    for w in words:
        phones = pronouncing.phones_for_word(w.lower().strip("'"))
        if phones:
            seen_lens: dict[int, str] = {}
            for ph in phones:
                st = pronouncing.stresses(ph)
                if len(st) not in seen_lens:
                    seen_lens[len(st)] = st
            word_opts.append(sorted(seen_lens.items())[:2])
        else:
            v = len(re.findall(r"[aeiouy]+", w.lower())) or 1
            word_opts.append([(v, "0" * v)])

    if not word_opts:
        return 0, 0.0

    # DP over syllable count (keeping best stress string per total syllable count <= 16)
    states: dict[int, str] = {0: ""}
    for opts in word_opts:
        nxt: dict[int, str] = {}
        for cur_n, cur_st in states.items():
            for add_n, add_st in opts:
                nn = cur_n + add_n
                if nn <= 16 and nn not in nxt:
                    nxt[nn] = cur_st + add_st
        states = nxt

    def score_reading(total_syl: int, stresses_str: str) -> float:
        feminine = (total_syl == 11 and stresses_str.endswith("0"))
        if total_syl == 10:
            syl_score = 1.0
        elif feminine:
            syl_score = 0.90
        elif total_syl in (9, 11):
            syl_score = 0.45
        else:
            syl_score = max(0.0, 1.0 - 0.35 * abs(total_syl - 10))
        checks = min(len(stresses_str), 10)
        hits = sum(1 for i in range(checks) if (i % 2 == 1) == (stresses_str[i] in ("1", "2")))
        cadence = hits / max(checks, 1)
        return 0.60 * syl_score + 0.40 * cadence

    best_syl, best_sc = max(
        ((n, score_reading(n, st)) for n, st in states.items()),
        key=lambda x: x[1],
    )
    return best_syl, best_sc


def score_sonnet(text: str, topic: str = "") -> SonnetScore:
    lines = _clean_lines(text)
    n = len(lines)

    if _is_plagiarized_shakespeare(text):
        return SonnetScore(0.0, 0.0, 0.0, 0.0, 0.0, n, 0)

    # 1. Line count
    line_score = 1.0 if n == 14 else max(0.0, 1.0 - 0.35 * abs(n - 14))

    # 2. Strict per-pair CMUdict rhymes (blocking identical & shared-root rhymes)
    rhymes_hit = 0
    if n >= 14:
        ends = [_last_word(lines[i]) for i in range(14)]
        for a, b in RHYME_PAIRS:
            if _words_rhyme(ends[a], ends[b]):
                rhymes_hit += 1
    rhyme_score = (rhymes_hit / len(RHYME_PAIRS)) ** 2.2

    # 3. Multi-pronunciation 10-syllable iambic pentameter + same-line echo check
    meter_vals = []
    same_line_echoes = 0
    for ln in lines[:14]:
        _, m = _line_syllables_and_iambic(ln)
        meter_vals.append(m)
        stems = [w.lower()[:5] for w in WORD_RE.findall(ln) if len(w) >= 5]
        if len(stems) != len(set(stems)):
            same_line_echoes += len(stems) - len(set(stems))
    meter_score = sum(meter_vals) / max(len(meter_vals), 1)

    # 4. Period vocabulary (inverse-frequency 1609 corpus, top-50 generic words stripped) + syntax
    _, rare_weights = _load_corpus()
    low = text.lower()
    unique_words = {w.strip("'") for w in WORD_RE.findall(low) if len(w) >= 4}
    vocab_sum = sum(rare_weights.get(w, 0.0) for w in unique_words)
    vocab_score = min(1.0, vocab_sum / 8.0)

    enjambed = sum(1 for ln in lines[:13] if ln and ln[-1] not in ",.;:!?—-")
    caesuras = sum(1 for ln in lines[:14] if any(p in ln[4:-3] for p in (",", ";", ":", "—", "?", "!")))
    syntax_score = min(1.0, (min(enjambed, 4) / 4.0) * 0.5 + (min(caesuras, 5) / 5.0) * 0.5)

    # Hard anachronism & AI-slop penalties
    anachronisms = (
        "cyber", "algorithm", "artificial", "circuit", "silicon", "digital",
        "neural", "pixel", "robot", "screen", "data", "binary", "virtual",
        "machine", "haze", "code", "compute", "server", "network", "ai ",
    )
    ai_slop = (
        "tapestry", "delve", "beacon", "testament", "symphony", "whispered",
        "cold embrace", "silent dawn", "endless", "realm", "echoes", "void",
    )
    anach_hits = sum(1 for w in anachronisms if w in low)
    slop_hits = sum(1 for w in ai_slop if w in low)
    archaic_count = len(re.findall(r"\b(doth|hath|thou|thee|thy|thine|'tis)\b", low))
    archaic_pen = max(0.0, (archaic_count - 6) * 0.06)

    penalty = min(0.95, anach_hits * 0.30 + slop_hits * 0.25 + archaic_pen + same_line_echoes * 0.08)
    style_score = max(0.0, 0.55 * vocab_score + 0.45 * syntax_score - penalty)

    # Smooth gradient below 0.48 when structure is incomplete; big step-jump + style unlock at 7/7 & 14 lines
    struct_score = 0.25 * line_score + 0.45 * rhyme_score + 0.30 * meter_score
    if n == 14 and rhymes_hit == len(RHYME_PAIRS) and anach_hits == 0:
        total = 0.55 + 0.20 * meter_score + 0.25 * style_score
    else:
        total = max(0.0, 0.48 * struct_score - min(0.30, anach_hits * 0.15))

    return SonnetScore(
        total=round(total, 4),
        line_score=round(line_score, 3),
        rhyme_score=round(rhyme_score, 3),
        meter_score=round(meter_score, 3),
        freshness_score=round(style_score, 3),
        line_count=n,
        rhymes_hit=rhymes_hit,
    )
