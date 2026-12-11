"""Tighter clips: cut filler words and long pauses, and join a clip's parts.

A clip is rendered from a list of "keeps": (start, end) stretches of the source video,
in order, that are played back to back. A plain clip has one keep. Filler/pause removal
splits it into several, and a multi-segment clip (setup at 12:40 + punchline at 14:05)
has keeps from each of its segments.

All times here are seconds in the source video unless a name says "out" (clip time).
"""
from __future__ import annotations

import re

# One-word fillers are cut wherever Whisper gives them as a word of their own;
# multi-word fillers only when there is a pause or comma on both sides.
DEFAULT_FILLERS = ["um", "uh", "erm", "uhm", "umm", "you know", "I mean", "sort of", "kind of"]

HANDLE = 0.04        # seconds of sound kept on each side of a cut
MIN_CUT = 0.12       # cuts shorter than this aren't worth a splice
PHRASE_PAUSE = 0.2   # a multi-word filler must have at least this pause (or a comma) on both sides
FADE = 0.01          # audio fade at each splice, against clicks


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word).lower()


def tighten_cfg(cfg: dict) -> dict:
    t = dict(cfg.get("tighten") or {})
    return {"enabled": bool(t.get("enabled", True)),
            "filler_words": [str(f) for f in (t.get("filler_words") if t.get("filler_words") is not None
                                              else DEFAULT_FILLERS) if str(f).strip()],
            "max_pause": float(t.get("max_pause", 0.45)),
            "min_keep": float(t.get("min_keep", 0.25)),
            "protect_first_seconds": float(t.get("protect_first_seconds", 0.0))}


def _filler_cuts(ws: list[dict], fillers: list[str]) -> list[tuple[float, float, int, int]]:
    """(start, end, first index, last index) of every filler to remove in ws."""
    singles = {_norm(f) for f in fillers if len(f.split()) == 1}
    phrases = [[_norm(x) for x in f.split()] for f in fillers if len(f.split()) > 1]
    toks = [_norm(w["word"]) for w in ws]
    out, i = [], 0
    while i < len(ws):
        if toks[i] in singles:
            out.append((ws[i]["start"], ws[i]["end"], i, i))
            i += 1
            continue
        hit = None
        for ph in phrases:
            j = i + len(ph) - 1
            if j < len(ws) and toks[i:j + 1] == ph:
                before = i == 0 or ws[i]["start"] - ws[i - 1]["end"] >= PHRASE_PAUSE \
                    or re.search(r"[,.!?…]$", ws[i - 1]["word"].strip())
                after = j == len(ws) - 1 or ws[j + 1]["start"] - ws[j]["end"] >= PHRASE_PAUSE \
                    or re.search(r"[,.!?…]$", ws[j]["word"].strip())
                if before and after:
                    hit = j
                    break
        if hit is not None:
            out.append((ws[i]["start"], ws[hit]["end"], i, hit))
            i = hit + 1
        else:
            i += 1
    return out


def _merge(iv: list[tuple[float, float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def plan_cuts(words: list[dict], start: float, end: float, cfg: dict) -> list[tuple[float, float]]:
    """Kept (start, end) stretches of start..end after removing fillers and long pauses.

    Only whole words are cut, so a cut never lands inside a word. Returns [(start, end)]
    unchanged when tightening is off or there is nothing to cut."""
    tc = tighten_cfg(cfg)
    if not tc["enabled"] or end - start <= 0:
        return [(start, end)]
    ws = [w for w in words if w["start"] >= start - 0.01 and w["end"] <= end + 0.01]
    if not ws:
        return [(start, end)]
    protect_until = start + tc["protect_first_seconds"]
    cuts: list[tuple[float, float]] = []
    removed: set[int] = set()
    for a, b, i, j in _filler_cuts(ws, tc["filler_words"]):
        if a < protect_until:
            continue
        cuts.append((a, b))
        removed.update(range(i, j + 1))
    # Long pauses between the words that stay (a removed filler joins the gaps around it).
    half = tc["max_pause"] / 2
    kept = [w for k, w in enumerate(ws) if k not in removed]
    for p, q in zip(kept, kept[1:]):
        if q["start"] - p["end"] > tc["max_pause"] and p["end"] >= protect_until:
            cuts.append((p["end"] + half, q["start"] - half))
    # Keep a little sound on each side of every cut, then drop cuts too small to matter.
    cuts = [(a + HANDLE, b - HANDLE) for a, b in cuts]
    cuts = [c for c in _merge([c for c in cuts if c[1] - c[0] > 0]) if c[1] - c[0] >= MIN_CUT]
    if not cuts:
        return [(start, end)]
    keeps = _complement(cuts, start, end)
    return _enforce_min_keep(keeps, cuts, ws, start, end, tc["min_keep"])


def _complement(cuts, start, end) -> list[tuple[float, float]]:
    keeps, t = [], start
    for a, b in cuts:
        a, b = max(a, start), min(b, end)
        if a > t:
            keeps.append((t, a))
        t = max(t, b)
    if t < end:
        keeps.append((t, end))
    return keeps


def _enforce_min_keep(keeps, cuts, ws, start, end, min_keep) -> list[tuple[float, float]]:
    """No kept fragment shorter than min_keep: a fragment without speech is dropped,
    one with speech gets the smaller cut next to it undone."""
    cuts = [list(c) for c in cuts]
    for _ in range(len(cuts) + 1):
        short = next((k for k in keeps if k[1] - k[0] < min_keep), None)
        if short is None or not cuts:
            break
        a, b = short
        has_word = any(w["start"] < b and w["end"] > a for w in ws)
        before = next((c for c in cuts if abs(c[1] - a) < 1e-6), None)
        after = next((c for c in cuts if abs(c[0] - b) < 1e-6), None)
        if not has_word and (before or after):
            # Silence or a sliver of padding: fold it into the neighbouring cut.
            c = before or after
            c[0], c[1] = min(c[0], a), max(c[1], b)
            cuts = [list(x) for x in _merge([tuple(x) for x in cuts])]
        else:
            nb = [c for c in (before, after) if c]
            if not nb:
                break
            cuts.remove(min(nb, key=lambda c: c[1] - c[0]))
        keeps = _complement([tuple(c) for c in cuts], start, end)
    return keeps


def plan_keeps(words: list[dict], m: dict, cfg: dict) -> list[list[tuple[float, float]]]:
    """Keeps for a snapped moment, grouped per segment (one group for a plain clip).

    A cold open ("cold_open": [start, end], a line from inside the clip) is one more group
    in front, so that line plays first and then again in its place."""
    spans = m.get("segments") or [[m["start"], m["end"]]]
    if m.get("cold_open"):
        spans = [m["cold_open"]] + list(spans)
    return [plan_cuts(words, float(a), float(b), cfg) for a, b in spans]


def out_time(t: float, keeps: list[tuple[float, float]]) -> float | None:
    """Clip time of source time t, or None when t falls in a cut."""
    acc = 0.0
    for a, b in keeps:
        if a - 1e-6 <= t <= b + 1e-6:
            return acc + min(max(t, a), b) - a
        acc += b - a
    return None


def remap_words(words: list[dict], keeps: list[tuple[float, float]]) -> list[dict]:
    """Words moved onto the clip timeline. Words that were cut are dropped; a word that
    straddles a splice is clipped to the part that is kept."""
    out = []
    acc = 0.0
    for a, b in keeps:
        for w in words:
            s, e = max(w["start"], a), min(w["end"], b)
            mid = (w["start"] + w["end"]) / 2
            if e - s <= 0.0 or not (a <= mid <= b):
                continue
            out.append({**w, "start": round(acc + s - a, 3), "end": round(acc + e - a, 3)})
        acc += b - a
    return out


def kept_seconds(keeps: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in keeps)
