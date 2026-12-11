"""Auto zoom punch-ins: short, smooth zoom-ins on the moments a speaker hits hardest.

A punch-in eases the picture from 1.0x to 1.12x in a quarter second, holds, and eases back.
Where they go is decided here, in clip time (after filler cuts and joined segments, via
tighten.out_time), from:
  - signals.json: loudness (energy_z) and raised-voice (pitch_z) peaks, and the start of
    laughter / applause / cheering
  - the transcript: strong words (never, insane, million, ...), words with "!" and words
    in CAPS
The strongest candidates win, at most one punch-in per MIN_GAP seconds and none in the
first NO_PUNCH_BEFORE seconds. render.py turns the times into a zoompan expression inside
the clip's single ffmpeg filtergraph.
"""
from __future__ import annotations

import math
import re

from .tighten import out_time

AMOUNT = 0.12           # extra zoom at the peak (1.0 -> 1.12)
RAMP_IN = 0.25          # seconds to zoom in
HOLD = 0.6              # seconds held at the peak
RAMP_OUT = 0.35         # seconds to ease back
LENGTH = RAMP_IN + HOLD + RAMP_OUT
MIN_GAP = 4.0           # at most one punch-in per this many seconds
NO_PUNCH_BEFORE = 1.0   # leave the first second (the hook) alone
LEAD = 0.08             # start zooming just before the word, so the zoom lands on it
Z_PEAK = 1.5            # energy / pitch z-score that counts as emphasis

# Base strength of each kind of clue (z-score peaks use the z-score itself).
EVENT_STRENGTH = {"laughter": 2.5, "applause": 2.3, "cheer": 2.3}
WORD_STRENGTH = {"exclaim": 1.8, "caps": 1.8, "hot": 1.5}

HOT_WORDS = re.compile(r"^(never|always|crazy|insane|secret|truth|nobody|everyone|worst|best|million|"
                       r"billion|money|fight|hate|love|died|dead|shocked|honestly|actually|wrong|lie|"
                       r"lied|scared|biggest|craziest|wild|unbelievable|mistake|regret|fired|broke|rich|"
                       r"literally|seriously|huge|massive|absolutely|completely|impossible|exactly)$", re.I)


def punch_mode(cfg: dict) -> str:
    """'auto' or 'off'. YAML reads a bare `off` as False, so accept booleans too."""
    v = cfg.get("zoom_punch", "auto")
    if v is False or v is None or str(v).strip().lower() in ("off", "false", "no", "0", "none"):
        return "off"
    return "auto"


def _word_kind(word: str) -> str | None:
    w = word.strip()
    core = re.sub(r"[^\w']", "", w)
    if not core:
        return None
    if w.rstrip("\"')]").endswith("!"):
        return "exclaim"
    if len(core) >= 3 and core.isalpha() and core.isupper():
        return "caps"
    if HOT_WORDS.match(core):
        return "hot"
    return None


def _onset(words: list[dict], a: float, b: float, fallback: float) -> float:
    """Start of the first word that starts in [a, b) (so a per-second peak lands on a word)."""
    for w in words:
        if a <= w["start"] < b:
            return w["start"]
    return fallback


def emphasis_candidates(words: list[dict], signals: dict | None,
                        keeps: list[tuple[float, float]]) -> list[dict]:
    """Every clue inside the kept pieces, as {"t": clip time, "strength": float, "why": str}.

    words and signals are in source-video time; t is the clip time the zoom starts at."""
    if not keeps:
        return []
    lo, hi = keeps[0][0], keeps[-1][1]
    inside = [w for w in words if w["end"] > lo and w["start"] < hi]
    raw: list[tuple[float, float, str]] = []  # (source time, strength, why)

    for w in inside:
        kind = _word_kind(str(w.get("word", "")))
        if kind:
            raw.append((w["start"], WORD_STRENGTH[kind], f"word:{kind}"))

    data = signals or {}
    start = float(data.get("start") or 0.0)
    series = data.get("series") or {}
    for name, why in (("energy_z", "loud"), ("pitch_z", "pitch")):
        arr = series.get(name) or []
        for a, b in keeps:
            i0 = max(0, int(math.floor(a - start)))
            i1 = min(len(arr), int(math.ceil(b - start)))
            for i in range(i0, i1):
                v = float(arr[i] or 0.0)
                if v < Z_PEAK:
                    continue
                left = float(arr[i - 1] or 0.0) if i > 0 else -math.inf
                right = float(arr[i + 1] or 0.0) if i + 1 < len(arr) else -math.inf
                if v >= left and v >= right:  # a local peak
                    s = start + i
                    raw.append((_onset(inside, s, s + 1.0, s), v, why))
    for e in data.get("events") or []:
        kind = e.get("type")
        if kind in EVENT_STRENGTH:
            raw.append((float(e["t"]), EVENT_STRENGTH[kind] + float(e.get("conf", 0.0)), kind))

    out = []
    for t_src, strength, why in raw:
        t = out_time(t_src, keeps)
        if t is not None:
            out.append({"t": round(max(0.0, t - LEAD), 3), "strength": round(float(strength), 3), "why": why})
    return out


def plan_punches(cands: list[dict], dur: float, min_gap: float = MIN_GAP,
                 first: float = NO_PUNCH_BEFORE) -> list[float]:
    """Pick punch-in start times (clip seconds): strongest first, never closer than min_gap
    to another, none before `first`, and each one finishes before the clip ends."""
    last = dur - LENGTH
    ok = sorted((c for c in cands if first <= c["t"] <= last), key=lambda c: (-c["strength"], c["t"]))
    chosen: list[float] = []
    for c in ok:
        if all(abs(c["t"] - x) >= min_gap - 1e-6 for x in chosen):
            chosen.append(c["t"])
    return sorted(round(t, 2) for t in chosen)


def punches_for(words: list[dict], signals: dict | None, keeps: list[tuple[float, float]],
                dur: float, cfg: dict) -> list[float]:
    if punch_mode(cfg) == "off":
        return []
    return plan_punches(emphasis_candidates(words, signals, keeps), dur)


def zoom_expr(punches: list[float], base: float = 1.0, fps: int = 30) -> str:
    """zoompan z expression: base zoom times (1 + AMOUNT x the sum of each punch's envelope).

    Each envelope is a smoothstep up over RAMP_IN, flat over HOLD, smoothstep down over
    RAMP_OUT; `on` is zoompan's output frame number, so on/fps is the clip time."""
    t = f"(on/{fps})"
    terms = []
    for p in punches:
        u = f"clip(({t}-{p:.3f})/{RAMP_IN},0,1)"
        v = f"clip(({t}-{p + RAMP_IN + HOLD:.3f})/{RAMP_OUT},0,1)"
        terms.append(f"{u}*{u}*(3-2*{u})*(1-{v}*{v}*(3-2*{v}))")
    if not terms:
        return f"{base:.4f}"
    return f"{base:.4f}*(1+{AMOUNT}*({'+'.join(terms)}))"


def zoom_at(punches: list[float], t: float, base: float = 1.0) -> float:
    """The zoom factor at clip time t (same curve as zoom_expr; for tests and checks)."""
    def ss(x):
        x = min(1.0, max(0.0, x))
        return x * x * (3 - 2 * x)
    return base * (1 + AMOUNT * sum(ss((t - p) / RAMP_IN) * (1 - ss((t - p - RAMP_IN - HOLD) / RAMP_OUT))
                                    for p in punches))
