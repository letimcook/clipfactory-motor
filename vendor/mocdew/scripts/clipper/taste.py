"""Learning from review edits: a taste profile that stays on this computer.

Every save in the review editor (`review` command) is appended to the clip folder's
edits.jsonl and, when `taste.enabled` is on, to <data folder>/profile/edits.jsonl.
`build` aggregates that log into <data folder>/profile/preferences.json:

- the user's typical start/end adjustment (median, capped), used by snap_moments as a prior;
- the clip length they approve;
- rejection reasons per niche;
- a few short approved/rejected examples, shown to the AI as "This user's taste".

`clipper_cli.py profile --show` prints it, `--reset` deletes it. Nothing is uploaded.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import statistics
from pathlib import Path

from .util import read_json, write_json

PROFILE_VERSION = 1
MAX_EXAMPLES = 20
REASON_TEXT = {"weak_hook": "weak hook", "needs_context": "needs context", "boring": "boring",
               "wrong_crop": "wrong crop", "other": "other"}


def _data_dir() -> Path:
    try:
        import setup_env  # scripts/ is on sys.path (stdlib-only module)
        return setup_env.data_dir()
    except ImportError:
        env = os.environ.get("AI_CLIPPER_HOME")
        return Path(env).expanduser() if env else Path.home() / ".ai-clipper"


def profile_dir() -> Path:
    """<data folder>/profile, or $AI_CLIPPER_PROFILE_DIR (tests use it to stay isolated)."""
    env = os.environ.get("AI_CLIPPER_PROFILE_DIR")
    return Path(env).expanduser() if env else _data_dir() / "profile"


def log_path() -> Path:
    return profile_dir() / "edits.jsonl"


def prefs_path() -> Path:
    return profile_dir() / "preferences.json"


def pcfg(cfg: dict | None) -> dict:
    p = (cfg or {}).get("taste") or {}
    return {"enabled": bool(p.get("enabled", True)), "trim_prior": bool(p.get("trim_prior", True)),
            "max_trim_prior": max(0.0, min(1.5, float(p.get("max_trim_prior", 1.5) or 0))),
            "min_samples": max(1, int(p.get("min_samples", 3) or 1)),
            "examples": max(0, min(MAX_EXAMPLES, int(p.get("examples", 12) or 0)))}


# ----------------------------------------------------------------- the log
def record(event: dict, cfg: dict | None = None) -> bool:
    """Append one review event to the profile log (only when the profile is on)."""
    if not pcfg(cfg)["enabled"]:
        return False
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return True


def load_events(path: Path | None = None) -> list[dict]:
    path = Path(path) if path else log_path()
    out = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("event") == "edit" and int(ev.get("v") or 0) >= 1:
            out.append(ev)
    return out


# ---------------------------------------------------------------- features
def clip_features(m: dict, words: list[dict], signals: dict | None = None) -> dict:
    """What the clip looked like, stored with each review event (for the personal ranker)."""
    import re

    from .select import moment_spans, signal_features
    spans = [(float(a), float(b)) for a, b in moment_spans(m)]
    dur = sum(b - a for a, b in spans)
    ws = [w for a, b in spans for w in words if a <= (w["start"] + w["end"]) / 2 <= b]
    first = []
    for w in ws[:25]:
        first.append(w["word"])
        if re.search(r"[.!?…][\"')\]]*$", w["word"]) and len(first) >= 3:
            break
    hook = " ".join(first)
    f = {"duration": round(dur, 2), "parts": len(spans), "score": m.get("score"),
         "cold_open": bool(m.get("cold_open")), "loop": bool(m.get("loop")),
         "words_per_second": round(len(ws) / dur, 2) if dur > 0 else 0.0,
         "first_line": hook, "hook_question": hook.rstrip(" \"')").endswith("?"),
         "hook_number": bool(re.search(r"\d", " ".join(first[:10])))}
    for k in ("rubric", "scores"):          # per-criterion scores from a judge step, when present
        if isinstance(m.get(k), dict):
            f["rubric"] = m[k]
    if signals:
        from .signals import SignalView
        sv = SignalView(signals)
        acc: dict = {}
        for a, b in spans:
            for k, v in signal_features(sv, a, b).items():
                acc[k] = acc.get(k, 0.0) + float(v) * (b - a)
        f["signals"] = {k: round(v / dur, 3) for k, v in sorted(acc.items())} if dur > 0 else {}
    return f


# ------------------------------------------------------------- aggregation
def _edges(t: dict | None) -> tuple[float, float] | None:
    if not t:
        return None
    segs = t.get("segments")
    try:
        if segs:
            return float(segs[0][0]), float(segs[-1][1])
        return float(t["start"]), float(t["end"])
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _length(t: dict | None) -> float | None:
    if not t:
        return None
    try:
        return sum(float(b) - float(a) for a, b in (t.get("segments") or [[t["start"], t["end"]]]))
    except (KeyError, TypeError, ValueError):
        return None


def latest_per_clip(events: list[dict]) -> list[dict]:
    """The last saved state of each reviewed clip (a clip is its video + its first-picked times)."""
    out: dict = {}
    for ev in sorted(events, key=lambda e: str(e.get("time") or "")):
        v = ev.get("video") or {}
        orig = _edges(ev.get("original")) or _edges(ev.get("before"))
        key = (v.get("source") or v.get("title") or "", ev.get("clip") if orig is None else
               (round(orig[0], 1), round(orig[1], 1)))
        out[key] = ev
    return list(out.values())


def _cap(x: float, limit: float) -> float:
    return round(max(-limit, min(limit, x)), 2)


def _short(text, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def aggregate(events: list[dict], cfg: dict | None = None) -> dict:
    """preferences.json from the review events (pure; deterministic for the same events)."""
    pc = pcfg(cfg)
    clips = latest_per_clip(events)
    starts, ends, approved_len = [], [], []
    niches: dict = {}
    for c in clips:
        niche = str(c.get("niche") or "unknown")
        n = niches.setdefault(niche, {"reviewed": 0, "approved": 0, "rejected": 0, "reasons": {}})
        n["reviewed"] += 1
        if c.get("approved") is True:
            n["approved"] += 1
        elif c.get("approved") is False:
            n["rejected"] += 1
            r = c.get("reject_reason") or "unspecified"
            n["reasons"][r] = n["reasons"].get(r, 0) + 1
            continue                          # a rejected clip's times say nothing about taste
        orig, after = _edges(c.get("original")), _edges(c.get("after"))
        moved = bool(orig and after and (abs(after[0] - orig[0]) > 0.01 or abs(after[1] - orig[1]) > 0.01))
        if orig and after and (moved or c.get("approved") is True):
            starts.append(after[0] - orig[0])
            ends.append(after[1] - orig[1])
        if c.get("approved") is True:
            ln = _length(c.get("after"))
            if ln:
                approved_len.append(ln)
    enough = len(starts) >= pc["min_samples"]
    lim = pc["max_trim_prior"]
    trim = {"start": _cap(statistics.median(starts), lim) if enough else 0.0,
            "end": _cap(statistics.median(ends), lim) if enough else 0.0,
            "samples": len(starts), "enough": enough}
    dur = None
    if approved_len:
        q = sorted(approved_len)
        dur = {"median": round(statistics.median(q), 1), "low": round(q[len(q) // 4], 1),
               "high": round(q[(3 * len(q)) // 4 if len(q) > 1 else 0], 1), "samples": len(q)}
    # Examples: the most recent approved and rejected clips, half and half.
    recent = sorted(clips, key=lambda e: str(e.get("time") or ""), reverse=True)

    def ex(c):
        f = c.get("features") or {}
        return {"verdict": "approved" if c.get("approved") else "rejected",
                "reason": REASON_TEXT.get(c.get("reject_reason")) if c.get("approved") is False else None,
                "note": _short(c.get("note"), 80) or None, "title": _short(c.get("title"), 70),
                "first_line": _short(f.get("first_line"), 110), "niche": c.get("niche"), "time": c.get("time")}
    good = [ex(c) for c in recent if c.get("approved") is True]
    bad = [ex(c) for c in recent if c.get("approved") is False]
    k = pc["examples"]
    take_bad = min(len(bad), max(k // 2, k - len(good)))
    examples = (good[: k - take_bad] + bad[:take_bad])[:k]
    return {"version": PROFILE_VERSION, "events": len(events), "clips_reviewed": len(clips),
            "approved": sum(1 for c in clips if c.get("approved") is True),
            "rejected": sum(1 for c in clips if c.get("approved") is False),
            "trim": trim, "duration": dur, "niches": niches, "examples": examples}


def build(cfg: dict | None = None) -> dict:
    """Rebuild preferences.json from the profile log and return it."""
    prof = aggregate(load_events(), cfg)
    prof["updated"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    path = prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("preferences.json.tmp")
    write_json(tmp, prof)
    os.replace(tmp, path)
    return prof


def load(cfg: dict | None = None) -> dict | None:
    if not pcfg(cfg)["enabled"]:
        return None
    prof = read_json(prefs_path())
    return prof if isinstance(prof, dict) and prof.get("version") == PROFILE_VERSION else None


def reset() -> list[str]:
    """Delete the profile folder. Returns what was removed."""
    d = profile_dir()
    gone = [str(p) for p in sorted(d.glob("*"))] if d.exists() else []
    shutil.rmtree(d, ignore_errors=True)
    return gone


# ---------------------------------------------------------------- using it
def trim_prior(cfg: dict | None, prof: dict | None = None) -> tuple[float, float]:
    """(start, end) seconds to move new moments by before snapping; (0, 0) when off/unknown."""
    pc = pcfg(cfg)
    prof = prof if prof is not None else load(cfg)
    if not pc["enabled"] or not pc["trim_prior"] or not prof:
        return 0.0, 0.0
    t = prof.get("trim") or {}
    if not t.get("enough"):
        return 0.0, 0.0
    lim = pc["max_trim_prior"]
    return _cap(float(t.get("start") or 0), lim), _cap(float(t.get("end") or 0), lim)


def taste_section(prof: dict | None, niche: str | None = None, max_chars: int = 1500) -> str:
    """The "This user's taste" block for the AI prompt / transcript header ('' without data)."""
    if not prof or not prof.get("clips_reviewed"):
        return ""
    lines = ["THIS USER'S TASTE (learned from their own review edits; weigh it, the rules above still apply):"]
    d = prof.get("duration")
    if d and d.get("samples", 0) >= 3:
        lines.append(f"- Clips they approve run about {d['median']:.0f}s (most {d['low']:.0f}-{d['high']:.0f}s).")
    t = prof.get("trim") or {}
    if t.get("enough"):
        bits = []
        for key, early, late in (("start", "start earlier", "start later"), ("end", "end earlier", "end later")):
            v = float(t.get(key) or 0)
            if abs(v) >= 0.3:
                bits.append(f"{early if v < 0 else late} (~{abs(v):.1f}s)")
        if bits:
            lines.append("- They usually " + " and ".join(bits) + " than first picked.")
    niches = prof.get("niches") or {}
    nd = niches.get(niche) if niche in niches else None
    reasons: dict = {}
    for _name, n in ([(niche, nd)] if nd and nd.get("rejected") else niches.items()):
        for r, k in (n.get("reasons") or {}).items():
            reasons[r] = reasons.get(r, 0) + k
    top = sorted(((k, r) for r, k in reasons.items() if r in REASON_TEXT and r != "other"), key=lambda x: (-x[0], x[1]))
    if top:
        lines.append("- Most rejected because: " + ", ".join(f"{REASON_TEXT[r]} ({k})" for k, r in top[:3]) + ".")
    # Approved and rejected examples take turns, so both kinds survive the length cap.
    exs = prof.get("examples") or []
    good = [e for e in exs if e.get("verdict") == "approved"]
    bad = [e for e in exs if e.get("verdict") != "approved"]
    mixed = [e for pair in zip(good, bad) for e in pair] + good[len(bad):] + bad[len(good):]
    for e in mixed:
        head = "Approved" if e.get("verdict") == "approved" else \
            ("Rejected" + (f" ({e['reason']})" if e.get("reason") else ""))
        line = f'- {head}: "{e.get("title") or ""}"'
        if e.get("first_line"):
            line += f' - starts "{e["first_line"]}"'
        if e.get("note"):
            line += f" - note: {e['note']}"
        lines.append(_short(line, 240))
    out = []
    size = 0
    for ln in lines:
        if size + len(ln) + 1 > max_chars:
            break
        out.append(ln)
        size += len(ln) + 1
    return "\n".join(out) if len(out) > 1 else ""


def summary_text(prof: dict) -> str:
    """Human-readable profile for `profile --show`."""
    t = prof.get("trim") or {}
    lines = [f"Reviewed clips: {prof.get('clips_reviewed', 0)} (approved {prof.get('approved', 0)}, "
             f"rejected {prof.get('rejected', 0)}) from {prof.get('events', 0)} saves."]
    if t.get("enough"):
        lines.append(f"Typical adjustment: start {t['start']:+.2f}s, end {t['end']:+.2f}s "
                     f"(median of {t['samples']} clips; applied to new clips before snapping).")
    else:
        lines.append(f"Typical adjustment: not enough data yet ({t.get('samples', 0)} clips).")
    d = prof.get("duration")
    if d:
        lines.append(f"Approved length: median {d['median']}s, middle half {d['low']}-{d['high']}s ({d['samples']} clips).")
    for name, n in sorted((prof.get("niches") or {}).items()):
        rs = ", ".join(f"{REASON_TEXT.get(r, r)} {k}" for r, k in sorted(n["reasons"].items(), key=lambda x: -x[1]))
        lines.append(f"Niche {name}: {n['reviewed']} reviewed, {n['approved']} approved, {n['rejected']} rejected"
                     + (f" ({rs})" if rs else "") + ".")
    return "\n".join(lines)
