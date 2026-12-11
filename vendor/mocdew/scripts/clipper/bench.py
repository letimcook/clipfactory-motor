"""Moment-selection benchmark: does selection get better or worse?

Each case is a folder bench/cases/<case>/ with a labels.json:

    {"source": "<url, path, or 'synthetic'>", "start": null, "end": null, "niche": "podcast",
     "gold": [{"start": 62, "end": 95, "hook_at": 62.4, "note": "million dollar story"}]}

"gold" = moments a human picked as clip-worthy (seconds in the original video, or
"m:ss" strings). "hook_at" = where the hook line starts. The benchmark prepares each case
into bench/.work/<case>/ (cached like `prepare`), runs selection, snaps the picks exactly
like `render` does, and scores them against the gold moments.

Synthetic cases ("source": "synthetic") use a made-up transcript, so they need no network,
no ffmpeg and no Whisper.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from .util import ClipperError, fmt_time, is_url, log, parse_time, read_json, write_json

# A pick "hits" a gold moment when their overlap is at least this share of their union.
MATCH_IOU = 0.3
# Metrics where a higher number is better (hook_error is lower-is-better).
HIGHER_IS_BETTER = {"precision": True, "recall": True, "length_ok": True, "hook_error": False}
METRIC_LABELS = {"precision": "P@k", "recall": "R@k", "hook_error": "hook err", "length_ok": "length ok"}

# The sentences behind the synthetic transcript (also used by tests/e2e_test.py).
SYNTHETIC_SENTENCES = [
    "Welcome back to the show everybody.", "Today we have a crazy story for you.",
    "I never thought this would happen to me.", "So I walk into the office on my first day.",
    "And my boss looks at me and says you're fired.", "I was shocked honestly.",
    "Nobody had ever told me the truth about that company.", "That is the biggest mistake I ever made.",
    "Let me tell you about the money.", "We made a million dollars in one week.",
    "Then we lost it all the next month.", "Do you know how that feels?",
    "This episode is brought to you by our sponsor.", "Use code CLIP for ten percent off.",
    "Anyway back to the story.", "My friend said this is insane.", "We started laughing so hard.",
    "Haha that was the best day ever.", "But then everything went wrong.", "I lied to my family about it.",
    "That was the worst decision of my life.", "Would you have done the same thing?",
]


def synthetic_transcript(seconds: float = 180) -> dict:
    """A deterministic fake transcript with word timestamps, cycling through SYNTHETIC_SENTENCES."""
    segs, t, i = [], 1.0, 0
    while t < seconds - 4:
        sent = SYNTHETIC_SENTENCES[i % len(SYNTHETIC_SENTENCES)]
        words, ws = [], t
        for w in sent.split():
            dur = 0.25 + 0.03 * len(w)
            words.append({"start": round(ws, 3), "end": round(ws + dur, 3), "word": w, "p": 0.95})
            ws += dur + 0.08
        segs.append({"start": words[0]["start"], "end": words[-1]["end"], "text": sent, "words": words})
        t = ws + (0.9 if i % 4 == 3 else 0.35)
        i += 1
    return {"model": "tiny", "language": "en", "offset": 0.0, "duration": seconds, "segments": segs}


# ------------------------------------------------------------------ metrics
def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Intersection over union of two time ranges (start, end). 0 when they don't overlap."""
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def best_match(pick: dict, gold: list[dict]) -> tuple[int | None, float]:
    """Index of the gold moment that overlaps `pick` most, and that IoU (None, 0 if none overlap)."""
    best, best_v = None, 0.0
    for i, g in enumerate(gold):
        v = iou((pick["start"], pick["end"]), (g["start"], g["end"]))
        if v > best_v:
            best, best_v = i, v
    return best, best_v


def score_case(picks: list[dict], gold: list[dict], k: int, min_s: float, max_s: float,
               threshold: float = MATCH_IOU) -> dict:
    """Score the top-k picks (best first) against the gold moments.

    precision  = share of the top-k picks whose best gold match has IoU >= threshold
    recall     = share of gold moments hit by at least one top-k pick (IoU >= threshold)
    hook_error = median |pick start - hook_at| in seconds over matched picks (None if none matched)
    length_ok  = share of top-k picks whose duration is within [min_s, max_s]
    Precision and length use the number of picks actually returned (up to k), so a selector
    that returns fewer clips isn't double-penalised: recall already shows what it missed.
    """
    top = picks[:k]
    matches = []
    for p in top:
        gi, v = best_match(p, gold)
        matches.append(gi if v >= threshold else None)
    hit_gold = {gi for gi, g in enumerate(gold)
                if any(iou((q["start"], q["end"]), (g["start"], g["end"])) >= threshold for q in top)}
    errors = [abs(p["start"] - gold[gi].get("hook_at", gold[gi]["start"]))
              for p, gi in zip(top, matches) if gi is not None]
    tol = 0.01  # snapped times are rounded to 0.01 s
    in_len = [min_s - tol <= (p["end"] - p["start"]) <= max_s + tol for p in top]
    return {
        "picks": len(top),
        "gold": len(gold),
        "precision": round(sum(m is not None for m in matches) / len(top), 4) if top else 0.0,
        "recall": round(len(hit_gold) / len(gold), 4) if gold else None,
        "hook_error": round(statistics.median(errors), 2) if errors else None,
        "length_ok": round(sum(in_len) / len(top), 4) if top else None,
        "matched": matches,
    }


def average(case_scores: list[dict]) -> dict:
    """Mean of each metric over the cases that have a value for it."""
    out = {}
    for key in HIGHER_IS_BETTER:
        vals = [c[key] for c in case_scores if c.get(key) is not None]
        out[key] = round(sum(vals) / len(vals), 4) if vals else None
    out["cases"] = len(case_scores)
    return out


def compare_results(new: dict, old: dict, noise: float = 0.0005, hook_noise: float = 0.05) -> list[dict]:
    """Rows of {case, metric, old, new, delta, worse} for every metric both runs have.

    `worse` is True when the change goes the wrong way by more than float noise
    (hook error is lower-is-better and uses a separate seconds tolerance)."""
    rows = []
    pairs = [("AVERAGE", new.get("average") or {}, old.get("average") or {})]
    old_cases = old.get("cases") or {}
    for name, sc in (new.get("cases") or {}).items():
        if name in old_cases and not sc.get("error") and not old_cases[name].get("error"):
            pairs.append((name, sc, old_cases[name]))
    for name, n, o in pairs:
        for key, higher in HIGHER_IS_BETTER.items():
            if n.get(key) is None or o.get(key) is None:
                continue
            delta = n[key] - o[key]
            tol = noise if higher else hook_noise
            worse = (delta < -tol) if higher else (delta > tol)
            rows.append({"case": name, "metric": key, "old": o[key], "new": n[key],
                         "delta": round(delta, 4), "worse": worse})
    return rows


# -------------------------------------------------------------------- cases
def load_case(case_dir: Path) -> dict:
    """Read and check bench/cases/<case>/labels.json. Times may be seconds or 'm:ss'."""
    path = case_dir / "labels.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ClipperError(f"Can't read {path}.")
    except ValueError as e:
        raise ClipperError(f"{path} isn't valid JSON ({e}).")
    if not isinstance(data, dict) or not data.get("source"):
        raise ClipperError(f"{path} needs a \"source\" (a link, a video path, or \"synthetic\").")
    gold = []
    for i, g in enumerate(data.get("gold") or []):
        try:
            s, e = parse_time(g.get("start")), parse_time(g.get("end"))
            h = parse_time(g.get("hook_at"))
        except (AttributeError, TypeError, ValueError):
            s = e = h = None
        if s is None or e is None or e <= s:
            raise ClipperError(f"{path}: gold moment {i + 1} needs a start before its end.")
        gold.append({"start": s, "end": e, "hook_at": s if h is None else h, "note": g.get("note", "")})
    if not gold:
        raise ClipperError(f"{path} has no gold moments. Add at least one {{\"start\", \"end\", \"hook_at\"}}.")
    data["gold"] = gold
    data["name"] = case_dir.name
    data["dir"] = case_dir
    return data


def find_cases(cases_dir: Path) -> list[dict]:
    if not cases_dir.is_dir():
        raise ClipperError(f"No benchmark cases folder at {cases_dir}. See bench/README.md.")
    dirs = sorted(d for d in cases_dir.iterdir() if (d / "labels.json").exists())
    if not dirs:
        raise ClipperError(f"{cases_dir} has no cases (folders with a labels.json).")
    return [load_case(d) for d in dirs]


def prepare_synthetic(case: dict, folder: Path, cfg: dict | None = None) -> None:
    """Write meta.json, transcript.json, loudness.json and signals.json for a synthetic case (no video)."""
    syn = case.get("synthetic") or {}
    seconds = float(syn.get("seconds", 180))
    a = parse_time(case.get("start")) or 0.0
    b = parse_time(case.get("end"))
    b = seconds if b is None else min(b, seconds)
    trans = synthetic_transcript(seconds)
    for seg in trans["segments"]:
        seg["words"] = [w for w in seg["words"] if w["start"] >= a and w["end"] <= b]
    trans["segments"] = [s for s in trans["segments"] if s["words"]]
    trans["offset"] = a
    peaks = sorted({float(t) for lo, hi in syn.get("loud") or [] for t in range(math.ceil(lo), math.ceil(hi))
                    if a <= t < b})
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "meta.json", {"source": "synthetic", "video": None, "title": case["name"],
                                      "duration": seconds, "window": [a, b], "source_offset": 0.0})
    write_json(folder / "transcript.json", trans)
    write_json(folder / "loudness.json", {"offset": a, "peaks": peaks})
    # Only the transcript-based signals can run here (no audio or video file).
    from .signals import build_signals
    from .transcribe import all_words
    build_signals(folder, read_json(folder / "meta.json"), cfg or {}, all_words(trans), None, None)


def prepare_case(case: dict, folder: Path, cfg: dict, force: bool = False) -> None:
    """Prepare a case into its work folder. Real videos reuse prepare's caches."""
    if str(case["source"]).lower() == "synthetic":
        prepare_synthetic(case, folder, cfg)
        return
    from .cli import prepare_one
    src = str(case["source"])
    if not is_url(src):
        p = Path(src).expanduser()
        if not p.is_absolute() and (case["dir"] / p).exists():
            p = case["dir"] / p
        src = str(p)
    args = SimpleNamespace(start=case.get("start"), end=case.get("end"), force=force, campaign=None)
    prepare_one(src, args, cfg, folder)


def find_moments_file(moments_dir: Path, name: str) -> Path | None:
    for cand in (moments_dir / f"{name}.json", moments_dir / name / "moments.json"):
        if cand.exists():
            return cand
    return None


def select_case(folder: Path, cfg: dict, mode: str, k: int, moments_file: Path | None = None) -> tuple[list[dict], list[str]]:
    """Run selection (or read moments_file) and snap the picks exactly like `render` does."""
    from .diarize import load_transcript
    from .select import (
        _title,
        generate_candidates,
        heuristic_pick,
        judge_pick,
        llm_pick,
        load_moments,
        load_topics,
        selection_style,
        snap_moments,
    )
    from .transcribe import all_words
    trans = load_transcript(folder)
    loud = read_json(folder / "loudness.json", {"peaks": []})
    meta = read_json(folder / "meta.json", {})
    if not trans:
        raise ClipperError(f"No transcript in {folder}.")
    signals = read_json(folder / "signals.json")
    if mode == "file":
        raw = load_moments(moments_file)
    elif mode == "candidates":
        # The shortlist itself, unsnapped and overlapping: its recall is the ceiling for judging.
        cands = generate_candidates(trans, loud, signals, cfg, k=k, topics=load_topics(folder, trans, cfg))
        return [{"start": round(c["start"], 2), "end": round(c["end"], 2), "score": c["score"],
                 "title": _title(c["text"])} for c in cands], []
    elif mode == "heuristic":
        raw = heuristic_pick(trans, loud, cfg, k, signals, load_topics(folder, trans, cfg))
    else:
        # Same asks as `run`; no silent heuristic fallback, so the score is the LLM's own.
        try:
            if selection_style(cfg) == "judge":
                report: dict = {}
                raw = judge_pick(trans, loud, cfg, k, mode, signals=signals,
                                 topics=load_topics(folder, trans, cfg), report=report)
                write_json(folder / f"bench_judged-{mode}.json", report)
            else:
                raw = llm_pick(trans, loud, cfg, k * 2, mode, signals=signals)
        except ValueError as e:
            raise ClipperError(f"{mode} returned no usable moments ({e}).")
    return snap_moments(raw, all_words(trans), cfg, meta.get("window"), n=k)


# ------------------------------------------------------------------- output
def _pct(v) -> str:
    return "-" if v is None else f"{v * 100:.0f}%"


def _sec(v) -> str:
    return "-" if v is None else f"{v:.1f}s"


def format_table(results: dict) -> str:
    k = results["settings"]["k"]
    head = f"{'case':<28} {'picks':>5} {'gold':>4} {'P@' + str(k):>6} {'R@' + str(k):>6} {'hook err':>9} {'length ok':>10}"
    lines = [head, "-" * len(head)]
    for name, c in results["cases"].items():
        if c.get("error"):
            lines.append(f"{name[:28]:<28} {'':>5} {'':>4} {'skipped: ' + c['error']}")
            continue
        lines.append(f"{name[:28]:<28} {c['picks']:>5} {c['gold']:>4} {_pct(c['precision']):>6} "
                     f"{_pct(c['recall']):>6} {_sec(c['hook_error']):>9} {_pct(c['length_ok']):>10}")
    av = results["average"]
    lines.append("-" * len(head))
    lines.append(f"{'AVERAGE (' + str(av['cases']) + ' cases)':<28} {'':>5} {'':>4} {_pct(av['precision']):>6} "
                 f"{_pct(av['recall']):>6} {_sec(av['hook_error']):>9} {_pct(av['length_ok']):>10}")
    return "\n".join(lines)


def _color_ok() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def format_compare(rows: list[dict], new: dict, old: dict) -> str:
    out = []
    keys = ("ai", "selection", "k", "min_seconds", "max_seconds", "whisper_model", "match_iou")
    diff = [f"{key} {old['settings'].get(key)} -> {new['settings'].get(key)}" for key in keys
            if (old.get("settings") or {}).get(key) != new["settings"].get(key)]
    if diff:
        out.append("NOTE: settings differ from the old run (" + "; ".join(diff) + "), so deltas mix both changes.")
    red, end = ("\033[31m", "\033[0m") if _color_ok() else ("", "")
    out.append(f"{'case':<28} {'metric':<10} {'old':>8} {'new':>8} {'delta':>8}")
    for r in rows:
        fmt = _sec if r["metric"] == "hook_error" else _pct
        d = r["delta"]
        dtxt = (f"{d:+.1f}s" if r["metric"] == "hook_error" else f"{d * 100:+.0f}%") if d else "0"
        line = (f"{r['case'][:28]:<28} {METRIC_LABELS[r['metric']]:<10} {fmt(r['old']):>8} "
                f"{fmt(r['new']):>8} {dtxt:>8}")
        out.append(f"{red}{line}  <- REGRESSION{end}" if r["worse"] else line)
    n_bad = sum(r["worse"] for r in rows)
    out.append(f"{n_bad} regression(s)." if n_bad else "No regressions.")
    return "\n".join(out)


def _git_commit(root: Path) -> str | None:
    try:
        p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(root), capture_output=True,
                           text=True, timeout=5)
        return p.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------- run
def run_bench(cases_dir: Path, work_dir: Path, cfg: dict, mode: str, k: int,
              moments_dir: Path | None = None, force: bool = False) -> dict:
    from . import __version__
    from .config import PLUGIN_ROOT
    from .select import selection_style
    if mode == "file" and not moments_dir:
        raise ClipperError("--ai file needs --moments-dir DIR (with <case>.json or <case>/moments.json files).")
    cases = find_cases(cases_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    min_s, max_s = float(cfg["min_seconds"]), float(cfg["max_seconds"])
    results = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "version": __version__,
               "commit": _git_commit(PLUGIN_ROOT),
               "settings": {"ai": mode, "k": k, "min_seconds": min_s, "max_seconds": max_s,
                            "whisper_model": cfg.get("whisper_model"),
                            "performance": (cfg.get("_profile") or {}).get("name"), "match_iou": MATCH_IOU,
                            "selection": None if mode in ("heuristic", "file", "candidates") else selection_style(cfg)},
               "cases": {}}
    for i, case in enumerate(cases, 1):
        name = case["name"]
        folder = work_dir / name
        log.progress("bench", 100.0 * (i - 1) / len(cases), name)
        ccfg = dict(cfg, niche=case.get("niche") or cfg.get("niche"))
        try:
            prepare_case(case, folder, ccfg, force=force)
            mfile = None
            if mode == "file":
                mfile = find_moments_file(moments_dir, name)
                if not mfile:
                    raise ClipperError(f"no {moments_dir / (name + '.json')} (transcript: "
                                       f"clipper_cli.py transcript \"{folder}\")")
            picks, warns = select_case(folder, ccfg, mode, k, mfile)
        except ClipperError as e:
            msg = str(e).strip().splitlines()[0]
            log(f"Case {name}: skipped ({msg})")
            results["cases"][name] = {"error": msg}
            continue
        # Gold times are in the original video; a downloaded range starts at source_offset.
        shift = float((read_json(folder / "meta.json", {}) or {}).get("source_offset") or 0.0)
        gold = [{**g, "start": g["start"] - shift, "end": g["end"] - shift, "hook_at": g["hook_at"] - shift}
                for g in case["gold"]]
        sc = score_case(picks, gold, k, min_s, max_s)
        sc["picks_detail"] = [{"start": p["start"], "end": p["end"], "score": p["score"], "title": p["title"],
                               "gold": m} for p, m in zip(picks, sc.pop("matched"))]
        sc["warnings"] = warns
        write_json(folder / f"bench_picks-{mode}.json", sc["picks_detail"])
        results["cases"][name] = sc
    log.progress("bench", 100.0, "scored")
    results["average"] = average([c for c in results["cases"].values() if not c.get("error")])
    return results


def default_cases_dir() -> Path:
    from .config import PLUGIN_ROOT
    here = Path.cwd() / "bench" / "cases"
    return here if here.is_dir() else PLUGIN_ROOT / "bench" / "cases"


def results_path(work_dir: Path) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out, n = work_dir / f"results-{stamp}.json", 2
    while out.exists():  # two runs in the same second
        out, n = work_dir / f"results-{stamp}-{n}.json", n + 1
    return out


def describe_picks(results: dict) -> str:
    """One line per pick, for reading next to the table."""
    lines = []
    for name, c in results["cases"].items():
        for p in c.get("picks_detail") or []:
            hit = f"gold #{p['gold'] + 1}" if p["gold"] is not None else "miss"
            lines.append(f"  {name[:24]:<24} {fmt_time(p['start'])}-{fmt_time(p['end'])} {hit:<8} {p['title']}")
    return "\n".join(lines)
