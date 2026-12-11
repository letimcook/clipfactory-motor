"""Moment selection helpers.

* transcript_lines / format_chunk: the compact transcript Claude reads.
* snap_moments: clean up any moments.json (word-boundary snapping, length, overlaps).
* generate_candidates: a shortlist of strong, distinct clip windows (the `candidates` command).
* heuristic_pick: no-AI selection (the top candidates, spread out).
* judge_pick: standalone selection through an OpenAI-compatible API: candidates -> rubric
  judging -> pairwise tie-breaks -> critic (JUDGE_RUBRIC, CRITIC_QUESTIONS).
* llm_pick + parse_llm_json: the older one-shot standalone selection (ai.selection: oneshot).
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

from .audio import loud_seconds
from .util import ClipperError, fmt_time, log, parse_time

SELECTION_RULES = """\
SELECTION RULES
- Strong hook in the first 2 seconds: start AT the most interesting line or punchline, not the slow setup.
- Self-contained: makes sense with no context. Has a clear payoff or ending.
- Length between {min_s} and {max_s} seconds.
- Never start or end mid-sentence (times are snapped to word boundaries automatically, with 0.3 s padding before and 0.5 s after).
- Avoid ad reads/sponsor segments, dead air, repeated content, and anything containing banned words. Follow the campaign brief.
- Loud peaks (LOUD), laughter (LAUGH), applause or cheering (APPLAUSE), fast excited talking (FAST), a raised voice (PITCH), rapid back-and-forth between speakers (BACK-AND-FORTH), strong opinions, surprising facts, conflict, emotional moments and story moments score high.
- No overlapping clips. Spread picks across the whole video, not all from one section.
- Most clips are one continuous stretch. If the setup and the payoff are far apart, you may join up to 3 segments into one clip (in time order, total length still {min_s}-{max_s} s). Only do this when the joined clip reads naturally with no missing context, and say so in reason. Filler words (um, uh) and long pauses are cut automatically.
- Captions: 3 distinct variants per clip (different wording and angle: e.g. a curiosity hook, a bold quote/claim, a question to the viewer). Do NOT add hashtags or @mentions yourself; the required ones are added automatically.
"""

MARKS_LEGEND = ("🔊 LOUD = loudness peak, 😂 LAUGH = laughter, 👏 APPLAUSE = applause/cheering, "
                "⚡ FAST = unusually fast talking, ↑ PITCH = raised voice, ✂ CUT = camera/scene cut, "
                "⇄ BACK-AND-FORTH = rapid speaker changes")

MOMENT_SCHEMA = """\
Output a JSON array, best clip first:
[{"start": 754.2, "end": 801.0, "title": "Short punchy title", "score": 9,
  "reason": "why this will hold attention", "captions": ["variant 1", "variant 2", "variant 3"]}]
start/end are seconds in the video (decimals ok). score is 1-10.
Optional "headline": up to 6 words shown on screen for the first seconds (when headlines
are on): a curiosity hook, not a spoiler, no clickbait lies. Defaults to the title.
To join parts of the video into one clip, add "segments": [[754.2, 770.0], [842.5, 861.0]]
(up to 3, in time order); start/end are then the first segment's start and the last one's end."""

# Extra rules, shown only when the matching setting is "auto" (cold_open / loop_endings).
COLD_OPEN_RULE = (
    "- Cold open (optional): if the best line is more than 5 seconds in and the clip can't simply start "
    "there, add \"cold_open\": [start, end] (2-6 s around that line, inside the clip). The clip then opens "
    "with that line, hard-cuts back to the beginning and plays in full, so the line is heard twice.")
LOOP_RULE = (
    "- Loop ending (optional): if the clip's last sentence leads naturally back into its first line (a "
    "question the opening answers, \"and he said...\" before a quote), add \"loop\": true. The end is moved "
    "to the best sentence end nearby that is followed by a pause, and the tail is trimmed so the clip "
    "replays seamlessly.")

# Cold open: the repeated line's length, and how far into the clip it must start to be worth it.
COLD_OPEN_MIN, COLD_OPEN_MAX = 2.0, 6.0
COLD_OPEN_MIN_OFFSET = 3.0
# Loop endings: padding before the first word, sound kept after the last word (faded out at
# render), how far (s) the end may move, and the pause needed after the last word.
LOOP_PAD_BEFORE = 0.1
LOOP_TAIL = 0.15
LOOP_SEARCH = 3.0
LOOP_MIN_PAUSE = 0.25
# Endings that lead into whatever comes next: a question, a colon or trailing dots, or a
# reporting/pointing word ("... and he said." -> the opening quote plays).
LOOP_LEAD_IN_WORDS = {"said", "says", "asked", "goes", "went", "like", "this", "why", "how", "what"}


def feature_mode(cfg: dict, key: str) -> str:
    """'auto' or 'off' for cold_open / loop_endings (YAML turns a bare off/on into False/True)."""
    v = str(cfg.get(key) if cfg.get(key) is not None else "off").strip().lower()
    return "auto" if v in ("auto", "on", "true", "yes", "1") else "off"


def selection_rules(cfg: dict) -> str:
    """SELECTION_RULES for this config, plus the cold-open / loop rules when they are on."""
    rules = SELECTION_RULES.format(min_s=cfg["min_seconds"], max_s=cfg["max_seconds"])
    if feature_mode(cfg, "cold_open") == "auto":
        rules += COLD_OPEN_RULE + "\n"
    if feature_mode(cfg, "loop_endings") == "auto":
        rules += LOOP_RULE + "\n"
    return rules

# Every weight the no-AI heuristic uses, in one place. A candidate clip's score is the sum of
# weight x feature. Features marked [signals] come from signals.json and are 0 without it.
HEURISTIC_WEIGHTS = {
    # transcript + loudness (the original heuristic)
    "loud": 1.6,          # loudness-peak seconds per 10 s of clip
    "laugh": 1.2,         # laughs: model laughter events when available, else "haha"/"(laughs)" in the text
    "hot_word": 0.6,      # each strong word (never, insane, million, ...)
    "question": 0.4,      # each "?"
    "exclaim": 0.5,       # each "!"
    "digits": 0.4,        # sqrt(number of digits): numbers make concrete claims
    "hook": 1.5,          # a strong word or question in the first 12 words
    "dead_air": -2.5,     # under 1.4 words per second
    "ad": -8.0,           # sponsor read / "use code" / "subscribe"
    # [signals]
    "applause": 1.0,      # applause or cheering events in the clip (max 3)
    "fast_speech": 1.0,   # share of seconds where speech_rate_z > 1.5
    "pitch_jump": 1.5,    # share of seconds where pitch_z > 1.5 (raised, excited voice)
    "animated": 0.8,      # pitch range vs the video's typical range: -1 (flat) .. +1 (lively)
    "energy_hook": 0.6,   # mean energy_z of the first 3 s, clipped to -1..2 (strong opening)
    "motion": 0.5,        # mean motion z-score, clipped to -1..2 (action on screen)
    "cuts": 0.2,          # scene cuts per 10 s, max 2 (visual variety)
    "music": -1.5,        # share of seconds where music > 0.5 (intros, breaks, copyright risk)
    "back_and_forth": 0.8,  # share of seconds with turn_rate >= TURNS_FAST (needs diarization)
    # [topics] (topics.json: sentence embeddings, or word overlap without the model)
    "topic_shift": -1.0,  # strongest topic change in the middle half of the clip (0..2, z-score above 1)
}
# Thresholds for transcript marks and features.
FAST_Z = 1.5
PITCH_Z = 1.5
TURNS_FAST = 9.0   # speaker changes per minute that count as rapid back-and-forth

LAUGH_RE = re.compile(r"\b(ha(ha)+|lol|lmao|\(laugh\w*\)|\[laugh\w*\]|laughing|laughter)\b", re.I)
SENT_END_RE = re.compile(r"[.!?…][\"')\]]*$")
AD_RE = re.compile(r"(sponsor|promo code|use code|discount code|brought to you by|link in (the )?description|"
                   r"check out .* (dot com|\.com)|smash (that|the) like|subscribe)", re.I)
HOT_WORDS = re.compile(r"\b(never|always|crazy|insane|secret|truth|nobody|everyone|worst|best|million|"
                       r"billion|money|fight|hate|love|died|dead|shocked|honestly|actually|wrong|lie|"
                       r"lied|scared|biggest|craziest|wild|unbelievable|mistake|regret|fired|broke|rich)\b", re.I)


# ---------------------------------------------------------------- transcript
def transcript_lines(transcript: dict, loud: dict, max_line_s: float = 14.0, signals: dict | None = None) -> list[dict]:
    """Group words into readable lines of up to ~max_line_s seconds, broken at sentence ends
    and at speaker changes (when words carry a "speaker" from diarize.load_transcript).

    Marks come from loudness and the text, plus signals.json when given: model-detected
    laughter/applause, fast speech, raised pitch, scene cuts and rapid speaker changes."""
    from .signals import SignalView
    sv = SignalView(signals)
    lines, cur = [], []
    for seg in transcript.get("segments", []):
        words = seg.get("words") or []
        if not words:
            continue
        for w in words:
            if cur and (w["start"] - cur[-1]["end"] > 1.5 or w["end"] - cur[0]["start"] > max_line_s
                        or w.get("speaker") != cur[-1].get("speaker")):
                lines.append(cur)
                cur = []
            cur.append(w)
            if SENT_END_RE.search(w["word"]) and w["end"] - cur[0]["start"] > 4:
                lines.append(cur)
                cur = []
    if cur:
        lines.append(cur)
    out = []
    for ws in lines:
        text = " ".join(w["word"] for w in ws).strip()
        a, b = ws[0]["start"], ws[-1]["end"]
        marks = []
        n_loud = loud_seconds(loud, math.floor(a), math.ceil(b))
        if n_loud:
            marks.append("🔊 LOUD" + ("x%d" % n_loud if n_loud > 1 else ""))
        if LAUGH_RE.search(text) or sv.count("laughter", a, b):
            marks.append("😂 LAUGH")
        if sv.count(("applause", "cheer"), a, b):
            marks.append("👏 APPLAUSE")
        # Line averages: a single fast or high second inside a 14 s line is noise.
        if sv.mean("speech_rate_z", a, b) > FAST_Z:
            marks.append("⚡ FAST")
        if sv.mean("pitch_z", a, b) > PITCH_Z:
            marks.append("↑ PITCH")
        if sv.count("scene_cut", a, b):
            marks.append("✂ CUT")
        if sv.mean("turn_rate", a, b) >= TURNS_FAST:
            marks.append("⇄ BACK-AND-FORTH")
        ln = {"start": a, "end": b, "text": text, "marks": marks}
        spk = ws[0].get("speaker")
        if spk:
            ln["speaker"] = spk
            ln["speaker_changed"] = not out or out[-1].get("speaker") != spk
        out.append(ln)
    return out


def chunk_lines(lines: list[dict], minutes: float) -> list[list[dict]]:
    if not lines:
        return []
    size = max(60.0, minutes * 60)
    chunks, cur, base = [], [], lines[0]["start"]
    for ln in lines:
        if cur and ln["start"] - base >= size:
            chunks.append(cur)
            cur, base = [], ln["start"]
        cur.append(ln)
    if cur:
        chunks.append(cur)
    return chunks


def format_line(ln: dict, hours: bool, show_speaker: bool = False) -> str:
    """[mm:ss] text  marks, with "S2: " before the text when the speaker changes (or show_speaker)."""
    m = ("  " + " ".join(ln["marks"])) if ln["marks"] else ""
    who = f"{ln['speaker']}: " if ln.get("speaker") and (show_speaker or ln.get("speaker_changed")) else ""
    return f"[{fmt_time(ln['start'], hours)}] {who}{ln['text']}{m}"


# ------------------------------------------------------------------ snapping
def _is_sentence_start(words: list[dict], i: int) -> bool:
    if i == 0:
        return True
    prev = words[i - 1]
    return bool(SENT_END_RE.search(prev["word"])) or words[i]["start"] - prev["end"] > 0.6


def _is_sentence_end(words: list[dict], i: int) -> bool:
    if i == len(words) - 1:
        return True
    return bool(SENT_END_RE.search(words[i]["word"])) or words[i + 1]["start"] - words[i]["end"] > 0.6


def _start_index(words, t, search=2.0):
    idx = next((i for i, w in enumerate(words) if w["end"] > t), len(words) - 1)
    best = None
    for i in range(max(0, idx - 40), min(len(words), idx + 40)):
        if abs(words[i]["start"] - t) <= search and _is_sentence_start(words, i):
            if best is None or abs(words[i]["start"] - t) < abs(words[best]["start"] - t):
                best = i
    return best if best is not None else idx


def _end_index(words, t, search=2.0):
    idx = max((i for i, w in enumerate(words) if w["start"] < t), default=0)
    best = None
    for i in range(max(0, idx - 40), min(len(words), idx + 40)):
        if abs(words[i]["end"] - t) <= search and _is_sentence_end(words, i):
            if best is None or abs(words[i]["end"] - t) < abs(words[best]["end"] - t):
                best = i
    return best if best is not None else idx


def _bounds(words, si, ei, pad_before=0.3, pad_after=0.5):
    start = words[si]["start"] - pad_before
    if si > 0:
        start = max(start, words[si - 1]["end"] + 0.02)
    end = words[ei]["end"] + pad_after
    if ei + 1 < len(words):
        end = min(end, max(words[ei + 1]["start"] - 0.05, words[ei]["end"] + 0.12))
    return max(0.0, start), end


MAX_SEGMENTS = 3
MIN_SEGMENT_SECONDS = 1.5


def moment_spans(m: dict) -> list[list[float]]:
    """The stretches of video a moment plays: its segments, or [start, end]."""
    return m.get("segments") or [[m["start"], m["end"]]]


def spans_overlap(m1: dict, m2: dict, margin: float = 1.0) -> bool:
    return any(a1 < b2 + margin and a2 < b1 + margin
               for a1, b1 in moment_spans(m1) for a2, b2 in moment_spans(m2))


def _parse_segments(raw) -> list[tuple[float, float]] | None:
    """[[start, end], ...] or [{"start":..,"end":..}, ...] -> [(s, e)], or None."""
    if not isinstance(raw, list) or not raw:
        return None
    out = []
    for seg in raw:
        try:
            if isinstance(seg, dict):
                s, e = parse_time(seg.get("start")), parse_time(seg.get("end"))
            else:
                s, e = parse_time(seg[0]), parse_time(seg[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if s is not None and e is not None:
            out.append((min(s, e), max(s, e)))
    return out or None


def _snap_segments(segs, words, lo, hi, max_s, k, warnings) -> list[tuple[int, int, float, float]]:
    """Snap each segment to sentence boundaries, in time order, merging parts that touch,
    at most MAX_SEGMENTS, total no longer than max_s. Returns [(si, ei, start, end)]."""
    segs = sorted((max(s, lo), min(e, hi)) for s, e in segs)
    usable = [(s, e) for s, e in segs if e - s >= MIN_SEGMENT_SECONDS]
    if len(usable) < len(segs):
        warnings.append(f"Moment {k + 1}: dropped {len(segs) - len(usable)} segment(s) shorter than "
                        f"{MIN_SEGMENT_SECONDS:.1f}s or outside the time range.")
    parts: list[list] = []
    for s, e in usable:
        si, ei = _start_index(words, s), _end_index(words, e)
        if ei < si:
            ei = si
        if parts and si <= parts[-1][1] + 1:
            parts[-1][1] = max(parts[-1][1], ei)   # overlapping/touching parts become one
        else:
            parts.append([si, ei])
    # Parts whose snapped bounds touch also merge (less than 1 s apart is not worth a splice).
    merged: list[list] = []
    for si, ei in parts:
        if merged and _bounds(words, si, ei)[0] - _bounds(words, *merged[-1])[1] < 1.0:
            merged[-1][1] = max(merged[-1][1], ei)
        else:
            merged.append([si, ei])
    if len(merged) > MAX_SEGMENTS:
        warnings.append(f"Moment {k + 1} has {len(merged)} segments; only the first {MAX_SEGMENTS} are used.")
        merged = merged[:MAX_SEGMENTS]
    out = [(si, ei, *_bounds(words, si, ei)) for si, ei in merged]
    # Too long in total: shorten the last part at a sentence end, or drop it.
    while len(out) > 1 and sum(b - a for _, _, a, b in out) > max_s:
        si, ei, a, _ = out[-1]
        room = max_s - sum(b - a for _, _, a, b in out[:-1])
        fit = [i for i in range(si, ei + 1) if words[i]["end"] + 0.5 - a <= room]
        ends = [i for i in fit if _is_sentence_end(words, i)]
        if ends and words[ends[-1]]["end"] - a >= MIN_SEGMENT_SECONDS:
            out[-1] = (si, ends[-1], *_bounds(words, si, ends[-1]))
            warnings.append(f"Moment {k + 1}: joined parts were longer than {max_s:.0f}s; "
                            "shortened the last part.")
            break
        warnings.append(f"Moment {k + 1}: joined parts were longer than {max_s:.0f}s; dropped the last part.")
        out.pop()
    return out


# Fields the review page (`review` command) adds to a moment; carried through to clips.json.
# (headline, cold_open and loop are moment fields of their own, handled below.)
REVIEW_KEYS = ("approved", "reject_reason", "note", "keep_times", "original")


def _exact_moment(m: dict, s: float, e: float, words: list[dict], lo: float, hi: float, cfg: dict,
                  k: int, banned: list[str], warnings: list[str], loop: bool = False) -> dict | None:
    """A moment whose times the user set by hand in the review page ("keep_times": true):
    no snapping to sentences, only kept inside the video and joined parts tidied up. Its
    cold_open is kept as it is when it still lies inside the clip (see _keep_cold_open)."""
    min_s, max_s = float(cfg["min_seconds"]), float(cfg["max_seconds"])
    raw = _parse_segments(m.get("segments")) or [(s, e)]
    spans: list[list[float]] = []
    for a, b in sorted((max(a, lo), min(b, hi)) for a, b in raw):
        if b - a < (MIN_SEGMENT_SECONDS if len(raw) > 1 else 2.0):
            continue
        if spans and a <= spans[-1][1] + 0.05:
            spans[-1][1] = max(spans[-1][1], b)   # overlapping parts become one
        else:
            spans.append([a, b])
    if not spans:
        warnings.append(f"Moment {k + 1} ({fmt_time(s)}) is too short or outside the video; skipped.")
        return None
    if len(spans) > MAX_SEGMENTS:
        warnings.append(f"Moment {k + 1} has {len(spans)} segments; only the first {MAX_SEGMENTS} are used.")
        spans = spans[:MAX_SEGMENTS]
    total = sum(b - a for a, b in spans)
    if not min_s <= total <= max_s:
        warnings.append(f"Moment {k + 1} ({fmt_time(spans[0][0])}) is {total:.0f}s (allowed {min_s:.0f}-"
                        f"{max_s:.0f}s); kept as you set it.")
    text = " … ".join(" ".join(w["word"] for w in words if a <= (w["start"] + w["end"]) / 2 <= b)
                      for a, b in spans)
    segs = [[round(a, 2), round(b, 2)] for a, b in spans] if len(spans) > 1 else None
    return _moment_record(m, spans[0][0], spans[-1][1], total, text, banned, warnings, segments=segs, loop=loop)


def _keep_cold_open(m: dict, rec: dict, words: list[dict], cold_on: bool, ignored: dict, k: int,
                    warnings: list[str]) -> None:
    """Cold open of an exact-times moment: used as it is when it is 2-6 s inside one part of
    the clip (it was snapped when first rendered, so re-rendering stays cached), snapped
    again otherwise."""
    raw = _parse_segments([m["cold_open"]]) if isinstance(m.get("cold_open"), (list, tuple, dict)) else None
    if raw and cold_on:
        a, b = raw[0]
        spans = moment_spans(rec)
        pos = next((i for i, (x, y) in enumerate(spans) if x - 0.01 <= a and b <= y + 0.01), None)
        offset = sum(y - x for x, y in spans[:pos]) + a - spans[pos][0] if pos is not None else -1
        if COLD_OPEN_MIN - 0.01 <= b - a <= COLD_OPEN_MAX + 0.01 and offset >= COLD_OPEN_MIN_OFFSET:
            rec["cold_open"] = [round(a, 2), round(b, 2)]
            rec["duration"] = round(rec["duration"] + b - a, 2)
            return
    _add_cold_open(m, rec, words, cold_on, ignored, k, warnings)


def _truthy(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "yes", "1", "on")


def _leads_in(word: str) -> bool:
    """Does a clip ending on this word lead into whatever plays next (the opening line)?"""
    w = word.strip()
    return bool(re.search(r"(\?|:|…|\.\.\.)[\"')\]]*$", w)) or re.sub(r"[^\w']", "", w).lower() in LOOP_LEAD_IN_WORDS


def loop_end(words: list[dict], si: int, ei: int, lo_t: float, hi_t: float) -> int | None:
    """Index of the best last word for a clip that loops, or None if there is no clean one.

    Candidates are sentence ends after word si, within LOOP_SEARCH seconds of the current
    last word ei, ending between lo_t and hi_t, and followed by a pause of at least
    LOOP_MIN_PAUSE (so the cut lands in silence, not on the next word). Score: the pause
    (up to 1 s) + 0.5 when the last words lead into the opening line (_leads_in), minus
    0.15 per second the end moves. Ties keep the earlier end."""
    cur = words[ei]["end"]
    best, best_score = None, 0.0
    for j in range(si, len(words)):
        t = words[j]["end"]
        if t > min(hi_t, cur + LOOP_SEARCH) + 1e-6:
            break
        if t < max(lo_t, cur - LOOP_SEARCH) - 1e-6 or not _is_sentence_end(words, j):
            continue
        pause = words[j + 1]["start"] - t if j + 1 < len(words) else 1.0
        if pause < LOOP_MIN_PAUSE:
            continue
        score = min(pause, 1.0) + (0.5 if _leads_in(words[j]["word"]) else 0.0) - 0.15 * abs(t - cur)
        if best is None or score > best_score + 1e-9:
            best, best_score = j, score
    return best


def _snap_cold_open(raw, words: list[dict], spans: list[list[float]], k: int,
                    warnings: list[str]) -> list[float] | None:
    """Snap a cold_open [start, end] to word boundaries inside the clip, 2-6 s long.
    Returns [start, end] in video seconds, or None (with a warning) when it can't be used."""
    s, e = raw
    mid = (s + e) / 2
    pos = next((i for i, (a, b) in enumerate(spans) if a <= mid <= b), None)
    if pos is None:
        warnings.append(f"Moment {k + 1}: cold_open {fmt_time(s)}-{fmt_time(e)} isn't inside the clip; ignored.")
        return None
    lo, hi = spans[pos]
    inside = [i for i, w in enumerate(words) if w["start"] >= lo - 0.01 and w["end"] <= hi + 0.01]
    if not inside:
        return None
    first, last = inside[0], inside[-1]

    def bounds(i, j):
        a, b = _bounds(words, i, j, pad_before=0.1, pad_after=0.25)
        return max(a, lo), min(b, hi)

    si = min(max(_start_index(words, max(s, lo), search=1.0), first), last)
    ei = min(max(_end_index(words, min(e, hi), search=1.0), si), last)
    a, b = bounds(si, ei)
    if b - a > COLD_OPEN_MAX:
        fit = [j for j in range(si, ei + 1) if bounds(si, j)[1] - a <= COLD_OPEN_MAX]
        ends = [j for j in fit if _is_sentence_end(words, j) and bounds(si, j)[1] - a >= COLD_OPEN_MIN]
        ei = ends[-1] if ends else (fit[-1] if fit else si)
        a, b = bounds(si, ei)
    while b - a < COLD_OPEN_MIN and ei < last and bounds(si, ei + 1)[1] - a <= COLD_OPEN_MAX:
        ei += 1
        a, b = bounds(si, ei)
    if not COLD_OPEN_MIN - 0.01 <= b - a <= COLD_OPEN_MAX + 0.01:
        warnings.append(f"Moment {k + 1}: cold_open must be {COLD_OPEN_MIN:.0f}-{COLD_OPEN_MAX:.0f}s of speech "
                        f"inside the clip (got {b - a:.1f}s); ignored.")
        return None
    offset = sum(y - x for x, y in spans[:pos]) + a - lo
    if offset < COLD_OPEN_MIN_OFFSET:
        warnings.append(f"Moment {k + 1}: cold_open starts {offset:.1f}s into the clip, which already opens "
                        "with that line; ignored.")
        return None
    return [round(a, 2), round(b, 2)]


def _add_cold_open(m: dict, rec: dict, words: list[dict], cold_on: bool, ignored: dict, k: int,
                   warnings: list[str]) -> None:
    """Validate m's cold_open against the snapped clip and store it in rec (its length is
    added to the duration: the line plays twice)."""
    raw = m.get("cold_open")
    if not raw:
        return
    span = _parse_segments([raw]) if isinstance(raw, (list, tuple, dict)) else None
    if not span:
        warnings.append(f"Moment {k + 1}: cold_open should be [start, end]; ignored.")
        return
    if not cold_on:
        ignored["cold_open"] += 1
        return
    co = _snap_cold_open(span[0], words, moment_spans(rec), k, warnings)
    if co:
        rec["cold_open"] = co
        rec["duration"] = round(rec["duration"] + co[1] - co[0], 2)


def _moment_record(m: dict, a: float, b: float, duration: float, text: str, banned: list[str],
                   warnings: list[str], segments: list | None = None, loop: bool = False) -> dict:
    hits = [bw for bw in banned if re.search(r"\b" + re.escape(bw) + r"\b", text.lower())]
    caps = [str(c).strip() for c in (m.get("captions") or []) if str(c).strip()]
    title = str(m.get("title") or text[:60]).strip()
    while len(caps) < 3:
        caps.append([title, text[:120], f"{title} 👀"][len(caps)])
    try:
        score = float(m.get("score", 5))
    except (TypeError, ValueError):
        score = 5.0
    rec = {"start": round(a, 2), "end": round(b, 2), "duration": round(duration, 2),
           "title": title, "score": round(score, 1), "reason": str(m.get("reason") or "").strip(),
           "captions": caps[:3], "text": text, "banned_hits": hits}
    if segments:
        rec["segments"] = segments
    headline = " ".join(str(m.get("headline") or "").split())
    if headline:
        rec["headline"] = headline
    if loop:
        rec["loop"] = True
    rec.update({k: m[k] for k in REVIEW_KEYS if m.get(k) is not None})
    if hits:
        warnings.append(f"'{title}' contains banned word(s): {', '.join(hits)}.")
    return rec


def snap_moments(moments: list[dict], words: list[dict], cfg: dict, window: list[float] | None = None,
                 n: int | None = None, prior: tuple[float, float] | None = None) -> tuple[list[dict], list[str]]:
    """Snap to word/sentence boundaries, enforce length, drop overlaps. Returns (clean, warnings).

    prior: the user's typical (start, end) adjustment from their review edits (taste.py),
    added to picked times before snapping. Not applied to times the user set by hand."""
    warnings: list[str] = []
    if not words:
        raise ClipperError("The transcript has no words (silent video or no speech found).")
    min_s, max_s = float(cfg["min_seconds"]), float(cfg["max_seconds"])
    banned = [b.lower() for b in (cfg.get("campaign") or {}).get("banned_words") or [] if b]
    lo, hi = (window or [words[0]["start"], words[-1]["end"]])
    cold_on = feature_mode(cfg, "cold_open") == "auto"
    loops_on = feature_mode(cfg, "loop_endings") == "auto"
    ignored = {"cold_open": 0, "loop": 0}
    cleaned = []
    for k, m in enumerate(moments):
        want_loop = _truthy(m.get("loop"))
        if want_loop and not loops_on:
            ignored["loop"] += 1
            want_loop = False
        loop = False
        try:
            s, e = parse_time(m.get("start")), parse_time(m.get("end"))
        except (TypeError, ValueError):
            s = e = None
        if s is None or e is None:
            warnings.append(f"Moment {k + 1} has no valid start/end; skipped.")
            continue
        if e < s:
            s, e = e, s
        if m.get("keep_times"):
            rec = _exact_moment(m, s, e, words, lo, hi, cfg, k, banned, warnings, loop=want_loop)
            if rec:
                cleaned.append(rec)
                if m.get("cold_open"):
                    _keep_cold_open(m, rec, words, cold_on, ignored, k, warnings)
            continue
        parts = None
        raw_segs = _parse_segments(m.get("segments"))
        if prior and any(prior) and not m.get("original"):
            s, e = s + prior[0], max(s + prior[0] + 1.0, e + prior[1])
            if raw_segs:
                raw_segs = sorted(raw_segs)
                raw_segs[0] = (raw_segs[0][0] + prior[0], raw_segs[0][1])
                raw_segs[-1] = (raw_segs[-1][0], raw_segs[-1][1] + prior[1])
        if raw_segs:
            parts = _snap_segments(raw_segs, words, lo, hi, max_s, k, warnings)
            if parts and len(parts) == 1:
                s, e = parts[0][2], parts[0][3]
                parts = None
            elif not parts:
                warnings.append(f"Moment {k + 1} has no usable segments; using its start/end instead.")
        if parts and want_loop:
            si_l, ei_l, a_l, _ = parts[-1]
            room = max_s - sum(b - a for _, _, a, b in parts[:-1])
            j = loop_end(words, si_l, ei_l, min(a_l + MIN_SEGMENT_SECONDS, words[ei_l]["end"]),
                         a_l + room - LOOP_TAIL)
            if j is None:
                warnings.append(f"Moment {k + 1}: no clean loop point near the end (a sentence end followed "
                                "by a pause); kept a normal ending.")
            else:
                parts[-1] = (si_l, j, a_l, _bounds(words, si_l, j, pad_after=LOOP_TAIL)[1])
                s0 = parts[0]
                parts[0] = (s0[0], s0[1], _bounds(words, s0[0], s0[1], pad_before=LOOP_PAD_BEFORE)[0], s0[3])
                loop = True
        if parts:
            total = sum(b - a for _, _, a, b in parts)
            if total < min_s:
                warnings.append(f"Moment {k + 1} ({fmt_time(parts[0][2])}) joins to only {total:.0f}s "
                                f"(min {min_s:.0f}s); kept anyway.")
            text = " … ".join(" ".join(w["word"] for w in words[si:ei + 1]) for si, ei, _, _ in parts)
            cleaned.append(_moment_record(m, parts[0][2], parts[-1][3], total, text, banned, warnings,
                                          segments=[[round(a, 2), round(b, 2)] for _, _, a, b in parts],
                                          loop=loop))
            _add_cold_open(m, cleaned[-1], words, cold_on, ignored, k, warnings)
            continue
        s, e = max(s, lo), min(e, hi)
        if e - s < 2:
            warnings.append(f"Moment {k + 1} ({fmt_time(s)}) is outside the video/time range; skipped.")
            continue
        si, ei = _start_index(words, s), _end_index(words, e)
        if ei < si:
            ei = si
        a, b = _bounds(words, si, ei)
        # Too long: cut at the last sentence end that fits, else the last word that fits.
        if b - a > max_s:
            fit = [i for i in range(si, ei + 1) if words[i]["end"] + 0.5 - a <= max_s]
            ends = [i for i in fit if _is_sentence_end(words, i) and words[i]["end"] - a >= min_s]
            ei = (ends[-1] if ends else (fit[-1] if fit else si))
            a, b = _bounds(words, si, ei)
        # Too short: extend to following sentence ends while it fits.
        if b - a < min_s:
            j = ei
            while j + 1 < len(words) and words[j + 1]["end"] + 0.5 - a <= max_s and words[j + 1]["end"] <= hi:
                j += 1
                if _is_sentence_end(words, j) and words[j]["end"] + 0.5 - a >= min_s:
                    break
            ei = j
            a, b = _bounds(words, si, ei)
            if b - a < min_s:
                warnings.append(f"Moment {k + 1} ({fmt_time(a)}) is only {b - a:.0f}s (min {min_s:.0f}s); kept anyway.")
        if want_loop:
            a0 = _bounds(words, si, ei, pad_before=LOOP_PAD_BEFORE)[0]
            j = loop_end(words, si, ei, min(a0 + min_s - LOOP_TAIL, words[ei]["end"]), a0 + max_s - LOOP_TAIL)
            if j is None:
                warnings.append(f"Moment {k + 1} ({fmt_time(a)}): no clean loop point near the end (a sentence "
                                "end followed by a pause); kept a normal ending.")
            else:
                ei, loop = j, True
                a, b = _bounds(words, si, ei, pad_before=LOOP_PAD_BEFORE, pad_after=LOOP_TAIL)
        text = " ".join(w["word"] for w in words[si:ei + 1])
        cleaned.append(_moment_record(m, a, b, b - a, text, banned, warnings, loop=loop))
        _add_cold_open(m, cleaned[-1], words, cold_on, ignored, k, warnings)
    if ignored["cold_open"]:
        warnings.append(f"{ignored['cold_open']} moment(s) have a cold_open but cold_open is off in the "
                        "settings; ignored (set cold_open: auto to use them).")
    if ignored["loop"]:
        warnings.append(f"{ignored['loop']} moment(s) ask for a loop ending but loop_endings is off in the "
                        "settings; ignored (set loop_endings: auto to use them).")
    cleaned.sort(key=lambda x: -x["score"])
    chosen: list[dict] = []
    for m in cleaned:
        clash = next((c for c in chosen if spans_overlap(m, c)), None)
        if clash:
            warnings.append(f"'{m['title']}' overlaps '{clash['title']}'; dropped the lower-scored one.")
            continue
        chosen.append(m)
    if n:
        chosen = chosen[:n]
    return chosen, warnings


# ----------------------------------------------------------------- heuristic
def _sentences(words: list[dict]) -> list[tuple[int, int]]:
    out, s = [], 0
    for i in range(len(words)):
        if _is_sentence_end(words, i):
            out.append((s, i))
            s = i + 1
    return out


def signal_features(sv, a: float, b: float) -> dict:
    """The [signals] features of HEURISTIC_WEIGHTS for the clip a..b (all 0 without signals)."""
    if not sv:
        return {}
    f = {}
    f["applause"] = min(3, sv.count(("applause", "cheer"), a, b))
    f["fast_speech"] = sv.share_above("speech_rate_z", FAST_Z, a, b)
    f["pitch_jump"] = sv.share_above("pitch_z", PITCH_Z, a, b)
    if sv.has("pitch_range") and sv.median_range > 0:
        f["animated"] = max(-1.0, min(1.0, sv.mean("pitch_range", a, b) / sv.median_range - 1))
    if sv.has("energy_z"):
        f["energy_hook"] = max(-1.0, min(2.0, sv.mean("energy_z", a, min(b, a + 3))))
    if sv.has("motion"):
        f["motion"] = max(-1.0, min(2.0, sv.mean("motion_z", a, b)))
    f["cuts"] = min(2.0, sv.count("scene_cut", a, b) / max(1.0, (b - a) / 10))
    f["music"] = sv.share_above("music", 0.5, a, b)
    f["back_and_forth"] = sv.share_above("turn_rate", TURNS_FAST - 1e-9, a, b)
    return f


# ---------------------------------------------------------------- candidates
# A shortlist keeps a candidate only if it overlaps every higher-scored one by less than this
# (intersection over union), and at most CANDIDATE_SPREAD[1] of the list may sit in any
# CANDIDATE_SPREAD[0] of the runtime, so one loud section can't fill it.
CANDIDATE_NMS_IOU = 0.35
CANDIDATE_SPREAD = (0.10, 0.30)


def _banned(cfg: dict) -> list[str]:
    return [b.lower() for b in (cfg.get("campaign") or {}).get("banned_words") or [] if b]


def sentence_windows(words: list[dict], min_s: float, max_s: float) -> list[tuple[int, int]]:
    """One window per sentence start: (first word, last word), ending at the first sentence
    end past the middle of min/max (or the last one that still fits)."""
    target = (min_s + max_s) / 2
    sents = _sentences(words)
    out = []
    for k, (si, _) in enumerate(sents):
        a = words[si]["start"]
        best_end = None
        for (_, ej) in sents[k:]:
            d = words[ej]["end"] - a
            if d > max_s:
                break
            if d >= min_s:
                best_end = ej
                if d >= target:
                    break
        if best_end is not None:
            out.append((si, best_end))
    return out


def window_features(words: list[dict], si: int, ei: int, loud: dict, sv, topics=None) -> dict:
    """Every HEURISTIC_WEIGHTS feature for words[si..ei] (missing = 0)."""
    a, b = words[si]["start"], words[ei]["end"]
    text = " ".join(w["word"] for w in words[si:ei + 1])
    low = text.lower()
    dur = b - a
    first = " ".join(w["word"] for w in words[si:min(si + 12, ei + 1)])
    laughs = len(LAUGH_RE.findall(low))
    if sv.has_audio_events:
        laughs = max(laughs, min(3, sv.count("laughter", a, b)))
    f = {"loud": loud_seconds(loud, a, b) / max(1.0, dur / 10), "laugh": laughs,
         "hot_word": len(HOT_WORDS.findall(low)), "question": low.count("?"), "exclaim": low.count("!"),
         "digits": len(re.findall(r"\d", low)) ** 0.5,
         "hook": 1.0 if (HOT_WORDS.search(first) or "?" in first) else 0.0,
         "dead_air": 1.0 if (ei - si + 1) / max(dur, 1) < 1.4 else 0.0,
         "ad": 1.0 if AD_RE.search(low) else 0.0}
    f.update(signal_features(sv, a, b))
    if topics:
        f["topic_shift"] = min(2.0, max(0.0, topics.shift_in(a, b) - topics.SHIFT_Z))
    return f


def window_iou(a: dict, b: dict) -> float:
    inter = min(a["end"], b["end"]) - max(a["start"], b["start"])
    if inter <= 0:
        return 0.0
    return inter / (max(a["end"], b["end"]) - min(a["start"], b["start"]))


def nms(cands: list[dict], iou: float = CANDIDATE_NMS_IOU) -> list[dict]:
    """Non-maximum suppression: best first, drop any candidate overlapping a kept one by more
    than `iou`."""
    kept: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["raw"]):
        if all(window_iou(c, k) <= iou for k in kept):
            kept.append(c)
    return kept


def spread_limit(cands: list[dict], k: int, lo: float, hi: float,
                 window_share: float = CANDIDATE_SPREAD[0], max_share: float = CANDIDATE_SPREAD[1]) -> list[dict]:
    """Best first, up to k candidates, with at most ceil(max_share * k) of them starting within
    any stretch of window_share of the runtime lo..hi."""
    cap = max(1, math.ceil(max_share * k))
    width = max(1.0, (hi - lo) * window_share)
    chosen: list[dict] = []
    for c in cands:
        if len(chosen) >= k:
            break
        t = c["start"]
        near = sorted(p["start"] for p in chosen if abs(p["start"] - t) <= width) + [t]
        near.sort()
        # Any stretch of `width` holding t can slide right until it starts at a point <= t.
        if any(sum(1 for q in near if p <= q <= p + width) > cap for p in near if p <= t):
            continue
        chosen.append(c)
    return chosen


def _fired(f: dict, loud_n: int) -> list[str]:
    """Short labels for the features that fired, for people and agents reading the list."""
    out = []
    if loud_n:
        out.append("LOUD" + ("x%d" % loud_n if loud_n > 1 else ""))
    labels = [("laugh", "LAUGH"), ("applause", "APPLAUSE"), ("fast_speech", "FAST"), ("pitch_jump", "PITCH"),
              ("cuts", "CUT"), ("hot_word", "strong words"), ("question", "question"), ("hook", "hook words"),
              ("digits", "numbers")]
    out += [lab for key, lab in labels if f.get(key, 0) > (0.1 if key in ("fast_speech", "pitch_jump") else 0)]
    if f.get("energy_hook", 0) > 0.5:
        out.append("loud opening")
    if f.get("motion", 0) > 0.5:
        out.append("motion")
    warn = [("dead_air", "slow/dead air"), ("ad", "AD READ?"), ("topic_shift", "topic shift"), ("music", "music")]
    out += ["-" + lab for key, lab in warn if f.get(key, 0) > (0.3 if key == "music" else 0)]
    return out


def generate_candidates(transcript: dict, loud: dict, signals: dict | None, cfg: dict, k: int | None = 30,
                        topics: dict | None = None) -> list[dict]:
    """Strong clip windows, best first: sentence-aligned, min..max seconds long, scored with
    HEURISTIC_WEIGHTS (text, loudness, signals.json, topic shifts), de-duplicated with
    non-maximum suppression and, when k is given, spread across the video and cut to k.

    topics: a topics.build_topics() result; None computes the cheap word-overlap version."""
    from .signals import SignalView
    from .topics import TopicView, build_topics
    from .transcribe import all_words
    W = HEURISTIC_WEIGHTS
    sv = SignalView(signals)
    words = all_words(transcript)
    if not words:
        raise ClipperError("No speech found in the transcript.")
    min_s, max_s = float(cfg["min_seconds"]), float(cfg["max_seconds"])
    banned = _banned(cfg)
    if topics is None:
        sents = _sentences(words)
        topics = build_topics([" ".join(w["word"] for w in words[a:b + 1]) for a, b in sents],
                              [words[b]["end"] for _, b in sents], cfg, method="tfidf")
    tv = TopicView(topics)
    cands = []
    for si, ei in sentence_windows(words, min_s, max_s):
        text = " ".join(w["word"] for w in words[si:ei + 1])
        low = text.lower()
        if any(re.search(r"\b" + re.escape(bw) + r"\b", low) for bw in banned):
            continue
        f = window_features(words, si, ei, loud, sv, tv)
        raw = sum(W[key] * v for key, v in f.items())
        a, b = words[si]["start"], words[ei]["end"]
        cands.append({"start": a, "end": b, "raw": raw, "text": text, "features": f,
                      "fired": _fired(f, loud_seconds(loud, a, b))})
    if not cands:
        raise ClipperError(f"No stretch of speech between {min_s:.0f} and {max_s:.0f} seconds was found. "
                           "Try a shorter min_seconds.")
    cands = nms(cands)
    if k:
        cands = spread_limit(cands, k, words[0]["start"], words[-1]["end"])
    hi = max(c["raw"] for c in cands)
    lo = min(c["raw"] for c in cands)
    for i, c in enumerate(cands, 1):
        c["id"] = i
        c["score"] = round(1 + 9 * ((c["raw"] - lo) / (hi - lo) if hi > lo else 1), 1)
    return cands


def timed_sentences(words: list[dict]) -> list[dict]:
    """[{"t": start, "text": sentence}] for a run of words (the first/last may be partial)."""
    return [{"t": round(words[a]["start"], 2), "text": " ".join(w["word"] for w in words[a:b + 1])}
            for a, b in _sentences(words)] if words else []


def candidate_record(c: dict, words: list[dict], before: float = 15.0, after: float = 10.0) -> dict:
    """A candidate as written to candidates.json: its timed sentences and the (timed) context
    around it, `before` seconds before and `after` seconds after."""
    ctx_b = [w for w in words if c["start"] - before <= w["start"] < c["start"] - 0.01]
    ctx_a = [w for w in words if c["end"] + 0.01 < w["end"] <= c["end"] + after]
    inside = [w for w in words if c["start"] - 0.01 <= w["start"] and w["end"] <= c["end"] + 0.01]
    return {"id": c["id"], "start": round(c["start"], 2), "end": round(c["end"], 2),
            "duration": round(c["end"] - c["start"], 2), "score": c["score"], "raw": round(c["raw"], 3),
            "fired": c["fired"], "features": {key: round(float(v), 3) for key, v in c["features"].items() if v},
            "text": c["text"], "sentences": timed_sentences(inside),
            "context_before": timed_sentences(ctx_b), "context_after": timed_sentences(ctx_a)}


def load_topics(folder: Path | None, transcript: dict, cfg: dict) -> dict:
    """Topic shifts for this transcript (topics.json in the folder, built when missing/stale)."""
    from .topics import build_topics
    from .transcribe import all_words
    words = all_words(transcript)
    sents = _sentences(words)
    return build_topics([" ".join(w["word"] for w in words[a:b + 1]) for a, b in sents],
                        [words[b]["end"] for _, b in sents], cfg, folder)


# ----------------------------------------------------------------- heuristic
def heuristic_pick(transcript: dict, loud: dict, cfg: dict, n: int, signals: dict | None = None,
                   topics: dict | None = None) -> list[dict]:
    """No-AI selection: generate_candidates(), then the top n, spread out and not overlapping."""
    from .signals import SignalView
    from .transcribe import all_words
    sv = SignalView(signals)
    words = all_words(transcript)
    cands = generate_candidates(transcript, loud, signals, cfg, k=None, topics=topics)
    total = words[-1]["end"] - words[0]["start"]
    spread = max(30.0, total / max(n, 1) * 0.5)
    picked: list[dict] = []
    pool = sorted(cands, key=lambda c: -c["raw"])
    while pool and len(picked) < n:
        best, best_v = None, -1e9
        for c in pool[:400]:
            if any(c["start"] < p["end"] + 1 and p["start"] < c["end"] + 1 for p in picked):
                continue
            near = sum(1 for p in picked if abs(c["start"] - p["start"]) < spread)
            v = c["raw"] - 2.0 * near
            if v > best_v:
                best, best_v = c, v
        if not best:
            break
        picked.append(best)
        pool.remove(best)
    hi = max(c["raw"] for c in picked) or 1
    lo = min(c["raw"] for c in picked)
    out = []
    for c in picked:
        sc = 5 + 4.5 * ((c["raw"] - lo) / (hi - lo) if hi > lo else 1)
        sents_txt = re.split(r"(?<=[.!?])\s+", c["text"])
        hook = max(sents_txt[:3], key=lambda s: len(HOT_WORDS.findall(s)) + ("?" in s), default=c["text"])
        title = _title(hook)
        out.append({"start": c["start"], "end": c["end"], "title": title, "score": round(sc, 1),
                    "reason": "heuristic: " + _reason(c, loud, sv),
                    "captions": [hook[:140], f"Wait for the end... {title.lower()} 😳",
                                 f"Do you agree? \"{_title(sents_txt[-1], 10)}\""]})
    return out


def _title(text: str, n_words: int = 7) -> str:
    words = re.sub(r"[^\w\s'?!]", "", text).split()
    t = " ".join(words[:n_words])
    return (t[:1].upper() + t[1:]) if t else "Clip"


def _reason(c: dict, loud: dict, sv=None) -> str:
    bits = []
    nl = loud_seconds(loud, c["start"], c["end"])
    if nl:
        bits.append(f"{nl} loud seconds")
    if LAUGH_RE.search(c["text"]) or (sv and sv.count("laughter", c["start"], c["end"])):
        bits.append("laughter")
    if sv and sv.count(("applause", "cheer"), c["start"], c["end"]):
        bits.append("applause")
    if sv and sv.share_above("pitch_z", PITCH_Z, c["start"], c["end"]) > 0.1:
        bits.append("raised voice")
    if sv and sv.share_above("speech_rate_z", FAST_Z, c["start"], c["end"]) > 0.1:
        bits.append("fast talking")
    if sv and sv.share_above("turn_rate", TURNS_FAST - 1e-9, c["start"], c["end"]) > 0.2:
        bits.append("back-and-forth")
    hw = len(HOT_WORDS.findall(c["text"]))
    if hw:
        bits.append(f"{hw} strong words")
    if "?" in c["text"]:
        bits.append("questions")
    return ", ".join(bits) or "steady talking segment"


# ----------------------------------------------------------------------- LLM
PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b",
             "key_env": "GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-flash-latest", "key_env": "GEMINI_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-5.4-mini", "key_env": "OPENAI_API_KEY"},
}


def parse_json_objects(text: str) -> list[dict]:
    """Pull a list of JSON objects out of a messy LLM reply (code fences, trailing commas,
    single quotes, unquoted keys, prose around it, {"moments": [...]} wrappers).
    Raises ValueError if hopeless."""
    if not text or not text.strip():
        raise ValueError("empty response")
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")

    def attempt(s: str):
        try:
            return json.loads(s)
        except ValueError:
            pass
        s2 = re.sub(r",\s*([\]}])", r"\1", s)                      # trailing commas
        s2 = re.sub(r"//[^\n]*", "", s2)                            # line comments
        s2 = re.sub(r"([{,]\s*)([A-Za-z_]\w*)\s*:", r'\1"\2":', s2)  # unquoted keys
        try:
            return json.loads(s2)
        except ValueError:
            pass
        # JS/Python-style single-quoted strings: 'text' -> "text" (only around JSON punctuation).
        s3 = re.sub(r"(?<=[\[{:,])\s*'((?:[^'\\]|\\.)*)'\s*(?=[,}\]:])",
                    lambda mo: json.dumps(mo.group(1)), s2)
        try:
            return json.loads(s3)
        except ValueError:
            return None

    data = attempt(t)
    if data is None:
        for open_c, close_c in (("[", "]"), ("{", "}")):
            i, j = t.find(open_c), t.rfind(close_c)
            if i != -1 and j > i:
                data = attempt(t[i:j + 1])
                if data is not None:
                    break
    if data is None:
        # Last resort: collect every {...} object that parses on its own.
        objs = []
        for mo in re.finditer(r"\{[^{}]*\}", t, re.S):
            o = attempt(mo.group(0))
            if isinstance(o, dict):
                objs.append(o)
        data = objs or None
    if data is None:
        raise ValueError("no JSON found in response")
    if isinstance(data, dict):
        for key in ("moments", "clips", "results", "data", "items", "candidates", "scores", "reviews"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]
    if not isinstance(data, list):
        raise ValueError("JSON wasn't a list or an object")
    return [item for item in data if isinstance(item, dict)]


def parse_llm_json(text: str) -> list[dict]:
    """Pull a list of moments out of a messy LLM reply. Raises ValueError if hopeless."""
    out = []
    for item in parse_json_objects(text):
        s = item.get("start", item.get("start_time", item.get("from")))
        e = item.get("end", item.get("end_time", item.get("to")))
        segs = _parse_segments(item.get("segments") or item.get("parts"))
        try:
            s, e = parse_time(s), parse_time(e)
        except (TypeError, ValueError):
            s = e = None
        if (s is None or e is None) and segs:
            s, e = segs[0][0], segs[-1][1]
        if s is None or e is None:
            continue
        caps = item.get("captions") or item.get("caption") or []
        if isinstance(caps, str):
            caps = [caps]
        mo = {"start": s, "end": e, "title": item.get("title") or "", "score": item.get("score", 5),
              "reason": item.get("reason") or item.get("why") or "", "captions": caps}
        if segs:
            mo["segments"] = [list(x) for x in segs]
        if item.get("headline"):
            mo["headline"] = str(item["headline"])
        co = _parse_segments([item["cold_open"]]) if isinstance(item.get("cold_open"), (list, tuple, dict)) else None
        if co:
            mo["cold_open"] = list(co[0])
        if _truthy(item.get("loop")):
            mo["loop"] = True
        out.append(mo)
    if not out:
        raise ValueError("JSON had no usable moments")
    return out


def build_prompt(lines: list[dict], cfg: dict, n: int, hours: bool) -> str:
    camp = cfg.get("campaign") or {}
    parts = [f"You are an expert short-form video editor picking the {n} best viral clips from a "
             f"{cfg.get('niche') or 'video'} transcript for TikTok, Reels and Shorts.",
             selection_rules(cfg)]
    if camp.get("brief"):
        parts.append("CAMPAIGN BRIEF (follow it):\n" + str(camp["brief"]).strip())
    if camp.get("banned_words"):
        parts.append("BANNED WORDS (never pick a moment containing these): " + ", ".join(camp["banned_words"]))
    from .taste import load, taste_section
    taste = taste_section(load(cfg), cfg.get("niche"))
    if taste:
        parts.append(taste)
    parts.append(MOMENT_SCHEMA)
    parts.append("Reply with ONLY the JSON array.\n\nTRANSCRIPT ([time] text; " + MARKS_LEGEND + "):")
    parts.append("\n".join(format_line(ln, hours, show_speaker=i == 0) for i, ln in enumerate(lines)))
    return "\n\n".join(parts)


def call_llm(prompt: str, cfg: dict, provider: str) -> str:
    import requests
    ai = cfg.get("ai") or {}
    p = PROVIDERS.get(provider, {})
    base = (ai.get("base_url") or p.get("base_url") or "").rstrip("/")
    model = ai.get("model") or p.get("model")
    key_env = ai.get("api_key_env") or p.get("key_env") or ""
    key = os.environ.get(key_env, "") if key_env else ""
    if not base or not model:
        raise ClipperError(f"Unknown AI provider '{provider}'. Use groq, gemini, openai, or set ai.base_url + ai.model.")
    if not key and provider in PROVIDERS:
        raise ClipperError(f"Set your API key first: environment variable {key_env}.")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": model, "temperature": float(ai.get("temperature", 0.4)),
            "messages": [{"role": "system", "content": "You return only valid JSON."},
                         {"role": "user", "content": prompt}]}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"   # ClipFactory: menos tokens de raciocínio, menos respostas vazias
    import time as _time
    r = None
    for tentativa in range(8):
        try:
            r = requests.post(f"{base}/chat/completions", headers=headers, json=body, timeout=180)
        except requests.RequestException as e:
            if tentativa == 7:
                raise ClipperError(f"Couldn't reach {provider}: {e}")
            _time.sleep(10)
            continue
        if r.status_code != 429 and r.status_code < 500:
            break
        # ClipFactory: limite por minuto (vários trabalhos em paralelo partilham a quota) -> esperar e repetir
        m = re.search(r"try again in ([\d.]+)(ms|s)", r.text or "")
        espera = float(r.headers.get("retry-after") or 0) or (
            (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 20.0)
        log(f"{provider} HTTP {r.status_code}; waiting {min(espera + 2, 65):.0f}s and retrying.")
        _time.sleep(min(espera + 2, 65))
    if r.status_code == 404:
        raise ClipperError(f"{provider} says model '{model}' doesn't exist. Set ai.model in clipper.yaml "
                           "to a current model name from the provider's model list.")
    if r.status_code >= 400:
        raise ClipperError(f"{provider} returned HTTP {r.status_code}: {r.text[:300]}")
    try:
        return r.json()["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError):
        return r.text


def llm_pick(transcript: dict, loud: dict, cfg: dict, n: int, provider: str,
             caller=None, signals: dict | None = None) -> list[dict]:
    """caller(prompt) -> str can be injected for testing."""
    lines = transcript_lines(transcript, loud, signals=signals)
    hours = (lines[-1]["end"] if lines else 0) >= 3600
    # Keep each request well under typical context limits (~45k chars of transcript).
    chunks, cur, size = [], [], 0
    for ln in lines:
        L = len(ln["text"]) + 16
        if cur and size + L > 45000:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(ln)
        size += L
    if cur:
        chunks.append(cur)
    caller = caller or (lambda pr: call_llm(pr, cfg, provider))
    found: list[dict] = []
    per = n if len(chunks) == 1 else max(2, math.ceil(n * 1.5 / len(chunks)))
    for i, ch in enumerate(chunks):
        log(f"Asking {provider} for moments (part {i + 1}/{len(chunks)})...")
        reply = caller(build_prompt(ch, cfg, per, hours))
        try:
            found += parse_llm_json(reply)
        except ValueError as e:
            log(f"Couldn't read the AI reply ({e}); retrying once with a stricter request.")
            reply = caller(build_prompt(ch, cfg, per, hours) + "\n\nIMPORTANT: output must be a valid JSON array only.")
            try:
                found += parse_llm_json(reply)
            except ValueError as e2:
                log(f"Still unreadable ({e2}); skipping this part.")
    if not found:
        raise ValueError("the AI returned no usable moments")
    return found


# ------------------------------------------------------------ judge + critic
# Standalone LLM selection in three phases: rubric judging of the candidate shortlist,
# pairwise tie-breaks between close scores, then a critic pass that tries to break each pick.
RUBRIC_WEIGHTS = {"hook": 0.35, "standalone": 0.2, "payoff": 0.2, "emotion": 0.15, "brief_fit": 0.1}

JUDGE_RUBRIC = """\
JUDGING RUBRIC (score every candidate 0-10 on each, with one short reason)
- hook: the first 2 seconds stop a scrolling viewer (a claim, conflict, question, or surprising line; not a greeting or setup).
- standalone: understandable with zero context; no unexplained "he"/"that" pointing outside the clip.
- payoff: ends on a punchline, answer, reveal or strong statement, not a trailing thought.
- emotion: laughter, anger, surprise, vulnerability, excitement.
- brief_fit: matches the campaign brief and avoids banned words (10 if there's no brief).
- total = 0.35*hook + 0.2*standalone + 0.2*payoff + 0.15*emotion + 0.1*brief_fit.
Also give suggested_start / suggested_end (seconds): tightened so the clip starts on the hook and ends on the payoff, anywhere inside the window or its context ({min_s}-{max_s} s long). Plus a short title and 3 captions.
Joining: most clips are one continuous stretch. If the setup and the payoff are far apart, you may propose "segments": up to 3 [start, end] parts in time order (total {min_s}-{max_s} s). Only do this when the joined clip reads naturally with no missing context, and say so in reason.
"""

CRITIC_QUESTIONS = """\
(1) Does the first sentence need something said before the clip?
(2) Is the first line a hook, or is the hook later; if later, where?
(3) Does it end on a payoff or trail off?
(4) Any banned words, sponsor read, or a claim that could be misleading out of context?
(5) If it joins segments: does every cut read naturally, with nothing missing in between?"""

JUDGE_PROMPT = """\
You are a senior short-form editor for TikTok, Reels and Shorts. Below are candidate clips from one {niche} video, \
each with a little context before and after. Score every candidate with the rubric. Be harsh: most candidates should \
score under 6. Judge only what is in the transcript; do not invent visuals. If a better start or end is inside the \
window or its context, give it as suggested_start / suggested_end (seconds). Return a JSON array: [{{"id", "hook", \
"standalone", "payoff", "emotion", "brief_fit", "total", "reason", "suggested_start", "suggested_end", "title", \
"captions": [3]}}] (add "segments": [[start, end], ...] only for a joined clip)."""

PAIRWISE_PROMPT = """\
Two clips from the same video. Which would get more completed views from a cold audience? \
Answer {"winner": "A"|"B", "why": "<one line>"}."""

CRITIC_PROMPT = """\
You are reviewing clips before they are posted. For each clip, try to break it:
{questions}
Return [{{"id", "verdict": "keep"|"fix"|"replace", "new_start", "new_end", "problem"}}]. \
For "fix", give the corrected new_start / new_end in seconds (inside the clip or its context; for a joined clip you may \
instead give "new_segments": [[start, end], ...], or one stretch to stop joining). Use "replace" only when no fix helps."""

JUDGE_BATCH = 12          # candidates per judging request
PAIRWISE_MAX = 10         # pairwise comparisons per run (2 requests each)
CRITIC_ROUNDS = 2


def rubric_total(j: dict, has_brief: bool = False) -> float:
    """The weighted total from the five rubric scores (each clamped to 0-10). A missing
    brief_fit counts as 10 without a brief and 5 with one; other missing scores count as 0."""
    tot = 0.0
    for key, w in RUBRIC_WEIGHTS.items():
        v = _num(j.get(key))
        if v is None:
            v = (5.0 if has_brief else 10.0) if key == "brief_fit" else 0.0
        tot += w * max(0.0, min(10.0, v))
    return round(tot, 2)


def _num(v) -> float | None:
    try:
        return None if v is None or v == "" else float(parse_time(v))
    except (TypeError, ValueError):
        return None


def _cand_id(v) -> int | None:
    try:
        return int(str(v).strip().lstrip("#"))
    except (TypeError, ValueError):
        return None


def format_candidate(rec: dict) -> str:
    """A candidates.json record as prompt text (times in seconds)."""
    out = [f"#{rec['id']} window [{rec['start']:.1f} - {rec['end']:.1f}] ({rec['duration']:.0f}s)"
           + (f"  signals: {', '.join(rec['fired'])}" if rec.get("fired") else "")]
    if rec.get("context_before"):
        out.append("  CONTEXT before (not in the clip): ..." +
                   " ".join(f"[{s['t']:.1f}] {s['text']}" for s in rec["context_before"]))
    out += [f"  [{s['t']:.1f}] {s['text']}" for s in rec.get("sentences") or [{"t": rec["start"], "text": rec["text"]}]]
    if rec.get("context_after"):
        out.append("  CONTEXT after (not in the clip): " +
                   " ".join(f"[{s['t']:.1f}] {s['text']}" for s in rec["context_after"]) + "...")
    return "\n".join(out)


def _brief_parts(cfg: dict, taste: bool = False) -> list[str]:
    camp = cfg.get("campaign") or {}
    parts = []
    if camp.get("brief"):
        parts.append("CAMPAIGN BRIEF:\n" + str(camp["brief"]).strip())
    if camp.get("banned_words"):
        parts.append("BANNED WORDS: " + ", ".join(camp["banned_words"]))
    if taste:
        from .taste import load, taste_section
        sec = taste_section(load(cfg), cfg.get("niche"))
        if sec:
            parts.append(sec)
    return parts


def judge_extras(cfg: dict) -> str:
    """Optional moment fields the judge may add: headline always, cold_open / loop when on."""
    out = ['Optional "headline": up to 6 words shown on screen for the first seconds (when headlines are on): '
           "a curiosity hook, not a spoiler, no clickbait lies."]
    if feature_mode(cfg, "cold_open") == "auto":
        out.append(COLD_OPEN_RULE.lstrip("- "))
    if feature_mode(cfg, "loop_endings") == "auto":
        out.append(LOOP_RULE.lstrip("- "))
    return "\n".join(out)


def critic_questions(cfg: dict) -> str:
    q = CRITIC_QUESTIONS
    if feature_mode(cfg, "cold_open") == "auto":
        q += ("\n(6) If it has a cold_open: is that the strongest line, and does the clip still make sense "
              "after the cut back to its start? If not, drop it (\"cold_open\": null) or move it.")
    return q


def build_judge_prompt(recs: list[dict], cfg: dict) -> str:
    parts = [JUDGE_PROMPT.format(niche=cfg.get("niche") or "long-form"),
             JUDGE_RUBRIC.format(min_s=cfg["min_seconds"], max_s=cfg["max_seconds"]), judge_extras(cfg)]
    parts += _brief_parts(cfg, taste=True)
    parts.append("CANDIDATES:\n\n" + "\n\n".join(format_candidate(r) for r in recs))
    parts.append("Reply with ONLY the JSON array, one object per candidate.")
    return "\n\n".join(parts)


def _ask_json(caller, prompt: str, what: str) -> list[dict]:
    """caller(prompt) -> parsed JSON objects, with one stricter retry. [] if still unreadable."""
    for attempt in range(2):
        reply = caller(prompt if attempt == 0 else prompt + "\n\nIMPORTANT: output must be valid JSON only.")
        try:
            return parse_json_objects(reply)
        except ValueError as e:
            log(f"Couldn't read the AI's {what} ({e})" + ("; retrying once." if attempt == 0 else "; skipping it."))
    return []


def judge_candidates(recs: list[dict], cfg: dict, caller, batch: int = JUDGE_BATCH) -> dict[int, dict]:
    """Phase 1: rubric scores for every candidate. {id: judgment with our own 'total'}."""
    has_brief = bool((cfg.get("campaign") or {}).get("brief"))
    by_id = {r["id"]: r for r in recs}
    out: dict[int, dict] = {}
    for i in range(0, len(recs), batch):
        part = recs[i:i + batch]
        log(f"Judging candidates {i + 1}-{i + len(part)} of {len(recs)}...")
        for j in _ask_json(caller, build_judge_prompt(part, cfg), "scores"):
            cid = _cand_id(j.get("id"))
            if cid not in by_id or cid in out:
                continue
            j = dict(j, id=cid)
            j["model_total"] = _num(j.get("total"))
            j["total"] = rubric_total(j, has_brief)
            out[cid] = j
    return out


def _pair_text(rec: dict, j: dict | None) -> str:
    a, b = _clip_bounds(rec, j)
    words = " ".join(s["text"] for s in (rec.get("sentences") or []) if a - 0.5 <= s["t"] <= b) or rec["text"]
    return f"[{a:.1f} - {b:.1f}] {words}"


def pairwise(rec_a: dict, rec_b: dict, caller, ja: dict | None = None, jb: dict | None = None) -> tuple[int | None, list]:
    """Phase 2: ask twice with A/B swapped. Returns (winner id or None when the two orders
    disagree or a reply is unreadable, [the two raw answers])."""
    answers = []
    for first, second in ((rec_a, rec_b), (rec_b, rec_a)):
        prompt = (PAIRWISE_PROMPT + f"\n\nCLIP A:\n{_pair_text(first, ja if first is rec_a else jb)}"
                  f"\n\nCLIP B:\n{_pair_text(second, jb if second is rec_b else ja)}\n\nReply with ONLY the JSON object.")
        got = _ask_json(caller, prompt, "comparison")
        w = str((got[0] if got else {}).get("winner", "")).strip().upper()[:1]
        answers.append(w)
    first_pick = rec_a["id"] if answers[0] == "A" else rec_b["id"] if answers[0] == "B" else None
    second_pick = rec_b["id"] if answers[1] == "A" else rec_a["id"] if answers[1] == "B" else None
    return (first_pick if first_pick is not None and first_pick == second_pick else None), answers


def tie_break(ranked: list[int], judged: dict[int, dict], by_id: dict[int, dict], caller, n: int,
              max_pairs: int = PAIRWISE_MAX) -> tuple[list[int], list[dict]]:
    """One pass down the top ~2n: neighbours within 1 point are compared head to head, and
    the lower one moves up only if it wins in both orders (its score then becomes 0.1 above
    the loser's, as "rank_total", so later sorting by score keeps the new order)."""
    order = list(ranked)
    log_rows: list[dict] = []
    top = min(len(order), 2 * n)
    for i in range(top - 1):
        if len(log_rows) >= max_pairs:
            break
        a, b = order[i], order[i + 1]
        if judged[a]["total"] - judged[b]["total"] > 1.0:
            continue
        win, answers = pairwise(by_id[a], by_id[b], caller, judged[a], judged[b])
        log_rows.append({"a": a, "b": b, "answers": answers, "winner": win})
        if win == b:
            order[i], order[i + 1] = b, a
            judged[b]["rank_total"] = round(judged[a].get("rank_total", judged[a]["total"]) + 0.1, 2)
    return order, log_rows


def _clip_bounds(rec: dict, j: dict | None, start_key: str = "suggested_start",
                 end_key: str = "suggested_end") -> tuple[float, float]:
    """The judge's start/end when they make sense (inside the window and its context, end
    after start), else the window's own."""
    lo = (rec["context_before"][0]["t"] if rec.get("context_before") else rec["start"]) - 1.0
    hi = rec["end"] + 11.0   # candidate_record shows 10 s after
    a, b = rec["start"], rec["end"]
    if j:
        s, e = _num(j.get(start_key)), _num(j.get(end_key))
        if s is not None and lo <= s < b:
            a = s
        if e is not None and a < e <= hi:
            b = e
    return a, b


def _to_moment(rec: dict, j: dict) -> dict:
    a, b = _clip_bounds(rec, j)
    caps = j.get("captions") or []
    m = {"start": round(a, 2), "end": round(b, 2), "title": str(j.get("title") or "").strip(),
         "score": round(max(1.0, j.get("rank_total", j["total"])), 1), "reason": str(j.get("reason") or "").strip(),
         "captions": [caps] if isinstance(caps, str) else list(caps)[:3], "candidate": rec["id"],
         "rubric": {key: _num(j.get(key)) for key in RUBRIC_WEIGHTS}}
    segs = _parse_segments(j.get("segments"))
    if segs and len(segs) > 1:
        m["segments"] = [[round(s, 2), round(e, 2)] for s, e in segs]
        m["start"], m["end"] = m["segments"][0][0], m["segments"][-1][1]
    # Optional fields, validated later by snap_moments (and ignored there when their setting is off).
    if str(j.get("headline") or "").strip():
        m["headline"] = str(j["headline"]).strip()
    if j.get("cold_open"):
        m["cold_open"] = j["cold_open"]
    if _truthy(j.get("loop")):
        m["loop"] = True
    return m


def build_critic_prompt(moms: list[dict], by_id: dict[int, dict], cfg: dict) -> str:
    parts = [CRITIC_PROMPT.format(questions=critic_questions(cfg))] + _brief_parts(cfg)
    clips = []
    for m in moms:
        rec = by_id[m["candidate"]]
        spans = moment_spans(m)
        inside = [s for s in (rec.get("context_before") or []) + (rec.get("sentences") or []) +
                  (rec.get("context_after") or []) if any(a - 0.5 <= s["t"] < b for a, b in spans)]
        head = (f"#{rec['id']} clip " + " + ".join(f"[{a:.1f} - {b:.1f}]" for a, b in spans) +
                (" (joined)" if len(spans) > 1 else "") + f" \"{m['title']}\"" +
                (f" cold_open {m['cold_open']}" if m.get("cold_open") else "") + (" loop" if m.get("loop") else ""))
        clips.append(head + "\n" + format_candidate(rec).split("\n", 1)[1] +
                     "\n  (the clip plays: " + " ".join(f"[{s['t']:.1f}] {s['text']}" for s in inside) + ")")
    parts.append("CLIPS (with their context):\n\n" + "\n\n".join(clips))
    parts.append("Reply with ONLY the JSON array, one object per clip.")
    return "\n\n".join(parts)


def _apply_fix(m: dict, rec: dict, v: dict) -> None:
    """Apply a critic 'fix' to moment m: new_segments (joined), or new_start/new_end (one
    stretch; on a joined clip they move its outer edges), and a moved or dropped cold_open.
    Nonsense times are ignored."""
    if "cold_open" in v:
        if v["cold_open"]:
            m["cold_open"] = v["cold_open"]
        else:
            m.pop("cold_open", None)
    segs = _parse_segments(v.get("new_segments"))
    if segs and len(segs) > 1:
        m["segments"] = [[round(s, 2), round(e, 2)] for s, e in segs]
        m["start"], m["end"] = m["segments"][0][0], m["segments"][-1][1]
        return
    ns, ne = (segs[0] if segs else (_num(v.get("new_start")), _num(v.get("new_end"))))
    if m.get("segments") and not segs:
        first, last = m["segments"][0], m["segments"][-1]
        if ns is not None and ns < first[1] - 1:
            first[0] = round(ns, 2)
        if ne is not None and ne > last[0] + 1:
            last[1] = round(ne, 2)
        m["start"], m["end"] = first[0], last[1]
        return
    if ns is None and ne is None:
        return
    m.pop("segments", None)
    a, b = _clip_bounds(rec, {"suggested_start": m["start"] if ns is None else ns,
                              "suggested_end": m["end"] if ne is None else ne})
    m["start"], m["end"] = round(a, 2), round(b, 2)


def critic_pass(moms: list[dict], pool: list[int], judged: dict[int, dict], by_id: dict[int, dict],
                cfg: dict, caller, rounds: int = CRITIC_ROUNDS) -> tuple[list[dict], list[dict]]:
    """Phase 3: the critic reviews the picks; fixes are applied, and a 'replace' promotes the
    next-best candidate that doesn't overlap, which is critiqued in the next round (max
    `rounds`; after the last one a replacement is used unreviewed)."""
    chosen = list(moms)
    used = {m["candidate"] for m in moms}
    review = [m["candidate"] for m in moms]
    notes: list[dict] = []

    def promote() -> dict | None:
        for cid in pool:
            if cid in used:
                continue
            m = _to_moment(by_id[cid], judged[cid])
            if any(spans_overlap(m, c) for c in chosen):
                continue
            used.add(cid)
            return m
        return None

    for rnd in range(1, rounds + 1):
        if not review:
            break
        todo = [m for m in chosen if m["candidate"] in review]
        log(f"Critic round {rnd}: reviewing {len(todo)} clip(s)...")
        verdicts = {_cand_id(v.get("id")): v for v in _ask_json(caller, build_critic_prompt(todo, by_id, cfg), "review")}
        review = []
        for m in todo:
            v = verdicts.get(m["candidate"]) or {"verdict": "keep", "problem": "(no review returned)"}
            verdict = str(v.get("verdict", "keep")).lower().strip()
            note = {"round": rnd, "id": m["candidate"], "verdict": verdict, "problem": str(v.get("problem") or "")}
            if verdict == "fix":
                _apply_fix(m, by_id[m["candidate"]], v)
                note["applied"] = [m["start"], m["end"]] + ([m["segments"]] if m.get("segments") else [])
                if note["problem"]:
                    m["reason"] = (m["reason"] + f" | critic fixed: {note['problem']}").strip(" |")
            elif verdict == "replace":
                chosen.remove(m)
                new = promote()
                note["replaced_by"] = new["candidate"] if new else None
                if new:
                    chosen.append(new)
                    if rnd < rounds:
                        review.append(new["candidate"])
                    else:
                        new["reason"] = (new["reason"] + " | (replacement, not reviewed by the critic)").strip(" |")
            notes.append(note)
    chosen.sort(key=lambda m: -m["score"])
    return chosen, notes


def judge_pick(transcript: dict, loud: dict, cfg: dict, n: int, provider: str, caller=None,
               signals: dict | None = None, topics: dict | None = None, report: dict | None = None,
               k: int | None = None) -> list[dict]:
    """Candidates -> rubric judging -> pairwise tie-breaks -> critic. caller(prompt) -> str can
    be injected for testing. `report` (a dict) is filled with every phase's results."""
    from .transcribe import all_words
    caller = caller or (lambda pr: call_llm(pr, cfg, provider))
    words = all_words(transcript)
    k = k or max(30, 3 * n)
    cands = generate_candidates(transcript, loud, signals, cfg, k=k, topics=topics)
    recs = [candidate_record(c, words) for c in cands]
    by_id = {r["id"]: r for r in recs}
    judged = judge_candidates(recs, cfg, caller)
    if not judged:
        raise ValueError("the AI returned no usable scores")
    ranked = sorted(judged, key=lambda cid: (-judged[cid]["total"], cid))
    ranked, pairs = tie_break(ranked, judged, by_id, caller, n)
    chosen: list[dict] = []
    for cid in ranked:
        if len(chosen) >= n:
            break
        m = _to_moment(by_id[cid], judged[cid])
        if not any(spans_overlap(m, c) for c in chosen):
            chosen.append(m)
    chosen, notes = critic_pass(chosen, ranked, judged, by_id, cfg, caller)
    for m in chosen:
        if not m["title"]:
            m["title"] = _title(by_id[m["candidate"]]["text"])
    if report is not None:
        report.update({"version": 1, "provider": provider, "candidates": len(recs),
                       "judged": [judged[cid] for cid in ranked], "pairwise": pairs, "critic": notes,
                       "picked": [m["candidate"] for m in chosen]})
    log(f"Judged {len(judged)} candidates, {len(pairs)} tie-break(s), "
        f"{sum(1 for x in notes if x['verdict'] != 'keep')} critic change(s).")
    return chosen


def selection_style(cfg: dict) -> str:
    """judge (candidates -> rubric -> tie-breaks -> critic) or oneshot (one prompt per chunk)."""
    v = str((cfg.get("ai") or {}).get("selection", "judge")).lower()
    return "oneshot" if v in ("oneshot", "one-shot", "one_shot", "simple") else "judge"


def local_pick(transcript: dict, loud: dict, cfg: dict, n: int, signals: dict | None) -> list[dict]:
    """ClipFactory: selecção sem IA externa (motor/seleccao.py: arco preparação -> pico -> reacção).
    A IA externa, se houver chave, só melhora os títulos; se falhar, ficam os títulos automáticos."""
    import seleccao
    if not signals:
        log("No signals.json; using the no-AI heuristic.")
        return heuristic_pick(transcript, loud, cfg, n, signals, None)
    ms = seleccao.escolher(transcript, signals, loud or {}, n=n, mn=float(cfg["min_seconds"]),
                           mx=float(cfg["max_seconds"]), piso=float(cfg.get("min_score") or 0))
    for m in ms:
        m["keep_times"] = True                   # as fronteiras do arco já estão em frases: não reencaixar
    log(f"Local selection: {len(ms)} moment(s): " + ", ".join(f"{fmt_time(m['start'])} [{m['score']}]" for m in ms))
    prov = next((o for o in ("groq", "gemini") if os.environ.get(PROVIDERS[o]["key_env"])), None)
    if ms and prov:
        pedido = ("Write a short, punchy social-media title (max 7 words, no hashtags, no quotes) and 3 short post "
                  "captions for each clip of the streamer, from its transcript. Reply ONLY a JSON array of "
                  '{"i": <index>, "title": "...", "captions": ["...","...","..."]}.\n\n'
                  + "\n".join(f"[{i}] {m['texto'][:700]}" for i, m in enumerate(ms)))
        try:
            for o in parse_json_objects(call_llm(pedido, cfg, prov)):
                i = int(o.get("i", -1))
                if 0 <= i < len(ms) and str(o.get("title", "")).strip():
                    ms[i]["title"] = str(o["title"]).strip()[:80]
                    if isinstance(o.get("captions"), list) and o["captions"]:
                        ms[i]["captions"] = [str(c)[:200] for c in o["captions"][:3]]
        except Exception as e:  # noqa: BLE001 — os títulos são um extra, nunca bloqueiam
            log(f"Titles by {prov} failed ({str(e)[:120]}); keeping automatic titles.")
    for m in ms:
        m.pop("texto", None)
    return ms


def pick_moments(transcript: dict, loud: dict, cfg: dict, n: int, mode: str,
                 signals: dict | None = None, topics: dict | None = None, report: dict | None = None) -> list[dict]:
    mode = (mode or "heuristic").lower()
    if mode == "local":
        return local_pick(transcript, loud, cfg, n, signals)
    if mode == "heuristic":
        return heuristic_pick(transcript, loud, cfg, n, signals, topics)
    # ClipFactory: se o fornecedor falhar (quota, rede), tenta o outro antes da heurística; nunca mata o trabalho
    tentar = [mode] + [o for o in ("groq", "gemini") if o != mode and os.environ.get(PROVIDERS[o]["key_env"])]
    for prov in tentar:
        try:
            if selection_style(cfg) == "judge":
                res = judge_pick(transcript, loud, cfg, n, prov, signals=signals, topics=topics, report=report)
            else:
                res = llm_pick(transcript, loud, cfg, n, prov, signals=signals)
            # ClipFactory: piso de qualidade; melhor nenhum clip do que um clip fraco (score 0-10 da IA)
            piso = float(cfg.get("min_score") or 0)
            fracos = [m for m in res if float(m.get("score") or 0) < piso]
            if fracos:
                log(f"Dropping {len(fracos)} clip(s) under the quality floor {piso}: "
                    + ", ".join(f"{m.get('title', '?')} [{m.get('score')}]" for m in fracos))
            return [m for m in res if float(m.get("score") or 0) >= piso]
        except (ValueError, ClipperError) as e:
            log(f"AI selection with {prov} failed ({e}); trying the next option.")
    log("Every AI option failed; using the no-AI heuristic instead.")
    return heuristic_pick(transcript, loud, cfg, n, signals, topics)


def load_moments(path: Path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        raise ClipperError(f"Can't read {path}.")
    try:
        return parse_llm_json(text)
    except ValueError as e:
        raise ClipperError(f"{path} isn't valid moments JSON ({e}).")
