"""Post-render self-check: look at every finished clip before the user does.

One ffmpeg pass per clip (picture scaled down) finds black or frozen stretches, silence,
loudness and clipping; the rest comes from the files render wrote: the .ass captions, the
.srt (the words actually left in the clip), clips.json (durations, face crop). Results go to
<folder>/qa.json and into clips.json / review.html as each clip's "qa". Every problem has a
plain-English description and a suggested fix. Cached per clip file and QA settings.
"""
from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

from .util import _bin, fmt_time, log, media_info, need_ffmpeg, read_json, write_json

QA_VERSION = 1
DEFAULTS = {
    "enabled": True,
    "black_seconds": 1.0,      # black picture longer than this is a problem
    "freeze_seconds": 1.0,     # a frozen picture longer than this is a problem
    "silence_seconds": 1.5,    # silence longer than this is a problem
    "silence_db": -45,         # quieter than this counts as silence
    "loudness_target": -16,    # LUFS (what the platforms play at)
    "loudness_tolerance": 3,   # ± LUFS
    "face_cutoff_max": 0.2,    # face mode: share of sampled frames where the face may stick out of the crop
    "first_caption_max": 0.5,  # seconds until the first caption shows
    "max_caption_lines": 2,    # caption lines on screen at once
}


def qcfg(cfg: dict) -> dict:
    q = dict(DEFAULTS)
    q.update({k: v for k, v in ((cfg or {}).get("qa") or {}).items() if v is not None})
    return q


# ------------------------------------------------------------------ ffmpeg pass
def analysis_cmd(path: Path, q: dict) -> list[str]:
    vf = (f"scale=270:-2,blackdetect=d={q['black_seconds']}:pix_th=0.10:pic_th=0.95,"
          f"freezedetect=n=0.003:d={q['freeze_seconds']}")
    af = f"silencedetect=n={q['silence_db']}dB:d={q['silence_seconds']},ebur128=peak=true,astats=measure_perchannel=none"
    return [_bin("ffmpeg"), "-hide_banner", "-nostats", "-i", str(Path(path).resolve()),
            "-vf", vf, "-af", af, "-f", "null", "-"]


def _num(s: str) -> float | None:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_analysis(log_text: str, duration: float) -> dict:
    """ffmpeg's stderr from analysis_cmd -> {"black": [[s, e]], "frozen": [[s, e]],
    "silence": [[s, e]], "lufs", "true_peak", "peak_db"}. Open-ended stretches run to the end."""
    out: dict = {"black": [], "frozen": [], "silence": [], "lufs": None, "true_peak": None, "peak_db": None}
    for m in re.finditer(r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)", log_text):
        out["black"].append([float(m.group(1)), float(m.group(2))])
    starts = [float(x) for x in re.findall(r"freeze_start:\s*([\d.]+)", log_text)]
    ends = [float(x) for x in re.findall(r"freeze_end:\s*([\d.]+)", log_text)]
    out["frozen"] = [[s, ends[i] if i < len(ends) else duration] for i, s in enumerate(starts)]
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?[\d.]+)", log_text)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([\d.]+)", log_text)]
    out["silence"] = [[max(0.0, s), ends[i] if i < len(ends) else duration] for i, s in enumerate(starts)]
    summary = log_text[log_text.rfind("Summary:"):] if "Summary:" in log_text else ""
    m = re.search(r"I:\s*(-?[\d.]+|-inf)\s*LUFS", summary)
    out["lufs"] = _num(m.group(1)) if m else None
    m = re.search(r"True peak:\s*Peak:\s*(-?[\d.]+|-inf)\s*dBFS", summary, re.S)
    out["true_peak"] = _num(m.group(1)) if m else None
    peaks = re.findall(r"Peak level dB:\s*(-?[\d.]+|-inf)", log_text)
    out["peak_db"] = _num(peaks[-1]) if peaks else None
    return out


def analyze(path: Path, q: dict, duration: float) -> dict:
    need_ffmpeg()
    p = subprocess.run(analysis_cmd(path, q), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return parse_analysis(p.stderr, duration)


# ------------------------------------------------------------------ captions
def caption_events(ass_text: str, style: str = "Cap") -> list[tuple[float, float, str]]:
    """(start, end, text without override tags) for each Dialogue line of `style`."""
    out = []
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10 or parts[3].strip() != style:
            continue
        out.append((_ass_time(parts[1]), _ass_time(parts[2]), re.sub(r"\{[^}]*\}", "", parts[9])))
    return out


def _ass_time(s: str) -> float:
    h, m, rest = s.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def ass_style(ass_text: str, style: str = "Cap") -> dict:
    """{"size", "margin_l", "margin_r", "play_w"} from the .ass header."""
    out = {"size": 82.0, "margin_l": 60, "margin_r": 60, "play_w": 1080}
    m = re.search(r"^PlayResX:\s*(\d+)", ass_text, re.M)
    if m:
        out["play_w"] = int(m.group(1))
    m = re.search(rf"^Style:\s*{style},([^\n]*)", ass_text, re.M)
    if m:
        f = m.group(1).split(",")
        try:
            out["size"] = float(f[1])
            out["margin_l"], out["margin_r"] = int(f[18]), int(f[19])
        except (IndexError, ValueError):
            pass
    return out


def estimate_lines(text: str, size: float, avail_w: float) -> int:
    """How many lines libass will need for `text` (\\N breaks plus wrapping), estimated with
    an average bold-caps glyph width of 0.62 em."""
    n = 0
    for part in text.split(r"\N"):
        width = len(part.strip()) * size * 0.62
        n += max(1, math.ceil(width / max(1.0, avail_w)))
    return n


def srt_cues(text: str) -> list[tuple[float, float, str]]:
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().splitlines()
        tl = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if tl is None:
            continue
        a, b = [x.strip().replace(",", ".") for x in lines[tl].split("-->")]
        out.append((_ass_time(a), _ass_time(b), " ".join(lines[tl + 1:])))
    return out


# ------------------------------------------------------------------ checks
def _p(check: str, problem: str, fix: str) -> dict:
    return {"check": check, "problem": problem, "fix": fix}


def _when(spans: list[list[float]]) -> str:
    return ", ".join(f"{fmt_time(a)}-{fmt_time(b)}" for a, b in spans[:3]) + (" ..." if len(spans) > 3 else "")


def _overlap(span: list[float], spans: list[list[float]]) -> float:
    return sum(max(0.0, min(span[1], b) - max(span[0], a)) for a, b in spans)


def check_media(c: dict, info: dict, a: dict, q: dict, cfg: dict) -> list[dict]:
    probs = []
    dur = float(c.get("duration") or info.get("duration") or 0)
    black = [s for s in a["black"] if s[1] - s[0] >= q["black_seconds"]]
    if black:
        probs.append(_p("black", f"black screen for {sum(b - s for s, b in black):.1f} s ({_when(black)} in the clip)",
                        "move the start/end (or a joined part) past it, or check the source video there"))
    # A black stretch is also "frozen": only report freezes that aren't mostly black.
    frozen = [s for s in a["frozen"] if s[1] - s[0] >= q["freeze_seconds"]
              and _overlap(s, black) < 0.5 * (s[1] - s[0])]
    if frozen:
        probs.append(_p("frozen", f"the picture freezes for {sum(b - s for s, b in frozen):.1f} s ({_when(frozen)})",
                        "pick a stretch with movement, or check the source video there"))
    silent = [s for s in a["silence"] if s[1] - s[0] >= q["silence_seconds"]]
    if silent:
        probs.append(_p("silence", f"{sum(b - s for s, b in silent):.1f} s of silence ({_when(silent)})",
                        "trim it with a new start/end, or keep tighten: on so long pauses are cut"))
    if a.get("lufs") is not None and abs(a["lufs"] - q["loudness_target"]) > q["loudness_tolerance"]:
        on = bool((cfg.get("video") or {}).get("normalize_audio", True))
        probs.append(_p("loudness", f"loudness {a['lufs']:.1f} LUFS (target {q['loudness_target']}"
                                    f"±{q['loudness_tolerance']})",
                        "the clip is mostly music or noise; check it" if on else
                        "turn on video.normalize_audio in clipper.yaml and render again"))
    if a.get("peak_db") is not None and a["peak_db"] >= -0.1:
        probs.append(_p("clipping", f"the audio hits full scale ({a['peak_db']:.1f} dB peak): it may crackle",
                        "keep video.normalize_audio on, or lower the source volume"))
    va, aa = info.get("video_seconds"), info.get("audio_seconds")
    if va and aa and abs(va - aa) > 0.1:
        probs.append(_p("av_length", f"picture and sound lengths differ ({va:.2f} s vs {aa:.2f} s)",
                        "render it again with --force; if it repeats, report it as a bug"))
    if dur and info.get("duration") and abs(info["duration"] - dur) > 0.2:
        probs.append(_p("length", f"the file is {info['duration']:.1f} s but should be {dur:.1f} s "
                                  "(after cuts, joins and cold open)", "render it again with --force"))
    if not info.get("has_audio"):
        probs.append(_p("no_audio", "the clip has no sound", "check the source video's audio"))
    w, h = c.get("width"), c.get("height")
    if w and h and (info.get("width"), info.get("height")) != (w, h):
        probs.append(_p("size", f"the file is {info.get('width')}x{info.get('height')}, expected {w}x{h}",
                        "render it again with --force"))
    return probs


def check_face(c: dict, q: dict) -> list[dict]:
    share = c.get("face_cutoff")
    if c.get("reframe") == "face" and share is not None and share > q["face_cutoff_max"]:
        return [_p("face_cutoff", f"the face is cut off by the crop edge in {share:.0%} of the clip",
                   "try --reframe blur, or a split layout (--reframe split) for two people")]
    return []


def check_captions(c: dict, ass_text: str | None, srt_text: str | None, q: dict) -> list[dict]:
    probs = []
    dur = float(c.get("duration") or 0)
    ev = caption_events(ass_text) if ass_text else []
    if ass_text and ev:
        first = ev[0][0]
        if first > q["first_caption_max"]:
            probs.append(_p("first_caption", f"the first caption only appears at {first:.1f} s",
                            "start the clip on the first spoken line (the opening is silent or music)"))
        st = ass_style(ass_text)
        avail = st["play_w"] - st["margin_l"] - st["margin_r"]
        too_many = [(a, b) for a, b, t in ev if estimate_lines(t, st["size"] * 1.08, avail) > q["max_caption_lines"]]
        overlaps = [(ev[i][0], ev[i][1]) for i in range(len(ev) - 1) if ev[i + 1][0] < ev[i][1] - 0.01]
        if too_many or overlaps:
            probs.append(_p("caption_lines", f"captions run to more than {q['max_caption_lines']} lines on screen "
                                             f"at {fmt_time((too_many or overlaps)[0][0])}",
                            "lower captions.words_per_line or captions.font_size"))
        if ev[-1][1] > dur + 0.05 or any(b < a for a, b, _ in ev):
            probs.append(_p("caption_sync", f"captions run past the end of the clip ({ev[-1][1]:.2f} s of {dur:.2f} s)",
                            "render it again with --force; if it repeats, report it as a bug"))
        if c.get("cold_open_seconds"):
            co = float(c["cold_open_seconds"])
            if not any(co - 0.05 <= a <= co + 1.0 for a, _, _ in ev):
                probs.append(_p("caption_sync", "captions don't restart after the cold open's cut",
                                "render it again with --force"))
    cues = srt_cues(srt_text) if srt_text else []
    if cues and ev and abs(cues[0][0] - ev[0][0]) > 0.15:
        probs.append(_p("caption_sync", f"the .srt starts at {cues[0][0]:.2f} s but the burned captions at "
                                        f"{ev[0][0]:.2f} s", "render it again with --force"))
    if cues and cues[-1][1] > dur + 0.05:
        probs.append(_p("caption_sync", "the .srt runs past the end of the clip", "render it again with --force"))
    return probs


def check_campaign(c: dict, srt_text: str | None, cfg: dict) -> list[dict]:
    camp = cfg.get("campaign") or {}
    spoken = " ".join(t for _, _, t in srt_cues(srt_text)).lower() if srt_text else ""
    probs = []
    banned = [b for b in camp.get("banned_words") or [] if b and re.search(r"\b" + re.escape(str(b).lower()) + r"\b",
                                                                           spoken)]
    if banned:
        probs.append(_p("banned_words", f"says banned word(s): {', '.join(banned)}",
                        "pick another moment, or cut that sentence with a new start/end"))
    need = [t for t in camp.get("required_terms") or [] if t]
    if need and srt_text is not None:
        caps = " ".join(spoken.split())
        missing = [t for t in need if str(t).lower() not in caps]
        if missing:
            probs.append(_p("required_terms", f"the captions never show {', '.join(missing)}",
                            "pick a moment where it's said, or fix the spelling (glossary) and render again"))
    return probs


# ------------------------------------------------------------------ run
def _file_id(path: Path) -> list:
    try:
        st = path.stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return [None, None]


def qa_clip(folder: Path, c: dict, cfg: dict, q: dict) -> dict:
    path = folder / c["file"]
    if not path.exists():
        return {"ok": False, "problems": [_p("missing", "the clip file is missing", "render again")]}
    mi = media_info(path)
    from .util import ffprobe
    streams = ffprobe(path).get("streams", [])
    for s in streams:
        key = "video_seconds" if s.get("codec_type") == "video" else "audio_seconds"
        if s.get("duration"):
            mi[key] = float(s["duration"])
    a = analyze(path, q, mi.get("duration") or 0)
    stem = Path(c["file"]).stem
    ass = folder / "work" / f"{stem}.ass"
    burned = bool((cfg.get("captions") or {}).get("enabled", True)) and bool((cfg.get("captions") or {}).get("burn", True))
    ass_text = ass.read_text(encoding="utf-8") if burned and ass.exists() else None
    srt_path = folder / c["srt"] if c.get("srt") else None
    srt_text = srt_path.read_text(encoding="utf-8") if srt_path and srt_path.exists() else None
    probs = check_media(c, mi, a, q, cfg) + check_face(c, q) + check_captions(c, ass_text, srt_text, q) \
        + check_campaign(c, srt_text, cfg)
    return {"ok": not probs, "problems": probs,
            "measured": {"duration": round(mi.get("duration") or 0, 2), "lufs": a.get("lufs"),
                         "peak_db": a.get("peak_db"), "black": a["black"], "frozen": a["frozen"],
                         "silence": a["silence"]}}


def run_qa(folder: Path, clips: list[dict], cfg: dict, force: bool = False) -> dict:
    """Check every clip, attach c["qa"], write qa.json, and return it."""
    q = qcfg(cfg)
    path = folder / "qa.json"
    old = (read_json(path, {}) or {}).get("clips") or {}
    camp = cfg.get("campaign") or {}
    settings = [QA_VERSION, {k: q[k] for k in DEFAULTS if k != "enabled"},
                sorted(map(str, camp.get("banned_words") or [])), sorted(map(str, camp.get("required_terms") or [])),
                bool((cfg.get("video") or {}).get("normalize_audio", True))]
    out = {"version": QA_VERSION, "clips": {}}
    for i, c in enumerate(clips, 1):
        f = folder / c["file"]
        srt = folder / c["srt"] if c.get("srt") else None
        ass = folder / "work" / f"{Path(c['file']).stem}.ass"
        key = [settings, _file_id(f), _file_id(srt) if srt else None, _file_id(ass),
               {k: c.get(k) for k in ("duration", "face_cutoff", "reframe", "cold_open_seconds", "width", "height")}]
        prev = old.get(c["file"])
        if not force and prev and prev.get("key") == key:
            res = prev["result"]
        else:
            log.progress("qa", 100.0 * (i - 1) / max(1, len(clips)), Path(c["file"]).name)
            res = qa_clip(folder, c, cfg, q)
        c["qa"] = {"ok": res["ok"], "problems": res["problems"]}
        out["clips"][c["file"]] = {"key": key, "result": res}
    log.progress("qa", 100.0, "checked")
    write_json(path, out)
    return out


def summary_lines(clips: list[dict]) -> list[str]:
    """'Clip 3: <problem>. Try: <fix>.' for every problem, or one all-clear line."""
    lines = []
    for i, c in enumerate(clips, 1):
        for p in (c.get("qa") or {}).get("problems") or []:
            lines.append(f"Clip {i} ({Path(c['file']).name}): {p['problem']}. Try: {p['fix']}.")
    checked = sum(1 for c in clips if c.get("qa"))
    if checked and not lines:
        lines.append(f"QA: all {checked} clips passed the automatic checks.")
    return lines
