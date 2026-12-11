"""Reframe to 9:16 (or 4:5 / 1:1) and encode each clip in one ffmpeg pass."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import statistics
import subprocess
from pathlib import Path

from . import faces
from . import punch as punch_mod
from .captions import headline_ass, write_ass, write_srt
from .select import LOOP_TAIL
from .tighten import FADE, kept_seconds, out_time, plan_keeps, remap_words
from .util import ClipperError, _bin, log, need_ffmpeg, read_json, run_ffmpeg, slugify

OUT_W, OUT_H = 1080, 1920  # the default (9:16) output size
LOOP_FADE_IN = 0.03   # seconds of audio fade-in at the start of a clip with a loop ending

# Output sizes for the `aspect` setting. Every one is 1080 wide.
ASPECTS = {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080)}


def out_size(cfg: dict) -> tuple[int, int]:
    """(width, height) of the rendered clips for cfg['aspect'] (9:16 when unset)."""
    aspect = str(cfg.get("aspect") or "9:16")
    if aspect not in ASPECTS:
        raise ClipperError(f"aspect must be 9:16, 4:5 or 1:1 (got {aspect!r}).")
    return ASPECTS[aspect]


def face_crop_w(src_w: int, src_h: int, out_w: int = OUT_W, out_h: int = OUT_H) -> int:
    """Width of the full-height crop that has the output's shape."""
    return _even(min(src_w, src_h * out_w / out_h))


def _even(x: float) -> int:
    v = int(round(x))
    return v - (v % 2)


# ------------------------------------------------------------------ encoders
# Hardware encoders to try for "encoder: auto", in order. They take the encoding work off
# the CPU (Intel Quick Sync, AMD AMF, NVIDIA NVENC, Apple VideoToolbox).
HW_ENCODERS = {"Darwin": ["h264_videotoolbox"],
               "Windows": ["h264_nvenc", "h264_qsv", "h264_amf"],
               "Linux": ["h264_nvenc", "h264_qsv"]}
HW_BITRATE = ["-b:v", "8M", "-maxrate", "12M", "-bufsize", "16M"]
_encoder_cache: dict[str, str] = {}


def encoder_args(encoder: str, vcfg: dict) -> list[str]:
    """ffmpeg video-encoder arguments (codec, quality, profile)."""
    if encoder == "libx264":
        return ["-c:v", "libx264", "-preset", str(vcfg.get("preset", "veryfast")),
                "-crf", str(vcfg.get("crf", 20)), "-profile:v", "high"]
    extra = {"h264_nvenc": ["-preset", "p4"],
             "h264_qsv": ["-preset", "veryfast"],
             "h264_amf": ["-quality", "speed"]}.get(encoder, [])
    return ["-c:v", encoder] + extra + HW_BITRATE + ["-profile:v", "high"]


def _encoder_works(encoder: str, vcfg: dict) -> bool:
    """Encode half a second of black 1080x1920 video: listed encoders often have no hardware."""
    cmd = [_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
           "-i", f"color=c=black:s={OUT_W}x{OUT_H}:r=30", "-t", "0.5", "-vf", "format=yuv420p",
           *encoder_args(encoder, vcfg), "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def pick_encoder(vcfg: dict) -> str:
    want = str(vcfg.get("encoder") or "libx264").strip().lower()
    if want in ("libx264", "x264", "cpu", "software"):
        return "libx264"
    if want in _encoder_cache:
        return _encoder_cache[want]
    candidates = HW_ENCODERS.get(platform.system(), []) if want in ("auto", "hardware", "gpu") else [want]
    chosen = next((e for e in candidates if _encoder_works(e, vcfg)), "libx264")
    if want not in ("auto", "hardware", "gpu") and chosen != want:
        log(f"Encoder '{want}' doesn't work on this computer; using libx264 (CPU).")
    _encoder_cache[want] = chosen
    return chosen


# ------------------------------------------------------------- face detection
def face_track(video: str, start: float, end: float, src_w: int, src_h: int, cfg: dict) -> dict:
    """Sample frames, return {'ratio': share of samples with a face, 'xs': [(t_rel, cx_px)],
    'ws': [face width px, one per xs entry]}."""
    import cv2
    every = float((cfg.get("face") or {}).get("sample_every", 0.5))
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        log("This OpenCV build has no Haar face detector (re-run setup to install OpenCV 4.x); using blur.")
        return {"ratio": 0.0, "xs": [], "ws": []}
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        log(f"Couldn't open the video file {video}; face tracking reports 0% and the clip falls back to blur.")
        return {"ratio": 0.0, "xs": [], "ws": []}
    det_w = 640
    scale = det_w / max(1, src_w)
    samples, hits, widths = 0, [], []
    t = start
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step_frames = max(1, int(round(every * fps)))
    frame_i = 0
    while t < end:
        # grab() only advances; retrieve() does the costly conversion to an image, so
        # only do it for the frames we actually look at.
        if not cap.grab():
            break
        if frame_i % step_frames == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            samples += 1
            small = cv2.resize(frame, (det_w, max(2, int(frame.shape[0] * scale))))
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            min_side = max(24, int(small.shape[0] * 0.08))
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(min_side, min_side))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                hits.append((t - start, (x + w / 2) / scale))
                widths.append(w / scale)
        frame_i += 1
        t = start + frame_i / fps
    cap.release()
    return {"ratio": (len(hits) / samples) if samples else 0.0, "xs": hits, "ws": widths}


def face_shots(track: dict, src_w: int, crop_w: int, dur: float, min_shot: float) -> list[tuple[float, int]]:
    """Piecewise-constant crop: [(shot start on the clip timeline, crop x px)], a 'camera
    cut' when the main face moves a lot."""
    xs = track["xs"]
    if not xs:
        return [(0.0, max(0, (src_w - crop_w) // 2))]
    # Median filter (window 5) to smooth jitter.
    vals = [x for _, x in xs]
    sm = [statistics.median(vals[max(0, i - 2):i + 3]) for i in range(len(vals))]
    times = [t for t, _ in xs]
    # Build shots: a new shot when the face center moves > 15% of the width and stays there.
    tol = src_w * 0.15
    shots = [[times[0], [sm[0]]]]
    for t, x in zip(times[1:], sm[1:]):
        cur_med = statistics.median(shots[-1][1])
        if abs(x - cur_med) > tol:
            shots.append([t, [x]])
        else:
            shots[-1][1].append(x)
    # Merge shots shorter than min_shot into the previous one.
    merged = []
    for i, (t0, pts) in enumerate(shots):
        t1 = shots[i + 1][0] if i + 1 < len(shots) else dur
        if merged and (t1 - t0) < min_shot:
            merged[-1][1].extend(pts)
        else:
            merged.append([t0, list(pts)])
    if merged:
        merged[0][0] = 0.0

    def clamp(cx):
        return int(max(0, min(src_w - crop_w, cx - crop_w / 2)))

    return [(t0, clamp(statistics.median(pts))) for t0, pts in merged]


def face_cutoff_share(track: dict, shots: list[tuple[float, int]], crop_w: int) -> float:
    """Share of the samples with a face where that face sticks out of the crop window
    (cut off by its left or right edge). 0 when no widths were recorded."""
    xs, ws = track.get("xs") or [], track.get("ws") or []
    if not xs or len(ws) != len(xs):
        return 0.0
    cut = 0
    for (t, cx), w in zip(xs, ws):
        x0 = next((x for t0, x in reversed(shots) if t0 <= t), shots[0][1])
        if cx - w / 2 < x0 - 1 or cx + w / 2 > x0 + crop_w + 1:
            cut += 1
    return cut / len(xs)


def face_crop_x_expr(track: dict, src_w: int, crop_w: int, dur: float, min_shot: float) -> str:
    """Piecewise-constant crop x as an ffmpeg expression (see face_shots)."""
    xs_px = face_shots(track, src_w, crop_w, dur, min_shot)
    # Nested if(): if(lt(t,T1),X0,if(lt(t,T2),X1,...X_last))
    expr = str(xs_px[-1][1])
    for i in range(len(xs_px) - 2, -1, -1):
        expr = f"if(lt(t\\,{xs_px[i + 1][0]:.2f})\\,{xs_px[i][1]}\\,{expr})"
    return expr


def track_keeps(video: str, groups: list[list[tuple[float, float]]], src_w: int, src_h: int, cfg: dict) -> dict:
    """face_track over each segment, with sample times moved onto the clip timeline
    (samples inside cut pieces are dropped). Groups may cover the same source time (a cold
    open repeats a line), so each group is mapped on its own."""
    keeps = [k for g in groups for k in g]
    if len(keeps) == 1:
        return face_track(video, keeps[0][0], keeps[0][1], src_w, src_h, cfg)
    xs, weighted, total, offset = [], 0.0, 0.0, 0.0
    for g in groups:
        a, b = g[0][0], g[-1][1]
        tr = face_track(video, a, b, src_w, src_h, cfg)
        weighted += tr["ratio"] * (b - a)
        total += b - a
        ws = tr.get("ws") or [0.0] * len(tr["xs"])
        for (t_rel, x), w in zip(tr["xs"], ws):
            t = out_time(a + t_rel, g)
            if t is not None:
                xs.append((offset + t, x, w))
        offset += kept_seconds(g)
    xs.sort()
    return {"ratio": weighted / total if total else 0.0, "xs": [(t, x) for t, x, _ in xs],
            "ws": [w for _, _, w in xs]}


# --------------------------------------------------------------- filtergraphs
def _fill(label_in: str, w: int, h: int, label_out: str) -> str:
    return (f"[{label_in}]scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1[{label_out}]")


def snap_keeps(keeps: list[tuple[float, float]], fps: int) -> list[tuple[float, float]]:
    """Make every kept piece a whole number of output frames, so sound and picture stay
    in step however many pieces are joined."""
    out = []
    for a, b in keeps:
        n = max(1, round((b - a) * fps))
        out.append((a, a + n / fps))
    return out


def join_filter(groups: list[list[tuple[float, float]]], fps: int) -> str:
    """Trim the kept pieces out of the inputs (one input per segment, starting at its first
    piece) and join them into [cv] + [ca], with tiny audio fades at each splice."""
    chains, pairs = [], []
    for j, g in enumerate(groups):
        base = g[0][0]
        vin, ain = f"vsrc{j}", f"asrc{j}"
        chains.append(f"[{j}:v]fps={fps},setpts=PTS-STARTPTS[{vin}]")
        chains.append(f"[{j}:a:0]asetpts=PTS-STARTPTS[{ain}]")
        if len(g) > 1:
            chains.append(f"[{vin}]split={len(g)}" + "".join(f"[{vin}_{k}]" for k in range(len(g))))
            chains.append(f"[{ain}]asplit={len(g)}" + "".join(f"[{ain}_{k}]" for k in range(len(g))))
        for k, (a, b) in enumerate(g):
            v_in = f"{vin}_{k}" if len(g) > 1 else vin
            a_in = f"{ain}_{k}" if len(g) > 1 else ain
            s0, ln = a - base, b - a
            # Video by frame number (exact after fps=), audio to the microsecond.
            f0 = round(s0 * fps)
            f1 = f0 + max(1, round(ln * fps))
            chains.append(f"[{v_in}]trim=start_frame={f0}:end_frame={f1},setpts=PTS-STARTPTS[pv{j}_{k}]")
            chains.append(f"[{a_in}]atrim=start={f0 / fps:.6f}:end={f1 / fps:.6f},asetpts=PTS-STARTPTS,"
                          f"afade=t=in:d={FADE},afade=t=out:st={max(0.0, (f1 - f0) / fps - FADE):.6f}:d={FADE}"
                          f"[pa{j}_{k}]")
            pairs.append(f"[pv{j}_{k}][pa{j}_{k}]")
    chains.append("".join(pairs) + f"concat=n={len(pairs)}:v=1:a=1[cv][ca]")
    return ";".join(chains)


def _zoompan(label_in: str, w: int, h: int, punches: list[float], base: float, fps: int, label_out: str) -> str:
    """Animated centre zoom (punch-ins) on a stream already at `fps`; output stays w x h."""
    z = punch_mod.zoom_expr(punches, base, fps)
    return (f"[{label_in}]zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:"
            f"s={w}x{h}:fps={fps}[{label_out}]")


def two_shot_chains(src: str, single: str, spans: list[dict], out_w: int, out_h: int, label_out: str) -> list[str]:
    """Overlay stacked two-face panels (top/bottom, from faces.plan_faces) on the `single`
    face crop during each span. `src` is a copy of the source stream for the panels."""
    top_h = _even(out_h / 2)
    chains = [f"[{src}]split={2 * len(spans)}" + "".join(f"[tp{j}]" for j in range(2 * len(spans)))]
    last = single
    for j, sp in enumerate(spans):
        (xa, ya, wa, ha), (xb, yb, wb, hb) = sp["boxes"]
        chains.append(f"[tp{2 * j}]crop={wa}:{ha}:{xa}:{ya},scale={out_w}:{top_h},setsar=1[ta{j}]")
        chains.append(f"[tp{2 * j + 1}]crop={wb}:{hb}:{xb}:{yb},scale={out_w}:{out_h - top_h},setsar=1[tb{j}]")
        chains.append(f"[ta{j}][tb{j}]vstack=inputs=2[two{j}]")
        nxt = label_out if j == len(spans) - 1 else f"ov{j}"
        chains.append(f"[{last}][two{j}]overlay=0:0:enable='between(t,{sp['start']:.3f},{sp['end']:.3f})'[{nxt}]")
        last = nxt
    return chains


def build_filter(mode: str, src_w: int, src_h: int, cfg: dict, zoom: float, crop_x_expr: str | None,
                 ass_name: str | None, fps: int, src: str = "0:v",
                 out_w: int = OUT_W, out_h: int = OUT_H, punches: list[float] | None = None,
                 two_shot: list[dict] | None = None) -> str:
    """The reframe + zoom + punch-ins + captions filtergraph, ending in [v] at out_w x out_h.
    Face mode can stack two faces during `two_shot` spans (speaker-aware framing)."""
    chains = []
    if punches:
        # zoompan counts frames, so give it a constant frame rate from the start.
        chains.append(f"[{src}]fps={fps}[srcf]")
        src = "srcf"
    if mode == "face":
        crop_h = src_h
        crop_w = face_crop_w(src_w, src_h, out_w, out_h)
        if two_shot:
            chains.append(f"[{src}]split=2[fsrc][tsrc]")
            src = "fsrc"
        chains.append(f"[{src}]crop={crop_w}:{crop_h}:x={crop_x_expr or (src_w - crop_w) // 2}:y=0,"
                      f"scale={out_w}:{out_h},setsar=1[{'single' if two_shot else 'base'}]")
        if two_shot:
            chains += two_shot_chains("tsrc", "single", two_shot, out_w, out_h, "base")
    elif mode == "blur":
        strength = int(cfg.get("blur_strength", 25))
        chains.append(f"[{src}]split=2[bgsrc][fgsrc]")
        bw, bh = _even(out_w / 4), _even(out_h / 4)  # blur at quarter size (cheap)
        chains.append(f"[bgsrc]scale={bw}:{bh}:force_original_aspect_ratio=increase,"
                      f"crop={bw}:{bh},boxblur={max(1, strength // 4)}:2,"
                      f"scale={out_w}:{out_h},setsar=1[bg]")
        chains.append(f"[fgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,setsar=1[fg]")
        chains.append("[bg][fg]overlay=(W-w)/2:(H-h)/2[base]")
    elif mode == "split":
        sp = cfg.get("split") or {}
        share = float(sp.get("facecam_share", 0.35))
        top_h = _even(out_h * min(0.8, max(0.15, share)))
        bot_h = out_h - top_h

        def box(b):
            left, t, w, h = [float(v) for v in b]
            w, h = max(0.02, min(1 - left, w)), max(0.02, min(1 - t, h))
            return (_even(src_w * w), _even(src_h * h), int(src_w * left), int(src_h * t))

        fw, fh, fx, fy = box(sp.get("facecam_box", [0, 0, 0.25, 0.3]))
        gw, gh, gx, gy = box(sp.get("gameplay_box", [0, 0, 1, 1]))
        chains.append(f"[{src}]split=2[cam][game]")
        chains.append(f"[cam]crop={fw}:{fh}:{fx}:{fy}[camc]")
        chains.append(_fill("camc", out_w, top_h, "top"))
        chains.append(f"[game]crop={gw}:{gh}:{gx}:{gy}[gamec]")
        chains.append(_fill("gamec", out_w, bot_h, "bot"))
        top = "top"
        if punches:  # punch in on the facecam (the reaction), not the gameplay
            chains.append(_zoompan("top", out_w, top_h, punches, 1.0, fps, "topz"))
            top = "topz"
        chains.append(f"[{top}][bot]vstack=inputs=2[base]")
    else:
        raise ClipperError(f"Unknown reframe mode {mode}")
    last = "base"
    if punches and mode != "split":
        # The variation zoom is folded into the punch-in zoom (one scaling step).
        chains.append(_zoompan(last, out_w, out_h, punches, max(1.0, zoom), fps, "zoomed"))
        last = "zoomed"
    elif zoom > 1.001:
        zw, zh = _even(out_w * zoom), _even(out_h * zoom)
        chains.append(f"[{last}]scale={zw}:{zh},crop={out_w}:{out_h}[zoomed]")
        last = "zoomed"
    tail = f"[{last}]fps={fps},format=yuv420p"
    if ass_name:
        tail += f",subtitles={ass_name}"
    chains.append(tail + "[v]")
    return ";".join(chains)


# ----------------------------------------------------------------- caching
# Bump when the rendering code changes in a way that should redo cached clips.
RENDER_VERSION = 2


# Integrated loudness (LUFS) that video.normalize_audio aims for, and that qa.py checks (±3).
LOUDNESS_TARGET = -16


def normalize_audio(cfg: dict) -> bool:
    return bool((cfg.get("video") or {}).get("normalize_audio", True))


def render_fingerprint(meta: dict, keeps: list, cfg: dict, zoom: float, ass_text: str | None,
                       loop: bool = False, punches: list[float] | None = None, face_key: str | None = None) -> str:
    """Hash of everything that changes a clip's pixels or sound.

    Captions (words, style, size, position) are covered by the .ass text itself.
    """
    mode = cfg.get("reframe", "face")
    vcfg = cfg.get("video") or {}
    key = {
        "v": RENDER_VERSION,
        "video": meta.get("video"), "size": [meta.get("width"), meta.get("height")],
        # The kept pieces cover the start/end, joined segments and filler/pause cuts.
        "keeps": [[round(float(a), 3), round(float(b), 3)] for a, b in keeps],
        "reframe": mode,
        "split": cfg.get("split") if mode == "split" else None,
        "face": cfg.get("face") if mode == "face" else None,
        "blur_strength": cfg.get("blur_strength"),
        "zoom": round(zoom, 4),
        "out": list(out_size(cfg)),
        "video_cfg": {k: vcfg.get(k) for k in ("fps", "crf", "preset", "encoder", "audio_bitrate")},
        "ass": hashlib.sha256(ass_text.encode("utf-8")).hexdigest() if ass_text is not None else None,
    }
    if normalize_audio(cfg):  # loudness normalisation changes the sound
        key["loudnorm"] = LOUDNESS_TARGET
    if face_key:  # speaker-aware face framing: detector version + the clip's speaker labels
        key["face_engine"] = face_key
    if loop:  # loop endings fade the sound in/out (left out otherwise: older caches stay valid)
        key["loop"] = True
    if punches:  # only when there are any, so clips without punch-ins keep their old key
        key["punches"] = {"t": [round(float(t), 2) for t in punches],
                          "shape": [punch_mod.AMOUNT, punch_mod.RAMP_IN, punch_mod.HOLD, punch_mod.RAMP_OUT]}
    blob = json.dumps(key, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _cached_render(out: Path, sidecar: Path, fp: str) -> dict | None:
    """The saved render info if `out` was made with exactly these settings."""
    if not out.exists() or out.stat().st_size <= 1000:
        return None
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and info.get("fingerprint") == fp else None


# ----------------------------------------------------------------------- main
def render_clips(meta: dict, moments: list[dict], words: list[dict], folder: Path, cfg: dict,
                 force: bool = False) -> list[dict]:
    video = meta["video"]
    src_w, src_h = int(meta.get("width") or 1920), int(meta.get("height") or 1080)
    clips_dir = folder / "clips"
    work = folder / "work"
    clips_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    vcfg = cfg.get("video") or {}
    fps = int(vcfg.get("fps", 30))
    cap_cfg = cfg.get("captions") or {}
    head_cfg = cfg.get("headline") or {}
    show_head = bool(head_cfg.get("enabled", False))
    var = cfg.get("variation") or {}
    use_var = bool(var.get("enabled", True))
    mode_cfg = cfg.get("reframe", "face")
    signals = read_json(folder / "signals.json") if punch_mod.punch_mode(cfg) == "auto" else None
    out_w, out_h = out_size(cfg)
    burn = bool(cap_cfg.get("enabled", True)) and bool(cap_cfg.get("burn", True))
    need_ffmpeg(captions=burn or show_head)
    encoder = None  # picked on the first clip that needs rendering
    results = []
    for i, m in enumerate(moments, 1):
        rng = random.Random(f"{slugify(meta.get('title', ''))}-{i}-{m['start']}")
        name = f"{i:02d}_{slugify(m['title'], 40)}"
        out = clips_dir / f"{name}.mp4"
        groups = [snap_keeps(g, fps) for g in plan_keeps(words, m, cfg)]
        keeps = [k for g in groups for k in g]
        dur = kept_seconds(keeps)
        spans = (m.get("segments") or [[m["start"], m["end"]]]) + ([m["cold_open"]] if m.get("cold_open") else [])
        # ClipFactory: em streams IRL a acção (gritos, multidão, música) não vem transcrita e o corte de pausas
        # destrói o momento (44 s -> 5 s). Se o aperto tirar demasiado, renderiza a janela inteira, sem cortes.
        bruto = sum(b - a for a, b in spans)
        lim = float((cfg.get("tighten") or {}).get("max_cut_share", 0.2))
        if bruto > 0 and (bruto - dur > lim * bruto or dur < 0.8 * float(cfg.get("min_seconds", 0))):
            ordem = ([m["cold_open"]] if m.get("cold_open") else []) + (m.get("segments") or [[m["start"], m["end"]]])
            groups = [snap_keeps([(float(a), float(b))], fps) for a, b in ordem]
            keeps = [k for g in groups for k in g]
            dur = kept_seconds(keeps)
        cut = sum(b - a for a, b in spans) - dur
        co_dur = kept_seconds(groups[0]) if m.get("cold_open") else 0.0
        loop = bool(m.get("loop"))
        zoom = 1.0 + rng.uniform(0, max(0.0, float(var.get("zoom_max", 1.04)) - 1.0)) if use_var else 1.0
        size = float(cap_cfg.get("font_size", 82))
        pos_y = float(cap_cfg.get("position_y", 0.70))
        if use_var:
            size *= 1 + rng.uniform(-1, 1) * float(var.get("font_size_jitter", 0.08))
            pos_y += rng.uniform(-1, 1) * float(var.get("position_jitter", 0.03))
        head = head_text = None
        if show_head:
            # Headline: the moment's own, else its title. Jittered like the captions.
            head_text = str(m.get("headline") or m["title"]).strip()
            h_size = float(head_cfg.get("font_size", 66))
            h_y = float(head_cfg.get("position_y", 0.12))
            if use_var:
                h_size *= 1 + rng.uniform(-1, 1) * float(var.get("font_size_jitter", 0.08))
                h_y += rng.uniform(-1, 1) * float(var.get("position_jitter", 0.03))
            head = headline_ass(head_text, float(head_cfg.get("seconds", 3.0)), dur, head_cfg,
                                font_size=h_size, position_y=h_y, play_h=out_h)
        clip_words = remap_words(words, keeps)  # on the clip timeline: same for .ass and .srt
        if co_dur:
            # The line after the cold open's hard cut always starts a new caption.
            nxt = next((w for w in clip_words if w["start"] >= co_dur - 1e-3), None)
            if nxt:
                nxt["line_break"] = True
        # Always written (cheap), for the platforms' own caption upload.
        srt = write_srt(clips_dir / f"{name}.srt", clip_words, dur)
        ass_name = ass_text = None
        if burn or head:
            # One .ass file for the captions and the headline: still a single ffmpeg pass.
            # The headline is burned in even when the captions aren't (captions.burn: false).
            ass_name = f"{name}.ass"
            ass_text = write_ass(work / ass_name, clip_words if burn else [], 0.0, dur, cap_cfg,
                                 font_size=size, position_y=pos_y, play_res=(out_w, out_h),
                                 headline=head).read_text(encoding="utf-8")
        punches = punch_mod.punches_for(words, signals, keeps, dur, cfg)
        face_key = faces.fingerprint_key(cfg, clip_words) if mode_cfg == "face" else None
        fp = render_fingerprint(meta, keeps, cfg, zoom, ass_text, loop=loop, punches=punches, face_key=face_key)
        sidecar = work / f"{name}.render.json"
        cached = None if force else _cached_render(out, sidecar, fp)
        if cached:
            mode, note = cached.get("reframe", mode_cfg), cached.get("reframe_note", "")
            face_cut = cached.get("face_cutoff")
            log(f"[{i}/{len(moments)}] {out.name} exists with the same settings (cached)")
        else:
            mode, note, crop_expr, two_shot, face_cut = mode_cfg, "", None, None, None
            narrow = src_w / max(1, src_h) <= out_w / out_h + 0.01  # nothing to crop sideways
            if mode == "face" or (mode != "split" and narrow):
                if narrow:
                    mode, note = "blur", f"source is already {cfg.get('aspect') or '9:16'} or narrower"
                else:
                    min_ratio = float((cfg.get("face") or {}).get("min_face_ratio", 0.3))
                    crop_w = face_crop_w(src_w, src_h, out_w, out_h)
                    plan = None
                    if faces.engine(cfg) == "yunet":
                        try:
                            plan = faces.plan_clip(video, groups, clip_words, src_w, src_h, crop_w, dur,
                                                   out_w, out_h, cfg)
                        except Exception as e:  # never lose a clip over the smarter framing
                            log(f"Face framing failed ({type(e).__name__}: {str(e)[:120]}); "
                                "using the simple face detector.")
                    if plan is not None:
                        if plan["ratio"] < min_ratio:
                            mode = "blur"
                            note = f"faces in only {plan['ratio']:.0%} of frames -> blur fallback"
                        else:
                            crop_expr, two_shot, note = plan["expr"], plan["two_shot"], plan["note"]
                            face_cut = plan.get("cutoff")
                    else:
                        track = track_keeps(video, groups, src_w, src_h, cfg)
                        if track["ratio"] < min_ratio:
                            mode = "blur"
                            note = f"faces in only {track['ratio']:.0%} of frames -> blur fallback"
                        else:
                            min_shot = float((cfg.get("face") or {}).get("min_shot_seconds", 2.0))
                            crop_expr = face_crop_x_expr(track, src_w, crop_w, dur, min_shot)
                            face_cut = round(face_cutoff_share(track, face_shots(track, src_w, crop_w, dur,
                                                                                 min_shot), crop_w), 3)
                            note = f"face tracked in {track['ratio']:.0%} of frames"
            if out.exists():
                log(f"[{i}/{len(moments)}] {out.name} settings changed; rendering again")
            parts = len(groups) - (1 if co_dur else 0)
            how = [mode] + ([note] if note else []) + ([f"{parts} parts joined"] if parts > 1 else []) \
                + ([f"cold open +{co_dur:.1f}s"] if co_dur else []) + (["loop ending"] if loop else []) \
                + ([f"tightened -{cut:.1f}s"] if cut >= 0.05 else []) \
                + ([f"{len(punches)} punch-in{'s' if len(punches) > 1 else ''}"] if punches else [])
            log(f"[{i}/{len(moments)}] Rendering {out.name} ({dur:.0f}s, {', '.join(how)})")
            if encoder is None:
                encoder = pick_encoder(vcfg)
                if encoder != "libx264":
                    log(f"Encoding with the hardware encoder {encoder}")
            if len(keeps) == 1:
                inputs = ["-ss", f"{keeps[0][0]:.3f}", "-i", video, "-t", f"{dur:.3f}"]
                fg = build_filter(mode, src_w, src_h, cfg, zoom, crop_expr, ass_name, fps,
                                  out_w=out_w, out_h=out_h, punches=punches, two_shot=two_shot)
                amap = "0:a:0?"
            else:
                # One input per segment (fast seek), then trim + join the kept pieces.
                inputs = []
                for g in groups:
                    inputs += ["-ss", f"{g[0][0]:.3f}", "-t", f"{g[-1][1] - g[0][0] + 0.1:.3f}", "-i", video]
                fg = join_filter(groups, fps) + ";" + build_filter(mode, src_w, src_h, cfg, zoom, crop_expr,
                                                                   ass_name, fps, src="cv",
                                                                   out_w=out_w, out_h=out_h, punches=punches,
                                                                   two_shot=two_shot)
                amap = "[ca]"
            if normalize_audio(cfg):
                # Even loudness across clips: one-pass EBU R128 normalisation to LOUDNESS_TARGET.
                src_a = "[ca]" if amap == "[ca]" else f"[0:a:0]atrim=end={dur:.6f},asetpts=PTS-STARTPTS,"
                fg += f";{src_a}loudnorm=I={LOUDNESS_TARGET}:TP=-1.5:LRA=11,aresample=48000[na]"
                amap = "[na]"
            if loop:
                # Loop ending: fade the sound in at the start and out over the short tail after
                # the last word, so the replay from the last frame to the first doesn't click.
                src_a = amap if amap in ("[ca]", "[na]") else f"[0:a:0]atrim=end={dur:.6f},asetpts=PTS-STARTPTS,"
                fg += (f";{src_a}afade=t=in:d={LOOP_FADE_IN},"
                       f"afade=t=out:st={max(0.0, dur - LOOP_TAIL):.6f}:d={LOOP_TAIL}[la]")
                amap = "[la]"

            def encode(enc: str) -> None:
                # Run with the work folder as cwd and the .ass name relative: avoids the
                # Windows drive-letter escaping problem in the subtitles filter.
                run_ffmpeg([*inputs, "-filter_complex", fg, "-map", "[v]", "-map", amap,
                            *encoder_args(enc, vcfg), "-r", str(fps),
                            "-c:a", "aac", "-b:a", str(vcfg.get("audio_bitrate", "160k")), "-ar", "48000",
                            "-movflags", "+faststart", str(out.resolve())],
                           cwd=work, what=f"Rendering clip {i}")

            sidecar.unlink(missing_ok=True)  # a half-written clip must never look cached
            try:
                encode(encoder)
            except ClipperError as e:
                if encoder == "libx264":
                    raise
                log(f"{encoder} failed ({str(e).splitlines()[-1][:160]}); using libx264 (CPU) from now on.")
                encoder = "libx264"
                encode(encoder)
            sidecar.write_text(json.dumps({"fingerprint": fp, "reframe": mode, "reframe_note": note,
                                           "face_cutoff": face_cut}),
                               encoding="utf-8")
            log.progress("render", 100.0 * i / len(moments), out.name)
        rec = {k: v for k, v in m.items() if k != "headline"}
        if head_text:
            rec["headline"] = head_text
        results.append({**rec, "file": f"clips/{out.name}", "srt": f"clips/{srt.name}",
                        "width": out_w, "height": out_h, "reframe": mode, "reframe_note": note,
                        "duration": round(dur, 2), "source_seconds": round(dur + cut, 2),
                        "tightened_seconds": round(max(0.0, cut), 2),
                        **({"cold_open_seconds": round(co_dur, 2)} if co_dur else {}),
                        **({"face_cutoff": face_cut} if face_cut is not None else {}),
                        "zoom": round(zoom, 3), "punches": punches, "caption_size": round(size),
                        "caption_y": round(pos_y, 3)})
    return results
