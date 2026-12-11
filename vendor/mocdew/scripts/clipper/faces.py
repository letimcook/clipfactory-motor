"""Speaker-aware face framing for reframe: face (the "camera" that follows whoever talks).

    sample_faces    YuNet face boxes + landmarks every face.sample_every seconds, plus how
                    much each mouth moves (frame difference ~0.1 s later)
    associate       detections -> tracks with stable ids (IoU + centre distance)
    choose_active   the talking track per sample: speaker labels (diarization) mapped to the
                    track whose mouth moves when they talk, else the busiest mouth while words
                    are spoken; held for at least face.min_shot_seconds
    camera_pieces   a smooth crop path: moving average + dead zone + max pan speed, and a
                    hard cut (not a pan) when the speaker changes to someone far away
    two_shot_spans  rapid back-and-forth between two people -> both faces stacked top/bottom
    plan_clip       all of the above over a clip's kept pieces (joined parts, cold open,
                    filler cuts), on the clip timeline

Detection is plain OpenCV (FaceDetectorYN, OpenCV >= 4.5.4) with the YuNet model (MIT,
232 KB, downloaded once with a checksum). When it can't be used, render falls back to the
old Haar path (largest face, piecewise-constant cuts) with a one-line log. Lite mode uses Haar.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics

import numpy as np

from .util import log

FACE_VERSION = 1
FACE_MODEL = {
    "name": "yunet-2023mar",
    "file": "face_detection_yunet_2023mar-f12e127.onnx",
    "url": "https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/"
           "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "size": 232589,
    "what": "the face detector model",
}
DET_W = 640             # frames are shrunk to this width before detecting
SCORE_MIN = 0.6         # YuNet confidence
MOUTH_GAP_S = 0.1       # mouth movement = difference to the frame this much later
MIN_TRACK_SHARE = 0.15  # tracks seen in fewer samples than this are ignored (passers-by, posters)
SMOOTH_S = 1.0          # mouth energy and camera target are averaged over +-this
DEADBAND = 0.06         # the camera holds still while the target is within this share of the crop width
CUT_FRAC = 0.25         # a speaker change further than this share of the crop width is a cut
TWO_SHOT_WINDOW = 10.0  # two people taking turns within this many seconds -> two-shot
TWO_SHOT_PAD = 1.5      # the two-shot starts/ends this long before/after the first/last switch
MAX_PIECES = 120        # longest crop expression (linear pieces)


# ------------------------------------------------------------------ config
def engine(cfg: dict) -> str:
    """'yunet' (speaker-aware) or 'haar' (the old cheap path, also lite mode's)."""
    v = str((cfg.get("face") or {}).get("detector") or "auto").lower()
    return "haar" if v == "haar" else "yunet"


def fingerprint_key(cfg: dict, clip_words: list[dict]) -> str | None:
    """Render-cache key part for the speaker-aware path (None for haar, so old caches stay valid)."""
    if engine(cfg) != "yunet":
        return None
    spk = [(w["start"], w.get("speaker")) for w in clip_words if w.get("speaker")]
    return f"yunet-{FACE_VERSION}-" + hashlib.sha1(json.dumps(spk).encode()).hexdigest()[:12]


# --------------------------------------------------------------- detection
class Detector:
    """YuNet via cv2.FaceDetectorYN. Raises signals.Unavailable when it can't run here."""

    def __init__(self):
        import cv2

        from .signals import Unavailable, ensure_model
        if not hasattr(cv2, "FaceDetectorYN"):
            raise Unavailable("this OpenCV has no FaceDetectorYN (needs 4.5.4 or newer)")
        path = ensure_model(FACE_MODEL)
        try:
            self.det = cv2.FaceDetectorYN.create(str(path), "", (DET_W, 360), SCORE_MIN, 0.3, 50)
        except cv2.error as e:
            raise Unavailable(f"OpenCV couldn't load the face model ({str(e)[:80]})")
        self.size = None

    def __call__(self, small) -> list[dict]:
        h, w = small.shape[:2]
        if self.size != (w, h):
            self.det.setInputSize((w, h))
            self.size = (w, h)
        _, faces = self.det.detect(small)
        out = []
        for f in faces if faces is not None else []:
            out.append({"box": [float(v) for v in f[:4]], "score": float(f[14]),
                        "mouth": [float(f[10]), float(f[11]), float(f[12]), float(f[13])]})
        return out


def mouth_box(det: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) around the mouth: from the mouth-corner landmarks, else the lower
    third of the face box."""
    x, y, w, h = det["box"]
    m = det.get("mouth")
    if m:
        cx, cy = (m[0] + m[2]) / 2, (m[1] + m[3]) / 2
        mw = max(abs(m[2] - m[0]) * 1.6, w * 0.4)
        return cx - mw / 2, cy - h * 0.15, cx + mw / 2, cy + h * 0.2
    return x + w * 0.2, y + h * 0.62, x + w * 0.8, y + h * 0.95


def mouth_energy(g0, g1, det: dict) -> float:
    """Mouth movement between two grey frames minus the movement of the upper face (so head
    motion and camera shake don't count as talking). >= 0."""
    H, W = g0.shape[:2]

    def mean_diff(x0, y0, x1, y1):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return 0.0
        return float(np.abs(g0[y0:y1, x0:x1].astype(np.float32) - g1[y0:y1, x0:x1].astype(np.float32)).mean())

    x, y, w, h = det["box"]
    upper = mean_diff(x + w * 0.15, y + h * 0.1, x + w * 0.85, y + h * 0.45)
    return max(0.0, mean_diff(*mouth_box(det)) - upper)


def sample_faces(video: str, start: float, end: float, src_w: int, cfg: dict, detect) -> list[dict]:
    """[{"t": seconds after start, "dets": [{"box" (source px), "score", "energy"}]}]."""
    import cv2
    every = float((cfg.get("face") or {}).get("sample_every", 0.5))
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    scale = DET_W / max(1, src_w)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(every * fps)))
    gap = max(1, min(step - 1, int(round(MOUTH_GAP_S * fps)))) if step > 1 else 1
    out, frame_i, pending = [], 0, None
    while start + frame_i / fps < end:
        # grab() only advances; retrieve() decodes, so only for the frames we look at.
        if not cap.grab():
            break
        due = pending is not None and frame_i == pending[0]
        if frame_i % step == 0 or due:
            ok, frame = cap.retrieve()
            if not ok:
                break
            small = cv2.resize(frame, (DET_W, max(2, int(frame.shape[0] * scale))))
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if due:
                for d in pending[2]:
                    d["energy"] = mouth_energy(pending[1], grey, d)
                pending = None
            if frame_i % step == 0:
                dets = [dict(d, energy=0.0) for d in detect(small) if d["score"] >= SCORE_MIN]
                out.append({"t": frame_i / fps, "dets": dets})
                if dets:
                    pending = (frame_i + gap, grey, dets)
        frame_i += 1
    cap.release()
    for s in out:  # back to source pixels
        for d in s["dets"]:
            d["box"] = [v / scale for v in d["box"]]
            d.pop("mouth", None)
    return out


# ---------------------------------------------------------------- tracking
def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def associate(samples: list[dict], max_gap: float = 2.0) -> int:
    """Give every detection a "track" id: matched to a track seen in the last `max_gap`
    seconds by IoU and centre distance (greedy, best pairs first). Returns the track count."""
    tracks: list[dict] = []  # {"box", "t"}
    for s in samples:
        alive = [k for k, tr in enumerate(tracks) if s["t"] - tr["t"] <= max_gap]
        pairs = []
        for di, d in enumerate(s["dets"]):
            x, y, w, h = d["box"]
            for k in alive:
                tx, ty, tw, th = tracks[k]["box"]
                dist = math.hypot((x + w / 2) - (tx + tw / 2), (y + h / 2) - (ty + th / 2)) / max(w, tw, 1)
                ov = iou(d["box"], tracks[k]["box"])
                size_ok = 0.5 < (w * h) / max(tw * th, 1e-6) < 2.0
                if (ov > 0.2 or dist < 0.6) and size_ok:
                    pairs.append((ov + (1 - min(dist, 1.0)), di, k))
        used_d, used_k = set(), set()
        for _, di, k in sorted(pairs, reverse=True):
            if di in used_d or k in used_k:
                continue
            s["dets"][di]["track"] = k
            used_d.add(di)
            used_k.add(k)
        for di, d in enumerate(s["dets"]):
            if di not in used_d:
                d["track"] = len(tracks)
                tracks.append({"box": d["box"], "t": s["t"]})
            tracks[d["track"]].update(box=d["box"], t=s["t"])
    return len(tracks)


# --------------------------------------------------------- active speaker
def _smooth(values: np.ndarray, times: np.ndarray, half: float) -> np.ndarray:
    """Mean over +-half seconds, ignoring NaN."""
    out = np.full(len(values), np.nan)
    for i, t in enumerate(times):
        m = (np.abs(times - t) <= half + 1e-9) & ~np.isnan(values)
        if m.any():
            out[i] = values[m].mean()
    return out


def speech_at(clip_words: list[dict], times, pad: float = 0.15) -> tuple[np.ndarray, list]:
    """(is someone talking, speaker label or None) at each time."""
    talking, who = np.zeros(len(times), bool), [None] * len(times)
    for i, t in enumerate(times):
        for w in clip_words:
            if w["start"] - pad <= t <= w["end"] + pad:
                talking[i] = True
                who[i] = w.get("speaker")
                break
    return talking, who


def collapse_short_runs(seq: list, times, min_len: float) -> list:
    """None entries carry the previous choice (the first choice at the very start); then runs
    shorter than min_len seconds take the value of the run before them (the first run takes
    the next one's)."""
    seq = list(seq)
    n = len(seq)
    if not n:
        return seq
    for i in range(1, n):
        if seq[i] is None:
            seq[i] = seq[i - 1]
    first = next((x for x in seq if x is not None), None)
    seq = [first if x is None else x for x in seq]
    times = list(times)
    step = times[-1] - times[-2] if n > 1 else 0.5
    end_t = times[1:] + [times[-1] + step]
    while True:
        runs, i = [], 0
        while i < n:
            j = i
            while j + 1 < n and seq[j + 1] == seq[i]:
                j += 1
            runs.append((i, j))
            i = j + 1
        short = [r for r, (i, j) in enumerate(runs) if end_t[j] - times[i] < min_len]
        if len(runs) < 2 or not short:
            return seq
        # Fix the shortest run first, so a flicker is absorbed before real shots are touched.
        r = min(short, key=lambda r: end_t[runs[r][1]] - times[runs[r][0]])
        i, j = runs[r]
        fill = seq[runs[r - 1][0]] if r > 0 else seq[runs[r + 1][0]]
        for k in range(i, j + 1):
            seq[k] = fill


def choose_active(samples: list[dict], clip_words: list[dict], min_shot: float = 2.0) -> dict:
    """The track to frame at each sample (clip times in samples[i]["t"], tracks from associate).

    Returns {"raw": per-sample choice before holding (None = no new information), "active":
    after holding for min_shot, "tracks": usable track ids, "mapping": {speaker: track}}."""
    times = np.array([s["t"] for s in samples], float)
    n = len(samples)
    seen: dict = {}
    for s in samples:
        for d in s["dets"]:
            seen[d["track"]] = seen.get(d["track"], 0) + 1
    tracks = [k for k, c in seen.items() if c >= max(2, MIN_TRACK_SHARE * n)] or list(seen)
    if not tracks:
        return {"raw": [None] * n, "active": [None] * n, "tracks": [], "mapping": {}}
    # Mouth energy per track, measured from that face's resting level (its 20th percentile)
    # in units of its own talking range, so a face that always moves a bit isn't "talking"
    # and someone who talks most of the time still stands out from their pauses.
    energy = {k: np.full(n, np.nan) for k in tracks}
    size = {k: np.zeros(n) for k in tracks}
    for i, s in enumerate(samples):
        for d in s["dets"]:
            if d["track"] in energy:
                energy[d["track"]][i] = d.get("energy", 0.0)
                size[d["track"]][i] = d["box"][2] * d["box"][3]
    ranges = {}
    for k, e in energy.items():
        v = e[~np.isnan(e)]
        ranges[k] = (float(np.percentile(v, 20)), float(np.percentile(v, 80))) if len(v) else (0.0, 0.0)
    floor = max(0.5, 0.25 * max(hi - lo for lo, hi in ranges.values()))
    z = {k: _smooth((e - ranges[k][0]) / max(ranges[k][1] - ranges[k][0], floor), times, SMOOTH_S)
         for k, e in energy.items()}
    talking, who = speech_at(clip_words, times)
    # Speaker label -> the track whose mouth moves more while that speaker talks than while
    # the others talk (a correlation of mouth movement with the diarization turns).
    mapping: dict = {}
    scores = []
    for spk in sorted({w for w in who if w}):
        sel = np.array([w == spk for w in who])
        other = np.array([bool(w) and w != spk for w in who])
        for k in tracks:
            m, o = sel & ~np.isnan(z[k]), other & ~np.isnan(z[k])
            if m.sum() >= 3:
                base = float(np.mean(z[k][o])) if o.sum() >= 3 else 0.0
                scores.append((float(np.mean(z[k][m])) - base, spk, k))
    for sc, spk, k in sorted(scores, reverse=True):
        if sc > 0.1 and spk not in mapping and k not in mapping.values():
            mapping[spk] = k
    biggest = max(tracks, key=lambda k: float(size[k].sum()))
    raw: list = []
    for i in range(n):
        visible = [k for k in tracks if not np.isnan(energy[k][i])]
        if not visible:
            raw.append(None)
        elif len(tracks) == 1:
            raw.append(visible[0])
        elif not talking[i]:
            raw.append(None)  # silence: keep whoever is on screen
        elif mapping.get(who[i]) in visible:
            raw.append(mapping[who[i]])
        else:
            best = max(visible, key=lambda k: -9.0 if np.isnan(z[k][i]) else z[k][i])
            raw.append(best if z[best][i] > 0.3 else None)
    if all(x is None for x in raw):
        raw = [biggest] * n
    return {"raw": raw, "active": collapse_short_runs(raw, times, min_shot), "tracks": tracks,
            "mapping": mapping}


# ------------------------------------------------------------------ camera
def track_boxes(samples: list[dict]) -> dict:
    """{track: {sample index: box}}."""
    out: dict = {}
    for i, s in enumerate(samples):
        for d in s["dets"]:
            out.setdefault(d["track"], {})[i] = d["box"]
    return out


def camera_pieces(times, targets: list, active: list, crop_w: int, src_w: int,
                  max_speed: float = 0.6, dur: float | None = None) -> list[tuple[float, float, float, float]]:
    """Crop-left-x path as linear pieces [(t0, t1, x0, x1)] covering 0..dur.

    `targets` is the wanted face centre (source px, None = unknown) per sample. Inside a shot
    (same active track) the target is averaged over +-SMOOTH_S, ignored while it stays in the
    dead zone, and followed at most `max_speed` crop widths per second. When the active track
    changes and the new face is more than CUT_FRAC of the crop width away, the camera cuts."""
    times = list(times)
    n = len(times)
    dur = float(dur if dur is not None else (times[-1] if times else 0.0))
    hi = float(max(0, src_w - crop_w))
    if not n:
        return [(0.0, dur, hi / 2, hi / 2)]
    tg = [None if t is None else max(0.0, min(hi, t - crop_w / 2)) for t in targets]
    last = next((x for x in tg if x is not None), hi / 2)
    for i in range(n):  # unknown -> the last known target (the next one at the very start)
        if tg[i] is None:
            tg[i] = last
        last = tg[i]
    vmax, dead = max_speed * crop_w, DEADBAND * crop_w
    xs: list[float] = []
    cuts: set = set()
    shot = 0
    for i in range(n):
        if i > 0 and active[i] != active[i - 1]:
            shot = i
        win = [tg[k] for k in range(shot, n)
               if abs(times[k] - times[i]) <= SMOOTH_S and active[k] == active[shot]]
        want = sum(win) / len(win) if win else tg[i]
        if i == 0:
            xs.append(want)
        elif i == shot and abs(want - xs[-1]) > CUT_FRAC * crop_w:
            xs.append(want)  # cut to the new speaker
            cuts.add(i)
        elif abs(want - xs[-1]) <= dead:
            xs.append(xs[-1])
        else:
            step = vmax * (times[i] - times[i - 1])
            xs.append(xs[-1] + max(-step, min(step, want - xs[-1])))
    pieces = []
    t_prev, x_prev = 0.0, xs[0]
    for i in range(1, n):
        t = max(0.0, min(dur, times[i]))
        if i in cuts:
            pieces.append((t_prev, t, x_prev, x_prev))
        else:
            pieces.append((t_prev, t, x_prev, xs[i]))
        t_prev, x_prev = t, xs[i]
    pieces.append((t_prev, dur, x_prev, x_prev))
    return simplify([p for p in pieces if p[1] - p[0] > 1e-6])


def simplify(pieces: list, tol: float = 3.0, max_pieces: int = MAX_PIECES) -> list:
    """Merge neighbouring continuous pieces into one straight line while the joint stays
    within `tol` px of it; doubles the tolerance until there are at most max_pieces."""
    while True:
        out: list = []
        for p in pieces:
            if out:
                t0, t1, x0, x1 = out[-1]
                if abs(x1 - p[2]) < 1e-6 and p[1] > t0:  # continuous (not a cut)
                    mid = x0 + (p[3] - x0) * (t1 - t0) / (p[1] - t0)
                    if abs(mid - x1) <= tol:
                        out[-1] = (t0, p[1], x0, p[3])
                        continue
            out.append(p)
        if len(out) <= max_pieces:
            return [(round(a, 3), round(b, 3), round(c, 1), round(d, 1)) for a, b, c, d in out]
        pieces, tol = out, tol * 2


def crop_x_expr(pieces: list) -> str:
    """ffmpeg expression for the crop x: nested if(lt(t,T1), line, ...), commas escaped."""
    if not pieces:
        return "0"

    def line(p):
        t0, t1, x0, x1 = p
        if abs(x1 - x0) < 0.5:
            return f"{x0:.1f}"
        return f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.3f})/{t1 - t0:.3f}"

    expr = line(pieces[-1])
    for p in reversed(pieces[:-1]):
        expr = f"if(lt(t\\,{p[1]:.3f})\\,{line(p)}\\,{expr})"
    return expr


def eval_pieces(pieces: list, t: float) -> float:
    """The crop x at clip time t (what crop_x_expr computes)."""
    for t0, t1, x0, x1 in pieces:
        if t < t1:
            return x0 + (x1 - x0) * (t - t0) / (t1 - t0) if t1 > t0 else x0
    return pieces[-1][3]


# ---------------------------------------------------------------- two-shot
def two_shot_spans(times, raw: list, dur: float, window: float = TWO_SHOT_WINDOW,
                   pad: float = TWO_SHOT_PAD, min_len: float = 4.0) -> list[dict]:
    """Stretches where two people take turns quickly: [{"start", "end", "tracks": [a, b]}],
    from at least two switches between the same two tracks, each within `window` seconds of
    the last. Uses the choices before holding, de-flickered at 0.8 s."""
    times = list(times)
    seq = collapse_short_runs(raw, times, 0.8)
    switches = [(times[i], seq[i - 1], seq[i]) for i in range(1, len(seq)) if seq[i] != seq[i - 1]]
    spans: list[dict] = []
    group: list = []

    def close():
        if len(group) >= 2:
            a, b = max(0.0, group[0][0] - pad), min(dur, group[-1][0] + pad)
            pair = sorted({group[0][1], group[0][2]})
            if b - a >= min_len:
                if spans and spans[-1]["tracks"] == pair and a <= spans[-1]["end"]:
                    spans[-1]["end"] = round(b, 3)
                else:
                    spans.append({"start": round(a, 3), "end": round(b, 3), "tracks": pair})

    for sw in switches:
        if group and sw[0] - group[-1][0] <= window and {sw[1], sw[2]} == {group[0][1], group[0][2]}:
            group.append(sw)
        else:
            close()
            group = [sw]
    close()
    return spans


def panel_box(boxes: list, src_w: int, src_h: int, aspect: float) -> list[int]:
    """[x, y, w, h] crop (source px, even numbers) with w/h = aspect around one face (the
    median of its boxes during the span), the head in the upper third."""
    fx = statistics.median(b[0] + b[2] / 2 for b in boxes)
    fy = statistics.median(b[1] + b[3] / 2 for b in boxes)
    fh = statistics.median(b[3] for b in boxes)
    h = min(float(src_h), max(fh * 3.2, src_h * 0.35))
    w = h * aspect
    if w > src_w:
        w, h = float(src_w), src_w / aspect
    x = max(0.0, min(src_w - w, fx - w / 2))
    y = max(0.0, min(src_h - h, fy - h / 3))

    def even(v):
        return int(v) - (int(v) % 2)

    return [even(x), even(y), even(w), even(h)]


# -------------------------------------------------------------------- plan
def plan_faces(samples: list[dict], clip_words: list[dict], src_w: int, src_h: int, crop_w: int,
               dur: float, out_w: int, out_h: int, cfg: dict) -> dict:
    """Everything render needs for one clip, from samples already on the clip timeline:
    {"ratio", "expr" (crop x), "pieces", "two_shot" (spans with panel boxes or None), "note"}."""
    fcfg = cfg.get("face") or {}
    ratio = sum(1 for s in samples if s["dets"]) / len(samples) if samples else 0.0
    if not ratio:
        return {"ratio": 0.0, "expr": None, "pieces": [], "two_shot": None, "note": "", "mapping": {},
                "cutoff": 0.0}
    associate(samples)
    ch = choose_active(samples, clip_words, float(fcfg.get("min_shot_seconds", 2.0)))
    boxes = track_boxes(samples)
    times = [s["t"] for s in samples]
    targets = []
    for i, k in enumerate(ch["active"]):
        b = boxes.get(k, {}).get(i)
        targets.append(None if b is None else b[0] + b[2] / 2)
    pieces = camera_pieces(times, targets, ch["active"], crop_w, src_w,
                           float(fcfg.get("max_pan_speed", 0.6)), dur)
    two = []
    # Stacked panels need a tall frame (9:16 or 4:5); a square output would squash the faces.
    if str(fcfg.get("two_speaker", "auto")).lower() not in ("off", "false", "no") and out_h >= out_w * 1.2:
        aspect = out_w / (out_h / 2)
        for sp in two_shot_spans(times, ch["raw"], dur):
            idx = [i for i, t in enumerate(times) if sp["start"] <= t <= sp["end"]]
            if not all(sum(1 for i in idx if i in boxes.get(k, {})) >= 0.6 * max(1, len(idx))
                       for k in sp["tracks"]):
                continue  # one of them is off screen too often
            first = next((ch["raw"][i] for i in idx if ch["raw"][i] in sp["tracks"]), sp["tracks"][0])
            order = [first] + [k for k in sp["tracks"] if k != first]
            sp["boxes"] = [panel_box([boxes[k][i] for i in idx if i in boxes[k]], src_w, src_h, aspect)
                           for k in order]
            two.append(sp)
    n_switch = sum(1 for i in range(1, len(ch["active"])) if ch["active"][i] != ch["active"][i - 1])
    framed = len({k for k in ch["active"] if k is not None})
    note = f"face tracked in {ratio:.0%} of frames, {framed} face{'s' if framed != 1 else ''} framed"
    if n_switch:
        note += f", {n_switch} speaker switch{'es' if n_switch > 1 else ''}"
    if two:
        note += f", two-shot {sum(s['end'] - s['start'] for s in two):.0f}s"
    return {"ratio": ratio, "expr": crop_x_expr(pieces), "pieces": pieces, "two_shot": two or None,
            "note": note, "mapping": ch["mapping"],
            "cutoff": round(cutoff_share(times, boxes, ch["active"], pieces, crop_w, two), 3)}


def cutoff_share(times, boxes: dict, active: list, pieces: list, crop_w: int, two: list | None = None) -> float:
    """Share of the samples with a framed face where that face sticks out of the crop window
    (cut off by its left or right edge); qa.py reports it. Two-shot spans don't count (both
    faces are shown in their own panels there)."""
    if not pieces:
        return 0.0
    n = cut = 0
    for i, (t, k) in enumerate(zip(times, active)):
        b = boxes.get(k, {}).get(i) if k is not None else None
        if b is None or any(sp["start"] <= t <= sp["end"] for sp in two or []):
            continue
        x0 = eval_pieces(pieces, t)
        n += 1
        if b[0] < x0 - 1 or b[0] + b[2] > x0 + crop_w + 1:
            cut += 1
    return cut / n if n else 0.0


def keeps_samples(video: str, groups: list, src_w: int, cfg: dict, detect) -> list[dict]:
    """sample_faces over each group (joined part / cold open) moved onto the clip timeline;
    samples inside cut pieces are dropped (the same mapping as render.track_keeps)."""
    from .tighten import kept_seconds, out_time
    out, offset = [], 0.0
    for g in groups:
        a, b = g[0][0], g[-1][1]
        for s in sample_faces(video, a, b, src_w, cfg, detect):
            t = out_time(a + s["t"], g)
            if t is not None:
                out.append({"t": round(offset + t, 3), "dets": s["dets"]})
        offset += kept_seconds(g)
    out.sort(key=lambda s: s["t"])
    return out


_DETECTOR: dict = {}


def get_detector():
    """One shared Detector; a failure is remembered so every clip doesn't retry the download."""
    if "d" not in _DETECTOR:
        try:
            _DETECTOR["d"] = Detector()
        except Exception as e:
            _DETECTOR["d"] = e
    d = _DETECTOR["d"]
    if isinstance(d, Exception):
        raise d
    return d


def plan_clip(video: str, groups, clip_words: list[dict], src_w: int, src_h: int, crop_w: int,
              dur: float, out_w: int, out_h: int, cfg: dict) -> dict | None:
    """Speaker-aware plan for one clip, or None when the detector can't run (caller uses Haar)."""
    try:
        det = get_detector()
    except Exception as e:
        if not _DETECTOR.get("logged"):
            log(f"Face framing: using the simple face detector ({str(e)[:140]}).")
            _DETECTOR["logged"] = True
        return None
    samples = keeps_samples(video, groups, src_w, cfg, det)
    return plan_faces(samples, clip_words, src_w, src_h, crop_w, dur, out_w, out_h, cfg)
