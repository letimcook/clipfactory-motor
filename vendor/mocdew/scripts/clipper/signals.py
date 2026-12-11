"""Per-second "signal map" built during prepare: <folder>/signals.json.

    {"version": 1, "hop": 1.0, "start": <video second of series[0]>, "seconds": N,
     "series": {"speech_rate": [...], "pitch_z": [...], ...},     # one float per second
     "events": [{"t": 63.0, "dur": 2.0, "type": "laughter", "conf": 0.71}, ...],
     "skipped": {"audio_events": "lite mode"}, "keys": {...}}

series[name][i] is the value for video second start + i (times include the window offset,
like transcript.json). Each signal group is computed by its own function, can be turned off
in config (signals: ...), is cached by its own key, and never stops prepare if it fails.

Groups and what they write:
  speech_rate   speech_rate (words/s, rolling 3 s), speech_rate_z         from the transcript
  pitch         pitch_z (median F0, z-scored), pitch_range (semitones)    YIN on the 16 kHz wav
  energy        energy_z (RMS loudness z-score)                           from loudness.json
  audio_events  laughter, applause, cheer, music (0-1) + events           CED-tiny ONNX model
  scene_cuts    scene_cut events, motion (mean frame difference)          ffmpeg scdet
  turn_rate     turn_rate (speaker changes per minute, 20 s window)       speakers.json (diarize.py)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from .util import log, read_json, write_json

SIGNALS_VERSION = 1
HOP = 1.0
SR = 16000

GROUP_SERIES = {"speech_rate": ["speech_rate", "speech_rate_z"], "pitch": ["pitch_z", "pitch_range"],
                "energy": ["energy_z"], "audio_events": ["laughter", "applause", "cheer", "music"],
                "scene_cuts": ["motion"], "turn_rate": ["turn_rate"]}
GROUP_EVENTS = {"audio_events": {"laughter", "applause", "cheer", "music"}, "scene_cuts": {"scene_cut"}}

# Audio event model. CED-tiny (Dinkel et al. 2023, Apache-2.0): 6.7 MB ONNX, AudioSet mAP 48.1
# (YAMNet ~31, PANNs CNN14 ~43 at ~300 MB). Takes the raw 16 kHz waveform (no mel step to
# reimplement) and runs ~3-7 ms per 2 s window on a laptop CPU. Pinned to one revision.
AUDIO_MODEL = {
    "name": "ced-tiny",
    "file": "ced-tiny-ace276d.onnx",
    "url": "https://huggingface.co/mispeech/ced-tiny/resolve/ace276d29dd0bb3f3517b0fa8cf300738c409019/model.onnx",
    "sha256": "3890f227660be71886ff48633d11a731993e0206db8a486781412c28a0873435",
    "size": 6681767,
}
# AudioSet class indices (of 527) grouped into the events we use; a group's score is its max.
EVENT_CLASSES = {
    "laughter": [16, 17, 18, 19, 20],  # Laughter, Baby laughter, Giggle, Snicker, Belly laugh
    "applause": [63, 67],              # Clapping, Applause
    "cheer": [66],                     # Cheering
    "music": [137],                    # Music
}
EVENT_WINDOW_S = 2      # model input length; windows start every second
MODEL_MAX_S = 10        # the ONNX graph rejects inputs longer than ~10 s


# ------------------------------------------------------------------ helpers
def zscore(values, mask=None, floor: float = 1e-6) -> np.ndarray:
    """z-score of `values`, with mean/std taken over `mask` (all if None). 0 where mask is False."""
    v = np.asarray(values, dtype=np.float64)
    m = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
    if not m.any():
        return np.zeros(len(v))
    mu, sd = v[m].mean(), v[m].std()
    z = (v - mu) / max(sd, floor)
    return np.where(m, z, 0.0)


def _r(a) -> list[float]:
    return [round(float(x), 3) for x in a]


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps([SIGNALS_VERSION, *parts], sort_keys=True, default=str)
                        .encode()).hexdigest()[:16]


def _file_id(path) -> list:
    try:
        st = Path(path).stat()
        return [st.st_size, st.st_mtime_ns]
    except (OSError, TypeError):
        return [None, None]


def wav_blocks(wav: Path, block_s: int = 60, tail_s: int = 1):
    """Yield (first_second, samples) for each block of `block_s` seconds plus `tail_s` extra
    seconds of look-ahead, so the whole file is never in memory at once."""
    with wave.open(str(wav), "rb") as w:
        sr, total = w.getframerate(), w.getnframes()
        pos = 0
        while pos < total:
            w.setpos(pos)
            raw = w.readframes(min((block_s + tail_s) * sr, total - pos))
            yield pos // sr, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            pos += block_s * sr


# -------------------------------------------------------------- speech rate
def speech_rate(words: list[dict], start: float, n: int, window: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Words per second around each second (centered rolling `window` s), and its z-score
    over the seconds that have speech nearby."""
    counts = np.zeros(n)
    for w in words:
        i = int(math.floor((w["start"] + w["end"]) / 2 - start))
        if 0 <= i < n:
            counts[i] += 1
    half = window // 2
    padded = np.concatenate([np.zeros(half), counts, np.zeros(window - 1 - half)])
    rate = np.convolve(padded, np.ones(window) / window, mode="valid")
    return rate, zscore(rate, rate > 0)


# -------------------------------------------------------------------- pitch
_LP = None


def _lowpass_taps(n: int = 31) -> np.ndarray:
    global _LP
    if _LP is None:  # windowed-sinc low-pass at 3.6 kHz for 16 -> 8 kHz
        k = np.arange(n) - (n - 1) / 2
        h = np.sinc(2 * 3600 / SR * k) * np.hamming(n)
        _LP = h / h.sum()
    return _LP


def yin(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0, hop: int = 160,
        win: int = 256, threshold: float = 0.15, min_db: float = -45.0) -> np.ndarray:
    """F0 in Hz per frame (NaN when unvoiced) with the YIN algorithm, vectorised with numpy.

    Frame i starts at sample i * hop. Uses the cumulative-mean-normalised difference function
    and the first dip below `threshold`, refined with parabolic interpolation."""
    tmin, tmax = max(2, int(sr / fmax)), int(math.ceil(sr / fmin))
    L = win + tmax + 1
    if len(x) < L:
        return np.zeros(0)
    n_frames = 1 + (len(x) - L) // hop
    idx = np.arange(L)[None, :] + hop * np.arange(n_frames)[:, None]
    X = x[idx].astype(np.float64)
    xw = X[:, :win]
    nfft = 1 << int(math.ceil(math.log2(L + win)))
    r = np.fft.irfft(np.conj(np.fft.rfft(xw, nfft)) * np.fft.rfft(X, nfft), nfft)[:, :tmax + 1]
    cs = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(X ** 2, axis=1)], axis=1)
    taus = np.arange(tmax + 1)
    e0 = cs[:, win][:, None]
    et = cs[:, taus + win] - cs[:, taus]
    d = np.maximum(e0 + et - 2 * r, 0.0)
    d[:, 0] = 0.0
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)
    c = cmnd[:, tmin - 1:tmax + 1]            # c[:, j] is tau = tmin - 1 + j
    mid = c[:, 1:-1]
    dip = (mid < threshold) & (mid <= c[:, :-2]) & (mid <= c[:, 2:])
    has = dip.any(axis=1)
    j = np.argmax(dip, axis=1)                 # first dip
    rows = np.arange(n_frames)
    a, b, cc = c[rows, j], c[rows, j + 1], c[rows, j + 2]
    den = a - 2 * b + cc
    shift = np.where(np.abs(den) > 1e-12, 0.5 * (a - cc) / np.where(den == 0, 1, den), 0.0)
    tau = (tmin + j) + np.clip(shift, -1, 1)
    rms_db = 10 * np.log10(np.maximum((xw ** 2).mean(axis=1), 1e-12))
    f0 = np.where(has & (rms_db > min_db), sr / tau, np.nan)
    return f0


def pitch_seconds(samples: np.ndarray, sr: int = SR, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-second median pitch and pitch range (10th-90th percentile), both in semitones
    (relative to 55 Hz). NaN for seconds with fewer than 3 voiced frames."""
    x8 = np.convolve(samples, _lowpass_taps(), mode="same")[::2] if sr == SR else samples
    sr8 = sr // 2 if sr == SR else sr
    hop = sr8 // 50  # 20 ms
    f0 = yin(x8, sr8, hop=hop)
    n = n if n is not None else int(math.ceil(len(samples) / sr))
    med, rng = np.full(n, np.nan), np.full(n, np.nan)
    if not len(f0):
        return med, rng
    win = 256
    centers = (np.arange(len(f0)) * hop + win / 2) / sr8
    sec = centers.astype(int)
    semis = 12 * np.log2(f0 / 55.0)
    for i in range(n):
        v = semis[(sec == i) & ~np.isnan(semis)]
        if len(v) >= 3:
            med[i] = np.median(v)
            rng[i] = np.percentile(v, 90) - np.percentile(v, 10)
    return med, rng


def pitch_series(med: np.ndarray, rng: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pitch_z (z-score of the per-second median over voiced seconds, 0 when unvoiced) and
    pitch_range (semitones, 0 when unvoiced)."""
    voiced = ~np.isnan(med)
    z = zscore(np.nan_to_num(med), voiced)
    return z, np.nan_to_num(rng)


def pitch_from_wav(wav: Path, n: int, progress=None) -> tuple[np.ndarray, np.ndarray]:
    med, rng = np.full(n, np.nan), np.full(n, np.nan)
    for first, x in wav_blocks(wav, 60, 1):
        m, r = pitch_seconds(x, SR)
        keep = min(60, n - first, len(m))
        if keep > 0:
            med[first:first + keep], rng[first:first + keep] = m[:keep], r[:keep]
        if progress:
            progress(first / max(n, 1))
    return pitch_series(med, rng)


# ------------------------------------------------------------------- energy
def energy_z(loud: dict, n: int) -> np.ndarray | None:
    """z-score of the per-second RMS dB that compute_loudness already stored (seconds quieter
    than -50 dB don't count toward the mean/std). Clipped to [-3, 3]."""
    db = (loud or {}).get("db")
    if not db:
        return None
    v = np.full(n, -100.0)
    k = min(n, len(db))
    v[:k] = db[:k]
    voiced = v > -50
    if not voiced.any():
        return np.zeros(n)
    mu, sd = v[voiced].mean(), max(v[voiced].std(), 1e-6)
    return np.clip((v - mu) / sd, -3.0, 3.0)  # silence clips to -3 instead of a huge negative


# ------------------------------------------------------------- audio events
class Unavailable(Exception):
    """A signal can't run here (missing package/model/file). The message is shown to the user."""


def _data_dir() -> Path:
    try:
        import setup_env
        return setup_env.data_dir()
    except ImportError:
        env = os.environ.get("AI_CLIPPER_HOME")
        return Path(env).expanduser() if env else Path.home() / ".ai-clipper"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(spec: dict = AUDIO_MODEL) -> Path:
    """Path to a model file (the audio event model by default), downloaded once into <data folder>/models."""
    folder = _data_dir() / "models"
    path = folder / spec["file"]
    if path.exists() and path.stat().st_size == spec["size"]:
        return path
    import requests
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    log(f"Downloading {spec.get('what', 'the audio event model')} ({spec['name']}, {spec['size'] / 1e6:.1f} MB, once)...")
    try:
        with requests.get(spec["url"], stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
    except (requests.RequestException, OSError) as e:
        part.unlink(missing_ok=True)
        raise Unavailable(f"couldn't download the model ({str(e)[:120]})")
    if _sha256(part) != spec["sha256"]:
        part.unlink(missing_ok=True)
        raise Unavailable("the downloaded model failed its checksum")
    os.replace(part, path)
    return path


def _session(model: Path, threads: int):
    try:
        import onnxruntime as ort
    except ImportError:
        raise Unavailable("onnxruntime isn't installed")
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, threads)
    so.log_severity_level = 3
    return ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])


def event_probs(windows: np.ndarray, run) -> dict[str, np.ndarray]:
    """Group scores per window: {event: max over its AudioSet classes}. `run(batch)` returns
    (batch, 527) probabilities."""
    out = {k: [] for k in EVENT_CLASSES}
    for i in range(0, len(windows), 32):
        p = run(windows[i:i + 32])
        for k, idx in EVENT_CLASSES.items():
            out[k].append(p[:, idx].max(axis=1))
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def per_second(window_p: np.ndarray, n: int, width: int = EVENT_WINDOW_S) -> np.ndarray:
    """Window k covers seconds k..k+width-1; a second's score is the max of the windows covering it."""
    out = np.zeros(n)
    for off in range(width):
        k = np.arange(n) - off
        ok = (k >= 0) & (k < len(window_p))
        out[ok] = np.maximum(out[ok], window_p[k[ok]])
    return out


def runs_to_events(p: np.ndarray, start: float, kind: str, threshold: float) -> list[dict]:
    """Consecutive seconds at or above `threshold` become one event (t = first second)."""
    events, i, n = [], 0, len(p)
    while i < n:
        if p[i] >= threshold:
            j = i
            while j + 1 < n and p[j + 1] >= threshold:
                j += 1
            events.append({"t": round(start + i, 2), "dur": float(j - i + 1), "type": kind,
                           "conf": round(float(p[i:j + 1].max()), 3)})
            i = j + 1
        else:
            i += 1
    return events


def audio_events(wav: Path, start: float, n: int, threshold: float, threads: int = 2,
                 progress=None) -> tuple[dict, list[dict]]:
    sess = _session(ensure_model(), threads)
    name = sess.get_inputs()[0].name

    def run(batch):
        return sess.run(None, {name: batch.astype(np.float32)})[0]

    w = EVENT_WINDOW_S * SR
    parts = {k: [] for k in EVENT_CLASSES}
    for first, x in wav_blocks(wav, 60, EVENT_WINDOW_S):
        starts = [s for s in range(60) if first + s < n]
        if not starts:
            break
        x = np.pad(x, (0, max(0, (starts[-1] * SR + w) - len(x))))
        wins = np.stack([x[s * SR:s * SR + w] for s in starts])
        for k, v in event_probs(wins, run).items():
            parts[k].append(v)
        if progress:
            progress(first / max(n, 1))
    series, events = {}, []
    for k, v in parts.items():
        p = per_second(np.concatenate(v) if v else np.zeros(0), n)
        series[k] = p
        events += runs_to_events(p, start, k, threshold)
    return series, events


# --------------------------------------------------------------- scene cuts
_PTS = re.compile(r"pts_time:\s*([-\d.]+)")
_META = re.compile(r"lavfi\.scd\.(mafd|score|time)=([-\d.]+)")


def parse_scdet(lines, offset: float, n: int, threshold: float) -> tuple[list[dict], np.ndarray]:
    """Parse ffmpeg `scdet,metadata=print` log lines into scene-cut events and a per-second
    motion series (mean MAFD = mean absolute frame difference, 0-100)."""
    cuts, tot, cnt = [], np.zeros(n), np.zeros(n)
    t = None
    for ln in lines:
        m = _PTS.search(ln)
        if m:
            t = float(m.group(1))
            continue
        m = _META.search(ln)
        if not m or t is None:
            continue
        key, val = m.group(1), float(m.group(2))
        i = int(t)
        if key == "mafd" and 0 <= i < n:
            tot[i] += val
            cnt[i] += 1
        elif key == "score" and val >= threshold:
            cuts.append({"t": round(offset + t, 2), "type": "scene_cut", "conf": round(min(1.0, val / 50), 3)})
    return cuts, np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)


def scene_cuts(video: str, window: list[float], n: int, threshold: float, progress=None) -> tuple[list[dict], np.ndarray]:
    from .util import _bin
    ff = _bin("ffmpeg")
    if not ff:
        raise Unavailable("ffmpeg isn't installed")
    if not video or not Path(video).exists():
        raise Unavailable("no video file")
    a, b = window
    # Non-reference frames are skipped (about half the decoding work) and frames are shrunk to
    # 160 px wide before comparing; cut times stay accurate to a frame or two.
    cmd = [ff, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-skip_frame", "noref",
           "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video), "-an", "-sn", "-dn",
           "-vf", f"scale=160:-2,scdet=threshold={threshold:g}:sc_pass=0,metadata=print",
           "-f", "null", "-"]
    lines = []
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    last = time.time()
    for ln in proc.stderr:
        if "lavfi.scd" in ln or "pts_time:" in ln:
            lines.append(ln)
            if progress and time.time() - last > 2:
                m = _PTS.search(ln)
                if m:
                    progress(float(m.group(1)) / max(b - a, 1))
                last = time.time()
    proc.wait()
    if proc.returncode != 0:
        raise Unavailable("ffmpeg couldn't analyse the video (scdet needs ffmpeg 4.4 or newer)")
    return parse_scdet(lines, a, n, threshold)


# ---------------------------------------------------------------- the map
def build_signals(folder: Path, meta: dict, cfg: dict, words: list[dict], loud: dict | None,
                  wav: Path | None, force: bool = False, turns: list[dict] | None = None) -> dict:
    """Compute (or reuse) every enabled signal group and write <folder>/signals.json.
    `turns` are the speaker turns from diarize.py (None = no diarization)."""
    scfg = cfg.get("signals") or {}
    out = folder / "signals.json"
    a, b = float(meta["window"][0]), float(meta["window"][1])
    n = max(1, int(math.ceil(b - a)))
    old = read_json(out) or {}
    if force or old.get("version") != SIGNALS_VERSION or old.get("start") != a or old.get("seconds") != n:
        old = {}
    data = {"version": SIGNALS_VERSION, "hop": HOP, "start": a, "seconds": n,
            "series": dict(old.get("series") or {}), "events": list(old.get("events") or []),
            "skipped": {}, "keys": dict(old.get("keys") or {}), "sources": dict(old.get("sources") or {})}
    if not scfg.get("enabled", True):
        data.update(series={}, events=[], keys={}, skipped={"all": "signals.enabled is false"})
        write_json(out, data)
        return data
    lite = (cfg.get("_profile") or {}).get("name") == "lite"
    wav_id = [str(wav) if wav else None, *_file_id(wav)] if wav else None
    words_id = hashlib.sha1(json.dumps([(w["start"], w["end"]) for w in words]).encode()).hexdigest()
    loud_id = hashlib.sha1(json.dumps([(loud or {}).get("offset"), (loud or {}).get("db")]).encode()).hexdigest()
    video = meta.get("video")
    from .perf import whisper_threads
    threads = min(4, whisper_threads(cfg))
    thr_ev = float(scfg.get("event_threshold", 0.4))
    thr_cut = float(scfg.get("scene_threshold", 10))
    want_motion = bool(scfg.get("motion", True))
    turns_id = hashlib.sha1(json.dumps([(t["start"], t["speaker"]) for t in turns or []]).encode()).hexdigest()

    groups = [
        ("speech_rate", scfg.get("speech_rate", True), None, _key("speech_rate", a, n, words_id)),
        ("energy", scfg.get("energy", True), None, _key("energy", a, n, loud_id)),
        ("pitch", scfg.get("pitch", True), None if wav else "no audio file", _key("pitch", a, n, wav_id)),
        ("audio_events", scfg.get("audio_events", True), None if wav else "no audio file",
         _key("audio_events", a, n, wav_id, AUDIO_MODEL["sha256"], thr_ev, EVENT_WINDOW_S)),
        ("scene_cuts", scfg.get("scene_cuts", True), None if (video and Path(str(video)).exists()) else "no video file",
         _key("scene_cuts", a, n, video, *_file_id(video), thr_cut, want_motion)),
        ("turn_rate", scfg.get("turn_rate", True), None if turns else "no speaker turns (diarization off or unavailable)",
         _key("turn_rate", a, n, turns_id)),
    ]
    todo = [g for g in groups if g[1] and not g[2] and data["keys"].get(g[0]) != g[3]]
    done = 0

    def drop(group):
        for s in GROUP_SERIES[group]:
            data["series"].pop(s, None)
        types = GROUP_EVENTS.get(group, set())
        data["events"] = [e for e in data["events"] if e["type"] not in types]
        data["keys"].pop(group, None)

    for name, enabled, missing, key in groups:
        if not enabled or missing:
            drop(name)
            why = missing or ("off in lite mode" if lite else f"signals.{name} is false")
            data["skipped"][name] = why + ("; laughter comes from the transcript text" if name == "audio_events" else "")
            continue
        if data["keys"].get(name) == key:
            continue
        base = 100.0 * done / max(len(todo), 1)

        def prog(frac, _name=name, _base=base):
            log.progress("signals", _base + frac * 100.0 / max(len(todo), 1), _name)

        prog(0)
        t0 = time.time()
        drop(name)
        try:
            if name == "speech_rate":
                rate, z = speech_rate(words, a, n)
                data["series"].update(speech_rate=_r(rate), speech_rate_z=_r(z))
            elif name == "energy":
                z = energy_z(loud, n)
                if z is None:
                    raise Unavailable("no loudness data")
                data["series"]["energy_z"] = _r(z)
            elif name == "pitch":
                z, rng = pitch_from_wav(wav, n, prog)
                data["series"].update(pitch_z=_r(z), pitch_range=_r(rng))
            elif name == "audio_events":
                series, events = audio_events(wav, a, n, thr_ev, threads, prog)
                data["series"].update({k: _r(v) for k, v in series.items()})
                data["events"] += events
                data["sources"]["audio_events"] = AUDIO_MODEL["name"]
            elif name == "scene_cuts":
                cuts, motion = scene_cuts(str(video), [a, b], n, thr_cut, prog)
                data["events"] += cuts
                if want_motion:
                    data["series"]["motion"] = _r(motion)
            elif name == "turn_rate":
                from .diarize import turn_rate
                data["series"]["turn_rate"] = _r(turn_rate(turns, a, n))
            data["keys"][name] = key
            log(f"Signals: {name} done ({time.time() - t0:.0f}s)", echo=False)
        except Unavailable as e:
            extra = "; laughter comes from the transcript text instead" if name == "audio_events" else ""
            log(f"Signals: skipped {name} ({e}){extra}.")
            data["skipped"][name] = str(e) + extra
        except Exception as e:  # a broken signal must never stop prepare
            log(f"Signals: skipped {name} after an error ({type(e).__name__}: {str(e)[:160]}).")
            data["skipped"][name] = f"error: {type(e).__name__}"
        done += 1
        data["events"].sort(key=lambda e: (e["t"], e["type"]))
        write_json(out, data)  # after every group, so an interrupted prepare keeps what's done
    if not want_motion and "scene_cuts" not in data["skipped"]:
        data["series"].pop("motion", None)
        data["skipped"]["motion"] = "off in lite mode" if lite else "signals.motion is false"
    data["events"].sort(key=lambda e: (e["t"], e["type"]))
    write_json(out, data)
    log.progress("signals", 100, "done" if todo else "cached")
    return data


# ----------------------------------------------------------- reading it back
class SignalView:
    """Fast lookups into a signals.json dict for selection (prefix sums, so each query is O(1))."""

    def __init__(self, data: dict | None):
        data = data or {}
        self.start = float(data.get("start") or 0.0)
        self.series = {k: np.asarray(v, dtype=np.float64) for k, v in (data.get("series") or {}).items()}
        self.events = data.get("events") or []
        skipped = data.get("skipped") or {}
        self.has_audio_events = "laughter" in self.series and "audio_events" not in skipped
        self._prefix: dict = {}
        if "motion" in self.series:
            m = self.series["motion"]
            self.series["motion_z"] = zscore(m, m > 0)
        if "pitch_range" in self.series:
            pr = self.series["pitch_range"]
            self.median_range = float(np.median(pr[pr > 0])) if (pr > 0).any() else 0.0

    def __bool__(self) -> bool:
        return bool(self.series or self.events)

    def has(self, name: str) -> bool:
        return name in self.series

    def _span(self, a: float, b: float, n: int) -> tuple[int, int]:
        i = max(0, int(math.floor(a - self.start)))
        j = min(n, int(math.ceil(b - self.start)))
        return i, max(i, j)

    def _sum(self, key, arr: np.ndarray, a: float, b: float) -> tuple[float, int]:
        if key not in self._prefix:
            self._prefix[key] = np.concatenate([[0.0], np.cumsum(arr)])
        i, j = self._span(a, b, len(arr))
        p = self._prefix[key]
        return float(p[j] - p[i]), j - i

    def mean(self, name: str, a: float, b: float, default: float = 0.0) -> float:
        if name not in self.series:
            return default
        s, k = self._sum(name, self.series[name], a, b)
        return s / k if k else default

    def share_above(self, name: str, thr: float, a: float, b: float) -> float:
        if name not in self.series:
            return 0.0
        s, k = self._sum((name, thr), (self.series[name] > thr).astype(np.float64), a, b)
        return s / k if k else 0.0

    def max(self, name: str, a: float, b: float, default: float = 0.0) -> float:
        if name not in self.series:
            return default
        i, j = self._span(a, b, len(self.series[name]))
        return float(self.series[name][i:j].max()) if j > i else default

    def count(self, types, a: float, b: float) -> int:
        types = {types} if isinstance(types, str) else set(types)
        return sum(1 for e in self.events if e["type"] in types and a <= e["t"] + e.get("dur", 0) and e["t"] <= b)
