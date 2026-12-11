"""Speaker diarization ("who speaks when"), made during prepare: <folder>/speakers.json.

    {"version": 1, "key": "...", "model": "wespeaker-resnet34", "count": 2,
     "turns": [{"start": 1.02, "end": 9.8, "speaker": "S1"}, ...],
     "words": ["S1", "S1", "S2", ...]}          # one label per transcript word, in order

Times are video seconds (window offset included), like transcript.json. transcript.json itself
is never changed: load_transcript() merges the labels into the words at read time, so the
Whisper cache stays valid and a stale speakers.json (made for another transcript) is ignored.

How it works (no torch, no Hugging Face token, nothing to install):
  1. speech regions = the transcript's word timings (Whisper already found the speech);
  2. a 2 s window every second inside them -> 80-bin log-mel features (Kaldi-style, numpy)
     -> a WeSpeaker ResNet34 speaker embedding (26.5 MB ONNX, Apache-2.0, ONNX Runtime,
     which faster-whisper already installs; downloads once with a checksum);
  3. agglomerative clustering (average linkage, cosine distance, stops at a threshold, so
     the number of speakers is estimated; or exactly `speakers:` when set);
  4. every word takes the label of the windows covering it; one-word flips inside another
     speaker's run are smoothed away; turns are runs of words with the same label.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import wave
from pathlib import Path

import numpy as np

from .util import log, read_json, write_json

DIARIZE_VERSION = 1
SR = 16000

# WeSpeaker ResNet34 trained on VoxCeleb2 (Apache-2.0). The same network pyannote 3.x uses,
# but as plain ONNX: input "feats" (batch, frames, 80) -> "embs" (batch, 256).
# ~30 ms per 2 s window on a laptop CPU (4 threads): about 2 minutes per hour of speech.
SPEAKER_MODEL = {
    "name": "wespeaker-resnet34",
    "file": "wespeaker-voxceleb-resnet34-ff1ac5b.onnx",
    "url": "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/resolve/"
           "ff1ac5bca8ef11e90662b879aa923979e0bd277b/voxceleb_resnet34.onnx",
    "sha256": "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1",
    "size": 26534127,
    "what": "the speaker model",
}
WIN_S = 2.0          # embedding window
HOP_S = 1.0          # one window per second of speech
MIN_WIN_S = 0.5      # shorter speech islands get no window of their own (they borrow a label)
REGION_GAP_S = 0.4   # words closer than this belong to one speech region
# Average cosine distance at which two clusters stop merging (2 s windows). Measured: a real
# 3-person NASA interview has 0.31-0.43 within a speaker and 0.94-0.97 between speakers (it
# starts splitting one person below ~0.45); two similar macOS TTS voices sit ~0.58 apart.
THRESHOLD = 0.55
MAX_CLUSTER_ITEMS = 600   # cluster an even sample of at most this many windows; assign the rest
MIN_SPEAKER_SHARE = 0.04  # a "speaker" with less than this share of the windows is merged away
FLIP_S = 0.6              # a run of words shorter than this between two runs of one speaker is smoothed


# ------------------------------------------------------------------ config
def wanted(cfg: dict) -> tuple[bool, str]:
    """(run diarization?, why not). `diarization: auto|on|off`; auto = on unless lite mode.
    YAML reads a bare on/off as True/False, so accept those too."""
    v = cfg.get("diarization", "auto")
    v = {True: "on", False: "off", None: "auto"}.get(v, v) if isinstance(v, (bool, type(None))) else str(v).lower()
    if v == "off":
        return False, "diarization is off"
    if v == "auto" and (cfg.get("_profile") or {}).get("name") == "lite":
        return False, "off in lite mode (set diarization: on to force it)"
    return True, ""


# -------------------------------------------------------------- features
_MEL: dict = {}


def mel_banks(n_mels: int = 80, n_fft: int = 512, sr: int = SR, low: float = 20.0, high: float = 0.0) -> np.ndarray:
    """Kaldi's triangular mel filterbank (mel = 1127 ln(1 + f/700)), shape (n_mels, n_fft//2 + 1)."""
    key = (n_mels, n_fft, sr, low, high)
    if key not in _MEL:
        nyq = sr / 2
        high = high if high > 0 else nyq + high
        mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)  # noqa: E731
        lo, hi = mel(low), mel(high)
        delta = (hi - lo) / (n_mels + 1)
        fft_mel = mel(np.arange(n_fft // 2) * sr / n_fft)
        left = lo + np.arange(n_mels)[:, None] * delta
        center, right = left + delta, left + 2 * delta
        up = (fft_mel[None, :] - left) / (center - left)
        down = (right - fft_mel[None, :]) / (right - center)
        w = np.maximum(0.0, np.minimum(up, down))
        _MEL[key] = np.concatenate([w, np.zeros((n_mels, 1))], axis=1)  # Nyquist bin gets no weight
    return _MEL[key]


def fbank(x: np.ndarray, sr: int = SR, n_mels: int = 80) -> np.ndarray:
    """80-bin log-mel features like torchaudio.compliance.kaldi.fbank with WeSpeaker's settings
    (25 ms Hamming frames every 10 ms, no dither, DC removal, pre-emphasis 0.97), then mean
    normalised over time. `x` is float audio in -1..1. Returns (frames, n_mels) float32."""
    flen, shift, n_fft = int(0.025 * sr), int(0.010 * sr), 512
    if len(x) < flen:
        return np.zeros((0, n_mels), np.float32)
    n = 1 + (len(x) - flen) // shift
    idx = np.arange(flen)[None, :] + shift * np.arange(n)[:, None]
    f = x[idx].astype(np.float64) * 32768.0
    f -= f.mean(axis=1, keepdims=True)
    f[:, 1:] -= 0.97 * f[:, :-1].copy()
    f[:, 0] *= 1 - 0.97
    f *= np.hamming(flen)[None, :]
    spec = np.abs(np.fft.rfft(f, n_fft)) ** 2
    feats = np.log(np.maximum(spec @ mel_banks(n_mels, n_fft, sr).T, np.finfo(np.float32).eps))
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


# ------------------------------------------------------- regions/windows
def speech_regions(words: list[dict], gap: float = REGION_GAP_S) -> list[list[float]]:
    """Merge word timings into [start, end] stretches of speech."""
    out: list[list[float]] = []
    for w in sorted(words, key=lambda w: w["start"]):
        a, b = float(w["start"]), float(w["end"])
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def make_windows(regions: list[list[float]], win: float = WIN_S, hop: float = HOP_S,
                 min_win: float = MIN_WIN_S) -> list[tuple[float, float]]:
    """Embedding windows inside the speech regions: `win` long every `hop`, the last one
    flush with the region's end; a region shorter than `win` is one window of its own length."""
    out = []
    for a, b in regions:
        length = b - a
        if length < min_win:
            continue
        if length <= win:
            out.append((a, b))
            continue
        k = int(math.ceil((length - win) / hop))
        out += [(a + i * hop, a + i * hop + win) for i in range(k)]
        out.append((b - win, b))
    return out


# -------------------------------------------------------------- clustering
def _normalise(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=np.float64)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def agglomerative(emb: np.ndarray, threshold: float = THRESHOLD, n_clusters: int = 0) -> np.ndarray:
    """Average-linkage clustering on cosine distance. Merges the closest pair of clusters until
    the closest pair is `threshold` apart (or, with n_clusters > 0, until that many are left).
    Returns one label per row, 0..k-1 in order of first appearance."""
    n = len(emb)
    if n == 0:
        return np.zeros(0, int)
    e = _normalise(emb)
    d = 1.0 - e @ e.T
    np.fill_diagonal(d, np.inf)
    size = np.ones(n)
    label = np.arange(n)
    alive = n
    while alive > 1:
        flat = int(np.argmin(d))
        i, j = divmod(flat, n)
        if n_clusters > 0:
            if alive <= n_clusters:
                break
        elif d[i, j] >= threshold:
            break
        si, sj = size[i], size[j]
        row = (si * d[i] + sj * d[j]) / (si + sj)
        d[i, :] = row
        d[:, i] = row
        d[i, i] = np.inf
        d[j, :] = np.inf
        d[:, j] = np.inf
        size[i] += sj
        label[label == j] = i
        alive -= 1
    return _relabel(label)


def _relabel(label: np.ndarray) -> np.ndarray:
    """Renumber labels 0..k-1 in order of first appearance."""
    order: dict = {}
    for x in label:
        order.setdefault(int(x), len(order))
    return np.array([order[int(x)] for x in label], int)


def centroids(emb: np.ndarray, label: np.ndarray) -> np.ndarray:
    e = _normalise(emb)
    return _normalise(np.stack([e[label == k].mean(axis=0) for k in range(int(label.max()) + 1)]))


def cluster(emb: np.ndarray, threshold: float = THRESHOLD, n_speakers: int = 0,
            max_items: int = MAX_CLUSTER_ITEMS, min_share: float = MIN_SPEAKER_SHARE) -> np.ndarray:
    """Speaker label per embedding. Long videos: cluster an even sample of `max_items` windows,
    then give every window its nearest cluster centre. Tiny clusters (under `min_share` of the
    windows: coughs, laughter, music) are folded into the nearest real speaker."""
    n = len(emb)
    if n == 0:
        return np.zeros(0, int)
    e = _normalise(emb)
    sample = np.unique(np.linspace(0, n - 1, min(n, max_items)).round().astype(int))
    lab = agglomerative(e[sample], threshold, n_speakers)
    cent = centroids(e[sample], lab)
    label = np.argmax(e @ cent.T, axis=1)
    if n_speakers <= 0 and len(cent) > 1:
        counts = np.bincount(label, minlength=len(cent))
        big = counts >= max(2, min_share * n)
        if big.any() and not big.all():
            cent = cent[big]
            label = np.argmax(e @ cent.T, axis=1)
    if len(cent) > 1:  # one refinement pass with the final centres
        cent = centroids(e, _relabel(label))
        label = np.argmax(e @ cent.T, axis=1)
    return _relabel(label)


# ----------------------------------------------------------- words/turns
def word_labels(words: list[dict], windows: list[tuple[float, float]], labels) -> list[int]:
    """Each word takes the label with the most window overlap (ties: the nearest window
    centre). Words no window touches take the label of the nearest window."""
    if not len(windows):
        return [0] * len(words)
    w_a = np.array([w[0] for w in windows])
    w_b = np.array([w[1] for w in windows])
    centers = (w_a + w_b) / 2
    labels = np.asarray(labels, int)
    k = int(labels.max()) + 1
    out = []
    for wd in words:
        a, b = float(wd["start"]), float(wd["end"])
        mid = (a + b) / 2
        ov = np.minimum(w_b, max(b, a + 0.05)) - np.maximum(w_a, a)
        hit = ov > 0
        if hit.any():
            score = np.zeros(k)
            # overlap, weighted towards windows centred on the word
            wt = ov[hit] / (1.0 + np.abs(centers[hit] - mid))
            np.add.at(score, labels[hit], wt)
            out.append(int(np.argmax(score)))
        else:
            out.append(int(labels[int(np.argmin(np.abs(centers - mid)))]))
    return out


def smooth_labels(words: list[dict], labels: list[int], flip_s: float = FLIP_S) -> list[int]:
    """Absorb short runs (under flip_s seconds) sandwiched between runs of one other speaker."""
    lab = list(labels)
    runs = []  # [first index, last index]
    for i, x in enumerate(lab):
        if runs and lab[runs[-1][0]] == x:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    for r in range(1, len(runs) - 1):
        i, j = runs[r]
        before, after = lab[runs[r - 1][0]], lab[runs[r + 1][0]]
        if before == after and words[j]["end"] - words[i]["start"] < flip_s:
            for t in range(i, j + 1):
                lab[t] = before
    return lab


def name_speakers(labels: list[int]) -> list[str]:
    """0, 3, 0, 1 -> S1, S2, S1, S3 (numbered by first appearance)."""
    order: dict = {}
    return [f"S{order.setdefault(x, len(order)) + 1}" for x in labels]


def to_turns(words: list[dict], names: list[str]) -> list[dict]:
    """Runs of consecutive words with the same speaker -> [{"start", "end", "speaker"}]."""
    turns: list[dict] = []
    for w, s in zip(words, names):
        if turns and turns[-1]["speaker"] == s:
            turns[-1]["end"] = round(float(w["end"]), 3)
        else:
            turns.append({"start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3), "speaker": s})
    return turns


def turn_rate(turns: list[dict], start: float, n: int, window: int = 20) -> np.ndarray:
    """Speaker changes per minute around each second (centered `window`-second count, x 60/window)."""
    counts = np.zeros(n)
    for prev, cur in zip(turns, turns[1:]):
        if cur["speaker"] != prev["speaker"]:
            i = int(math.floor(cur["start"] - start))
            if 0 <= i < n:
                counts[i] += 1
    half = window // 2
    padded = np.concatenate([np.zeros(half), counts, np.zeros(window - 1 - half)])
    return np.convolve(padded, np.ones(window), mode="valid") * (60.0 / window)


# --------------------------------------------------------------- reading
def words_id(words: list[dict]) -> str:
    return hashlib.sha1(json.dumps([(w["start"], w["end"]) for w in words]).encode()).hexdigest()[:16]


def load_speakers(folder: Path, words: list[dict] | None = None) -> dict | None:
    """speakers.json if it exists and was made for these words (None otherwise)."""
    data = read_json(Path(folder) / "speakers.json")
    if not isinstance(data, dict) or not data.get("turns"):
        return None
    if words is not None and data.get("words_id") != words_id(words):
        return None
    return data


def attach_speakers(transcript: dict, speakers: dict | None) -> dict:
    """A copy of the transcript with "speaker" on every word (and segment, by majority)."""
    if not transcript or not speakers or not speakers.get("words"):
        return transcript
    labels = iter(speakers["words"])
    segs = []
    for seg in transcript.get("segments", []):
        words = [dict(w, speaker=next(labels, None)) for w in seg.get("words", [])]
        s = dict(seg, words=words)
        names = [w["speaker"] for w in words if w["speaker"]]
        if names:
            s["speaker"] = max(set(names), key=names.count)
        segs.append(s)
    return dict(transcript, segments=segs)


def load_transcript(folder: Path) -> dict | None:
    """transcript.json with speaker labels merged in when a matching speakers.json exists."""
    trans = read_json(Path(folder) / "transcript.json")
    if not trans:
        return trans
    words = [w for s in trans.get("segments", []) for w in s.get("words", [])]
    return attach_speakers(trans, load_speakers(folder, words))


# --------------------------------------------------------------- running
def _read_span(w: wave.Wave_read, a: float, b: float) -> np.ndarray:
    """Samples from a to b seconds of the wav (exactly round((b - a) * SR) when inside the file)."""
    total = w.getnframes()
    i = max(0, min(total, int(round(a * SR))))
    j = max(i, min(total, i + int(round((b - a) * SR))))
    w.setpos(i)
    return np.frombuffer(w.readframes(j - i), dtype=np.int16).astype(np.float32) / 32768.0


def embed_windows(wav: Path, windows: list[tuple[float, float]], offset: float, threads: int = 2,
                  progress=None, batch: int = 32) -> np.ndarray:
    """One speaker embedding per window (video times; the wav starts at `offset`)."""
    from .signals import _session, ensure_model
    sess = _session(ensure_model(SPEAKER_MODEL), threads)
    name = sess.get_inputs()[0].name
    out = np.zeros((len(windows), 256), np.float32)
    full = int(round(WIN_S * 100)) - 2   # frames in a full window
    with wave.open(str(wav), "rb") as w:
        pending: list[tuple[int, np.ndarray]] = []

        def flush():
            if pending:
                x = np.stack([f for _, f in pending])
                y = sess.run(None, {name: x})[0]
                for (k, _), e in zip(pending, y):
                    out[k] = e
                pending.clear()

        for k, (a, b) in enumerate(windows):
            f = fbank(_read_span(w, a - offset, b - offset))
            if len(f) == full:
                pending.append((k, f))
                if len(pending) >= batch:
                    flush()
            elif len(f) >= 20:
                out[k] = sess.run(None, {name: f[None]})[0][0]
            if progress and k % 64 == 0:
                progress(k / max(len(windows), 1))
        flush()
    return out


def diarize_words(words: list[dict], emb_fn, n_speakers: int = 0, threshold: float = THRESHOLD) -> dict:
    """The pure pipeline after audio: regions -> windows -> emb_fn(windows) -> labels -> turns."""
    windows = make_windows(speech_regions(words))
    if not windows:
        return {"count": 0, "turns": [], "words": []}
    emb = np.asarray(emb_fn(windows))
    ok = np.linalg.norm(emb, axis=1) > 0
    windows = [w for w, keep in zip(windows, ok) if keep]
    emb = emb[ok]
    if not len(emb):
        return {"count": 0, "turns": [], "words": []}
    labels = cluster(emb, threshold, n_speakers)
    names = name_speakers(smooth_labels(words, word_labels(words, windows, labels)))
    return {"count": len(set(names)), "turns": to_turns(words, names), "words": names}


def build_speakers(folder: Path, meta: dict, cfg: dict, words: list[dict], wav: Path | None,
                   force: bool = False) -> dict | None:
    """Make (or reuse) speakers.json. Never stops prepare: returns None and logs one line when
    diarization is off or can't run here."""
    out = Path(folder) / "speakers.json"
    ok, why = wanted(cfg)
    if not ok:
        log(f"Speakers: skipped ({why}).", echo=False)
        return None
    if not words or not wav:
        log("Speakers: skipped (no speech in the transcript).")
        return None
    n_speakers = int(cfg.get("speakers") or 0)
    try:
        st = Path(wav).stat()
        wav_id = [st.st_size, st.st_mtime_ns]
    except OSError:
        wav_id = None
    wid = words_id(words)
    key = hashlib.sha1(json.dumps([DIARIZE_VERSION, SPEAKER_MODEL["sha256"], wid, wav_id, meta.get("window"),
                                   n_speakers, THRESHOLD, WIN_S, HOP_S]).encode()).hexdigest()[:16]
    old = read_json(out)
    if not force and isinstance(old, dict) and old.get("key") == key:
        log.progress("speakers", 100, "cached")
        return old
    from .perf import whisper_threads
    from .signals import Unavailable
    threads = min(4, whisper_threads(cfg))
    offset = float(meta["window"][0])
    t0 = time.time()
    log.progress("speakers", 0, "finding who speaks when")
    try:
        res = diarize_words(words, lambda wins: embed_windows(
            wav, wins, offset, threads, lambda f: log.progress("speakers", 100 * f)), n_speakers)
    except Unavailable as e:
        log(f"Speakers: skipped ({e}); the transcript won't say who is talking.")
        return None
    except Exception as e:  # diarization must never stop prepare
        log(f"Speakers: skipped after an error ({type(e).__name__}: {str(e)[:160]}).")
        return None
    data = {"version": DIARIZE_VERSION, "key": key, "words_id": wid, "model": SPEAKER_MODEL["name"], **res}
    write_json(out, data)
    log.progress("speakers", 100, f"{res['count']} speaker(s)")
    log(f"Speakers: {res['count']} found, {len(res['turns'])} turns ({time.time() - t0:.0f}s)")
    return data
