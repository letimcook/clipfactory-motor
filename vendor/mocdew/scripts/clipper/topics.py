"""Topic shifts in the transcript, so candidate clips don't change subject halfway.

Each sentence becomes a vector: a small local embedding model (all-MiniLM-L6-v2 as ONNX,
23 MB, downloaded once with a checksum) when it can run, else TF-IDF word weights (numpy,
no download). Like TextTiling, the gap after each sentence is scored by how different the
few sentences before it are from the few after it; a deep dip in similarity is a topic
shift. The result is cached in <folder>/topics.json:

    {"version": 1, "method": "minilm|tfidf", "key": "...", "t": [gap times], "depth_z": [...]}
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .util import log, read_json, write_json

TOPICS_VERSION = 1
BLOCK = 3          # sentences on each side of a gap that are compared
MINILM = {
    "name": "all-MiniLM-L6-v2 (quantized)",
    "what": "the sentence embedding model",
    "file": "all-MiniLM-L6-v2-q-751bff3.onnx",
    "url": "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/"
           "onnx/model_quantized.onnx",
    "sha256": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    "size": 22972370,
}
MINILM_TOKENIZER = {
    "name": "all-MiniLM-L6-v2 tokenizer",
    "what": "the sentence embedding tokenizer",
    "file": "all-MiniLM-L6-v2-tokenizer-751bff3.json",
    "url": "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/"
           "tokenizer.json",
    "sha256": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "size": 711661,
}

STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
now of off on once only or other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up very was we were what when
where which while who whom why will with would you your yours yourself yourselves yeah okay oh um uh like really
know think mean gonna got get go going say said thing things right well also one two""".split())
TOKEN_RE = re.compile(r"[a-z][a-z']+")


# ------------------------------------------------------------------ vectors
def _tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        t = t.strip("'")
        if len(t) < 3 or t in STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude plural folding: "stories" ~ "storie", "dollars" ~ "dollar"
        out.append(t)
    return out


def tfidf_vectors(texts: list[str]) -> list[dict]:
    """One sparse {token: weight} vector per text (sublinear tf x idf, L2-normalised)."""
    docs = [Counter(_tokens(t)) for t in texts]
    df = Counter(tok for d in docs for tok in d)
    n = max(1, len(docs))
    out = []
    for d in docs:
        v = {tok: (1 + math.log(c)) * math.log((1 + n) / (1 + df[tok])) for tok, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({tok: x / norm for tok, x in v.items()})
    return out


def minilm_vectors(texts: list[str], threads: int = 2, batch: int = 32) -> np.ndarray:
    """(n, 384) unit sentence embeddings from all-MiniLM-L6-v2. Raises signals.Unavailable."""
    from .signals import Unavailable, _session, ensure_model
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise Unavailable("the tokenizers package isn't installed")
    model = ensure_model(MINILM)
    tok = Tokenizer.from_file(str(ensure_model(MINILM_TOKENIZER)))
    tok.enable_truncation(max_length=128)
    tok.enable_padding()
    sess = _session(model, threads)
    names = {i.name for i in sess.get_inputs()}
    out = []
    for i in range(0, len(texts), batch):
        enc = tok.encode_batch([t or "." for t in texts[i:i + batch]])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = sess.run(None, feed)[0]
        m = mask[..., None].astype(np.float32)
        emb = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)   # mean pooling
        out.append(emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9))
    return np.concatenate(out) if out else np.zeros((0, 384), dtype=np.float32)


# ------------------------------------------------------------------ shifts
def _cos_sparse(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _add_sparse(vs: list[dict]) -> dict:
    out: dict = {}
    for v in vs:
        for k, x in v.items():
            out[k] = out.get(k, 0.0) + x
    return out


def gap_similarity(vecs, block: int = BLOCK) -> np.ndarray:
    """Similarity across each gap between sentence i and i+1 (len n-1): the cosine of the
    summed vectors of up to `block` sentences before and after. Dense (n, d) or sparse dicts."""
    n = len(vecs)
    sims = np.zeros(max(0, n - 1))
    dense = isinstance(vecs, np.ndarray)
    for g in range(n - 1):
        left, right = vecs[max(0, g - block + 1):g + 1], vecs[g + 1:g + 1 + block]
        if dense:
            a, b = left.sum(0), right.sum(0)
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            sims[g] = float(a @ b / (na * nb)) if na and nb else 0.0
        else:
            sims[g] = _cos_sparse(_add_sparse(list(left)), _add_sparse(list(right)))
    return sims


def depth_scores(sims: np.ndarray) -> np.ndarray:
    """TextTiling depth: how far each gap's similarity dips below the highest point reached
    climbing left and climbing right of it. Deep dips are topic shifts."""
    n = len(sims)
    out = np.zeros(n)
    for i in range(n):
        lp = sims[i]
        j = i - 1
        while j >= 0 and sims[j] >= lp:
            lp = sims[j]
            j -= 1
        rp = sims[i]
        j = i + 1
        while j < n and sims[j] >= rp:
            rp = sims[j]
            j += 1
        out[i] = (lp - sims[i]) + (rp - sims[i])
    return out


def shift_z(depth: np.ndarray) -> np.ndarray:
    if len(depth) < 3:
        return np.zeros(len(depth))
    sd = float(depth.std())
    return (depth - float(depth.mean())) / sd if sd > 1e-9 else np.zeros(len(depth))


def _key(method: str, texts: list[str], times: list[float]) -> str:
    h = hashlib.sha256()
    h.update(f"{TOPICS_VERSION}|{method}|{BLOCK}|".encode())
    for t, x in zip(texts, times):
        h.update(f"{x:.2f}|{t}\n".encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def wanted_method(cfg: dict) -> str:
    """minilm, tfidf or off, from candidates.topic_model (auto = minilm unless lite mode)."""
    want = str((cfg.get("candidates") or {}).get("topic_model", "auto")).lower()
    if want in ("off", "false", "none", "no"):
        return "off"
    if want == "auto":
        lite = (cfg.get("_profile") or {}).get("name") == "lite"
        return "tfidf" if lite else "minilm"
    return "minilm" if want == "minilm" else "tfidf"


def build_topics(texts: list[str], gap_times: list[float], cfg: dict, folder: Path | None = None,
                 method: str | None = None) -> dict:
    """Topic-shift scores for the gaps after each sentence (gap_times[i] = end of sentence i).
    Cached in <folder>/topics.json when a folder is given."""
    method = method or wanted_method(cfg)
    if method == "off" or len(texts) < 2 * BLOCK + 1:
        return {"version": TOPICS_VERSION, "method": "off", "t": [], "depth_z": []}
    path = folder / "topics.json" if folder else None
    for m in ([method, "tfidf"] if method == "minilm" else [method]):
        key = _key(m, texts, gap_times)
        old = read_json(path) if path else None
        if old and old.get("key") == key:
            return old
        if m == "minilm":
            from .signals import Unavailable
            try:
                vecs = minilm_vectors(texts)
            except Unavailable as e:
                log(f"Topic check: using word overlap instead of the embedding model ({e}).")
                continue
        else:
            vecs = tfidf_vectors(texts)
        z = shift_z(depth_scores(gap_similarity(vecs)))
        data = {"version": TOPICS_VERSION, "method": m, "key": key,
                "t": [round(float(x), 2) for x in gap_times[:len(z)]], "depth_z": [round(float(x), 3) for x in z]}
        if path:
            write_json(path, data)
        return data
    return {"version": TOPICS_VERSION, "method": "off", "t": [], "depth_z": []}


class TopicView:
    """shift_in(a, b): the strongest topic shift (depth z-score above SHIFT_Z, else 0) in the
    middle half of a..b. Shifts near the edges are fine: a clip may start or end there.
    SHIFT_Z is high on purpose: a story's turn ("but then everything went wrong") also dips a
    little; only clear changes of subject should cost a candidate points."""
    SHIFT_Z = 2.0

    def __init__(self, data: dict | None):
        data = data or {}
        self.t = np.asarray(data.get("t") or [], dtype=np.float64)
        self.z = np.asarray(data.get("depth_z") or [], dtype=np.float64)
        self.method = data.get("method", "off")

    def __bool__(self) -> bool:
        return len(self.t) > 0

    def shift_in(self, a: float, b: float, inner: float = 0.25) -> float:
        if not len(self.t):
            return 0.0
        lo, hi = a + inner * (b - a), b - inner * (b - a)
        i, j = np.searchsorted(self.t, lo), np.searchsorted(self.t, hi, side="right")
        if j <= i:
            return 0.0
        m = float(self.z[i:j].max())
        return m if m > self.SHIFT_Z else 0.0
