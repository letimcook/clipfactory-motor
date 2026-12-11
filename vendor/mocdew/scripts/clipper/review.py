"""`review` command: a tiny local web server that turns review.html into an editor.

It listens on 127.0.0.1 only. Every request needs the random token that starts the URL
path (http://127.0.0.1:<port>/<token>/), so other web pages and other programs can't talk
to it, and the Host header must be 127.0.0.1/localhost (blocks DNS-rebinding tricks). The
browser never sends file paths: clips are served by the names listed in clips.json only.

Edits go to moments.json (the version from before this session is kept as
moments.prev.json) and to edits.jsonl, an append-only log (format: EDIT_LOG_FORMAT below).
Re-rendering goes through the normal render, so unchanged clips stay cached.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import taste
from .select import MAX_SEGMENTS, _parse_segments, feature_mode, moment_spans, snap_moments, spans_overlap
from .tighten import plan_keeps
from .transcribe import all_words
from .util import ClipperError, fmt_time, log, parse_time, read_json, write_json

WEB = Path(__file__).resolve().parent / "web"
REJECT_REASONS = {"weak_hook": "Weak hook", "needs_context": "Needs context", "boring": "Boring",
                  "wrong_crop": "Wrong crop", "other": "Other"}
# What render/write_outputs add to a moment; everything else in a clip is the moment itself
# (so fields other features carry through snap_moments survive a review re-render).
RENDER_KEYS = {"file", "srt", "width", "height", "reframe", "reframe_note", "duration", "source_seconds",
               "tightened_seconds", "cold_open_seconds", "zoom", "punches", "caption_size", "caption_y", "posts",
               "required_tags", "text", "banned_hits", "face_cutoff", "qa"}
PREVIEW_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm"}
MAX_BODY = 256 * 1024
MAX_TRANSCRIPT_SPAN = 900.0

# One JSON object per line in <folder>/edits.jsonl, appended each time a clip is saved
# (and to <data folder>/profile/edits.jsonl for the taste profile, see taste.py).
EDIT_LOG_VERSION = 2
EDIT_LOG_FORMAT = """\
v           format version (2; version 1 had no "features")
time        UTC time of the save, ISO 8601
event       "edit"
video       {title, source} of the source video
clip        clip number (1-based) and file (clips/01_....mp4) at the time of the edit
title, score, niche, campaign
original    {start, end, segments, cold_open, duration}: the clip as first picked, before any review edit
before      {start, end, segments, cold_open, loop, snap}: the clip before this save
after       {start, end, segments, cold_open, loop, snap}: the clip after this save
changed     names of the fields this save changed (times, snap, cold_open, loop, captions,
            headline, title, approved, reject_reason, note)
approved    true (approved), false (rejected) or null (no decision yet)
reject_reason  one of weak_hook, needs_context, boring, wrong_crop, other, or null
note        free text from the user ("" when none)
captions, headline   the current post captions and headline
features    the clip after this save: duration (s, before tightening), parts, score, cold_open, loop,
            words_per_second, first_line (its first sentence), hook_question, hook_number,
            rubric (judge scores, when the moment has them), signals (signal-map features
            averaged over the clip: applause, fast_speech, pitch_jump, animated, energy_hook,
            motion, cuts, music; only when signals.json exists)"""


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def moment_from_clip(c: dict) -> dict:
    """The editable moment behind a rendered clip. Its times were already snapped, so they
    are kept exactly as they are (re-rendering an unedited clip then hits the cache)."""
    m = {k: v for k, v in c.items() if k not in RENDER_KEYS and v is not None}
    m.setdefault("keep_times", True)
    return m


def _spans(m: dict) -> list[list[float]]:
    return [[round(float(a), 2), round(float(b), 2)] for a, b in moment_spans(m)]


def _val(v):
    """Empty text/lists count as unset; False stays False."""
    return None if v is None or v == "" or v == [] else v


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ReviewApp:
    """The API, independent of HTTP so tests can call the handlers directly."""

    def __init__(self, folder: Path, render_fn=None):
        self.folder = Path(folder)
        self.token = secrets.token_urlsafe(24)
        self.port = 0
        self.meta = read_json(self.folder / "meta.json", {}) or {}
        self.data = read_json(self.folder / "clips.json")
        if not self.data or not self.data.get("clips"):
            raise ClipperError("There are no rendered clips in this folder yet. Render them first, then run review.")
        trans = read_json(self.folder / "transcript.json")
        self.words = all_words(trans) if trans else []
        if not self.words:
            raise ClipperError("No transcript in this folder (transcript.json). Run prepare first.")
        self.moments = [moment_from_clip(c) for c in self.data["clips"]]
        self.signals = read_json(self.folder / "signals.json")
        self.lock = threading.Lock()
        self.job = {"running": False, "done": False, "error": None, "warnings": [], "started": None,
                    "finished": None}
        self.render_fn = render_fn or self._render
        self._prev_saved = False
        self._t0 = 0.0
        self.cfg = self._load_cfg()

    # ------------------------------------------------------------ settings
    def args(self) -> argparse.Namespace:
        """The command-line settings of the last render (render_args.json)."""
        from .cli import RENDER_ARG_KEYS
        saved = read_json(self.folder / "render_args.json", {}) or {}
        ns = argparse.Namespace(**{k: saved.get(k) for k in RENDER_ARG_KEYS})
        ns.clips, ns.dry_run, ns.force = None, False, False
        return ns

    def _load_cfg(self) -> dict:
        from .cli import _cfg
        return _cfg(self.args(), self.folder)

    @property
    def window(self) -> list[float]:
        w = self.meta.get("window") or [self.words[0]["start"], self.words[-1]["end"]]
        return [float(w[0]), float(w[1])]

    def source_preview(self) -> Path | None:
        """The source video, when the browser can play it (for previewing edits)."""
        p = Path(self.meta.get("video") or "")
        return p if p.suffix.lower() in PREVIEW_TYPES and p.is_file() else None

    # ------------------------------------------------------------- helpers
    def _preview(self, m: dict) -> tuple[dict | None, list[str]]:
        """What the render will make of this moment (snapped or kept as set)."""
        clean, warns = snap_moments([m], self.words, self.cfg, self.window)
        return (clean[0] if clean else None), warns

    def _changed(self, i: int, rec: dict | None) -> list[str]:
        m, c = self.moments[i], self.data["clips"][i]
        out = []
        if rec is None or _spans(rec) != _spans(c):
            out.append("times")
        for k in ("cold_open", "loop", "title", "captions", "headline", "approved"):
            if rec is not None and k in ("cold_open", "loop"):
                if _val(rec.get(k)) != _val(c.get(k)):
                    out.append(k)
                continue
            if _val(m.get(k)) != _val(c.get(k)):
                out.append(k)
        return out

    def clip_view(self, i: int) -> dict:
        m, c = self.moments[i], self.data["clips"][i]
        rec, warns = self._preview(m)
        keeps = [[round(a, 3), round(b, 3)] for g in plan_keeps(self.words, rec, self.cfg) for a, b in g] \
            if rec else []
        return {"index": i, "file": c.get("file"), "title": m.get("title"), "score": m.get("score"),
                "start": m.get("start"), "end": m.get("end"), "segments": m.get("segments"),
                "cold_open": m.get("cold_open"), "loop": bool(m.get("loop")),
                "width": c.get("width"), "height": c.get("height"),
                "snap": not m.get("keep_times", True), "captions": list(m.get("captions") or []),
                "headline": m.get("headline") or "", "approved": m.get("approved"),
                "reject_reason": m.get("reject_reason"), "note": m.get("note") or "",
                "will_render": ({"start": rec["start"], "end": rec["end"], "segments": rec.get("segments"),
                                 "cold_open": rec.get("cold_open"), "loop": bool(rec.get("loop")),
                                 "seconds": round(sum(b - a for a, b in keeps), 2)} if rec else None),
                "keeps": keeps, "warnings": warns,
                "rendered": {k: c.get(k) for k in ("start", "end", "segments", "duration", "source_seconds",
                                                   "tightened_seconds", "cold_open_seconds", "reframe")},
                "changed": self._changed(i, rec)}

    # ------------------------------------------------------------ handlers
    def api_clips(self) -> dict:
        with self.lock:
            clips = [self.clip_view(i) for i in range(len(self.moments))]
        return {"title": self.data.get("title"), "window": self.window,
                "min_seconds": self.cfg.get("min_seconds"), "max_seconds": self.cfg.get("max_seconds"),
                "max_segments": MAX_SEGMENTS, "reasons": REJECT_REASONS,
                "features": {"headline": bool((self.cfg.get("headline") or {}).get("enabled", False)),
                             "cold_open": feature_mode(self.cfg, "cold_open") == "auto",
                             "loop_endings": feature_mode(self.cfg, "loop_endings") == "auto",
                             "aspect": str(self.cfg.get("aspect") or "9:16")},
                "source_preview": self.source_preview() is not None, "clips": clips, "status": self.api_status()}

    def api_transcript(self, query: dict) -> dict:
        try:
            a, b = parse_time((query.get("start") or [None])[0]), parse_time((query.get("end") or [None])[0])
        except (TypeError, ValueError):
            a = b = None
        if a is None or b is None or b < a:
            raise ApiError(400, "Give start and end times (seconds), with start before end.")
        b = min(b, a + MAX_TRANSCRIPT_SPAN)
        words = [{"word": w["word"], "start": w["start"], "end": w["end"]} for w in self.words
                 if w["end"] >= a and w["start"] <= b]
        return {"start": a, "end": b, "words": words}

    def api_status(self) -> dict:
        prog = read_json(self.folder / "progress.json") if self.job["running"] else None
        if prog and float(prog.get("time") or 0) < self._t0:
            prog = None   # left over from an earlier run
        return {**self.job, "progress": prog}

    def api_moment(self, i: int, body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "Send a JSON object.")
        with self.lock:
            if self.job["running"]:
                raise ApiError(409, "A render is running. Wait for it to finish, then save again.")
            if not 0 <= i < len(self.moments):
                raise ApiError(404, f"There is no clip {i + 1}.")
            before = self.moments[i]
            m = self._apply(copy.deepcopy(before), body)
            changed = []
            if _spans(m) != _spans(before):
                changed.append("times")
            if m.get("keep_times", True) != before.get("keep_times", True):
                changed.append("snap")
            changed += [k for k in ("cold_open", "loop", "title", "captions", "headline", "approved",
                                    "reject_reason", "note")
                        if _val(m.get(k)) != _val(before.get(k))]
            if not changed:
                return {"ok": True, "changed": [], "clip": self.clip_view(i), "warnings": []}
            rec, warns = self._preview(m)
            if rec is None:
                raise ApiError(400, " ".join(warns) or "Those times don't make a usable clip.")
            if "original" not in m:
                c = self.data["clips"][i]
                m["original"] = {"start": c.get("start"), "end": c.get("end"), "segments": c.get("segments"),
                                 "cold_open": c.get("cold_open"), "duration": c.get("duration")}
            for j, other in enumerate(self.moments):
                if j != i and other.get("approved") is not False and spans_overlap(rec, other):
                    warns.append(f"Clip {i + 1} now overlaps clip {j + 1}; the render keeps only the "
                                 "higher-scored one.")
            self.moments[i] = m
            self._save_moments()
            self._log_edit(i, before, m, changed, rec)
            return {"ok": True, "changed": changed, "clip": self.clip_view(i), "warnings": warns}

    def api_render(self) -> dict:
        with self.lock:
            if self.job["running"]:
                raise ApiError(409, "Already rendering.")
            self.job = {"running": True, "done": False, "error": None, "warnings": [], "started": _now(),
                        "finished": None}
            moments = [copy.deepcopy(m) for m in self.moments]
            self._t0 = time.time()
        threading.Thread(target=self._run_job, args=(moments,), daemon=True).start()
        return {"started": True}

    # ------------------------------------------------------------ internals
    def _apply(self, m: dict, body: dict) -> dict:
        """Validate the posted fields and apply them to moment m."""
        lo, hi = self.window
        old = copy.deepcopy(m)

        def num(key):
            try:
                v = parse_time(body[key])
            except (TypeError, ValueError):
                v = None
            if v is None:
                raise ApiError(400, f"'{key}' must be a time in seconds.")
            return round(v, 2)

        if "segments" in body:
            raw = body["segments"]
            segs = None if raw in (None, []) else _parse_segments(raw)
            if raw not in (None, []) and (not segs or len(segs) != len(raw)):
                raise ApiError(400, "'segments' must be a list of [start, end] pairs.")
            if segs and len(segs) > MAX_SEGMENTS:
                raise ApiError(400, f"A clip can join at most {MAX_SEGMENTS} parts.")
            m.pop("segments", None)
            if segs and len(segs) > 1:
                m["segments"] = [[round(a, 2), round(b, 2)] for a, b in sorted(segs)]
            elif segs:
                m["start"], m["end"] = round(segs[0][0], 2), round(segs[0][1], 2)
        if "start" in body:
            v = num("start")
            if m.get("segments"):
                m["segments"][0][0] = v
            else:
                m["start"] = v
        if "end" in body:
            v = num("end")
            if m.get("segments"):
                m["segments"][-1][1] = v
            else:
                m["end"] = v
        if m.get("segments"):
            m["start"], m["end"] = m["segments"][0][0], m["segments"][-1][1]
        for a, b in (moment_spans(m) if _spans(m) != _spans(old) else []):
            if not (lo - 0.01 <= a < b <= hi + 0.01):
                raise ApiError(400, f"Times must be inside the video ({fmt_time(lo)}-{fmt_time(hi)}) "
                                    "with each start before its end.")
        if "snap" in body:
            m["keep_times"] = not bool(body["snap"])
        if "cold_open" in body:
            co = body["cold_open"]
            if co in (None, []):
                m.pop("cold_open", None)
            else:
                span = _parse_segments([co]) if isinstance(co, list) else None
                if not span:
                    raise ApiError(400, "'cold_open' must be [start, end] or null.")
                m["cold_open"] = [round(span[0][0], 2), round(span[0][1], 2)]
        if "loop" in body:
            if body["loop"] not in (True, False, None):
                raise ApiError(400, "'loop' must be true or false.")
            if body["loop"]:
                m["loop"] = True
            else:
                m.pop("loop", None)
        for key, limit in (("title", 200), ("headline", 200), ("note", 1000)):
            if key in body:
                v = body[key]
                if v is not None and not isinstance(v, str):
                    raise ApiError(400, f"'{key}' must be text.")
                v = (v or "").strip()[:limit]
                if v or key != "title":
                    m[key] = v
        if "captions" in body:
            caps = body["captions"]
            if not isinstance(caps, list) or not all(isinstance(c, str) for c in caps):
                raise ApiError(400, "'captions' must be a list of texts.")
            caps = [c.strip()[:2200] for c in caps if c.strip()][:3]
            if caps:
                m["captions"] = caps
        if "approved" in body:
            if body["approved"] not in (True, False, None):
                raise ApiError(400, "'approved' must be true, false or null.")
            m["approved"] = body["approved"]
        if "reject_reason" in body:
            r = body["reject_reason"] or None
            if r is not None and r not in REJECT_REASONS:
                raise ApiError(400, "'reject_reason' must be one of: " + ", ".join(REJECT_REASONS) + ".")
            m["reject_reason"] = r
        if m.get("approved") is not False:
            m.pop("reject_reason", None)
        for k in [k for k, v in m.items() if v is None]:
            del m[k]
        return m

    def _save_moments(self) -> None:
        mp = self.folder / "moments.json"
        if not self._prev_saved and mp.exists():
            shutil.copyfile(mp, self.folder / "moments.prev.json")
        self._prev_saved = True
        tmp = mp.with_name("moments.json.tmp")
        write_json(tmp, self.moments)
        os.replace(tmp, mp)

    def _log_edit(self, i: int, before: dict, m: dict, changed: list[str], rec: dict) -> None:
        def times(x):
            return {"start": x.get("start"), "end": x.get("end"), "segments": x.get("segments"),
                    "cold_open": x.get("cold_open"), "loop": bool(x.get("loop")),
                    "snap": not x.get("keep_times", True)}
        ev = {"v": EDIT_LOG_VERSION, "time": _now(), "event": "edit",
              "video": {"title": self.meta.get("title"), "source": self.meta.get("source")},
              "clip": i + 1, "file": self.data["clips"][i].get("file"), "title": m.get("title"),
              "score": m.get("score"), "niche": self.cfg.get("niche"),
              "campaign": (self.cfg.get("campaign") or {}).get("name"),
              "original": m.get("original"), "before": times(before), "after": times(m), "changed": changed,
              "approved": m.get("approved"), "reject_reason": m.get("reject_reason"), "note": m.get("note") or "",
              "captions": m.get("captions"), "headline": m.get("headline"),
              "features": taste.clip_features(rec, self.words, self.signals)}
        with open(self.folder / "edits.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        try:
            if taste.record(ev, self.cfg):
                taste.build(self.cfg)
        except OSError as e:
            log(f"Couldn't update the taste profile ({e}).")

    def _render(self, moments: list[dict]) -> dict:
        from .cli import _cfg, _finish_render
        ns = self.args()
        self.cfg = _cfg(ns, self.folder)
        log(f"=== review: re-render {len(moments)} clip(s) ===", echo=False)
        return _finish_render(self.folder, moments, self.cfg, ns)

    def _run_job(self, moments: list[dict]) -> None:
        err, warns = None, []
        try:
            data = self.render_fn(moments)
            with self.lock:
                self.data = data
                self.moments = [moment_from_clip(c) for c in data["clips"]]
                self._save_moments()
            warns = list(data.get("warnings") or [])
        except ClipperError as e:
            err = str(e)
        except Exception as e:  # keep the server alive and show the problem in the page
            err = f"{type(e).__name__}: {e}"
        if err:
            log(f"Review re-render failed: {err}")
        self.job = {**self.job, "running": False, "done": err is None, "error": err, "warnings": warns,
                    "finished": _now()}

    # --------------------------------------------------------------- routing
    def check_request(self, path: str, host: str | None) -> str | None:
        """The part of the path after the token, or None when the request isn't allowed."""
        allowed = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        if (host or "").lower() not in allowed:
            return None
        parts = urlsplit(path).path.split("/", 2)
        if len(parts) < 2 or not hmac.compare_digest(parts[1].encode(), self.token.encode()):
            return None
        return parts[2] if len(parts) > 2 else ""

    def clip_file(self, name: str) -> Path | None:
        """A rendered clip by its file name, only if clips.json lists it."""
        listed = {Path(c.get("file") or "").name for c in self.data.get("clips", [])}
        if name not in listed or "/" in name or "\\" in name or name.startswith("."):
            return None
        p = self.folder / "clips" / name
        return p if p.is_file() else None

    def page(self) -> str:
        from .outputs import review_html
        html = review_html(self.data)
        inject = '<link rel="stylesheet" href="editor.css">\n<script src="editor.js"></script>\n'
        k = html.rfind("</body>")
        return html[:k] + inject + html[k:] if k >= 0 else html + inject


def _handler(app: ReviewApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Clipsmith"
        sys_version = ""

        def log_message(self, fmt, *args):  # quiet: the terminal shows render progress instead
            pass

        def _head(self, status: int, ctype: str, length: int, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                             "style-src 'self' 'unsafe-inline'; media-src 'self'; img-src 'self' data:; "
                             "connect-src 'self'; frame-ancestors 'none'")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _send(self, status: int, body, ctype: str = "application/json; charset=utf-8") -> None:
            if not isinstance(body, (bytes, str)):
                body = json.dumps(body, ensure_ascii=False)
            data = body.encode("utf-8") if isinstance(body, str) else body
            self._head(status, ctype, len(data))
            if self.command != "HEAD":
                self.wfile.write(data)

        def _send_file(self, path: Path, ctype: str) -> None:
            size = path.stat().st_size
            start, end, status, extra = 0, size - 1, 200, {"Accept-Ranges": "bytes"}
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    self._head(416, "text/plain", 0, {"Content-Range": f"bytes */{size}"})
                    return
                status = 206
                extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            self._head(status, ctype, end - start + 1, extra)
            if self.command == "HEAD":
                return
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(256 * 1024, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (ConnectionError, OSError):
                pass  # the browser stopped reading (seeking, closed tab)

        def _route(self) -> None:
            rest = app.check_request(self.path, self.headers.get("Host"))
            if rest is None:
                return self._send(404, {"error": "Not found."})
            if self.command == "POST":
                if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                    return self._send(415, {"error": "Send JSON."})
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    return self._send(413, {"error": "Too much data."})
                try:
                    body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                except ValueError:
                    return self._send(400, {"error": "That isn't valid JSON."})
                mo = re.fullmatch(r"api/moment/(\d+)", rest)
                if mo:
                    return self._send(200, app.api_moment(int(mo.group(1)), body))
                if rest == "api/render":
                    return self._send(202, app.api_render())
                return self._send(404, {"error": "Not found."})
            if rest == "" and urlsplit(self.path).path.endswith("/"):
                return self._send(200, app.page(), "text/html; charset=utf-8")
            if rest == "":
                self.send_response(301)
                self.send_header("Location", f"/{app.token}/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if rest in ("editor.js", "editor.css"):
                ctype = "text/javascript" if rest.endswith(".js") else "text/css"
                return self._send(200, (WEB / rest).read_bytes(), ctype + "; charset=utf-8")
            if rest.startswith("clips/"):
                p = app.clip_file(rest[len("clips/"):])
                return self._send_file(p, "video/mp4") if p else self._send(404, {"error": "No such clip."})
            if rest == "source":
                p = app.source_preview()
                if not p:
                    return self._send(404, {"error": "The source video can't be previewed in the browser."})
                return self._send_file(p, PREVIEW_TYPES[p.suffix.lower()])
            query = parse_qs(urlsplit(self.path).query)
            if rest == "api/clips":
                return self._send(200, app.api_clips())
            if rest == "api/status":
                return self._send(200, app.api_status())
            if rest == "api/transcript":
                return self._send(200, app.api_transcript(query))
            return self._send(404, {"error": "Not found."})

        def _safe(self) -> None:
            try:
                self._route()
            except ApiError as e:
                self._send(e.status, {"error": str(e)})
            except (ConnectionError, BrokenPipeError):
                pass
            except Exception as e:  # never kill the server thread silently
                log(f"Review server error: {type(e).__name__}: {e}")
                try:
                    self._send(500, {"error": f"{type(e).__name__}: {e}"})
                except OSError:
                    pass

        do_GET = do_POST = do_HEAD = _safe

    return Handler


def make_server(app: ReviewApp, port: int = 0) -> ThreadingHTTPServer:
    """Bind to 127.0.0.1 only. port 0 = any free port."""
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), _handler(app))
    except OSError as e:
        raise ClipperError(f"Can't start the review server on port {port} ({e}). Try --port 0.")
    httpd.daemon_threads = True
    app.port = httpd.server_address[1]
    return httpd


def serve(folder: Path, port: int | None = None, open_browser: bool = True) -> None:
    app = ReviewApp(folder)
    rcfg = app.cfg.get("review") or {}
    httpd = make_server(app, int(port if port is not None else (rcfg.get("port") or 0)))
    url = f"http://127.0.0.1:{app.port}/{app.token}/"
    print(f"REVIEW_URL: {url}", flush=True)
    print("Edit the clips in your browser, then press 'Re-render changed clips'. "
          "This link only works on this computer. Press Ctrl+C here to stop.", flush=True)
    log(f"Review server started on 127.0.0.1:{app.port}", echo=False)
    if open_browser and rcfg.get("open_browser", True):
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever(poll_interval=0.5)
    finally:
        httpd.server_close()
