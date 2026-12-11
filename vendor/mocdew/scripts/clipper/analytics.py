"""Analytics import: learn which clips actually performed.

Reads only files the user exported themselves (YouTube Studio, TikTok Studio, Meta Business
Suite for Instagram: CSV, XLSX, YouTube's .zip, or JSON). It never logs in, scrapes, or calls
a platform's API. Each row is matched to a rendered clip (clips.json / post_queue.csv under a
root folder) by its caption/title text and posting date, then stored with that clip's features
in the local profile: <data folder>/profile/analytics.json.

Stored format (version 1), read by later features such as a personal ranker:

    {"version": 1, "updated": "2026-12-04T10:00:00",
     "records": {"<row_id>": {
        "row_id": "yt-1a2b3c4d", "platform": "youtube|tiktok|instagram",
        "post_id": str|null, "title": str, "url": str|null,
        "published": "YYYY-MM-DDTHH:MM"|null, "post_duration": float|null,
        "metrics": {"views", "avg_watch_seconds", "avg_pct_viewed" (fraction), "completion_rate"
                    (fraction), "likes", "shares", "comments", "follows", "saves", "reach"}  # only those in the export
        "source_file": str, "imported_at": iso time,
        "clip": null | {"id", "folder", "file", "title", "how": "text"|"manual", "score"},
        "features": null | {see clip_features()}}}}
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import unicodedata
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

from .util import ClipperError, log, read_json

PLATFORMS = ("youtube", "tiktok", "instagram")
SHORT = {"youtube": "yt", "tiktok": "tt", "instagram": "ig"}
METRICS = ("views", "avg_watch_seconds", "avg_pct_viewed", "completion_rate", "likes", "shares",
           "comments", "follows", "saves", "reach")
PERCENT_FIELDS = {"avg_pct_viewed", "completion_rate"}
SECONDS_FIELDS = {"avg_watch_seconds", "post_duration"}
TEXT_FIELDS = ("post_id", "title", "url", "published", "post_duration")

# Default header names per platform, most preferred first. Exports change and are localised,
# so every list can be extended in clipper.yaml under analytics.columns. Matching ignores case
# and surrounding spaces. These names come from the platforms' help pages and third-party guides,
# not from verified sample files; see docs/GUIDE.md "Analytics import".
COLUMNS = {
    # YouTube Studio > Analytics > Advanced mode > Content > Export current view > CSV
    # (a .zip with "Table data.csv"; its first data row is "Total").
    "youtube": {
        "post_id": ["Content", "Video ID", "Video"],
        "title": ["Video title", "Title"],
        "published": ["Video publish time", "Publish time", "Published"],
        "post_duration": ["Duration"],
        "views": ["Views"],
        "avg_watch_seconds": ["Average view duration"],
        "avg_pct_viewed": ["Average percentage viewed (%)", "Average percentage viewed"],
        "likes": ["Likes"],
        "shares": ["Shares"],
        "comments": ["Comments added", "Comments"],
        "follows": ["Subscribers gained", "Subscribers"],
    },
    # TikTok Studio > Analytics > Content > Export (desktop), or the "Download your data" JSON.
    "tiktok": {
        "post_id": ["Video ID", "Post ID", "Item ID"],
        "title": ["Video title", "Video name", "Title", "Caption", "Video description", "Description"],
        "published": ["Post time", "Posted on", "Date posted", "Publish time", "Create time", "Date"],
        "url": ["Video link", "Link", "Share URL", "Video URL"],
        "post_duration": ["Video duration", "Duration"],
        "views": ["Video views", "Total views", "Views", "Plays"],
        "avg_watch_seconds": ["Average watch time", "Avg. watch time", "Average time watched"],
        "completion_rate": ["Watched full video", "Watched full video (%)", "Full video watched rate",
                            "Completion rate"],
        "likes": ["Likes", "Total likes"],
        "shares": ["Shares", "Total shares"],
        "comments": ["Comments", "Total comments"],
        "follows": ["New followers", "Followers gained"],
        "saves": ["Saves", "Favorites", "Add to Favorites"],
    },
    # Meta Business Suite > Insights > Content > Export data (Instagram, CSV).
    "instagram": {
        "post_id": ["Post ID", "Media ID"],
        "title": ["Description", "Caption", "Title"],
        "published": ["Publish time", "Published", "Publish date"],
        "url": ["Permalink", "Link"],
        "post_duration": ["Duration (sec)", "Duration"],
        "views": ["Views", "Plays", "Impressions"],
        "avg_watch_seconds": ["Average watch time", "Avg. watch time"],
        "reach": ["Reach", "Accounts reached"],
        "likes": ["Likes"],
        "shares": ["Shares"],
        "comments": ["Comments"],
        "follows": ["Follows", "Follows from post"],
        "saves": ["Saves"],
    },
}
# Headers only one platform's export has (lower case), used to detect the platform.
MARKERS = {
    "youtube": {"content", "video publish time", "average view duration", "average percentage viewed (%)",
                "comments added", "watch time (hours)", "subscribers gained",
                "impressions click-through rate (%)", "stayed to watch (%)"},
    "tiktok": {"video link", "post time", "video views", "watched full video", "watched full video (%)",
               "total play time", "new followers", "video name", "videolist", "share url"},
    "instagram": {"permalink", "post type", "account username", "account name", "account id",
                  "publish time", "duration (sec)", "data comment", "reach"},
}
TOTAL_ROWS = {"total", "totals", "grand total", "lifetime total"}


# ------------------------------------------------------------------ storage
def _data_dir() -> Path:
    try:
        import setup_env
        return setup_env.data_dir()
    except ImportError:
        env = os.environ.get("AI_CLIPPER_HOME")
        return Path(env).expanduser() if env else Path.home() / ".ai-clipper"


def store_path(cfg: dict | None = None) -> Path:
    custom = ((cfg or {}).get("analytics") or {}).get("store")
    if custom:
        return Path(str(custom)).expanduser().resolve()
    return _data_dir() / "profile" / "analytics.json"


def load_store(cfg: dict | None = None) -> dict:
    data = read_json(store_path(cfg), None)
    if not isinstance(data, dict) or not isinstance(data.get("records"), dict):
        data = {"version": 1, "records": {}}
    return data


def save_store(data: dict, cfg: dict | None = None) -> Path:
    p = store_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    data["version"] = 1
    data["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p


# ------------------------------------------------------------------ reading
def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _csv_rows(text: str) -> list[list[str]]:
    sample = text[:4096]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
    return [row for row in csv.reader(io.StringIO(text), delimiter=delim)]


def _xlsx_rows(data: bytes) -> list[list[str]]:
    """First worksheet of an .xlsx as rows of strings (stdlib only, no openpyxl)."""
    import xml.etree.ElementTree as ET
    m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(m + "si"):
                shared.append("".join(t.text or "" for t in si.iter(m + "t")))
        sheets = [n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)]
        if not sheets:
            raise ClipperError("That .xlsx file has no worksheet.")
        sheet = min(sheets, key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
        root = ET.fromstring(z.read(sheet))
    except (zipfile.BadZipFile, ET.ParseError, KeyError) as e:
        raise ClipperError(f"Couldn't read that .xlsx file ({e}). Save it as CSV and import that instead.")
    rows = []
    for row in root.iter(m + "row"):
        cells, nxt = {}, 0
        for c in row.findall(m + "c"):
            ref = re.match(r"([A-Z]+)", c.get("r") or "")
            idx = nxt
            if ref:
                idx = 0
                for ch in ref.group(1):
                    idx = idx * 26 + ord(ch) - 64
                idx -= 1
            nxt = idx + 1
            v = c.find(m + "v")
            t = c.get("t")
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(m + "t"))
            else:
                val = (v.text or "") if v is not None else ""
            cells[idx] = val
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def _json_rows(data) -> tuple[list[list[str]], str]:
    """The longest list of objects anywhere in the JSON, as rows (header first), plus its path."""
    best: tuple[list, str] = ([], "")

    def walk(node, path):
        nonlocal best
        if isinstance(node, list) and node and all(isinstance(x, dict) for x in node):
            if len(node) > len(best[0]):
                best = (node, path)
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else []
        for k, v in items:
            walk(v, f"{path}/{k}")

    walk(data, "")
    objs, path = best
    if not objs:
        raise ClipperError("That JSON file has no list of posts in it.")
    header: list[str] = []
    for o in objs:
        for k in o:
            if k not in header and not isinstance(o[k], (dict, list)):
                header.append(k)
    return [header] + [["" if o.get(k) is None else str(o.get(k)) for k in header] for o in objs], path


def read_table(path: Path) -> tuple[list[list[str]], str]:
    """Rows of an export file (CSV, TSV, XLSX, JSON, or a .zip holding one) + a hint for detection."""
    path = Path(path)
    if not path.exists():
        raise ClipperError(f"{path} doesn't exist.")
    raw = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if n.lower().endswith((".csv", ".xlsx", ".json"))]
            if not names:
                raise ClipperError(f"{path.name} has no CSV, XLSX or JSON file inside.")
            pick = next((n for n in names if Path(n).name.lower() == "table data.csv"), names[0])
            raw, suffix = z.read(pick), Path(pick).suffix.lower()
    if suffix == ".xlsx":
        return _xlsx_rows(raw), ""
    if suffix == ".json":
        try:
            rows, where = _json_rows(json.loads(_decode(raw)))
        except ValueError as e:
            raise ClipperError(f"{path.name} isn't valid JSON ({e}).")
        return rows, where
    return _csv_rows(_decode(raw)), ""


# ------------------------------------------------------------------ parsing values
def _clean(s) -> str:
    return str(s if s is not None else "").replace(" ", " ").replace(" ", " ").strip()


def parse_number(s) -> float | None:
    """'1,234' '1.2K' '12%' '12,5 %' '3 400' -> float; '', '-', 'n/a' -> None."""
    t = _clean(s).lower().replace(" ", "").rstrip("%")
    if t in ("", "-", "—", "–", "n/a", "na", "none", "null", "--"):
        return None
    mult = 1.0
    if t and t[-1] in "kmb" and re.match(r"^[\d.,]+[kmb]$", t):
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}[t[-1]]
        t = t[:-1]
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", t):
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d+,\d+", t):
        t = t.replace(",", ".")
    try:
        v = float(t) * mult
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_seconds(s) -> float | None:
    """'0:00:23' '1:05' '23s' '1m 5s' '23.4' -> seconds."""
    t = _clean(s).lower()
    if not t:
        return None
    if ":" in t:
        try:
            total = 0.0
            for part in t.split(":"):
                total = total * 60 + float(part)
            return total
        except ValueError:
            return None
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)\s*h)?\s*(?:(\d+(?:\.\d+)?)\s*m(?:in)?)?\s*(?:(\d+(?:\.\d+)?)\s*s(?:ec)?)?", t)
    if m and any(m.groups()):
        h, mi, se = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + se
    return parse_number(t)


DATE_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y/%m/%d %H:%M", "%Y/%m/%d",
                "%b %d, %Y", "%B %d, %Y", "%b %d, %Y %I:%M %p", "%d %b %Y", "%d %B %Y", "%b %d %Y"]
US_FORMATS = ["%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M %p", "%m/%d/%Y", "%m/%d/%y"]


def parse_date(s, dayfirst: bool = False) -> dt.datetime | None:
    t = _clean(s)
    if not t:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", t):
        v = float(t)
        if v > 1e11:          # unix time in milliseconds
            v /= 1000
        if v > 1e8:           # unix time in seconds
            return dt.datetime.fromtimestamp(v, dt.timezone.utc).replace(tzinfo=None)
        if 20000 < v < 80000:  # spreadsheet serial date
            return dt.datetime(1899, 12, 30) + dt.timedelta(days=v)
        return None
    try:
        d = dt.datetime.fromisoformat(t.replace("Z", "+00:00"))
        return d.replace(tzinfo=None)
    except ValueError:
        pass
    fmts = DATE_FORMATS + ([f.replace("%m/%d", "%d/%m") for f in US_FORMATS] if dayfirst else US_FORMATS)
    for f in fmts:
        try:
            return dt.datetime.strptime(t, f)
        except ValueError:
            continue
    return None


def _dayfirst(values: list[str]) -> bool:
    """Slash dates: day first if any value's first number can't be a month."""
    for v in values:
        m = re.match(r"\s*(\d{1,2})/(\d{1,2})/", v or "")
        if m and int(m.group(1)) > 12:
            return True
    return False


# ------------------------------------------------------------------ platform + columns
def _aliases(platform: str, cfg: dict) -> dict[str, list[str]]:
    out = {k: list(v) for k, v in COLUMNS[platform].items()}
    extra = ((cfg.get("analytics") or {}).get("columns") or {}).get(platform) or {}
    for field, names in extra.items():
        if field not in METRICS and field not in TEXT_FIELDS:
            raise ClipperError(f"analytics.columns.{platform}.{field}: unknown field. "
                               f"Use one of {', '.join(TEXT_FIELDS + METRICS)}.")
        names = [names] if isinstance(names, str) else list(names or [])
        out[field] = [str(n) for n in names] + out.get(field, [])
    return out


def _header_row(rows: list[list[str]], platform: str | None, cfg: dict) -> int:
    known = set()
    for p in ([platform] if platform else PLATFORMS):
        for names in _aliases(p, cfg).values():
            known |= {n.strip().lower() for n in names}
    best, best_n = 0, -1
    for i, row in enumerate(rows[:15]):
        n = sum(1 for c in row if _clean(c).lower() in known)
        if n > best_n:
            best, best_n = i, n
    if best_n < 2:
        raise ClipperError("Couldn't find the column names in that file. Export the per-video (content) "
                           "table as CSV, or map your columns under analytics.columns in clipper.yaml.")
    return best


def detect_platform(header: list[str], hint: str = "") -> str | None:
    cols = {_clean(c).lower() for c in header}
    if "videolist" in hint.lower():
        return "tiktok"
    scores = {p: len(cols & MARKERS[p]) for p in PLATFORMS}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if ranked[0][1] >= 2 and ranked[0][1] > ranked[1][1]:
        return ranked[0][0]
    return None


def map_columns(header: list[str], platform: str, cfg: dict) -> dict[str, int]:
    low = [_clean(c).lower() for c in header]
    out = {}
    for field, names in _aliases(platform, cfg).items():
        for n in names:
            n = n.strip().lower()
            if n in low:
                out[field] = low.index(n)
                break
    return out


def parse_export(path: Path, platform: str | None, cfg: dict) -> tuple[str, list[dict]]:
    """(platform, rows) where each row has TEXT_FIELDS + metrics (only the ones present)."""
    rows, hint = read_table(path)
    rows = [r for r in rows if any(_clean(c) for c in r)]
    if not rows:
        raise ClipperError(f"{Path(path).name} is empty.")
    h = _header_row(rows, platform, cfg)
    header = rows[h]
    if not platform:
        platform = detect_platform(header, hint)
        if not platform:
            raise ClipperError("Couldn't tell which platform this export is from. Add "
                               "--platform tiktok, youtube or instagram. Columns found: "
                               + ", ".join(_clean(c) for c in header if _clean(c))[:400])
    cols = map_columns(header, platform, cfg)
    if not ({"title", "post_id", "url"} & set(cols)) or not (set(METRICS) & set(cols)):
        raise ClipperError(f"This doesn't look like a per-video {platform} export: no title/ID column or no "
                           f"metric columns were recognised. Columns found: "
                           + ", ".join(_clean(c) for c in header if _clean(c))[:400]
                           + f". Map them under analytics.columns.{platform} in clipper.yaml.")
    body = rows[h + 1:]

    def cell(r, field):
        i = cols.get(field)
        return _clean(r[i]) if i is not None and i < len(r) else ""

    dayfirst = _dayfirst([cell(r, "published") for r in body])
    pct_header = {f: "%" in _clean(header[cols[f]]) for f in PERCENT_FIELDS if f in cols}
    out = []
    for r in body:
        first = _clean(r[0]).lower() if r else ""
        if first in TOTAL_ROWS or cell(r, "post_id").lower() in TOTAL_ROWS or cell(r, "title").lower() in TOTAL_ROWS:
            continue
        rec = {"post_id": cell(r, "post_id") or None, "title": cell(r, "title"), "url": cell(r, "url") or None}
        if not (rec["post_id"] or rec["title"] or rec["url"]):
            continue
        when = parse_date(cell(r, "published"), dayfirst)
        rec["published"] = when.isoformat(timespec="minutes") if when else None
        rec["post_duration"] = parse_seconds(cell(r, "post_duration"))
        metrics = {}
        for f in METRICS:
            raw = cell(r, f)
            if f in SECONDS_FIELDS:
                v = parse_seconds(raw)
            else:
                v = parse_number(raw)
                if v is not None and f in PERCENT_FIELDS and ("%" in raw or pct_header.get(f) or v > 1.5):
                    v /= 100.0
            if v is not None:
                metrics[f] = round(v, 4)
        rec["metrics"] = metrics
        out.append(rec)
    return platform, out


def row_id(platform: str, rec: dict) -> str:
    key = rec.get("post_id") or rec.get("url") or f"{rec.get('title')}|{rec.get('published')}"
    return f"{SHORT[platform]}-" + hashlib.sha1(f"{platform}|{key}".encode("utf-8")).hexdigest()[:8]


# ------------------------------------------------------------------ clips
def clip_id(folder: Path, file: str) -> str:
    return "c-" + hashlib.sha1(f"{Path(folder).name}/{file}".encode("utf-8")).hexdigest()[:10]


def find_clips(root: Path) -> list[dict]:
    """Every rendered clip under root (each folder with a clips.json)."""
    out = []
    root = Path(root)
    if not root.exists():
        return out
    for cj in sorted(root.rglob("clips.json")):
        folder = cj.parent
        data = read_json(cj, {}) or {}
        planned: dict[str, dict] = {}
        queue_text: dict[str, list[str]] = {}
        pq = folder / "post_queue.csv"
        if pq.exists():
            try:
                with open(pq, encoding="utf-8-sig", newline="") as f:
                    for r in csv.DictReader(f):
                        when = parse_date(r.get("suggested_post_time") or "")
                        if when:
                            planned.setdefault(r.get("file", ""), {})[r.get("platform", "")] = when
                        queue_text.setdefault(r.get("file", ""), []).append(r.get("caption") or "")
            except (OSError, csv.Error):
                pass
        made = min((p.stat().st_mtime for p in (folder / "transcript.json", folder / "meta.json", cj) if p.exists()))
        for c in data.get("clips") or []:
            if not c.get("file"):
                continue
            texts = {"any": [c.get("title") or ""] + list(c.get("captions") or []) + queue_text.get(c["file"], [])}
            for post in c.get("posts") or []:
                texts.setdefault(post.get("platform") or "any", []).append(post.get("caption") or "")
            out.append({"id": clip_id(folder, c["file"]), "folder": folder, "file": c["file"], "title": c.get("title"),
                        "texts": {k: [_norm(t) for t in v if t] for k, v in texts.items()},
                        "planned": planned.get(c["file"], {}), "made": dt.datetime.fromtimestamp(made),
                        "clip": c, "campaign": data.get("campaign")})
    return out


def _combine_signals(parts: list[tuple[float, dict]]) -> dict:
    """Per-segment signal features -> one dict: counts add up, the hook comes from the first
    segment, everything else is a length-weighted mean."""
    parts = [(w, f) for w, f in parts if f]
    if not parts:
        return {}
    total = sum(w for w, _ in parts) or 1.0
    out = {}
    for k in {k for _, f in parts for k in f}:
        if k == "applause":
            out[k] = min(3, sum(f.get(k, 0) for _, f in parts))
        elif k == "energy_hook":
            out[k] = parts[0][1].get(k, 0.0)
        else:
            out[k] = sum(w * f.get(k, 0.0) for w, f in parts) / total
    return {k: round(float(v), 4) for k, v in sorted(out.items())}


def clip_features(folder: Path, c: dict, campaign: str | None = None, _sv_cache: dict | None = None) -> dict:
    """What we know about a rendered clip, stored next to its results."""
    from .select import signal_features
    from .signals import SignalView
    segs = c.get("segments") or [[c.get("start", 0.0), c.get("end", 0.0)]]
    cache = _sv_cache if _sv_cache is not None else {}
    key = str(folder)
    if key not in cache:
        cache[key] = SignalView(read_json(Path(folder) / "signals.json"))
    sv = cache[key]
    sig = _combine_signals([(float(b) - float(a), signal_features(sv, float(a), float(b))) for a, b in segs]) if sv else {}
    meta = read_json(Path(folder) / "meta.json", {}) or {}
    return {
        "duration": c.get("duration"),
        "source_seconds": c.get("source_seconds"),
        "tightened_seconds": float(c.get("tightened_seconds") or 0.0),
        "joined": len(segs) > 1,
        "segments": len(segs),
        "reframe": c.get("reframe"),
        "score": c.get("score"),
        "start": float(segs[0][0]),
        "source_title": meta.get("title"),
        "campaign": campaign,
        "signals": sig,
    }


# ------------------------------------------------------------------ matching
_URL = re.compile(r"https?://\S+")
_TAG = re.compile(r"[#@][\w.]+", re.UNICODE)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    s = _TAG.sub(" ", _URL.sub(" ", s))
    s = re.sub(r"[\W_]+", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def text_similarity(a: str, b: str) -> float:
    """0..1 for two normalised texts: sequence ratio, or word containment when one text is
    the other plus extra words (a caption pasted with more text after it)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = set(a.split()), set(b.split())
    small = min(len(ta), len(tb))
    overlap = len(ta & tb) / small if small >= 3 else 0.0
    return max(SequenceMatcher(None, a, b, autojunk=False).ratio(), 0.95 * overlap)


def score_clip(row: dict, platform: str, clip: dict) -> float:
    text = _norm(row.get("title") or "")
    best = 0.0
    for key, texts in clip["texts"].items():
        bonus = 0.03 if key == platform else 0.0
        for t in texts:
            best = max(best, text_similarity(text, t) + bonus)
    if best <= 0:
        return 0.0
    when = parse_date(row.get("published") or "")
    if when:
        planned = clip["planned"].get(platform)
        if planned and abs((when - planned).total_seconds()) <= 3 * 86400:
            best += 0.05
        if when < clip["made"] - dt.timedelta(days=2):
            best -= 0.15   # posted before the clip existed
    return min(1.0, best)


def match_rows(rows: list[dict], platform: str, clips: list[dict], cfg: dict) -> list[dict]:
    """For each row: {"clip": clip|None, "score", "candidates": [(score, clip), ...]}."""
    acfg = cfg.get("analytics") or {}
    thr = float(acfg.get("match_threshold", 0.6))
    margin = float(acfg.get("match_margin", 0.05))
    out = []
    for r in rows:
        scored = sorted(((score_clip(r, platform, c), c) for c in clips), key=lambda x: -x[0])
        scored = [x for x in scored if x[0] > 0][:3]
        pick = None
        if scored and scored[0][0] >= thr:
            runner = next((s for s, c in scored[1:] if c["id"] != scored[0][1]["id"]), 0.0)
            if scored[0][0] - runner >= margin:
                pick = scored[0][1]
        out.append({"clip": pick, "score": round(scored[0][0], 3) if scored else 0.0, "candidates": scored})
    return out


# ------------------------------------------------------------------ commands
def _clip_ref(c: dict, how: str, score: float | None) -> dict:
    return {"id": c["id"], "folder": str(c["folder"]), "file": c["file"], "title": c.get("title"),
            "how": how, "score": score}


def import_export(path: Path, platform: str | None, root: Path, cfg: dict) -> dict:
    platform, rows = parse_export(path, platform, cfg)
    if not rows:
        raise ClipperError(f"No video rows found in {Path(path).name}.")
    clips = find_clips(root)
    if not clips:
        log(f"No rendered clips found under {root}; rows are stored unmatched. "
            f"Use --root to point at your clips folder.")
    matches = match_rows(rows, platform, clips, cfg)
    store = load_store(cfg)
    recs = store["records"]
    now = dt.datetime.now().isoformat(timespec="seconds")
    sv_cache: dict = {}
    known = {c["id"] for c in clips}
    summary = {"platform": platform, "rows": len(rows), "new": 0, "updated": 0, "matched": 0, "unmatched": []}
    for r, m in zip(rows, matches):
        rid = row_id(platform, r)
        old = recs.get(rid)
        rec = {"row_id": rid, "platform": platform, **{k: r[k] for k in TEXT_FIELDS}, "metrics": r["metrics"],
               "source_file": Path(path).name, "imported_at": now, "clip": None, "features": None}
        if old and (old.get("clip") or {}).get("how") == "manual":
            rec["clip"], rec["features"] = old["clip"], old.get("features")
            c = next((x for x in clips if x["id"] == old["clip"]["id"]), None)
            if c:
                rec["features"] = clip_features(c["folder"], c["clip"], c["campaign"], sv_cache)
        elif m["clip"]:
            c = m["clip"]
            rec["clip"] = _clip_ref(c, "text", m["score"])
            rec["features"] = clip_features(c["folder"], c["clip"], c["campaign"], sv_cache)
        elif old and old.get("clip") and old["clip"]["id"] not in known:
            # Matched before, but its clip folder isn't under this root: keep that match.
            rec["clip"], rec["features"] = old["clip"], old.get("features")
        summary["updated" if old else "new"] += 1
        if rec["clip"]:
            summary["matched"] += 1
        else:
            rec["candidates"] = [{"file": str(Path(c["folder"]) / c["file"]), "score": round(s, 3)}
                                 for s, c in m["candidates"]]
            summary["unmatched"].append(rec)
        recs[rid] = rec
    summary["store"] = str(save_store(store, cfg))
    return summary


def _resolve_clip_file(clip_file: str) -> tuple[Path, dict, str | None]:
    p = Path(clip_file).expanduser().resolve()
    folder = p.parent.parent if p.parent.name == "clips" else p.parent
    data = read_json(folder / "clips.json")
    if not data:
        raise ClipperError(f"No clips.json next to {p}. Give the path of a rendered clip, "
                           f"e.g. clips-output/<video>/clips/01_title.mp4.")
    rel = f"clips/{p.name}"
    c = next((x for x in data.get("clips") or [] if x.get("file") == rel or Path(x.get("file", "")).name == p.name), None)
    if not c:
        raise ClipperError(f"{p.name} isn't one of the clips in {folder / 'clips.json'}.")
    return folder, c, data.get("campaign")


def link(rid: str, clip_file: str, cfg: dict | None = None) -> dict:
    store = load_store(cfg)
    rec = store["records"].get(rid)
    if not rec:
        raise ClipperError(f"No imported row '{rid}'. Row IDs are listed by `analytics import` and `analytics report`.")
    folder, c, campaign = _resolve_clip_file(clip_file)
    ref = {"id": clip_id(folder, c["file"]), "folder": folder, "file": c["file"], "title": c.get("title")}
    rec["clip"] = _clip_ref(ref, "manual", None)
    rec["features"] = clip_features(folder, c, campaign)
    rec.pop("candidates", None)
    save_store(store, cfg)
    return rec


# ------------------------------------------------------------------ report
def retention(rec: dict) -> tuple[float | None, str]:
    """Completion rate when the platform gives it, else average % viewed, else watch time / length."""
    m = rec.get("metrics") or {}
    if m.get("completion_rate") is not None:
        return m["completion_rate"], "completion"
    if m.get("avg_pct_viewed") is not None:
        return m["avg_pct_viewed"], "avg % viewed"
    dur = (rec.get("features") or {}).get("duration") or rec.get("post_duration")
    if m.get("avg_watch_seconds") is not None and dur:
        return m["avg_watch_seconds"] / float(dur), "watch time / length"
    return None, ""


def shares_per_view(rec: dict) -> float | None:
    m = rec.get("metrics") or {}
    if m.get("shares") is None or not m.get("views"):
        return None
    return m["shares"] / m["views"]


def feature_vector(rec: dict) -> dict[str, float]:
    f = rec.get("features") or {}
    out = {}
    for k in ("duration", "tightened_seconds", "segments", "score"):
        if isinstance(f.get(k), (int, float)):
            out[k] = float(f[k])
    out["joined"] = 1.0 if f.get("joined") else 0.0
    for mode in ("face", "blur", "split"):
        out[f"reframe={mode}"] = 1.0 if f.get("reframe") == mode else 0.0
    for k, v in (f.get("signals") or {}).items():
        out[f"signal:{k}"] = float(v)
    return out


def _rankdata(x):
    import numpy as np
    x = np.asarray(x, dtype=float)
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty(len(x), dtype=int)
    inv[sorter] = np.arange(len(x))
    xs = x[sorter]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def spearman(x, y) -> float | None:
    import numpy as np
    if len(x) < 3:
        return None
    rx, ry = _rankdata(x), _rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _platform_percentiles(recs: list[dict], values: list[float]) -> list[float]:
    """Rank each value within its own platform (0..1), so platform differences don't drive results."""
    out = [0.0] * len(values)
    for p in {r["platform"] for r in recs}:
        idx = [i for i, r in enumerate(recs) if r["platform"] == p]
        ranks = _rankdata([values[i] for i in idx])
        for i, rk in zip(idx, ranks):
            out[i] = (rk - 0.5) / len(idx)
    return out


def correlations(recs: list[dict], target) -> tuple[int, list[tuple[str, float, int]]]:
    rows = [(r, target(r)) for r in recs]
    rows = [(r, v) for r, v in rows if v is not None]
    if not rows:
        return 0, []
    rs = [r for r, _ in rows]
    pct = _platform_percentiles(rs, [v for _, v in rows])
    vecs = [feature_vector(r) for r in rs]
    out = []
    for name in sorted({k for v in vecs for k in v}):
        pairs = [(v[name], y) for v, y in zip(vecs, pct) if name in v]
        rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
        if rho is not None:
            out.append((name, rho, len(pairs)))
    return len(rows), sorted(out, key=lambda x: -abs(x[1]))


def _line(rec: dict) -> str:
    ret, how = retention(rec)
    m = rec.get("metrics") or {}
    bits = [f"{ret:.0%} {how}" if ret is not None else "no retention data"]
    if m.get("views") is not None:
        bits.append(f"{int(m['views']):,} views")
    spv = shares_per_view(rec)
    if spv is not None:
        bits.append(f"{spv * 1000:.1f} shares/1k views")
    clip = rec.get("clip") or {}
    return f"[{rec['platform']}] {clip.get('title') or rec.get('title')}  ({', '.join(bits)})  {clip.get('file', '')}"


def build_report(store: dict, cfg: dict, top: int = 5) -> str:
    acfg = cfg.get("analytics") or {}
    min_n = int(acfg.get("min_samples", 30))
    recs = list(store.get("records", {}).values())
    matched = [r for r in recs if r.get("clip")]
    unmatched = [r for r in recs if not r.get("clip")]
    lines = [f"ANALYTICS: {len(recs)} imported posts, {len(matched)} matched to "
             f"{len({r['clip']['id'] for r in matched})} clips, {len(unmatched)} unmatched."]
    by_p = {}
    for r in matched:
        by_p[r["platform"]] = by_p.get(r["platform"], 0) + 1
    if by_p:
        lines.append("Matched per platform: " + ", ".join(f"{p} {n}" for p, n in sorted(by_p.items())))
    # Platforms measure retention differently (Shorts loop past 100%), so rank within each one.
    for p in PLATFORMS:
        ranked = [r for r in matched if r["platform"] == p and retention(r)[0] is not None]
        if not ranked:
            continue
        ranked.sort(key=lambda r: -retention(r)[0])
        k = min(top, max(1, len(ranked) // 2))
        lines += ["", f"{p.upper()} TOP {k} of {len(ranked)} (by retention)"]
        lines += [f"  {i}. {_line(r)}" for i, r in enumerate(ranked[:k], 1)]
        if len(ranked) > 1:
            lines += [f"{p.upper()} BOTTOM {k}"]
            lines += [f"  {i}. {_line(r)}" for i, r in enumerate(reversed(ranked[-k:]), 1)]
    for label, target in (("completion / retention", lambda r: retention(r)[0]), ("shares per view", shares_per_view)):
        n, cors = correlations(matched, target)
        lines += ["", f"WHAT GOES WITH {label.upper()} (n={n} posts; ranked within each platform; Spearman)"]
        if n < min_n:
            lines.append(f"  Not enough data yet: {n} posts with this metric, need about {min_n}. "
                         f"Correlations on fewer posts are mostly noise.")
            continue
        if not cors:
            lines.append("  No feature varies across these clips.")
            continue
        for name, rho, k in cors[:8]:
            sure = "clear" if abs(rho) >= 1.96 / math.sqrt(max(1, k - 1)) else "weak"
            arrow = "higher" if rho > 0 else "lower"
            lines.append(f"  {name:<22} rho {rho:+.2f} ({sure}, n={k}): more of it -> {arrow} {label}")
        lines.append("  Correlation isn't cause: treat these as hints to test, not rules.")
    if unmatched:
        lines += ["", "UNMATCHED (link by hand: clipper_cli.py analytics link <row-id> <clip file>)"]
        for r in sorted(unmatched, key=lambda r: r.get("published") or "")[:40]:
            when = (r.get("published") or "")[:10]
            lines.append(f"  {r['row_id']}  [{r['platform']}] {when}  {(r.get('title') or r.get('url') or '')[:70]}")
        if len(unmatched) > 40:
            lines.append(f"  ... and {len(unmatched) - 40} more")
    lines += ["", f"Stored in {store_path(cfg)} (local only)."]
    return "\n".join(lines)
