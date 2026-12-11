"""Contact sheets, so the agent can look at the video and not only read it.

One JPEG per window: SHEET_FRAMES frames spread evenly across it in a 3x2 grid, each labelled
with its timestamp, at most SHEET_MAX_W pixels wide (cheap for a model to read). Sheets go to
<folder>/frames/ and are cached in frames/index.json by video file, window and layout.
"""
from __future__ import annotations

from pathlib import Path

from .util import ClipperError, fmt_time, read_json, write_json

FRAMES_VERSION = 1
SHEET_FRAMES = 6
SHEET_COLS = 3
SHEET_MAX_W = 1600
TILE_MAX_H = 640          # keeps sheets of vertical clips readable (3 x 360 px wide)
JPEG_QUALITY = 80
GAP = 6


def frame_times(a: float, b: float, n: int = SHEET_FRAMES) -> list[float]:
    """n times spread evenly across a..b (the middle of n equal slices, so never the very
    first or last frame, which are often black or mid-transition)."""
    if b <= a:
        return [a] * n
    step = (b - a) / n
    return [round(a + (i + 0.5) * step, 3) for i in range(n)]


def tile_size(src_w: int, src_h: int, cols: int = SHEET_COLS, max_w: int = SHEET_MAX_W,
              max_h: int = TILE_MAX_H, gap: int = GAP) -> tuple[int, int]:
    """Tile (w, h) keeping the source aspect, so cols tiles plus gaps fit in max_w."""
    if src_w <= 0 or src_h <= 0:
        raise ValueError("bad frame size")
    w = min(src_w, (max_w - gap * (cols + 1)) // cols)
    h = round(w * src_h / src_w)
    if h > max_h:
        h = max_h
        w = round(h * src_w / src_h)
    return max(2, w), max(2, h)


def sheet_size(tile: tuple[int, int], n: int = SHEET_FRAMES, cols: int = SHEET_COLS, gap: int = GAP) -> tuple[int, int]:
    rows = -(-n // cols)
    return cols * tile[0] + gap * (cols + 1), rows * tile[1] + gap * (rows + 1)


def parse_ranges(spec: str, default_len: float = 30.0) -> list[tuple[float, float]]:
    """'12:30,45:10-46:00' -> [(735, 765), (2710, 2760)]: a single time is a window of
    default_len seconds centred on it."""
    from .util import parse_time
    out = []
    for part in [p.strip() for p in str(spec).split(",") if p.strip()]:
        try:
            if "-" in part.lstrip("-"):
                a, b = part.split("-", 1)
                s, e = parse_time(a.strip()), parse_time(b.strip())
            else:
                t = parse_time(part)
                s, e = (t - default_len / 2, t + default_len / 2) if t is not None else (None, None)
        except ValueError:
            s = e = None
        if s is None or e is None or e <= s:
            raise ClipperError(f"Can't read the time '{part}'. Use e.g. 12:30 or 12:30-13:05.")
        out.append((max(0.0, s), e))
    if not out:
        raise ClipperError("Give at least one time, e.g. --at 12:30 or --at 12:30-13:05.")
    return out


def _file_id(path) -> list:
    try:
        st = Path(path).stat()
        return [st.st_size, st.st_mtime_ns]
    except (OSError, TypeError):
        return [None, None]


def contact_sheet(video: str | Path, a: float, b: float, out: Path, label: str = "",
                  show_offset: float = 0.0, hours: bool = False) -> dict:
    """Write a contact sheet of video a..b (seconds in the file) to `out`. Timestamps are
    shown as t + show_offset. Returns {"path", "times", "size": [w, h], "black": [bools]}."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ClipperError(f"Can't open the video {video}.")
    try:
        sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        if n_frames > 0:
            b = min(b, n_frames / fps - 0.05)   # don't seek past the end
        try:
            tw, th = tile_size(sw, sh)
        except ValueError:
            raise ClipperError(f"Can't read frames from {video}.")
        times = frame_times(a, b)
        tiles, black = [], []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
            ok, img = cap.read()
            if not ok or img is None:
                img = np.zeros((sh or th, sw or tw, 3), np.uint8)
            black.append(bool(img.mean() < 12))
            tiles.append(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    W, H = sheet_size((tw, th))
    sheet = np.full((H, W, 3), 24, np.uint8)
    scale = max(0.45, min(1.0, tw / 500))
    for i, (img, t) in enumerate(zip(tiles, times)):
        r, c = divmod(i, SHEET_COLS)
        x, y = GAP + c * (tw + GAP), GAP + r * (th + GAP)
        sheet[y:y + th, x:x + tw] = img
        text = fmt_time(t + show_offset, hours) + (f"  {label}" if label and i == 0 else "")
        org = (x + 8, y + int(28 * scale) + 4)
        cv2.putText(sheet, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(sheet, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.jpg")
    if not cv2.imwrite(str(tmp), sheet, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise ClipperError(f"Couldn't write {out}.")
    tmp.replace(out)
    return {"path": str(out), "times": [round(t + show_offset, 2) for t in times], "size": [W, H], "black": black}


def make_sheets(folder: Path, jobs: list[dict], force: bool = False) -> list[dict]:
    """jobs: [{"name", "video", "start", "end", "label", "offset"}] -> sheet results, reusing
    cached sheets whose video file, window and layout are unchanged."""
    out_dir = folder / "frames"
    index_path = out_dir / "index.json"
    index = read_json(index_path, {}) or {}
    results = []
    for j in jobs:
        out = out_dir / f"{j['name']}.jpg"
        key = [FRAMES_VERSION, SHEET_FRAMES, SHEET_COLS, SHEET_MAX_W, TILE_MAX_H, JPEG_QUALITY,
               str(j["video"]), _file_id(j["video"]), round(j["start"], 2), round(j["end"], 2),
               j.get("label", ""), round(j.get("offset", 0.0), 2)]
        old = index.get(j["name"])
        if not force and old and old.get("key") == key and out.exists():
            results.append(dict(old["result"], cached=True))
            continue
        res = contact_sheet(j["video"], j["start"], j["end"], out, j.get("label", ""), j.get("offset", 0.0),
                            j.get("hours", False))
        index[j["name"]] = {"key": key, "result": res}
        results.append(dict(res, cached=False))
    if jobs:
        write_json(index_path, index)
    return results
