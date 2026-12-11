"""Load settings: config.default.yaml < ./clipper.yaml < ./campaigns/<name>.yaml < CLI flags."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .captions import CAPTION_PRESETS
from .util import ClipperError, slugify

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PLUGIN_ROOT / "config.default.yaml"

# Campaign-file keys that override top-level settings.
CAMPAIGN_TOP_LEVEL = {"min_seconds", "max_seconds", "reframe", "clips_per_video", "niche",
                      "language", "split", "captions", "variation", "schedule", "aspect"}
ASPECTS = ("9:16", "4:5", "1:1")
CAMPAIGN_FIELDS = {"name", "brief", "required_mentions", "required_hashtags", "extra_hashtags",
                   "banned_words", "required_terms", "notes"}


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _caption_overrides(layer: dict) -> dict:
    captions = layer.get("captions")
    return captions if isinstance(captions, dict) else {}


def _load_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ClipperError(f"{path} has a formatting error: {e}")
    if not isinstance(data, dict):
        raise ClipperError(f"{path} should contain settings like `key: value`.")
    return data


def normalize_aspect(value) -> str:
    """'9:16', '4:5' or '1:1'. An unquoted 4:5 in YAML reads as the number 245 (base 60),
    so numbers are turned back into m:s; 9x16 and 9/16 are accepted too."""
    if value in (None, ""):
        return "9:16"
    if isinstance(value, int) and not isinstance(value, bool):
        value = f"{value // 60}:{value % 60}"
    v = str(value).strip().lower().replace(" ", "").replace("x", ":").replace("/", ":")
    if v not in ASPECTS:
        raise ClipperError(f"aspect must be \"9:16\", \"4:5\" or \"1:1\" (got {value!r}).")
    return v


def find_campaign(name: str, cwd: Path | None = None) -> Path | None:
    cwd = Path(cwd or Path.cwd())
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    for cand in (cwd / "campaigns" / f"{name}.yaml", cwd / "campaigns" / f"{name}.yml",
                 cwd / "campaigns" / f"{slugify(name)}.yaml"):
        if cand.exists():
            return cand
    return None


def apply_campaign(cfg: dict, campaign: dict) -> dict:
    top = {k: v for k, v in campaign.items() if k in CAMPAIGN_TOP_LEVEL and v not in (None, "")}
    camp = {k: v for k, v in campaign.items() if k in CAMPAIGN_FIELDS}
    nested = campaign.get("campaign") if isinstance(campaign.get("campaign"), dict) else {}
    cfg = deep_merge(cfg, top)
    cfg["campaign"] = deep_merge(cfg.get("campaign") or {}, {**nested, **camp})
    for key in ("required_mentions", "required_hashtags", "extra_hashtags", "banned_words"):
        val = cfg["campaign"].get(key) or []
        if isinstance(val, str):
            val = [x.strip() for x in val.replace(",", " ").split() if x.strip()]
        cfg["campaign"][key] = list(val)
    terms = cfg["campaign"].get("required_terms") or []   # may contain spaces: split a string on commas only
    cfg["campaign"]["required_terms"] = [x.strip() for x in terms.split(",") if x.strip()] \
        if isinstance(terms, str) else [str(x) for x in terms]
    return cfg


def load_config(cwd: Path | None = None, campaign: str | None = None,
                overrides: dict | None = None) -> dict:
    cwd = Path(cwd or Path.cwd())
    cfg = _load_yaml(DEFAULT_CONFIG)
    user = cwd / "clipper.yaml"
    user_cfg = _load_yaml(user) if user.exists() else {}
    # The performance profile sits between the defaults and the user's own settings,
    # so a value set in clipper.yaml, a campaign or a CLI flag always wins over it.
    from .perf import LITE_PRESET, resolve_profile
    requested = (overrides or {}).get("performance") or user_cfg.get("performance") or cfg.get("performance")
    profile = resolve_profile(requested)
    if profile["name"] == "lite":
        cfg = deep_merge(cfg, LITE_PRESET)
    explicit_captions = _caption_overrides(user_cfg)
    cfg = deep_merge(cfg, user_cfg)
    cfg["_profile"] = profile
    cfg = apply_campaign(cfg, {})
    if campaign:
        path = find_campaign(campaign, cwd)
        if not path:
            raise ClipperError(f"Campaign '{campaign}' not found. Expected ./campaigns/{campaign}.yaml "
                               f"(create it with /ai-clipper:campaign {campaign}).")
        data = _load_yaml(path)
        data.setdefault("name", campaign)
        explicit_captions = deep_merge(explicit_captions, _caption_overrides(data))
        cfg = apply_campaign(cfg, data)
    if overrides:
        explicit_captions = deep_merge(explicit_captions, _caption_overrides(overrides))
        cfg = deep_merge(cfg, {k: v for k, v in overrides.items() if v is not None})
    captions = cfg.get("captions")
    if isinstance(captions, dict):
        preset = captions.get("preset", "bold")
        if not isinstance(preset, str) or preset not in CAPTION_PRESETS:
            raise ClipperError(f"captions.preset must be bold, minimal or boxed (got {preset!r}).")
        cfg["captions"] = deep_merge(deep_merge(captions, CAPTION_PRESETS[preset]), explicit_captions)
    cfg["aspect"] = normalize_aspect(cfg.get("aspect"))
    if cfg.get("reframe") not in ("face", "blur", "split"):
        raise ClipperError(f"reframe must be face, blur or split (got {cfg.get('reframe')!r}).")
    if float(cfg["min_seconds"]) > float(cfg["max_seconds"]):
        cfg["min_seconds"], cfg["max_seconds"] = cfg["max_seconds"], cfg["min_seconds"]
    return cfg
