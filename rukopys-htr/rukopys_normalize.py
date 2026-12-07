"""Parse raw model replies into dataset-format regions [{bbox, type, text}].

No third-party dependencies. Used by run_api.py / run_vllm.py (is the reply parseable?) and score.py.

What it accepts:
  * a JSON array of regions, a {"regions": [...]} object, a ```json fenced block, or a reply truncated
    mid-array (complete objects are kept; a regex fallback handles broken braces);
  * bbox as [x1, y1, x2, y2], "x1 y1 x2 y2" or "(x1,y1),(x2,y2)"; Qwen-style `bbox_2d` in the same order;
  * Google-style `box_2d` / `box` in [y_min, x_min, y_max, x_max] order (Gemini and Gemma answer this way
    even when asked for another key) -- swapped to [x1, y1, x2, y2] here;
  * `type` or `category`; unknown types become "handwritten"; text from text / text_content /
    transcription / content.
"""
from __future__ import annotations

import json
import re

VALID_TYPES = frozenset({"handwritten", "printed", "formula", "table",
                         "annotation", "image", "graph"})
TYPE_ALIASES = {"figure": "image", "text": "handwritten", "": "handwritten"}
DEFAULT_TYPE = "handwritten"

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_FENCE_OPEN = re.compile(r"^```[a-zA-Z]*\s*")
_FENCE_CLOSE = re.compile(r"```\s*$")


def parse_bbox(raw):
    """Accept "(x1,y1),(x2,y2)", "x1 y1 x2 y2", or [x1, y1, x2, y2]."""
    if isinstance(raw, (list, tuple)):
        try:
            nums = [float(v) for v in raw]
        except (TypeError, ValueError):
            return None
    elif isinstance(raw, str):
        nums = [float(v) for v in _NUM.findall(raw)]
    else:
        return None
    if len(nums) != 4:
        return None
    x1, y1, x2, y2 = nums
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


_LOOSE_BOX = re.compile(r'"(bbox_2d|bbox|box_2d|box)"\s*:\s*\[([^\]]*)\]')
_LOOSE_TYPE = re.compile(r'"(?:type|category)"\s*:\s*"([^"]*)"')
_LOOSE_TEXT = re.compile(r'"(?:text|text_content|transcription)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _loose_regions(s: str) -> list:
    """Last resort for replies with broken braces (e.g. an object missing its
    closing `}` before the next one). Anchors on the bbox key and
    reads type/text up to the next bbox key; keeps the key name so the caller
    can still apply the yx rule for `box`/`box_2d`."""
    hits = list(_LOOSE_BOX.finditer(s))
    out = []
    for i, m in enumerate(hits):
        chunk = s[m.end(): hits[i + 1].start() if i + 1 < len(hits) else len(s)]
        reg = {m.group(1): [v for v in _NUM.findall(m.group(2))]}
        t = _LOOSE_TYPE.search(chunk)
        if t:
            reg["type"] = t.group(1)
        x = _LOOSE_TEXT.search(chunk)
        if x:
            try:
                reg["text"] = json.loads('"' + x.group(1) + '"')
            except json.JSONDecodeError:
                reg["text"] = x.group(1)
        out.append(reg)
    return out


def extract_json(raw: str):
    """Return (regions, was_repaired) from a possibly fenced/truncated reply."""
    s = raw.strip()
    if s.startswith("```"):
        s = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", s)).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(parsed, dict):          # json_schema object wrapper
            parsed = parsed.get("regions", [])
        return (parsed if isinstance(parsed, list) else []), False

    start = s.find("[")
    if start == -1:
        return _loose_regions(s), True
    objs, depth, cur, instr, esc = [], 0, "", False, False
    for ch in s[start + 1:]:
        if depth == 0 and ch not in "{ \n\t\r,":
            if ch == "]":
                break
            continue
        cur += ch
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
        elif ch == '"':
            instr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    objs.append(json.loads(cur.strip().lstrip(",").strip()))
                except json.JSONDecodeError:
                    pass
                cur = ""
    loose = _loose_regions(s)
    return (loose if len(loose) > len(objs) else objs), True


def region_type(region: dict) -> str:
    rtype = region.get("type") or region.get("category") or DEFAULT_TYPE
    rtype = TYPE_ALIASES.get(str(rtype).strip().lower(), rtype)
    return rtype if rtype in VALID_TYPES else DEFAULT_TYPE


MAX_REGION_TEXT_CHARS = 2000  # a longer region text is a decoding loop, not a transcription


def normalize(raw: str, image_width: int, image_height: int,
              coord_scale: float = 1000.0) -> dict:
    """Raw model reply -> {"regions": [{bbox, type, text}], "repaired", "dropped"}.

    bbox comes back in absolute pixels, clamped to the image. Pass
    coord_scale=0 to keep the model's coordinates untouched.
    """
    regions, repaired = extract_json(raw)
    out, dropped = [], 0
    for r in regions:
        if not isinstance(r, dict):
            dropped += 1
            continue
        # Qwen-VL grounding convention is `bbox_2d` (x1,y1,x2,y2)
        bbox = parse_bbox(r.get("bbox") if r.get("bbox") is not None else r.get("bbox_2d"))
        if bbox is None:
            # Google-family models (Gemma/Gemini) answer with `box`/`box_2d`
            # in [y1, x1, y2, x2] order even when asked for `bbox` x1y1x2y2.
            g = r.get("box") if r.get("box") is not None else r.get("box_2d")
            if isinstance(g, (list, tuple)) and len(g) == 4:
                try:
                    gy1, gx1, gy2, gx2 = (float(v) for v in g)
                    bbox = [min(gx1, gx2), min(gy1, gy2), max(gx1, gx2), max(gy1, gy2)]
                except (TypeError, ValueError):
                    bbox = None
        if bbox is None:
            dropped += 1
            continue
        if coord_scale:
            bbox = [bbox[0] / coord_scale * image_width,
                    bbox[1] / coord_scale * image_height,
                    bbox[2] / coord_scale * image_width,
                    bbox[3] / coord_scale * image_height]
        bbox = [round(min(max(bbox[0], 0), image_width)),
                round(min(max(bbox[1], 0), image_height)),
                round(min(max(bbox[2], 0), image_width)),
                round(min(max(bbox[3], 0), image_height))]
        # some models rename the text field (text_content, transcription, content)
        text = next((r[k] for k in ("text", "text_content", "transcription", "content")
                     if isinstance(r.get(k), str) and r.get(k)), "")
        if len(text) > MAX_REGION_TEXT_CHARS:   # runaway repetition, not a transcription
            dropped += 1
            continue
        out.append({"bbox": bbox, "type": region_type(r), "text": text})
    return {"regions": out, "repaired": repaired, "dropped": dropped}
