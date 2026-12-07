"""RUKOPYS dataset loading, streaming, image preparation, and VLM formatting utilities.

Verified against `UkrainianCatholicUniversity/rukopys` (v3.0, revision 50b4cdc0):
  - train:  1,330 pages /  25,649 regions (annotator: 845, volunteer: 485)
  - silver: 8,930 pages / 204,386 regions (auto v2.3 consensus)
  - test:     382 pages /   8,616 regions (annotator, public GT)
  - dev:       48 pages from train (dev_pages.txt, 12 per source)

Schema per metadata.jsonl row:
  file_name, image_width, image_height, source, source_detail, annotation_source, regions
  where each region has: {bbox: [x1, y1, x2, y2], type, language, legibility, text}
"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Optional

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # Archival scans can exceed Pillow's default 89MP limit

DATASET_REPO = "UkrainianCatholicUniversity/rukopys"
DATASET_REVISION = "50b4cdc0e861ae2adf481def238068563f405ff8"
HF_RESOLVE_BASE = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"
)

HERE = Path(__file__).resolve().parent
JPEG_QUALITY = 92
INTERMEDIATE_LONG_SIDE = 2560

VALID_REGION_TYPES = (
    "handwritten",
    "printed",
    "formula",
    "table",
    "annotation",
    "image",
    "graph",
)

# Concise, structured prompt aligned with Qwen2.5-VL / Qwen3.5-VL 0..1000 grounding
# and RUKOPYS leaderboard transcription rules (skips redundant verbosity to save tokens).
RUKOPYS_PROMPT = (
    "Transcribe this Ukrainian document page from RUKOPYS. Detect every physical line "
    "or non-text region and return ONLY a JSON array in reading order (top to bottom, "
    "left to right):\n"
    '[{"bbox": [x1, y1, x2, y2], "type": "handwritten", "text": "..."}]\n'
    "Rules:\n"
    "- bbox: [x1, y1, x2, y2] integers on a 0..1000 normalized grid of the image.\n"
    "- type: handwritten | printed | formula | table | annotation | image | graph.\n"
    "- Keep original spelling, mistakes, archaic orthography, punctuation and hyphenation. "
    "Do not correct or modernize text.\n"
    "- Struck-out text: ~~word~~; correction above struck-out word: ~~old~~{new}; "
    "unreadable word: [illegible].\n"
    "- Formula: plain LaTeX (e.g. x^2 + 3x = 10, \\frac{a}{b}). "
    "Table: one region, rows separated by \\n and cells by ' | '. "
    "Image/graph: empty text ''."
)


def load_dev_page_ids(dev_file: Optional[Path] = None) -> set[str]:
    """Load the official 48-page dev split IDs (12 per source from train)."""
    path = dev_file or (HERE / "dev_pages.txt")
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _fit_long_side(im: Image.Image, long_side: int) -> Image.Image:
    scale = min(1.0, long_side / max(im.size))
    if scale < 1.0:
        im = im.resize(
            (round(im.size[0] * scale), round(im.size[1] * scale)),
            Image.LANCZOS,
        )
    return im


def _to_jpeg_bytes(im: Image.Image, quality: int = JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def prepare_image(
    image_or_path: Image.Image | str | Path,
    long_side: int = 1568,
    max_pixels: int = 16_777_216,
) -> tuple[Image.Image, tuple[int, int]]:
    """Prepare image following the exact official RUKOPYS leaderboard protocol.

    For `long_side > 0`, applies the two-step LANCZOS + JPEG q92 downscale
    (2560 -> long_side) used by `UkrainianCatholicUniversity/rukopys-eval/data.py`.
    Returns `(prepared_pil_rgb, (sent_width, sent_height))`.
    """
    if isinstance(image_or_path, (str, Path)):
        im = Image.open(image_or_path).convert("RGB")
    else:
        im = image_or_path.convert("RGB")

    if long_side <= 0:
        scale = min(1.0, (max_pixels / max(im.size[0] * im.size[1], 1)) ** 0.5)
        if scale < 1.0:
            im = im.resize(
                (round(im.size[0] * scale), round(im.size[1] * scale)),
                Image.LANCZOS,
            )
        reencoded = Image.open(io.BytesIO(_to_jpeg_bytes(im))).convert("RGB")
        return reencoded, reencoded.size

    im = _fit_long_side(im, INTERMEDIATE_LONG_SIDE)
    im = Image.open(io.BytesIO(_to_jpeg_bytes(im))).convert("RGB")
    im = _fit_long_side(im, long_side)
    reencoded = Image.open(io.BytesIO(_to_jpeg_bytes(im))).convert("RGB")
    return reencoded, reencoded.size


def px_to_xy1000(bbox: list[float], width: int, height: int) -> list[int]:
    """Convert absolute pixel bbox [x1, y1, x2, y2] -> clamped integer [0..1000]."""
    x1, y1, x2, y2 = bbox
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return [
        max(0, min(1000, round(x1 / max(width, 1) * 1000))),
        max(0, min(1000, round(y1 / max(height, 1) * 1000))),
        max(0, min(1000, round(x2 / max(width, 1) * 1000))),
        max(0, min(1000, round(y2 / max(height, 1) * 1000))),
    ]


def xy1000_to_px(bbox: list[float], width: int, height: int) -> list[int]:
    """Convert normalized [0..1000] bbox -> absolute original page pixels."""
    x1, y1, x2, y2 = bbox
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return [
        max(0, min(width, round(x1 / 1000.0 * width))),
        max(0, min(height, round(y1 / 1000.0 * height))),
        max(0, min(width, round(x2 / 1000.0 * width))),
        max(0, min(height, round(y2 / 1000.0 * height))),
    ]


def format_target_json(
    regions: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    compact: bool = True,
) -> str:
    """Serialize GT regions into the target 0..1000 JSON array string for VLM SFT."""
    formatted = []
    for reg in regions:
        rtype = reg.get("type", "handwritten")
        if rtype not in VALID_REGION_TYPES:
            rtype = "handwritten"
        text = "" if rtype in ("image", "graph") else (reg.get("text") or "")
        formatted.append(
            {
                "bbox": px_to_xy1000(reg["bbox"], image_width, image_height),
                "type": rtype,
                "text": text,
            }
        )
    if compact:
        return json.dumps(formatted, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(formatted, ensure_ascii=False, indent=2)


def build_chat_messages(
    image: Image.Image,
    target_json: Optional[str] = None,
    prompt: str = RUKOPYS_PROMPT,
) -> list[dict[str, Any]]:
    """Build Qwen2.5-VL / standard multimodal chat messages."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if target_json is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target_json}],
            }
        )
    return messages


def stream_samples_from_hub(
    split: str = "test",
    limit: int = 5,
    revision: str = DATASET_REVISION,
    fetch_images: bool = True,
    timeout: int = 30,
) -> Iterator[dict[str, Any]]:
    """Stream up to `limit` real samples directly via HF Hub HTTP (zero `datasets` dep).

    Useful for fast zero-GPU smoke tests and lightweight inspection.
    """
    base = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{revision}"
    meta_url = f"{base}/{split}/metadata.jsonl"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "rukopys-htr/1.0"})
    count = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["page_id"] = Path(rec["file_name"]).stem
            rec["split"] = split
            if fetch_images:
                img_url = f"{base}/{split}/{rec['file_name']}"
                img_req = urllib.request.Request(
                    img_url, headers={"User-Agent": "rukopys-htr/1.0"}
                )
                with urllib.request.urlopen(img_req, timeout=timeout) as img_resp:
                    raw_bytes = img_resp.read()
                rec["image"] = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                rec["image_bytes"] = len(raw_bytes)
            yield rec
            count += 1
            if count >= limit:
                break


def download_split(
    split: str = "train",
    data_dir: Optional[str | Path] = None,
    revision: str = DATASET_REVISION,
    with_images: bool = True,
) -> list[dict[str, Any]]:
    """Download/load a full RUKOPYS split (`train`, `silver`, `test`, or `dev`).

    `dev` loads the official 48 pages from `train` listed in `dev_pages.txt`.
    `train_no_dev` loads the 1,282 `train` pages strictly excluding `dev_pages.txt`.
    """
    if split in ("dev", "train_no_dev"):
        folder = "train"
        dev_ids = load_dev_page_ids()
    else:
        folder = split
        dev_ids = set()

    if data_dir is not None:
        root = Path(data_dir) / folder
    else:
        from huggingface_hub import snapshot_download

        patterns = [f"{folder}/metadata.jsonl"]
        if with_images:
            if split == "dev" and dev_ids:
                patterns += [f"{folder}/images/{uid}.jpg" for uid in sorted(dev_ids)]
            else:
                patterns.append(f"{folder}/images/*")
        snap = snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=revision,
            allow_patterns=patterns,
        )
        root = Path(snap) / folder

    records: list[dict[str, Any]] = []
    meta_path = root / "metadata.jsonl"
    with open(meta_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = Path(rec["file_name"]).stem
            if split == "dev" and pid not in dev_ids:
                continue
            if split == "train_no_dev" and pid in dev_ids:
                continue
            rec["page_id"] = pid
            rec["split"] = split
            rec["image_path"] = str(root / rec["file_name"])
            records.append(rec)

    if split == "dev" and dev_ids and len(records) != len(dev_ids):
        raise RuntimeError(
            f"Expected {len(dev_ids)} official dev pages, found {len(records)} in {root}"
        )
    return records
