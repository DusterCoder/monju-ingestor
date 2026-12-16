"""Measure standalone-image OCR with isolated cold/warm caches, not OCR quality."""

import argparse
import hashlib
import json
import mimetypes
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from monju_ingestor.application.image import extract_image
from monju_ingestor.main import Options, validate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--languages", default="ita+eng")
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    kind, media = validate(args.image, args.image.name)
    if kind != "image" or media != mimetypes.guess_type(args.image.name)[0]:
        parser.error("input must be a supported image")
    with args.image.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    observations = []
    with tempfile.TemporaryDirectory(prefix="monju-image-bench-") as temp:
        root = Path(temp)
        for index in range(args.pairs):
            cache = root / f"cache-{index}"
            for state in ("cold", "warm"):
                start = time.perf_counter()
                result = extract_image(args.image, root / f"asset-{index}-{state}", uuid4(), uuid4(), uuid4(), media,
                                       options=Options(ocr_languages=args.languages), cache_dir=cache, cancel=threading.Event())
                elapsed = time.perf_counter() - start
                raw = "".join(unit["raw_text"] or "" for unit in result["units"] if unit["content_type"] == "OCR_TEXT")
                observations.append({"pair": index + 1, "state": state, "wall_seconds": elapsed,
                                     "ocr_status": result["ocr"]["status"], "cache_hit": result["ocr"].get("cache_hit"),
                                     "text_characters": len(raw), "text_sha256": hashlib.sha256(raw.encode()).hexdigest()})
    print(json.dumps({"input_sha256": source_hash, "languages": args.languages, "measurements": observations,
                      "limitations": "Wall time only; no OCR accuracy, CPU, RAM or VRAM measurement."}, indent=2))


if __name__ == "__main__":
    main()
