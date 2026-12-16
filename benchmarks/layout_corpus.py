"""Create and check a local, opt-in layout annotation pilot without copying sources."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import struct
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TYPES = {"TEXT", "HEADING", "LIST", "FORMULA", "IMAGE", "CHART", "TABLE", "DIAGRAM", "CAPTION", "UNKNOWN"}
STATUSES = {"UNANNOTATED", "DRAFT", "REVIEWED", "ADJUDICATED"}
PARTITIONS = {"UNASSIGNED", "DEVELOPMENT", "EVALUATION"}
CASE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("renderer did not produce PNG")
    return struct.unpack(">II", data[16:24])


def output(command: list[str], timeout: int = 60) -> bytes:
    return subprocess.run(command, capture_output=True, check=True, timeout=timeout).stdout


def version(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, check=True, timeout=10)
    lines = (result.stdout or result.stderr).decode("utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError("renderer did not report its version")
    return lines[0]


def pdf_geometry(source: Path, page: int) -> dict[str, Any]:
    text = output(["pdfinfo", "-f", str(page), "-l", str(page), "-box", str(source)]).decode("utf-8", errors="replace")
    box = re.search(rf"^Page\s+{page}\s+CropBox:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", text, re.MULTILINE)
    rotation = re.search(rf"^Page\s+{page}\s+rot:\s+(\d+)", text, re.MULTILINE)
    if not box or not rotation:
        raise ValueError("could not establish PDF crop box and rotation")
    return {"crop_box_pdf_points": [float(value) for value in box.groups()], "rotation_degrees": int(rotation.group(1))}


def make_case(case: dict[str, Any], directory: Path) -> dict[str, Any]:
    case_id = case["id"]
    if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id):
        raise ValueError("invalid case ID")
    source = Path(case["source_path"]).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("source is not a regular file")
    source_hash = digest(source)
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        page = case.get("page")
        if type(page) is not int or page < 1:
            raise ValueError("PDF case requires a one-based page number")
        geometry = pdf_geometry(source, page)
        preview = output(["pdftoppm", "-f", str(page), "-l", str(page), "-cropbox", "-r", "144", "-png", "-singlefile", str(source)])
        kind = "pdf"
    elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        if case.get("page") is not None:
            raise ValueError("a still image case must not specify a page")
        page = None
        probe = json.loads(output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                   "-show_entries", "stream=codec_name,width,height,nb_read_frames", "-of", "json", str(source)]))
        streams = probe.get("streams", [])
        if len(streams) != 1 or streams[0].get("nb_read_frames") != "1":
            raise ValueError("only a verified single-frame image is supported")
        expected_codec = {".png": "png", ".jpg": "mjpeg", ".jpeg": "mjpeg", ".webp": "webp"}[suffix]
        if streams[0].get("codec_name") != expected_codec:
            raise ValueError("image content does not match the file extension")
        geometry = {"original_width": streams[0]["width"], "original_height": streams[0]["height"],
                    "original_codec": streams[0]["codec_name"], "frame_count": 1, "autorotate": False}
        preview = output(["ffmpeg", "-v", "error", "-xerror", "-noautorotate", "-i", str(source), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
        kind = "image"
    else:
        raise ValueError("only PDFs and single-frame PNG, JPEG or WebP can be used in the pilot; TIFF is not yet supported")
    if digest(source) != source_hash:
        raise ValueError("source changed while creating the case")
    width, height = png_dimensions(preview)
    if kind == "image" and (width, height) != (geometry["original_width"], geometry["original_height"]):
        raise ValueError("image preview dimensions do not match the original")
    preview_path = directory / "previews" / f"{case_id}.png"
    with preview_path.open("xb") as stream:
        stream.write(preview)
    annotation: dict[str, Any] = {"schema_version": "layout-annotation-v1", "case_id": case_id,
                  "status": "UNANNOTATED", "scope": "PARTIAL", "reviewer": None,
                  "review_method": None, "second_reviewer": None, "adjudicator": None,
                  "empty_page_confirmed": False,
                  "coordinate_system": "PREVIEW_PIXELS_TOP_LEFT", "bbox_convention": "XYXY_HALF_OPEN",
                  "regions": [], "reading_order": [], "relations": [], "notes": ""}
    annotation_path = directory / "annotations" / f"{case_id}.json"
    with annotation_path.open("x", encoding="utf-8") as stream:
        json.dump(annotation, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return {"id": case_id, "source_path": str(source), "source_sha256": source_hash,
            "source_kind": kind, "page": page, "source_geometry": geometry,
            "preview": {"path": f"previews/{case_id}.png", "sha256": hashlib.sha256(preview).hexdigest(),
                        "width": width, "height": height, "dpi": 144 if kind == "pdf" else None},
            "annotation_path": f"annotations/{case_id}.json", "partition": "UNASSIGNED",
            "selection_notes": case.get("selection_notes", "")}


def initialize(selection: Path, destination: Path) -> None:
    cases = json.loads(selection.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("selection must be a non-empty JSON list")
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case IDs must be unique")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "previews").mkdir()
    (destination / "annotations").mkdir()
    records = [make_case(case, destination) for case in cases]
    manifest = {"schema_version": "layout-corpus-v1", "purpose": "pilot, not a validated benchmark",
                "renderer": {"pdf": "pdftoppm -cropbox -r 144", "image": "ffmpeg -noautorotate -frames:v 1",
                             "pdftoppm_version": version(["pdftoppm", "-v"]),
                             "ffmpeg_version": version(["ffmpeg", "-version"])},
                "cases": records}
    with (destination / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Created {len(records)} cases in {destination}")


def validate_annotation(annotation: dict[str, Any], case: dict[str, Any]) -> list[str]:
    errors = []
    if annotation.get("schema_version") != "layout-annotation-v1" or annotation.get("case_id") != case["id"]:
        errors.append("annotation identity or version mismatch")
    status = annotation.get("status")
    if status not in STATUSES or annotation.get("scope") not in {"PARTIAL", "FULL"}:
        errors.append("invalid review status or scope")
    if status in {"REVIEWED", "ADJUDICATED"}:
        reviewer = annotation.get("reviewer")
        if not isinstance(reviewer, str) or not reviewer.strip() or annotation.get("review_method") != "HUMAN":
            errors.append("reviewed annotations need a human reviewer attribution")
    if status == "ADJUDICATED":
        second = annotation.get("second_reviewer")
        adjudicator = annotation.get("adjudicator")
        if (not isinstance(second, str) or not second.strip() or second == annotation.get("reviewer")
                or not isinstance(adjudicator, str) or not adjudicator.strip()):
            errors.append("adjudicated annotations need independent reviewers and an adjudicator")
    if annotation.get("coordinate_system") != "PREVIEW_PIXELS_TOP_LEFT" or annotation.get("bbox_convention") != "XYXY_HALF_OPEN":
        errors.append("unsupported coordinate system")
    regions = annotation.get("regions")
    if not isinstance(regions, list):
        return [*errors, "regions must be a list"]
    if status == "UNANNOTATED" and (regions or annotation.get("reading_order") or annotation.get("relations")):
        errors.append("unannotated case cannot contain labels")
    if status == "UNANNOTATED" and annotation.get("scope") != "PARTIAL":
        errors.append("unannotated scope must be partial")
    if status in {"REVIEWED", "ADJUDICATED"} and annotation.get("scope") == "FULL" and not regions and annotation.get("empty_page_confirmed") is not True:
        errors.append("a fully reviewed page without regions must be explicitly confirmed empty")
    ids: set[str] = set()
    for region in regions:
        if not isinstance(region, dict):
            errors.append("invalid region")
            continue
        region_id, region_type, bbox = region.get("id"), region.get("type"), region.get("bbox")
        if not isinstance(region_id, str) or not region_id or region_id in ids:
            errors.append("invalid or duplicate region ID")
        else:
            ids.add(region_id)
        if region_type not in TYPES:
            errors.append("invalid region type")
        if region.get("label_certainty") not in {"CERTAIN", "UNCERTAIN"} or region.get("geometry_certainty") not in {"CERTAIN", "UNCERTAIN"}:
            errors.append("region label and geometry certainty must be explicit")
        if (not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) is not int for v in bbox)
                or not (0 <= bbox[0] < bbox[2] <= case["preview"]["width"] and 0 <= bbox[1] < bbox[3] <= case["preview"]["height"])):
            errors.append("invalid or out-of-bounds bounding box")
    order = annotation.get("reading_order")
    if not isinstance(order, list) or any(not isinstance(v, str) or v not in ids for v in order) or len(set(order)) != len(order):
        errors.append("invalid reading order")
    relations = annotation.get("relations")
    if not isinstance(relations, list):
        errors.append("relations must be a list")
    else:
        for relation in relations:
            if (not isinstance(relation, dict) or relation.get("type") not in {"CONTAINS", "CAPTION_OF", "REFERENCES"}
                    or relation.get("from") not in ids or relation.get("to") not in ids or relation.get("from") == relation.get("to")):
                errors.append("invalid relation")
    return errors


def verify(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "layout-corpus-v1":
        raise ValueError("unsupported corpus schema")
    if not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("corpus must contain cases")
    errors: list[str] = []
    partitions: dict[str, set[str]] = {}
    counts = dict.fromkeys(STATUSES, 0)
    seen: set[str] = set()
    revision_count = 0
    for case in manifest["cases"]:
        case_id = case["id"]
        if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id) or case_id in seen:
            raise ValueError("invalid or duplicate case ID in manifest")
        seen.add(case_id)
        if case["preview"]["path"] != f"previews/{case_id}.png" or case["annotation_path"] != f"annotations/{case_id}.json":
            raise ValueError("unexpected corpus path")
        partition = case["partition"]
        if partition not in PARTITIONS:
            errors.append(f"{case_id}: invalid partition")
        elif partition != "UNASSIGNED":
            partitions.setdefault(case["source_sha256"], set()).add(partition)
        try:
            if digest(Path(case["source_path"])) != case["source_sha256"]:
                errors.append(f"{case_id}: source hash mismatch")
            preview = directory / case["preview"]["path"]
            if digest(preview) != case["preview"]["sha256"]:
                errors.append(f"{case_id}: preview hash mismatch")
            if png_dimensions(preview.read_bytes()) != (case["preview"]["width"], case["preview"]["height"]):
                errors.append(f"{case_id}: preview dimensions mismatch")
            annotation = json.loads((directory / case["annotation_path"]).read_text(encoding="utf-8"))
            errors.extend(f"{case_id}: {error}" for error in validate_annotation(annotation, case))
            status = annotation.get("status")
            if status in counts:
                counts[status] += 1
            revision_dir = directory / "revisions" / case_id
            if revision_dir.exists():
                for revision in revision_dir.iterdir():
                    if not revision.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", revision.name):
                        errors.append(f"{case_id}: invalid revision directory")
                        continue
                    revision_count += 1
                    saved = (revision / "annotation.json").read_bytes()
                    record = json.loads((revision / "record.json").read_text(encoding="utf-8"))
                    if (hashlib.sha256(saved).hexdigest() != revision.name or
                            record.get("annotation_sha256") != revision.name or
                            record.get("schema_version") != "layout-reference-revision-v1" or
                            record.get("case_id") != case_id or record.get("source_sha256") != case["source_sha256"] or
                            record.get("preview_sha256") != case["preview"]["sha256"]):
                        errors.append(f"{case_id}: invalid revision hash or provenance")
                    saved_annotation = json.loads(saved)
                    if saved_annotation.get("status") not in {"REVIEWED", "ADJUDICATED"}:
                        errors.append(f"{case_id}: revision is not reviewed")
                    errors.extend(f"{case_id}: revision: {error}" for error in validate_annotation(saved_annotation, case))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{case_id}: {type(exc).__name__}: {exc}")
    if any(len(values) > 1 for values in partitions.values()):
        errors.append("the same source hash appears in multiple partitions")
    for error in errors:
        print(error)
    print(json.dumps({"cases": len(seen), "review_status": counts, "revisions": revision_count, "errors": len(errors)}, ensure_ascii=False))
    if errors:
        raise ValueError("corpus verification failed")


def report(directory: Path, name: str) -> None:
    """Produce static local review pages without editing the reference images."""
    if not CASE_ID.fullmatch(name):
        raise ValueError("invalid report directory name")
    verify(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    destination = directory / name
    destination.mkdir(exist_ok=False)
    links = []
    for case in manifest["cases"]:
        case_id = case["id"]
        annotation = json.loads((directory / case["annotation_path"]).read_text(encoding="utf-8"))
        labels = []
        for region in annotation["regions"]:
            x0, y0, x1, y1 = region["bbox"]
            caption = html.escape(f"{region['id']} · {region['type']}")
            labels.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
                          'fill="#00a964" fill-opacity="0.08" stroke="#d00000" stroke-width="3" />'
                          f'<text x="{x0 + 4}" y="{max(20, y0 + 20)}" fill="#b00000" '
                          f'font-size="18" stroke="white" stroke-width="0.8" paint-order="stroke">{caption}</text>')
        status = html.escape(str(annotation["status"]))
        scope = html.escape(str(annotation["scope"]))
        notes = html.escape(str(annotation.get("notes", "")))
        width, height = case["preview"]["width"], case["preview"]["height"]
        page = ('<!doctype html><html lang="it"><meta charset="utf-8">'
                f'<title>{html.escape(case_id)} – revisione layout</title><body>'
                f'<p><a href="index.html">Tutti i casi</a> · {html.escape(case_id)} · {status} / {scope}</p>'
                f'<p>{notes}</p><p><a href="../annotations/{case_id}.json">Annotazione JSON</a></p>'
                f'<div style="position:relative;max-width:{width}px">'
                f'<img src="../previews/{case_id}.png" alt="Anteprima della fonte" style="width:100%;display:block">'
                f'<svg viewBox="0 0 {width} {height}" style="position:absolute;inset:0;width:100%;height:100%" '
                f'aria-label="Regioni proposte">{"".join(labels)}</svg></div></body></html>')
        (destination / f"{case_id}.html").write_text(page, encoding="utf-8")
        links.append(f'<li><a href="{case_id}.html">{html.escape(case_id)}</a> · {status} / {scope} · '
                     f'{html.escape(str(case.get("selection_notes", "")))}</li>')
    index = ('<!doctype html><html lang="it"><meta charset="utf-8"><title>Corpus layout</title>'
             '<body><h1>Corpus layout: revisione locale</h1><p>Le bozze non sono riferimento verificato. '
             'Queste pagine sono statiche: rigenerare un nuovo report dopo modifiche alle annotazioni.</p>'
             f'<ul>{"".join(links)}</ul></body></html>')
    (destination / "index.html").write_text(index, encoding="utf-8")
    print(f"Created review pages in {destination}")


def freeze(directory: Path, case_id: str) -> None:
    """Retain an exact reviewed annotation and its source/preview hashes."""
    if not CASE_ID.fullmatch(case_id):
        raise ValueError("invalid case ID")
    verify(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    case = next((item for item in manifest["cases"] if item["id"] == case_id), None)
    if case is None:
        raise ValueError("unknown case")
    data = (directory / case["annotation_path"]).read_bytes()
    annotation = json.loads(data)
    if annotation.get("status") not in {"REVIEWED", "ADJUDICATED"}:
        raise ValueError("only reviewed or adjudicated annotations can be frozen")
    if validate_annotation(annotation, case):
        raise ValueError("annotation is invalid")
    if digest(Path(case["source_path"])) != case["source_sha256"] or digest(directory / case["preview"]["path"]) != case["preview"]["sha256"]:
        raise ValueError("source or preview changed during freeze")
    annotation_hash = hashlib.sha256(data).hexdigest()
    parent = directory / "revisions" / case_id
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / annotation_hash
    record = {"schema_version": "layout-reference-revision-v1", "case_id": case_id,
              "source_sha256": case["source_sha256"], "preview_sha256": case["preview"]["sha256"],
              "annotation_sha256": annotation_hash, "recorded_at": datetime.now(UTC).isoformat()}
    if target.exists():
        old_record = json.loads((target / "record.json").read_text(encoding="utf-8"))
        if ((target / "annotation.json").read_bytes() != data or
                any(old_record.get(key) != record[key] for key in ("schema_version", "case_id", "source_sha256", "preview_sha256", "annotation_sha256"))):
            raise ValueError("existing revision does not match its recorded evidence")
        print(f"Revision already exists: {target}")
        return
    with tempfile.TemporaryDirectory(prefix=".writing-", dir=parent) as temp:
        pending = Path(temp)
        (pending / "annotation.json").write_bytes(data)
        (pending / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.rename(pending, target)
    print(f"Created reviewed revision: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("init")
    create.add_argument("--selection", required=True, type=Path)
    create.add_argument("--output", required=True, type=Path)
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    render = commands.add_parser("report")
    render.add_argument("directory", type=Path)
    render.add_argument("--name", default="reports")
    seal = commands.add_parser("freeze")
    seal.add_argument("directory", type=Path)
    seal.add_argument("case_id")
    args = parser.parse_args()
    if args.command == "init":
        initialize(args.selection, args.output)
    elif args.command == "verify":
        verify(args.directory)
    elif args.command == "report":
        report(args.directory, args.name)
    else:
        freeze(args.directory, args.case_id)


if __name__ == "__main__":
    main()
