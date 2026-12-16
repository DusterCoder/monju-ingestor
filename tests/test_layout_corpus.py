"""Validate corpus provenance and review safeguards using synthetic sources."""

import importlib.util
import json
from pathlib import Path

import pytest
from test_image import blank_png
from test_pdf import make_pdf

spec = importlib.util.spec_from_file_location("layout_corpus", Path(__file__).parents[1] / "benchmarks" / "layout_corpus.py")
assert spec and spec.loader
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


def make_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    pdf = tmp_path / "source.pdf"
    image = tmp_path / "source.png"
    pdf.write_bytes(make_pdf())
    image.write_bytes(blank_png())
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps([
        {"id": "pdf-case", "source_path": str(pdf), "page": 1},
        {"id": "image-case", "source_path": str(image)},
    ]), encoding="utf-8")
    output = tmp_path / "corpus"
    corpus.initialize(selection, output)
    return output, pdf, image


def test_corpus_initialization_preserves_sources_and_refuses_overwrite(tmp_path: Path) -> None:
    output, pdf, image = make_corpus(tmp_path)
    assert pdf.read_bytes() == make_pdf() and image.read_bytes() == blank_png()
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["cases"]) == 2
    assert manifest["renderer"]["pdftoppm_version"] and manifest["renderer"]["ffmpeg_version"]
    for case in manifest["cases"]:
        annotation = json.loads((output / case["annotation_path"]).read_text())
        assert annotation["status"] == "UNANNOTATED" and annotation["regions"] == []
        assert case["partition"] == "UNASSIGNED"
    corpus.verify(output)
    with pytest.raises(FileExistsError):
        corpus.initialize(tmp_path / "selection.json", output)
    assert pdf.read_bytes() == make_pdf() and image.read_bytes() == blank_png()


def test_reference_verification_detects_modified_sources_and_previews(tmp_path: Path) -> None:
    output, pdf, _ = make_corpus(tmp_path)
    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)
    pdf.write_bytes(make_pdf())
    preview = output / "previews" / "pdf-case.png"
    preview.write_bytes(b"changed")
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)


def test_annotation_requires_valid_geometry_and_human_review_declaration(tmp_path: Path) -> None:
    output, _, _ = make_corpus(tmp_path)
    path = output / "annotations" / "image-case.json"
    annotation = json.loads(path.read_text())
    annotation.update(status="DRAFT", regions=[{"id": "r1", "type": "CHART", "bbox": [0, 0, 81, 60],
                                                  "label_certainty": "UNCERTAIN", "geometry_certainty": "UNCERTAIN"}])
    path.write_text(json.dumps(annotation))
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)
    annotation["regions"][0]["bbox"] = [0, 0, 80, 60]
    annotation["status"] = "REVIEWED"
    path.write_text(json.dumps(annotation))
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)
    annotation.update(reviewer="reviewer-1", review_method="HUMAN", scope="FULL")
    path.write_text(json.dumps(annotation))
    corpus.verify(output)
    annotation["status"] = "ADJUDICATED"
    path.write_text(json.dumps(annotation))
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)
    annotation.update(second_reviewer="reviewer-2", adjudicator="reviewer-1")
    path.write_text(json.dumps(annotation))
    corpus.verify(output)


def test_same_source_cannot_leak_across_partitions(tmp_path: Path) -> None:
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(make_pdf())
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps([{"id": "one", "source_path": str(pdf), "page": 1},
                                     {"id": "two", "source_path": str(pdf), "page": 1}]))
    output = tmp_path / "corpus"
    corpus.initialize(selection, output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"][0]["partition"] = "DEVELOPMENT"
    manifest["cases"][1]["partition"] = "EVALUATION"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)


def test_review_report_shows_draft_boxes_without_changing_evidence(tmp_path: Path) -> None:
    output, _, _ = make_corpus(tmp_path)
    annotation_path = output / "annotations" / "image-case.json"
    annotation = json.loads(annotation_path.read_text())
    annotation.update(status="DRAFT", regions=[{"id": "r1", "type": "CHART", "bbox": [0, 0, 80, 60],
                                                  "label_certainty": "UNCERTAIN", "geometry_certainty": "UNCERTAIN"}])
    annotation_path.write_text(json.dumps(annotation))
    before = (output / "previews" / "image-case.png").read_bytes()
    corpus.report(output, "reports")
    page = (output / "reports" / "image-case.html").read_text()
    assert "DRAFT / PARTIAL" in page and "r1 · CHART" in page
    assert 'width="80" height="60"' in page
    assert (output / "previews" / "image-case.png").read_bytes() == before
    with pytest.raises(FileExistsError):
        corpus.report(output, "reports")


def test_reviewed_revisions_keep_exact_bytes_and_detect_tampering(tmp_path: Path) -> None:
    output, _, _ = make_corpus(tmp_path)
    path = output / "annotations" / "image-case.json"
    with pytest.raises(ValueError, match="only reviewed"):
        corpus.freeze(output, "image-case")
    annotation = json.loads(path.read_text())
    annotation.update(status="REVIEWED", scope="FULL", reviewer="reviewer-1", review_method="HUMAN",
                      empty_page_confirmed=True)
    path.write_text(json.dumps(annotation))
    first_bytes = path.read_bytes()
    corpus.freeze(output, "image-case")
    corpus.freeze(output, "image-case")  # The identical revision is idempotent.
    revisions = output / "revisions" / "image-case"
    first = next(revisions.iterdir())
    assert (first / "annotation.json").read_bytes() == first_bytes
    annotation["notes"] = "Second review"
    path.write_text(json.dumps(annotation))
    corpus.freeze(output, "image-case")
    assert len(list(revisions.iterdir())) == 2
    assert (first / "annotation.json").read_bytes() == first_bytes
    corpus.verify(output)
    (first / "annotation.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verification failed"):
        corpus.verify(output)


def test_multiframe_images_are_not_silently_reduced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = tmp_path / "animated.webp"
    image.write_bytes(b"not used by the mocked probe")
    monkeypatch.setattr(corpus, "output", lambda *_args, **_kwargs: json.dumps(
        {"streams": [{"codec_name": "webp", "width": 10, "height": 10, "nb_read_frames": "2"}]}
    ).encode())
    with pytest.raises(ValueError, match="single-frame"):
        corpus.make_case({"id": "animated", "source_path": str(image)}, tmp_path)
    tiff = tmp_path / "source.tiff"
    tiff.write_bytes(b"not decoded")
    with pytest.raises(ValueError, match="TIFF is not yet supported"):
        corpus.make_case({"id": "tiff", "source_path": str(tiff)}, tmp_path)
