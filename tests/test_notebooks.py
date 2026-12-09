"""Structural and execution checks for all chapter and solution notebooks."""
from __future__ import annotations

import pathlib
import nbformat
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAPTERS = sorted((ROOT / "notebooks").rglob("*.ipynb")) if (ROOT / "notebooks").is_dir() else []
SOLUTIONS = sorted((ROOT / "solutions").rglob("*.ipynb")) if (ROOT / "solutions").is_dir() else []
ALL_NOTEBOOKS = CHAPTERS + SOLUTIONS


@pytest.mark.skipif(not ALL_NOTEBOOKS, reason="notebooks directory not included in sdist")
def test_notebook_counts_and_unique_cell_ids():
    assert len(CHAPTERS) == 10
    assert len(SOLUTIONS) == 10
    seen_ids: set[str] = set()
    for nb_path in ALL_NOTEBOOKS:
        nb = nbformat.read(nb_path, as_version=4)
        assert (nb.nbformat, nb.nbformat_minor) >= (4, 5), f"{nb_path.name} is not nbformat >= 4.5"
        for i, cell in enumerate(nb.cells):
            cid = cell.get("id")
            assert cid and isinstance(cid, str), f"{nb_path.name} cell {i} missing id"
            assert cid not in seen_ids, f"duplicate cell id {cid!r} in {nb_path.name}"
            seen_ids.add(cid)


@pytest.mark.skipif(not ALL_NOTEBOOKS, reason="notebooks directory not included in sdist")
@pytest.mark.parametrize("nb_path", ALL_NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook_executed_cleanly_with_figures(nb_path: pathlib.Path):
    nb = nbformat.read(nb_path, as_version=4)
    png_count = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        assert cell.get("execution_count") is not None, f"{nb_path.name} cell {i} was not executed"
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"{nb_path.name} cell {i} error: {out.get('evalue')}"
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                pytest.fail(f"{nb_path.name} cell {i} wrote to stderr: {out.get('text', '')[:120]}")
            if "image/png" in out.get("data", {}):
                png_count += 1
    if "notebooks" in nb_path.parts:
        assert png_count >= 3, f"{nb_path.name} has only {png_count} figures (expected >= 3)"


@pytest.mark.skipif(not ALL_NOTEBOOKS, reason="docs/images not included in sdist")
def test_gallery_images_exist_and_are_valid_png():
    img_dir = ROOT / "docs" / "images"
    pngs = sorted(img_dir.glob("*.png"))
    assert len(pngs) == 21
    for p in pngs:
        header = p.read_bytes()[:8]
        assert header == b"\x89PNG\r\n\x1a\n", f"{p.name} is not a valid PNG"
        assert p.stat().st_size > 10_000, f"{p.name} looks unexpectedly tiny ({p.stat().st_size} bytes)"


@pytest.mark.skipif(not ALL_NOTEBOOKS, reason="docs/images not included in sdist")
def test_readme_animations_exist_and_are_valid_gif():
    img_dir = ROOT / "docs" / "images"
    expected = ("hotend_melting.gif", "nozzle_squeeze.gif", "road_welding.gif")
    for name in expected:
        p = img_dir / name
        assert p.is_file(), f"missing animation {name}"
        header = p.read_bytes()[:6]
        assert header in (b"GIF87a", b"GIF89a"), f"{name} is not a valid GIF"
        assert p.stat().st_size > 100_000, f"{name} looks unexpectedly tiny ({p.stat().st_size} bytes)"
