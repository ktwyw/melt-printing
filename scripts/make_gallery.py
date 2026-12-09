"""Copy one figure per chapter out of the executed notebooks into docs/images/ for the README.

The images are taken from the notebook outputs as they are; nothing is redrawn.
Run from the repository root:  python scripts/make_gallery.py
"""
import base64
import pathlib

import nbformat

ROOT = pathlib.Path(__file__).resolve().parents[1]
# (notebook, index of the figure within the notebook counted from 1, output name)
GALLERY = [
    ("notebooks/part1_hotend/01_force.ipynb", 1, "ch01_flow_curve.png"),
    ("notebooks/part1_hotend/01_force.ipynb", 2, "ch01_force.png"),
    ("notebooks/part1_hotend/01_force.ipynb", 3, "checks_ch01.png"),
    ("notebooks/part1_hotend/02_melting.ipynb", 1, "ch02_heating.png"),
    ("notebooks/part1_hotend/02_melting.ipynb", 2, "ch02_melting_limit.png"),
    ("notebooks/part1_hotend/03_contact.ipynb", 2, "ch03_force_wall.png"),
    ("notebooks/part1_hotend/03_contact.ipynb", 3, "checks_ch03.png"),
    ("notebooks/part1_hotend/04_speed.ipynb", 1, "ch04_force_buckling.png"),
    ("notebooks/part1_hotend/04_speed.ipynb", 2, "ch04_speed_map.png"),
    ("notebooks/part2_road/05_road.ipynb", 2, "ch05_back_pressure.png"),
    ("notebooks/part2_road/05_road.ipynb", 3, "checks_ch05.png"),
    ("notebooks/part2_road/06_strand.ipynb", 1, "ch06_swell.png"),
    ("notebooks/part2_road/06_strand.ipynb", 2, "ch06_drawing.png"),
    ("notebooks/part2_road/07_cooling.ipynb", 1, "ch07_layer.png"),
    ("notebooks/part2_road/07_cooling.ipynb", 2, "ch07_single_road.png"),
    ("notebooks/part3_part/08_welding.ipynb", 2, "ch08_healing.png"),
    ("notebooks/part3_part/08_welding.ipynb", 3, "checks_ch08.png"),
    ("notebooks/part3_part/09_warping.ipynb", 1, "ch09_bilayer.png"),
    ("notebooks/part3_part/09_warping.ipynb", 2, "ch09_warp.png"),
    ("notebooks/part3_part/10_project.ipynb", 1, "ch10_nozzle.png"),
    ("notebooks/part3_part/10_project.ipynb", 2, "ch10_feed.png"),
]


def figures(path):
    nb = nbformat.read(ROOT / path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                yield base64.b64decode(data["image/png"])


def main():
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for nb_path, k, name in GALLERY:
        figs = list(figures(nb_path))
        (out_dir / name).write_bytes(figs[k - 1])
        print(f"{name}: figure {k} of {nb_path}")


if __name__ == "__main__":
    main()
