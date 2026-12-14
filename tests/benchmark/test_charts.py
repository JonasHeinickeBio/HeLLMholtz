"""README chart generators: valid SVG, sensible geometry, no crashes on sparse data."""

import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

SPEC = importlib.util.spec_from_file_location(
    "charts", Path(__file__).resolve().parents[2] / "scripts/charts.py"
)
charts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(charts)


def _data(n=12):
    rows = [
        {
            "display": f"alias-model-{i}",
            "score": 99 - i * 3,
            "speed_score": 10 + i * 7,
            "categories": {"coding": 90 - i, "math": None if i % 3 == 0 else 80},
            "new": i == 0,
        }
        for i in range(n)
    ]
    return {"generated": "2026-12-14", "rows": rows, "categories": ["coding", "math"]}


def test_pareto_keeps_only_unbeaten_points():
    pts = [(1, 5, 0), (2, 4, 1), (3, 3, 2), (2, 2, 3)]
    assert sorted(charts.pareto(pts)) == [0, 1, 2]


def test_scatter_and_heatmap_are_well_formed_svg():
    for svg in (charts.render_scatter(_data()), charts.render_heatmap(_data())):
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
    assert "alias-model-0".removeprefix("alias-") in charts.render_scatter(_data())


def test_charts_survive_missing_speed_and_empty_rows():
    data = _data(3)
    for r in data["rows"]:
        r["speed_score"] = None
    ET.fromstring(charts.render_scatter(data))
    ET.fromstring(charts.render_scatter({"generated": "x", "rows": [], "categories": []}))
    ET.fromstring(charts.render_heatmap({"generated": "x", "rows": [], "categories": []}))


def test_scatter_marks_points_below_the_axis():
    data = _data(10)
    data["rows"][-1]["score"] = 12.0
    svg = charts.render_scatter(data)
    ET.fromstring(svg)
    assert 'class="o"' in svg and "(12)" in svg


def test_heatmap_scale_stays_below_the_top():
    data = _data(3)
    for r in data["rows"]:
        r["score"] = 100.0
        r["categories"] = {c: 100.0 for c in data["categories"]}
    assert "scale 90-100" in charts.render_heatmap(data)


def test_every_below_axis_point_keeps_its_score_label():
    data = _data(25)
    for r in data["rows"][-3:]:
        r["score"] = 10.0
        r["speed_score"] = 50.0
    svg = charts.render_scatter(data)
    assert svg.count("(10)") == 3


def test_below_axis_labels_stay_inside_the_chart():
    import re

    data = _data(25)
    for r in data["rows"][-5:]:
        r["score"] = 10.0
        r["speed_score"] = 50.0
    svg = charts.render_scatter(data)
    assert svg.count('class="o"') == 5
    ys = [float(y) for y in re.findall(r'<text class="l" x="[\d.]+" y="([\d.]+)"', svg)]
    assert ys and max(ys) < 480 - 48
