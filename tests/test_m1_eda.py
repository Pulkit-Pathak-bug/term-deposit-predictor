import json

import pytest

from tests._scaffold import ROOT, setting

pytestmark = pytest.mark.m1


def _notebook():
    path = ROOT / setting("m1", "eda_notebook")
    assert path.exists(), f"{path} does not exist"
    return json.loads(path.read_text(encoding="utf-8"))


def test_notebook_has_been_run():
    cells = [c for c in _notebook()["cells"] if c["cell_type"] == "code"]
    executed = [c for c in cells if c.get("outputs")]
    assert len(executed) >= 8, "Run the notebook top to bottom and save it with outputs (need 8+ executed cells)"


def test_notebook_has_written_observations():
    cells = [c for c in _notebook()["cells"] if c["cell_type"] == "markdown"]
    words = sum(len("".join(c["source"]).split()) for c in cells)
    assert words >= 150, "Write what you SEE after each plot, in your own words (150+ words in total)"


def test_notebook_has_plots():
    nb = _notebook()
    images = 0
    for c in nb["cells"]:
        for out in c.get("outputs", []):
            if "image/png" in out.get("data", {}):
                images += 1
    assert images >= 5, "Need at least 5 plots saved in the notebook"
