"""Predictor names, titles, font and saving of the figures."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

INK = "#1A1A1A"
SHORT = {"Fibrin degradation products": "FDP"}
UNITS = {"Operation duration": "min", "Age": "years", "D-dimer": "mg/L", "Fibrin degradation products": "mg/L",
         "APTT": "s", "Albumin": "g/L", "Intraoperative blood loss": "mL", "Lactate dehydrogenase": "U/L",
         "Urea": "mmol/L", "Intraoperative fluid volume": "mL"}

installed = {f.name for f in font_manager.fontManager.ttflist}
plt.switch_backend("agg")
fonts = ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [f for f in fonts if f in installed]
plt.rcParams["axes.unicode_minus"] = False


def english(col, short=False):
    """Name of a predictor column without its prefix, e.g. 'lab:D-dimer' -> 'D-dimer'."""
    name = str(col).split(":", 1)[-1]
    return SHORT.get(name, name) if short else name


def english_unit(col):
    """Predictor name with its unit, for an axis."""
    name = english(col)
    return f"{name} ({UNITS[name]})" if name in UNITS else name


def title(fig, text, sub=None, size=11, sub_size=None):
    """Title centred above everything drawn, with an optional subtitle."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.get_tightbbox(renderer)
    w, h = fig.get_size_inches()
    x, y = (box.x0 + box.x1) / 2 / w, (box.y1 + 8 / 72) / h
    if sub:
        s = fig.text(x, y, sub, ha="center", va="bottom", fontsize=sub_size or size - 2, color="#444444")
        y = (s.get_window_extent(renderer).y1 / fig.dpi + 3 / 72) / h
    fig.suptitle(text, x=x, y=y, ha="center", va="bottom", fontsize=size, fontweight="bold", color=INK)


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {Path(path).name}", flush=True)
