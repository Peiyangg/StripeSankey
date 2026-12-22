"""
What the supplementary-figure scripts of this example share: the consensus
clusters with their colours, and a static picture of a StripeSankey widget.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

import stripesankey as ss

HERE = Path(__file__).resolve().parent.parent          # example/microbiome
BASE = HERE / "stripesankey_output"
META = HERE / "data" / "metadata.csv"
FIGURES = HERE / "figures"


def consensus_labels() -> tuple[pd.Series, dict]:
    """(sample -> cluster id, {cluster id: colour}), ids as ``consensus.json`` has them.

    The colours are ``coherent_cluster_palette`` over the matrix the clusters
    were cut from, so they are the StripeSankey's: C1 the reddest, C8 the bluest.
    """
    run_info = ss.load_run_info(BASE)
    W = ss.load_W(BASE, run_info["k_list"])
    index = next(iter(W.values())).index
    labels = pd.Series(ss.load_consensus(BASE)["sample_to_cluster"],
                       name="cluster").astype(int)
    Q = ss.consensus_affinity({k: w.to_numpy(float) for k, w in W.items()})
    palette = ss.coherent_cluster_palette(Q, labels.reindex(index).to_numpy())
    return labels, palette


# ---- a widget as a PNG ------------------------------------------------------

# The page as the paper shows it: the notebook's font, a white ground, and no
# export buttons.
STATIC_CSS = """
#w { font-family: 'PT Sans', -apple-system, Helvetica, Arial, sans-serif; }
#w .__exp { display: none !important; }
#w svg { background: #ffffff !important; border: none !important; }
"""
RENDER = 'await _mod.default.render({ model, el: document.getElementById("w") });\n'
# A click on a cluster's leaf in the legend tree -- what a reader does to trace
# that cluster. If the leaf is missing, the picture says so instead.
CLICK = """{
  const leaf = [...document.querySelectorAll("g.__leftleaf")]
    .find(g => g.__data__ && +g.__data__.id === %(cluster)d);
  if (leaf) leaf.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  else document.body.insertAdjacentHTML("afterbegin",
    '<h1 style="color:red">no legend leaf for C%(cluster)d</h1>');
}
"""


def chrome() -> str:
    for c in (os.environ.get("CHROME"),
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("google-chrome"), shutil.which("chromium"),
              shutil.which("chromium-browser")):
        if c and Path(c).exists():
            return c
    raise SystemExit("the widget figures need Chrome or Chromium: set CHROME to its path")


def photograph(widget, html: Path, *, click_cluster: int | None = None,
               scale: int = 2) -> Path:
    """Save ``widget`` as a standalone page at ``html`` and a PNG beside it.

    ``click_cluster`` clicks that cluster's leaf in the legend first, so the
    picture shows it traced through every column. The page loads d3 from its
    CDN, so this needs a network connection.
    """
    ss.save_widget_html(widget, str(html))
    page = html.read_text(encoding="utf-8").replace("</style>", STATIC_CSS + "</style>", 1)
    if click_cluster is not None:
        if RENDER not in page:
            raise RuntimeError("save_widget_html's page has changed; update RENDER")
        page = page.replace(RENDER, RENDER + CLICK % {"cluster": click_cluster}, 1)
    html.write_text(page, encoding="utf-8")

    png = html.with_suffix(".png")
    png.unlink(missing_ok=True)
    run = subprocess.run(
        [chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
         f"--force-device-scale-factor={scale}",
         f"--window-size={widget.width},{widget.height}",
         "--virtual-time-budget=20000",          # let d3 load and the page draw
         f"--screenshot={png}", html.resolve().as_uri()],
        capture_output=True, text=True)
    if run.returncode or not png.exists():
        raise SystemExit(f"Chrome could not photograph {html}:\n{run.stderr}")
    print(f"wrote {png}  ({widget.width * scale} x {widget.height * scale} px)")
    return png
