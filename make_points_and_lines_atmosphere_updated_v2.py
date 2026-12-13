#!/usr/bin/env python3
"""
Points and Lines — presentation wrapper and artwork generator.

Run from ~/SecondMatter:
    source .venv/bin/activate
    python make_points_and_lines_atmosphere_updated.py

Required files:
    points_and_lines_slop_source.csv
    points_and_lines_slop_embeddings.npy
    points_and_lines_slop_spread_coordinates.csv
    koi-logo.svg

The script rebuilds the three-neighbour semantic network from the original
embeddings and writes:
    points_and_lines_artwork_atmosphere.html

Edit the settings below to change the page text, fonts, logo size, or
background image. The network coordinates, neighbour rule and category
palette are kept as in the existing artwork.
"""

from pathlib import Path
from html import escape
import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# EDITABLE PAGE SETTINGS
# ---------------------------------------------------------------------------

PAGE_HEADING = "012 :: XMAS // 26"
INTRODUCTION = "Machine Kintsugi :: Machine Mottainai"
ADDITIONAL_TEXT = "www.dkoi.design"

# Google Fonts URL. Replace the family in this URL if you want another font.
GOOGLE_FONTS_URL = (
    "https://fonts.googleapis.com/css2?"
   "family=Roboto+Mono:wght@300;400;500;600&family=Lora:wght@400;500;600&display=swap"
)
HEADING_FONT = "'Roboto Mono', sans-serif"
BODY_FONT = "'Roboto Mono', sans-serif"

LOGO_FILE = "koi-logo.svg"
LOGO_WIDTH = 1048  # pixels

# Leave as "none" to use only the built-in atmospheric gradients.
# Example: "url('background.jpg')"
BACKGROUND_IMAGE = "none"

# Page layout
HEADER_TOP = 30
HEADER_LEFT = 36
TEXT_MAX_WIDTH = 620

# Output
HTML_OUTPUT = "points_and_lines_artwork_atmosphere.html"

# Network settings — keep these unchanged to preserve the existing network.
NEIGHBOURS_PER_POINT = 3

# Existing category palette
CATEGORY_COLOURS = {
    "claude_style_phrasing": "#78D6C6",
    "formulaic_contrasts": "#E7C58A",
    "consultancy_frameworks": "#BDA8E8",
    "dramatic_linkedin_style": "#D4E0DC",
}

# Existing edge-strength styling
EDGE_STYLES = [
    ("Weak", "rgba(185,195,210,0.025)", 0.35),
    ("Moderate", "rgba(105,175,155,0.065)", 0.55),
    ("Strong", "rgba(90,155,235,0.20)", 0.90),
    ("Very strong", "rgba(190,135,245,0.48)", 1.50),
]


# ---------------------------------------------------------------------------
# FILES AND DATA
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = BASE_DIR / "points_and_lines_slop_source.csv"
EMBEDDINGS_FILE = BASE_DIR / "points_and_lines_slop_embeddings.npy"
COORDINATES_FILE = BASE_DIR / "points_and_lines_slop_spread_coordinates.csv"
LOGO_PATH = BASE_DIR / LOGO_FILE
OUTPUT_PATH = BASE_DIR / HTML_OUTPUT


def load_data():
    for path in (SOURCE_FILE, EMBEDDINGS_FILE, COORDINATES_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path.name}\n"
                "Put this script in the same folder as the three data files."
            )

    source = pd.read_csv(SOURCE_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)
    coordinates = pd.read_csv(COORDINATES_FILE)

    if len(source) != len(embeddings) or len(source) != len(coordinates):
        raise ValueError(
            "The source CSV, embeddings and coordinate CSV do not contain "
            "the same number of rows. Check that they belong to the same run."
        )

    required_coordinates = {"x", "y", "z"}
    if not required_coordinates.issubset(coordinates.columns):
        raise ValueError(
            "The coordinate CSV must contain x, y and z columns. "
            f"Found: {', '.join(coordinates.columns)}"
        )

    if "category" not in source.columns:
        raise ValueError("The source CSV must contain a 'category' column.")

    return source, embeddings, coordinates


def build_edges(embeddings):
    """Build an undirected graph from each point's three nearest neighbours."""
    vectors = np.asarray(embeddings, dtype=np.float64)

    if not np.isfinite(vectors).all():
        raise ValueError(
            "The embeddings contain NaN or infinite values. "
            "Please check points_and_lines_slop_embeddings.npy."
        )

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError(
            "At least one embedding has a zero or invalid length. "
            "Please check the embeddings file."
        )

    # Normalise before the dot product; this is cosine similarity.
    vectors /= norms
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -1.0)

    count = len(vectors)
    edge_similarity = {}

    for i in range(count):
        nearest = np.argpartition(
            similarity[i], -min(NEIGHBOURS_PER_POINT, count - 1)
        )[-min(NEIGHBOURS_PER_POINT, count - 1):]

        for j in nearest:
            j = int(j)
            a, b = sorted((i, j))
            score = float(similarity[i, j])
            edge_similarity[(a, b)] = max(
                score, edge_similarity.get((a, b), -1.0)
            )

    edges = [(a, b, score) for (a, b), score in edge_similarity.items()]
    if not edges:
        return [[] for _ in EDGE_STYLES]

    scores = np.array([edge[2] for edge in edges])
    q1, q2, q3 = np.quantile(scores, [0.25, 0.50, 0.75])

    groups = [[] for _ in EDGE_STYLES]
    for a, b, score in edges:
        if score <= q1:
            group = 0
        elif score <= q2:
            group = 1
        elif score <= q3:
            group = 2
        else:
            group = 3
        groups[group].append((a, b))

    return groups


def make_figure(source, embeddings, coordinates):
    x = coordinates["x"].to_numpy()
    y = coordinates["y"].to_numpy()
    z = coordinates["z"].to_numpy()

    edge_groups = build_edges(embeddings)
    traces = []

    # Draw each edge-strength group as one trace to keep the HTML compact.
    for group, (label, colour, width) in zip(edge_groups, EDGE_STYLES):
        if not group:
            continue
        ex, ey, ez = [], [], []
        for a, b in group:
            ex.extend((x[a], x[b], None))
            ey.extend((y[a], y[b], None))
            ez.extend((z[a], z[b], None))

        traces.append(
            go.Scatter3d(
                x=ex,
                y=ey,
                z=ez,
                mode="lines",
                line=dict(color=colour, width=width),
                hoverinfo="skip",
                showlegend=False,
                name=label,
            )
        )

    categories = source["category"].fillna("other").astype(str)
    for category in categories.unique():
        indices = np.flatnonzero(categories.to_numpy() == category)
        colour = CATEGORY_COLOURS.get(category, "#D4E0DC")

        # Soft outer halo
        traces.append(
            go.Scatter3d(
                x=x[indices],
                y=y[indices],
                z=z[indices],
                mode="markers",
                marker=dict(
                    size=8,
                    color=colour,
                    opacity=0.075,
                    line=dict(width=0),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Mid glow
        traces.append(
            go.Scatter3d(
                x=x[indices],
                y=y[indices],
                z=z[indices],
                mode="markers",
                marker=dict(
                    size=3.8,
                    color=colour,
                    opacity=0.32,
                    line=dict(width=0),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Point core
        traces.append(
            go.Scatter3d(
                x=x[indices],
                y=y[indices],
                z=z[indices],
                mode="markers",
                marker=dict(
                    size=1.65,
                    color=colour,
                    opacity=0.92,
                    line=dict(width=0),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        autosize=True,
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, showbackground=False, showgrid=False, zeroline=False),
            yaxis=dict(visible=False, showbackground=False, showgrid=False, zeroline=False),
            zaxis=dict(visible=False, showbackground=False, showgrid=False, zeroline=False),
            aspectmode="data",
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
        ),
        dragmode="orbit",
        uirevision="points-and-lines-stable",
    )
    return fig


def make_page_overlay():
    heading = escape(PAGE_HEADING)
    intro = escape(INTRODUCTION)
    additional = escape(ADDITIONAL_TEXT)

    text_parts = []
    if heading:
        text_parts.append(f'<h1 class="page-heading">{heading}</h1>')
    if intro:
        text_parts.append(f'<p class="intro">{intro}</p>')
    if additional:
        text_parts.append(f'<div class="additional-text">{additional}</div>')

    logo_html = ""
    logo_candidates = [
        LOGO_PATH,
        Path.cwd() / LOGO_FILE,
    ]
    logo_file = next((candidate for candidate in logo_candidates if candidate.is_file()), None)

    if logo_file:
        svg_bytes = logo_file.read_bytes()
        svg_base64 = base64.b64encode(svg_bytes).decode("ascii")
        logo_html = (
            f'<img class="koi-logo" src="data:image/svg+xml;base64,{svg_base64}" '
            f'alt="Kói" />'
        )
        print(f"Logo embedded from: {logo_file}")
    else:
        print(
            f"Note: {LOGO_FILE} was not found in the script folder "
            "or current working folder. Copy it into SecondMatter to show it."
        )

    content_html = "\n".join(text_parts)

    return f"""
<style>
@import url('{GOOGLE_FONTS_URL}');

:root {{
  --heading-font: {HEADING_FONT};
  --body-font: {BODY_FONT};
  --logo-width: {LOGO_WIDTH}px;
  --background-image: {BACKGROUND_IMAGE};
}}

html, body {{
  margin: 0 !important;
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: #020713;
}}

body {{
  font-family: var(--body-font);
  color: rgba(235, 242, 248, 0.92);
}}

#points-lines-atmosphere {{
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  background:
    var(--background-image),
    radial-gradient(ellipse at 48% 45%,
      rgba(21, 48, 78, 0.48) 0%,
      rgba(7, 20, 39, 0.50) 42%,
      rgba(2, 7, 19, 0.98) 100%),
    linear-gradient(145deg, #07172c 0%, #030b1b 48%, #01040d 100%);
  background-size: cover, cover, cover;
  background-position: center, center, center;
}}

#points-lines-atmosphere::before {{
  content: "";
  position: absolute;
  inset: 0;
  opacity: 0.80;
  background-image:
    radial-gradient(1px 1px at 12% 18%, rgba(210,230,255,.60) 50%, transparent 100%),
    radial-gradient(1px 1px at 78% 22%, rgba(190,220,255,.45) 50%, transparent 100%),
    radial-gradient(1px 1px at 34% 76%, rgba(210,230,255,.40) 50%, transparent 100%),
    radial-gradient(1px 1px at 89% 71%, rgba(190,220,255,.42) 50%, transparent 100%),
    radial-gradient(1px 1px at 61% 91%, rgba(210,230,255,.35) 50%, transparent 100%);
  background-size: 410px 360px, 530px 460px, 470px 390px, 590px 500px, 630px 540px;
}}

#points-lines-atmosphere::after {{
  content: "";
  position: absolute;
  inset: 0;
  background: radial-gradient(ellipse at center,
    transparent 38%, rgba(0, 3, 12, 0.40) 100%);
}}

#page-header {{
  position: fixed;
  z-index: 20;
  top: 250px;
  left: 60px;
  max-width: min(620px, calc(100vw - 72px));
  pointer-events: none;
}}

.koi-logo {{
  position: fixed;
  top: 60px;
  left: 60px;
  display: block;
  width: 250px;
  height: auto;
  max-height: none;
  object-fit: contain;
  object-position: left top;
  margin: 0;
}}

.page-heading {{
  margin: 0 0 12px 0;
  font-family: var(--heading-font);
  font-size: clamp(17px, 3vw, 30px);
  line-height: 1.12;
  font-weight: 400;
  letter-spacing: -0.035em;
  color: rgba(245, 248, 252, 0.96);
}}

.intro, .additional-text {{
  margin: 0 0 24px 0;
  }}
  .additional-text {{
  margin: 24px 0 12px 0;
  font-family: 'Lora', serif;
  font-size: 14px;
  line-height: 1.55;
  font-weight: 300;
  letter-spacing: 0.005em;
  color: rgba(222, 232, 244, 0.78);
}}

#page-header:empty {{ display: none; }}

#points-lines-plot {{
  position: fixed !important;
  inset: 0 !important;
  z-index: 2;
  width: 100vw !important;
  height: 100vh !important;
}}

#points-lines-plot .plotly,
#points-lines-plot .plot-container,
#points-lines-plot .svg-container {{
  width: 100% !important;
  height: 100% !important;
}}

@media (max-width: 600px) {{
  #page-header {{
  position: absolute;
  top: 20px;
  left: 20px;
  right: 20px;
  max-width: none;
  padding-top: 115px;
}}

 #page-header {{
    background: linear-gradient(
      to bottom,
      rgba(2, 7, 19, 0) 0%,
      rgba(2, 7, 19, 0.98) 75%,
      rgba(2, 7, 19, 0) 100%
    );
  }}

.koi-logo {{
  position: absolute;
  top: 0;
  left: 0;
  width: 160px;
  height: auto;
  max-height: none;
  margin: 0;
}}

  #points-lines-plot {{
   position: fixed !important;
  top: 0 !important;
  left: 0 !important;
  width: 100vw !important;
  height: 100vh !important;
  }}

  .page-heading {{
    font-size: 24px;
  }}

  .intro, .additional-text {{
    font-size: 13px;
    max-width: 90vw;
  }}
}}
</style>
<div id="points-lines-atmosphere"></div>
<div id="page-header">
  {logo_html}
  {content_html}
</div>
"""


def main():
    source, embeddings, coordinates = load_data()
    figure = make_figure(source, embeddings, coordinates)

    html_doc = figure.to_html(
        full_html=True,
        include_plotlyjs=True,
        config={
            "displayModeBar": False,
            "scrollZoom": True,
            "responsive": True,
            "doubleClick": "reset",
        },
        div_id="points-lines-plot",
    )

    overlay = make_page_overlay()
    style_start = overlay.find("<style>")
    style_end = overlay.find("</style>", style_start) + len("</style>")
    style_block = overlay[style_start:style_end]
    body_markup = overlay[style_end:]

    html_doc = html_doc.replace("</head>", style_block + "\n</head>", 1)
    html_doc = html_doc.replace("<body>", "<body>\n" + body_markup, 1)
    pinch_script = """
<script>
(function () {
    const plot = document.getElementById('points-lines-plot');
    if (!plot) return;

    let startDistance = null;
    let startEye = null;

    function distance(touches) {
        const dx = touches[0].clientX - touches[1].clientX;
        const dy = touches[0].clientY - touches[1].clientY;
        return Math.hypot(dx, dy);
    }

    plot.addEventListener('touchstart', function(e) {
        if (e.touches.length === 2) {
            startDistance = distance(e.touches);
            const eye = plot._fullLayout.scene.camera.eye;
            startEye = {x: eye.x, y: eye.y, z: eye.z};
        }
    }, {passive: true});

    plot.addEventListener('touchmove', function(e) {
        if (e.touches.length !== 2 || !startDistance || !startEye) return;

        const newDistance = distance(e.touches);
        const scale = startDistance / newDistance;

        Plotly.relayout(plot, {
            'scene.camera.eye': {
                x: startEye.x * scale,
                y: startEye.y * scale,
                z: startEye.z * scale
            }
        });
    }, {passive: true});

    plot.addEventListener('touchend', function(e) {
        if (e.touches.length < 2) {
            startDistance = null;
            startEye = null;
        }
    });
})();
</script>
"""
    html_doc = html_doc.replace("</body>", pinch_script + "\n</body>", 1)
    OUTPUT_PATH.write_text(html_doc, encoding="utf-8")

    edge_count = sum(len(group) for group in build_edges(embeddings))
    print(f"Created: {OUTPUT_PATH}")
    print(f"Points: {len(source):,}")
    print(f"Undirected semantic links: {edge_count:,}")
    print("The logo is embedded in the HTML when found. Google Fonts require an internet connection.")


if __name__ == "__main__":
    main()
