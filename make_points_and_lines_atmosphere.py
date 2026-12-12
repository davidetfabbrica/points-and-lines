
#!/usr/bin/env python3
"""Atmospheric art-directed Points and Lines artwork."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


BASE = Path(__file__).resolve().parent

SOURCE = BASE / "points_and_lines_slop_source.csv"
EMBEDDINGS = BASE / "points_and_lines_slop_embeddings.npy"
COORDS = BASE / "points_and_lines_slop_spread_coordinates.csv"

HTML = BASE / "points_and_lines_artwork_atmosphere.html"
PNG = BASE / "points_and_lines_artwork_print_6000x3375.png"

PALETTE = {
    "claude_style_phrasing": "#78D6C6",
    "formulaic_contrasts": "#E7C58A",
    "consultancy_frameworks": "#BDA8E8",
    "dramatic_linkedin_style": "#D4E0DC",
}


def main():

    # Check that all required input files exist.
    for file_path in (SOURCE, EMBEDDINGS, COORDS):
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {file_path.name}"
            )

    print("Loading source data...")

    df = pd.read_csv(SOURCE).fillna("")
    embeddings = np.load(EMBEDDINGS).astype(np.float64)
    coordinates = pd.read_csv(COORDS)

    # Check that the three datasets correspond.
    if len(df) != len(embeddings) or len(df) != len(coordinates):
        raise ValueError(
            "Source, embedding and coordinate row counts do not match."
        )

    required_columns = {"category", "x", "y", "z"}

    if not required_columns.issubset(
        set(df.columns).union(set(coordinates.columns))
    ):
        raise ValueError("Required data columns are missing.")

    if not {"x", "y", "z"}.issubset(coordinates.columns):
        raise ValueError(
            "Coordinate file must contain x, y and z columns."
        )

    x = coordinates["x"].to_numpy()
    y = coordinates["y"].to_numpy()
    z = coordinates["z"].to_numpy()

    print(f"Loaded {len(df)} points.")

    # Normalise embeddings and calculate semantic similarities.
    print("Calculating semantic connections...")

    embeddings /= np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True),
        1e-12
    )

    similarity = embeddings @ embeddings.T
    np.fill_diagonal(similarity, -1)

    # Find the three nearest semantic neighbours for every point.
    nearest = np.argpartition(
        -similarity, kth=2, axis=1
    )[:, :3]

    edges = {}

    for i, neighbours in enumerate(nearest):
        for j in neighbours:
            a, b = sorted((i, int(j)))
            edges[(a, b)] = float(similarity[a, b])

    if not edges:
        raise ValueError("No semantic connections were generated.")

    # Divide connections into four similarity groups.
    q1, q2, q3 = np.quantile(
        list(edges.values()), [0.25, 0.5, 0.75]
    )

    fig = go.Figure()

    connection_groups = [
        (
            lambda weight: weight <= q1,
            "rgba(151,184,190,0.025)",
            0.35
        ),
        (
            lambda weight: q1 < weight <= q2,
            "rgba(119,181,166,0.065)",
            0.55
        ),
        (
            lambda weight: q2 < weight <= q3,
            "rgba(148,159,205,0.16)",
            0.85
        ),
        (
            lambda weight: weight > q3,
            "rgba(196,169,230,0.36)",
            1.2
        ),
    ]

    # Draw semantic connections.
    print("Drawing network connections...")

    for test, colour, width in connection_groups:

        xx, yy, zz = [], [], []

        for (i, j), weight in edges.items():

            if test(weight):
                xx.extend([x[i], x[j], None])
                yy.extend([y[i], y[j], None])
                zz.extend([z[i], z[j], None])

        if xx:
            fig.add_trace(
                go.Scatter3d(
                    x=xx,
                    y=yy,
                    z=zz,
                    mode="lines",
                    line=dict(
                        color=colour,
                        width=width
                    ),
                    hoverinfo="skip",
                    showlegend=False
                )
            )

    # Draw points in their original category colours.
    print("Drawing points...")

    categories = df["category"].astype(str)

    for category in sorted(categories.unique()):

        mask = (categories == category).to_numpy()
        colour = PALETTE.get(category, "#D4E0DC")

        # Three layers create the luminous particle effect.
        for size, opacity in (
            (10, 0.035),
            (5.5, 0.14),
            (2, 0.92)
        ):

            fig.add_trace(
                go.Scatter3d(
                    x=x[mask],
                    y=y[mask],
                    z=z[mask],
                    mode="markers",
                    marker=dict(
                        size=size,
                        color=colour,
                        opacity=opacity
                    ),
                    hoverinfo="skip",
                    showlegend=False
                )
            )

    # Set the camera, remove axes and hide the Plotly interface.
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,

        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            aspectmode="data",

            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),

            camera=dict(
                eye=dict(x=1.55, y=1.65, z=1.15),
                up=dict(x=0, y=0, z=1)
            )
        )
    )

    # Generate the interactive HTML.
    print("Building interactive artwork...")

    html = fig.to_html(
        full_html=True,
        include_plotlyjs=True,
        config={
            "displayModeBar": False,
            "responsive": True,
            "scrollZoom": True
        }
    )

    # Atmospheric background styling.
    style = """
<style>
html,body{
  width:100%;
  height:100%;
  margin:0;
  padding:0;
  overflow:hidden;
  background:
    radial-gradient(ellipse at 48% 43%,rgba(38,76,116,.42) 0%,rgba(19,43,72,.24) 31%,transparent 68%),
    radial-gradient(ellipse at 18% 78%,rgba(24,52,83,.22) 0%,transparent 43%),
    radial-gradient(ellipse at 82% 19%,rgba(49,57,91,.17) 0%,transparent 46%),
    radial-gradient(ellipse at 54% 54%,rgba(9,18,34,.05) 0%,rgba(1,4,11,.42) 78%),
    linear-gradient(145deg,#14253d 0%,#0a172a 43%,#030711 100%);
}

body:before{
  content:"";
  position:fixed;
  inset:0;
  pointer-events:none;
  z-index:0;
  background:
    radial-gradient(circle at 7% 16%,rgba(205,221,238,.34) 0 1px,transparent 1.6px),
    radial-gradient(circle at 19% 73%,rgba(160,195,224,.25) 0 1px,transparent 1.7px),
    radial-gradient(circle at 31% 29%,rgba(205,221,238,.23) 0 1px,transparent 1.6px),
    radial-gradient(circle at 43% 86%,rgba(160,195,224,.20) 0 1px,transparent 1.7px),
    radial-gradient(circle at 58% 12%,rgba(205,221,238,.25) 0 1px,transparent 1.6px),
    radial-gradient(circle at 71% 68%,rgba(160,195,224,.22) 0 1px,transparent 1.7px),
    radial-gradient(circle at 86% 37%,rgba(205,221,238,.28) 0 1px,transparent 1.6px),
    radial-gradient(circle at 94% 88%,rgba(160,195,224,.19) 0 1px,transparent 1.7px),
    radial-gradient(ellipse at 50% 50%,rgba(113,150,190,.075),transparent 66%);
  opacity:.72;
}

.plot-container,
.svg-container,
.main-svg{
  background:transparent!important;
}

.plotly-graph-div{
  width:100vw!important;
  height:100vh!important;
  position:relative;
  z-index:1;
}
</style>
"""

    html = html.replace("</head>", style + "</head>")

    html = html.replace(
        "<body>",
        '<body style="width:100vw;height:100vh;">'
    )

    # Save HTML before attempting PNG export.
    HTML.write_text(html, encoding="utf-8")

    print(f"Created interactive artwork: {HTML.name}")
    print(f"Points: {len(df)}")
    print(f"Connections: {len(edges)}")
    print("No title, legend, axes, toolbar or hover tooltips.")

    # Attempt high-resolution PNG export separately.
    print("Attempting high-resolution PNG export...")

    try:

        fig.write_image(
            str(PNG),
            width=6000,
            height=3375,
            scale=1
        )

        print(f"Created high-resolution still: {PNG.name}")

    except Exception as exc:

        print("PNG export unavailable.")
        print("The interactive HTML has still been created.")
        print("Renderer detail:", str(exc)[:500])


if __name__ == "__main__":
    main()
