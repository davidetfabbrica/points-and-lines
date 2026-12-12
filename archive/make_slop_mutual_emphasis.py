#!/usr/bin/env python3
"""
Create a mutual nearest-neighbour version of the Points and Lines AI-slop network.

Keeps every point, but draws an edge only when each article is among the
other article's three nearest neighbours in embedding space.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

BASE = Path(__file__).resolve().parent
SOURCE_CSV = BASE / "points_and_lines_slop_source.csv"
EMBEDDINGS_FILE = BASE / "points_and_lines_slop_embeddings.npy"
COORDS_CSV = BASE / "points_and_lines_slop_spread_coordinates.csv"
OUTPUT_HTML = BASE / "points_and_lines_slop_network_mutual_emphasis.html"

NEIGHBOURS = 3

CATEGORY_COLOURS = {
    "claude_style_phrasing": "#62c6d8",
    "formulaic_contrasts": "#e6ad55",
    "consultancy_frameworks": "#bd8be5",
    "dramatic_linkedin_style": "#ed7894",
}

def main():
    if not SOURCE_CSV.exists() or not EMBEDDINGS_FILE.exists() or not COORDS_CSV.exists():
        raise FileNotFoundError(
            "I need points_and_lines_slop_source.csv, "
            "points_and_lines_slop_embeddings.npy, and "
            "points_and_lines_slop_spread_coordinates.csv in this folder."
        )

    df = pd.read_csv(SOURCE_CSV).fillna("")
    coords = pd.read_csv(COORDS_CSV)
    embeddings = np.load(EMBEDDINGS_FILE).astype(np.float64)

    if len(df) != len(coords) or len(df) != len(embeddings):
        raise ValueError("The source, coordinate and embedding files have different row counts.")

    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarity = embeddings @ embeddings.T
    np.fill_diagonal(similarity, -1.0)

    # Each point selects its three closest neighbours.
    nearest = np.argpartition(-similarity, kth=NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]
    nearest_sets = [set(row.tolist()) for row in nearest]

    # Keep only reciprocal selections; store each undirected edge once.
    edges = []
    for i in range(len(df)):
        for j in nearest_sets[i]:
            if i < j and i in nearest_sets[j]:
                edges.append((i, j, float(similarity[i, j])))

    if edges:
        weights = np.array([e[2] for e in edges])
        q1, q2, q3 = np.quantile(weights, [0.25, 0.50, 0.75])
    else:
        q1 = q2 = q3 = 0.0

    # Push the strongest semantic links forward; let weaker links recede.
    styles = [
        ("Weaker", "rgba(185,195,210,0.008)", 0.25),
        ("Moderate", "rgba(105,175,155,0.025)", 0.4),
        ("Strong", "rgba(90,155,235,0.16)", 1.0),
        ("Very strong", "rgba(205,150,255,0.88)", 2.2),
    ]

    fig = go.Figure()

    buckets = [[] for _ in range(4)]
    for i, j, weight in edges:
        bucket = 0 if weight <= q1 else 1 if weight <= q2 else 2 if weight <= q3 else 3
        buckets[bucket].append((i, j))

    x = coords["x"].to_numpy()
    y = coords["y"].to_numpy()
    z = coords["z"].to_numpy()

    for bucket, (label, colour, width) in enumerate(styles):
        xs, ys, zs = [], [], []
        for i, j in buckets[bucket]:
            xs.extend([x[i], x[j], None])
            ys.extend([y[i], y[j], None])
            zs.extend([z[i], z[j], None])
        if xs:
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode="lines",
                line=dict(color=colour, width=width),
                name=f"{label} connections",
                hoverinfo="skip",
            ))

    categories = df["category"].astype(str)
    for category in sorted(categories.unique()):
        mask = categories == category
        colour = CATEGORY_COLOURS.get(category, "#d5d5d5")
        titles = df.loc[mask, "title"].astype(str)
        sources = df.loc[mask, "source"].astype(str)
        hover = [
            f"<b>{t}</b><br>{s}<br>{category}"
            for t, s in zip(titles, sources)
        ]
        fig.add_trace(go.Scatter3d(
            x=x[mask.to_numpy()],
            y=y[mask.to_numpy()],
            z=z[mask.to_numpy()],
            mode="markers",
            name=category.replace("_", " ").title(),
            marker=dict(size=3.2, color=colour, opacity=0.9),
            text=hover,
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(
        title="Points and Lines — Mutual network, strongest links emphasised",
        template="plotly_dark",
        paper_bgcolor="#05060a",
        plot_bgcolor="#05060a",
        margin=dict(l=0, r=0, t=45, b=0),
        legend=dict(font=dict(color="#cccccc")),
        scene=dict(
            bgcolor="#05060a",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
        ),
    )

    fig.write_html(OUTPUT_HTML, include_plotlyjs=True, full_html=True)
    print("Finished.")
    print(f"Points: {len(df)}")
    print(f"Mutual connections: {len(edges)}")
    print(f"Each point considered its {NEIGHBOURS} nearest neighbours.")
    print(f"Saved: {OUTPUT_HTML.name}")

if __name__ == "__main__":
    main()
