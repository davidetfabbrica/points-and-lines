import numpy as np
import pandas as pd
import umap
import plotly.graph_objects as go
import plotly.express as px

SOURCE_CSV = "points_and_lines_slop_source.csv"
EMBEDDINGS_FILE = "points_and_lines_slop_embeddings.npy"
OUTPUT_COORDS = "points_and_lines_slop_spread_coordinates.csv"
OUTPUT_HTML = "points_and_lines_slop_network_spread.html"
NEIGHBOURS_PER_POINT = 3

print("Loading articles and embeddings...")
df = pd.read_csv(SOURCE_CSV, encoding="utf-8-sig", low_memory=False)
embeddings = np.load(EMBEDDINGS_FILE)
if len(df) != len(embeddings):
    raise ValueError(f"Record count mismatch: source={len(df)}, embeddings={len(embeddings)}")

print("Recalculating 3D positions with more space between points...")
reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.4,
                    spread=1.5, metric="cosine", random_state=42)
xyz = reducer.fit_transform(embeddings)

coords = df.copy()
coords["x"], coords["y"], coords["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
coords.to_csv(OUTPUT_COORDS, index=False, encoding="utf-8-sig")

print("Calculating semantic neighbours...")
vectors = embeddings.astype(np.float64)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
similarity = vectors @ vectors.T
np.fill_diagonal(similarity, -1.0)
nearest = np.argpartition(similarity, -NEIGHBOURS_PER_POINT, axis=1)[:, -NEIGHBOURS_PER_POINT:]

edges = {}
for i in range(len(df)):
    for j in nearest[i]:
        a, b = sorted((int(i), int(j)))
        if a != b:
            edges[(a, b)] = float(similarity[a, b])
edge_items = list(edges.items())
scores = np.array([score for _, score in edge_items])
q1, q2, q3 = np.quantile(scores, [0.25, 0.50, 0.75])

styles = [
    ("Weaker connections", "rgba(185,195,210,0.025)", 0.35, lambda s: s <= q1),
    ("Moderate connections", "rgba(105,175,155,0.065)", 0.55, lambda s: q1 < s <= q2),
    ("Strong connections", "rgba(90,155,235,0.20)", 0.9, lambda s: q2 < s <= q3),
    ("Very strong connections", "rgba(190,135,245,0.48)", 1.5, lambda s: s > q3),
]
fig = go.Figure()
for label, color, width, condition in styles:
    selected = [(edge, score) for edge, score in edge_items if condition(score)]
    xs, ys, zs = [], [], []
    for (a, b), score in selected:
        xs.extend([xyz[a, 0], xyz[b, 0], None])
        ys.extend([xyz[a, 1], xyz[b, 1], None])
        zs.extend([xyz[a, 2], xyz[b, 2], None])
    if xs:
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
            line=dict(color=color, width=width), name=label, hoverinfo="skip"))

categories = (df["category"].fillna("uncategorised").astype(str)
              if "category" in df.columns else pd.Series(["Articles"] * len(df)))
palette = px.colors.qualitative.Dark24
category_colours = {c: palette[i % len(palette)] for i, c in enumerate(sorted(categories.unique()))}
titles = df["title"].fillna("").astype(str).to_numpy() if "title" in df.columns else np.array([""] * len(df))
sources = df["source"].fillna("").astype(str).to_numpy() if "source" in df.columns else np.array([""] * len(df))

for category in sorted(categories.unique()):
    mask = categories.to_numpy() == category
    indices = np.where(mask)[0]
    fig.add_trace(go.Scatter3d(x=xyz[mask, 0], y=xyz[mask, 1], z=xyz[mask, 2],
        mode="markers", name=category,
        marker=dict(size=3.2, color=category_colours[category], opacity=0.96),
        text=[f"<b>{titles[i]}</b><br>{sources[i]}<br>{category}" for i in indices],
        hovertemplate="%{text}<extra></extra>"))

fig.update_layout(title="Points and Lines — AI Slop: Spaced Semantic Network",
    template="plotly_dark", paper_bgcolor="#050609", plot_bgcolor="#050609",
    scene=dict(bgcolor="#050609", xaxis=dict(visible=False),
               yaxis=dict(visible=False), zaxis=dict(visible=False), aspectmode="data"),
    legend_title_text="Collection group / connection strength",
    margin=dict(l=0, r=0, t=45, b=0))
fig.write_html(OUTPUT_HTML, include_plotlyjs=True)

print("\\nFinished.")
print(f"Points: {len(df)}")
print(f"Unique undirected connections: {len(edge_items)}")
print("UMAP settings: min_dist=0.4, spread=1.5, n_neighbors=15")
print(f"Coordinates saved: {OUTPUT_COORDS}")
print(f"Network saved: {OUTPUT_HTML}")
