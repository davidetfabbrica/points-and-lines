import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import spaces

# Hugging Face ZeroGPU startup requirement; this function is not used by the app.
@spaces.GPU
def zerogpu_compatibility():
    return True


def inspect_csv(file_path):
    if not file_path:
        return "Please upload your cleaned CSV file.", None, None, None

    try:
        # Detect comma, semicolon or tab separators; handle UTF-8 BOM.
        df = pd.read_csv(
            file_path, sep=None, engine="python",
            encoding="utf-8-sig", dtype=str, keep_default_na=False
        )
    except Exception as exc:
        return f"Could not read the CSV file: {exc}", None, None, None

    if df.empty or len(df.columns) == 0:
        return "The CSV appears to be empty.", None, None, None

    lookup = {str(c).strip().lower(): c for c in df.columns}
    preferred = ["title", "description", "text", "headline", "summary"]
    text_columns = [lookup[n] for n in preferred if n in lookup]
    if not text_columns:
        text_columns = list(df.columns)

    text = df[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
    nonempty = text[text != ""]
    words = sum(len(value.split()) for value in nonempty)

    summary = (
        f"**Rows:** {len(df):,}  \n"
        f"**Non-empty text records:** {len(nonempty):,}  \n"
        f"**Words in selected columns:** {words:,}  \n"
        f"**Columns used:** {', '.join(map(str, text_columns))}  \n"
        f"**CSV columns found:** {', '.join(map(str, df.columns))}"
    )

    category = next(
        (c for c in df.columns if str(c).strip().lower() in ["category", "categories", "topic"]),
        None
    )
    chart = None
    if category is not None:
        counts = df[category].replace("", "Uncategorised").value_counts()
        fig, ax = plt.subplots(figsize=(9, max(3, 0.45 * len(counts))))
        counts.sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Number of records")
        ax.set_ylabel("")
        ax.set_title("Records by category")
        fig.tight_layout()
        chart = fig

    preview_names = ["title", "description", "category", "source"]
    preview_cols = [lookup[n] for n in preview_names if n in lookup]
    if not preview_cols:
        preview_cols = list(df.columns[:4])
    preview = df[preview_cols].head(12)
    sample = "\n\n".join(nonempty.head(5).tolist())
    return summary, chart, preview, sample


with gr.Blocks(title="Points and Lines") as demo:
    gr.Markdown("# Points and Lines")
    gr.Markdown("Inspect the collected text before numerical analysis and visualisation.")
    upload = gr.File(label="Upload the cleaned collection CSV", file_types=[".csv"], type="filepath")
    button = gr.Button("Inspect collection", variant="primary")
    summary_out = gr.Markdown()
    chart_out = gr.Plot(label="Category distribution")
    table_out = gr.Dataframe(label="Sample records", interactive=False)
    text_out = gr.Textbox(label="Text sample", lines=10, interactive=False)
    button.click(inspect_csv, inputs=upload, outputs=[summary_out, chart_out, table_out, text_out])

if __name__ == "__main__":
    demo.launch()
