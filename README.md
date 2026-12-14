# Points and Lines // 点と線

![Points and Lines](images/points-and-lines-preview.png)

**Points and Lines** **(点と線)** is a generative visual artwork exploring patterns and relationships in contemporary digital language.

The application processes a collection of text using a language embedding model, converting each text into a numerical representation. These representations are then reduced to three-dimensional coordinates and plotted as an interactive network.

Each point represents a text sample. Lines connect semantically similar points, creating a visual structure in which clusters and connections emerge from the language itself.

The result is a visual interpretation of linguistic patterns, presented as an interactive, three-dimensional artwork.

Interactive version running at: https://huggingface.co/spaces/dk01t4un4/points-and-lines 

## Technology stack

- **Python** : data processing and application logic.
- **Sentence Transformers** : text embeddings using `all-MiniLM-L6-v2`.
- **Hugging Face** : model hosting and distribution.
- **NumPy** : numerical processing and vector similarity calculations.
- **UMAP** : dimensionality reduction from 384 dimensions to three-dimensional coordinates.
- **Plotly** : interactive 3D network visualisation.
- **HTML, CSS and JavaScript** : presentation, layout and interaction.

## Running locally

The project uses Python and a virtual environment.

## Project

An exploration of computational art, language, geometry and the visual possibilities of transforming text into space.
