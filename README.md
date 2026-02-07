# GPT-style Transformer on Wine Reviews

Decoder-only Transformer (GPT-style) trained on the [Wine Reviews](https://www.kaggle.com/datasets/zynicide/wine-reviews) dataset. Built with TensorFlow/Keras; runs on CPU or Apple Silicon (no CUDA required).

**Repository:** [github.com/kaviasok/gpt-variation-winedataset](https://github.com/kaviasok/gpt-variation-winedataset)

## Features

- **Data pipeline:** Load, clean, tokenize, and build fixed-length sequences from wine review text.
- **GPT model:** Small decoder-only Transformer with token + position embeddings, multi-head attention, and feed-forward blocks.
- **Training:** Adam optimizer, sparse categorical crossentropy; model saved in Keras native format (`.keras`).
- **Text generation:** Temperature sampling with comparison at 0.2, 0.5, 0.75, 1.0, and 1.5; three example prompts with clear input/output and logging.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt ipykernel
```

Register the venv as a Jupyter kernel:

```bash
source venv/bin/activate
python -m ipykernel install --user --name gpt-wine --display-name "gpt-wine"
```

Then select the **gpt-wine** kernel in Cursor/Jupyter for the notebooks.

Optional (Apple M1/M2/M3 GPU):

```bash
pip install tensorflow-metal
```

## Data

Download [Wine Reviews](https://www.kaggle.com/datasets/zynicide/wine-reviews) and place `winemag-data_first150k.csv` in the project root. The pipeline uses the review text column to build training sequences.

## Run order

Run the notebooks in order:

| # | Notebook | Description |
|---|----------|-------------|
| 1 | **01_data_processing.ipynb** | Load CSV, clean text, build vectorizer and sequences; writes `artifacts/config.json`, `artifacts/sequences.npz`, `artifacts/vectorizer.keras` |
| 2 | **02_token_position_embedding.ipynb** | `TokenAndPositionEmbedding` layer |
| 3 | **03_gpt_model.ipynb** | GPT model definition (transformer blocks, embeddings) |
| 4 | **04_train_gpt.ipynb** | Load artifacts, compile (Adam, SparseCategoricalCrossentropy), train, save `artifacts/gpt_model.keras` |
| 5 | **05_text_generation.ipynb** | Load model and vectorizer; 3 example prompts with input/output; temperature comparison at 0.2, 0.5, 0.75, 1.0, 1.5 |

## Project layout

```
├── 01_data_processing.ipynb
├── 02_token_position_embedding.ipynb
├── 03_gpt_model.ipynb
├── 04_train_gpt.ipynb
├── 05_text_generation.ipynb
├── artifacts/              # created by 01 and 04 (config, sequences, vectorizer, model)
├── requirements.txt
├── winemag-data_first150k.csv   # you provide
└── README.md
```

## License

Use and adapt as you like. Data is from the Wine Reviews dataset on Kaggle; respect its terms if you redistribute.
