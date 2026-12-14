# Regesten search (deploy version)

Streamlit app for the Regesten similarity search. This folder holds only what the app needs
at runtime: no training scripts, raw data or reports.

The fine-tuned embedding model (1.1 GB) is **not** in this repo. It is downloaded from the
Hugging Face Hub repo set in `config.py` (`MODEL_REPO`) the first time the app starts.

## Run locally (Python 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
## Streamlit Community Cloud

- Main file: `app.py`, Python version: 3.12 (Advanced settings)
- Memory: the model plus the spaCy model need roughly 3 GB at their peak, about the limit of
  Community Cloud. Searching by ID does not load spaCy; free-text search with the
  name/place check does.
