# Product Quality Inspection

NTI AI for Business — final project (Project 01).
A photo of a cast part goes in; the app says OK or Defective and sends the doubtful ones to a human inspector.

## Team

- Mohamed Elsayed Abdelsalam Ayad
- Ibrahim Mohamed Ibrahim Salem
- Yousef Maher Mahmoud Yousef

## Files

- `Product_Quality_Inspection.ipynb` — data, duplicate check, split, baseline CNN, MobileNetV2, metrics, error analysis, model export.
- `app.py` — the Streamlit app.
- `model.tflite` — produced by the last notebook cell (copy it next to `app.py`).
- `metrics.json` — test results, shown inside the app.
- `requirements.txt`, `runtime.txt` — what Streamlit Cloud installs.

## Run the notebook

1. Open the notebook in Colab or VS Code (Python 3.10+).
2. Run all cells. It downloads the dataset by itself (about 160 MB) the first time.
3. Training on a free Colab GPU takes about 15 minutes. On a CPU it is much slower.
4. The last cells write `model.tflite` and `metrics.json`, then pack them into `app_files.zip` and download it (inside Colab).

## Run the app locally

```
pip install -r requirements.txt
streamlit run app.py
```

Unzip `app_files.zip` and put `model.tflite` and `metrics.json` in the same folder as `app.py`.

## Deploy

1. Push the folder to a public GitHub repository (without `data/`).
2. Go to share.streamlit.io, sign in with GitHub, New app, pick the repository and `app.py`.
3. In Advanced settings set Python to 3.11 (`runtime.txt` asks for it) because `tflite-runtime` has no wheel for 3.12.
4. Deploy, then open the link from another device to check it works.

No API keys are needed for this project.

## Results

Test set: 1098 images the model never saw. Decision threshold 0.90.

| Model | Recall (defective) | Precision | F1 | Accuracy |
|---|---|---|---|---|
| CNN from scratch | 0.765 | 0.927 | 0.838 | 0.831 |
| MobileNetV2 (fine-tuned) | 0.970 | 1.000 | 0.985 | 0.983 |

MobileNetV2 catches 97% of the defective parts and never calls a good part defective.

## Note on the data

The folders that ship with the dataset put the same part in both train and test (59 defective and 100 ok parts overlap), so the notebook splits by part instead of trusting the folders.
