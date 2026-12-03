# NewsScope AI — News Article & Document Classification Web App

Full-stack NLP classification web application built with **FastAPI**, **scikit-learn**, and **React (Vite)** around the news dataset and notebook in [`News-Article-Classification-NLP/`](News-Article-Classification-NLP/).

Submit raw news context, **PDF**, or **Word (`.docx`) / `.txt` / `.md`** documents to automatically predict the **news category**, generate an **extractive headline**, inspect **confidence scores across all 10 categories**, and compare how all 3 ML models evaluated the input.

---

## Live Deployment

- **Web App (Vercel):** https://news-article-classification-nlp.vercel.app/
- **Backend API (Render):** https://news-article-classification-nlp-5svw.onrender.com/
- **Interactive API Docs (Swagger):** https://news-article-classification-nlp-5svw.onrender.com/docs
- **Health Check:** https://news-article-classification-nlp-5svw.onrender.com/api/health

> **Note:** The backend runs on Render's free tier and may take ~30–50 seconds to wake up on the first request after inactivity.

---

## Key Features

- **Multi-Format Input Pipeline**
  - **Text Input:** Accepts raw news context / article content with one-click sample presets.
  - **PDF Upload (`.pdf`):** Multi-page text extraction via `pypdf` with page count reporting and clear error handling for encrypted or scanned/blank PDFs.
  - **Word & Text Upload (`.docx`, `.txt`, `.md`):** Extracts paragraphs and table cells via `python-docx` (up to 10 MB; rejects legacy binary `.doc` with guidance).
- **Automated Multi-Model Evaluation & Selection**
  - Preprocesses text identically to the training notebook (lowercasing, regex punctuation cleanup, NLTK English stopword removal, and `WordNetLemmatizer`) and vectorizes with `TfidfVectorizer(max_features=10000)`.
  - Evaluates every input across **all 3 trained classifiers** simultaneously and selects the highest-confidence prediction (breaking ties by benchmark test accuracy), displaying each model's benchmark accuracy, input prediction, confidence, and the selection rationale.
- **80% Confidence Threshold Advisory**
  - Predictions below **80%** confidence trigger a recommendation prompting the user to supply fuller news context for more reliable classification.
- **Extractive Headline Prediction & Explainability**
  - Generates a formatted headline directly from the input context using boilerplate filtering, TF-IDF sentence salience, keyword overlap, and lead-position weighting (`backend/ml/headline.py`).
  - Displays top contributing TF-IDF keywords, an extracted text preview, and clickable in-session classification history.

---

## Supported Categories (10)

`BUSINESS` · `ENTERTAINMENT` · `FOOD & DRINK` · `PARENTING` · `POLITICS` · `SPORTS` · `STYLE & BEAUTY` · `TRAVEL` · `WELLNESS` · `WORLD NEWS`

---

## Model Benchmarks

Trained on `News-Article-Classification-NLP/data_news.csv` (**47,332** non-null articles; **37,865** train / **9,467** stratified test split):

| Model | Test Accuracy | Macro F1 | Weighted F1 |
| --- | :---: | :---: | :---: |
| **Linear SVM (Calibrated)** (`linear_svm`) | **81.85%** | 0.8175 | 0.8180 |
| **Logistic Regression** (`logistic_regression`) | 81.34% | 0.8126 | 0.8131 |
| **Multinomial Naive Bayes** (`naive_bayes`) | 80.03% | 0.7990 | 0.7999 |

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Service summary and doc/health links |
| `GET` | `/api/health` | Service status, supported file extensions, categories, and model metadata |
| `POST` | `/api/predict/text` | Classify JSON `{ "text": "..." }` (optional `"headline"` & `"model_id"`) |
| `POST` | `/api/predict/file` | Extract and classify uploaded `.pdf`, `.docx`, `.txt`, or `.md` (`multipart/form-data`) |

---

## Project Structure

```text
├── News-Article-Classification-NLP/   # Original EDA/training notebook & data_news.csv
├── backend/
│   ├── main.py                        # FastAPI app, CORS setup, and REST endpoints
│   ├── extractors.py                  # PDF, DOCX, TXT, and text normalization extractors
│   ├── requirements.txt               # Pinned Python dependencies
│   ├── ml/
│   │   ├── preprocess.py              # NLTK corpus setup & TextPreprocessor
│   │   ├── train.py                   # Model training & joblib serialization script
│   │   ├── headline.py                # Extractive headline generator
│   │   └── predictor.py               # Multi-model inference, threshold check & rationale
│   ├── artifacts/                     # Pre-trained news_classifier.joblib & model_metrics.json
│   └── tests/test_pipeline.py         # Pytest unit & API integration tests (12 tests)
├── frontend/
│   ├── src/                           # React UI (App.jsx, api.js, index.css, main.jsx)
│   ├── vercel.json                    # Vercel SPA rewrite rules
│   └── .env.example                   # Frontend API URL template
├── render.yaml                        # Render Blueprint configuration
├── requirements.txt                   # Root requirements pointing to backend/requirements.txt
└── README.md
```

---

## Running Locally

### 1. Backend (FastAPI)
From the repository root:
```powershell
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```
API docs are available at `http://127.0.0.1:8000/docs`.

*(Optional) Retrain and regenerate `backend/artifacts/news_classifier.joblib`:*
```powershell
python -m backend.ml.train
```

### 2. Frontend (React + Vite)
In a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (Vite proxies `/api/*` requests to `http://127.0.0.1:8000`).

### 3. Run Tests
```powershell
pytest backend/tests -v
```

---

## Deployment Architecture (Render + Vercel)

- **Backend on Render:** Uses `render.yaml` (`PYTHON_VERSION=3.12.8`, build command installs `requirements.txt` and downloads NLTK corpora, start command runs `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, health check at `/api/health`). `DEFAULT_CORS_ORIGINS` in `backend/main.py` allows `https://news-article-classification-nlp.vercel.app` and `https://*.vercel.app` by default.
- **Frontend on Vercel:** Root directory set to `frontend`, built with `npm run build` (`dist/`). Uses `VITE_API_BASE_URL` when configured and falls back to `https://news-article-classification-nlp-5svw.onrender.com` in production builds.
