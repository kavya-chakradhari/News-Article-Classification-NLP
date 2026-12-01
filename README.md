# NewsScope AI — News Article & Document Classification Web App

Full-stack NLP classification web application built with **FastAPI**, **scikit-learn**, and **React (Vite)** around the dataset and pipeline in `News-Article-Classification-NLP/`.

## Features
- **Multi-Format Input:**
  - **Text Input:** News context / article content with quick sample presets.
  - **PDF Upload (`.pdf`):** Multi-page text extraction via `pypdf` with page count & text preview (detects encrypted or image-only PDFs).
  - **Word & Plain Text Upload (`.docx`, `.txt`, `.md`):** Extracts paragraphs and tables via `python-docx`.
- **Automated Multi-Model Pipeline (`backend/ml/`):**
  - Notebook-aligned preprocessing (lowercasing, regex cleaning, NLTK English stopword removal, `WordNetLemmatizer`).
  - `TfidfVectorizer(max_features=10000)` evaluated across 3 classifiers:
    - **Linear SVM (Calibrated)** — 81.85% test accuracy
    - **Logistic Regression** — 81.34% test accuracy
    - **Multinomial Naive Bayes** — 80.03% test accuracy
  - Automatically selects the highest-confidence prediction (with test accuracy as tie-breaker), explains the selection rationale, enforces an **80% confidence threshold advisory**, generates an extractive **Predicted Headline**, and surfaces top TF-IDF keywords.

## Project Structure
```text
├── News-Article-Classification-NLP/   # Original notebook & data_news.csv
├── backend/
│   ├── main.py                        # FastAPI endpoints (/, /api/health, /api/predict/text, /api/predict/file)
│   ├── extractors.py                  # PDF, DOCX, TXT, and text normalization extractors
│   ├── requirements.txt
│   ├── ml/
│   │   ├── preprocess.py              # NLTK setup + TextPreprocessor
│   │   ├── train.py                   # Training & joblib serialization script
│   │   ├── headline.py                # Extractive headline generator
│   │   └── predictor.py               # Multi-model inference & rationale builder
│   ├── artifacts/                     # Pre-trained news_classifier.joblib & model_metrics.json
│   └── tests/test_pipeline.py         # Pytest suite
├── frontend/                          # React + Vite web UI (Vercel-ready)
├── render.yaml                        # Render backend Blueprint
└── requirements.txt                   # Root requirements pointing to backend/requirements.txt
```

## Running Locally

### 1. Start the FastAPI Backend
```powershell
uvicorn backend.main:app --reload --port 8000
```
API docs: `http://127.0.0.1:8000/docs`.

### 2. Start the React Frontend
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

## Deploying to Render (Backend) + Vercel (Frontend)

### 1. Deploy Backend on Render
1. Go to [Render](https://render.com) → **New +** → **Blueprint** (or **Web Service**) and connect this GitHub repository (`kavya-chakradhari/News-Article-Classification-NLP`).
2. If creating a **Web Service** manually (without Blueprint):
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt && python -c "from backend.ml.preprocess import ensure_nltk_data; ensure_nltk_data()"`
   - **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
   - **Environment Variables:** `PYTHON_VERSION=3.12.8`, `CORS_ORIGINS=*`
3. Copy your deployed Render URL (e.g., `https://news-article-classifier-api.onrender.com`).

### 2. Deploy Frontend on Vercel
1. Go to [Vercel](https://vercel.com) → **Add New Project** → import `kavya-chakradhari/News-Article-Classification-NLP`.
2. Set **Root Directory** to `frontend`.
3. Add Environment Variable:
   - `VITE_API_BASE_URL` = your Render backend URL (e.g., `https://news-article-classifier-api.onrender.com`)
4. Deploy! Vercel will run `npm run build` and serve `dist/`.
