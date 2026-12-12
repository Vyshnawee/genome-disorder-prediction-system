# Advanced Genetic Disorder Prediction Model (AGDPM)

## Overview

The **Advanced Genetic Disorder Prediction Model (AGDPM)** is a full‑stack machine‑learning web application that predicts the likelihood of two genetic disorder categories – _Single gene inherited disease_ and _Multifactorial genetic disorder_ – from a set of 12 clinical and genetic features.

- **Backend** – FastAPI (Python 3.11+), SQLite, JWT authentication, SQLAlchemy + Alembic migrations.
- **Frontend** – React + Vite, Tailwind CSS, Recharts, React‑Hook‑Form & Zod for validation, Framer Motion & Sonner for UI polish.
- **Machine‑learning** – Scikit‑learn pipelines (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost). The best‑validated model is serialized with Joblib and served by the API.

All predictions are based on a real dataset (~1 000 patient records) and the model is evaluated with standard classification metrics (accuracy, precision, recall, F1, ROC‑AUC, etc.).

---

## Repository Structure

```
├─ backend/                 # FastAPI source code
│   ├─ app/                 # API routers, models, schemas
│   ├─ tests/               # Pytest suite
│   └─ alembic/             # DB migrations
├─ frontend/                # React/Vite source code
│   ├─ src/                 # Components, pages, hooks
│   ├─ public/              # Static assets
│   └─ test/                # Vitest + React Testing Library
├─ ml/                      # Data, training scripts & reports
│   ├─ data/                # CSV dataset
│   ├─ scripts/             # Training / inference pipeline
│   └─ reports/             # Model evaluation report
├─ .gitignore
└─ README.md                # THIS FILE
```

---

## Setup & Installation

> **Prerequisites**: Windows 10/11, Python 3.11+, Node.js 20+, Git.

### 1️⃣ Backend

```bash
# Navigate to the project root
cd "d:\major project\genitic"

# Create a virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install Python dependencies
pip install -r backend/requirements.txt

# Apply database migrations (SQLite by default)
alembic upgrade head

# Start the API server
uvicorn backend.app.main:app --reload
```

The API will be reachable at `http://127.0.0.1:8000/`.

### 2️⃣ Frontend

```bash
# From the repository root
cd frontend

# Install Node dependencies (pnpm is preferred; runs outside the sandbox)
pnpm install

# Run the development server
pnpm dev
```

The UI will be available at `http://localhost:5173/`.

### 3️⃣ Machine‑Learning Pipeline

```bash
cd ml
# Train / evaluate models (creates a best_model.joblib and a report)
python train.py
```

The trained pipeline (`best_model.joblib`) is automatically loaded by the FastAPI backend at startup.

---

## Running Tests

### Backend

```bash
cd backend
pytest -q
```

All unit tests should pass (≈ 15 tests covering auth, predictions, PDF reports, dashboard stats, etc.).

### Frontend

```bash
cd frontend
pnpm test
```

Vitest will execute the React component tests (2 tests currently).

---

## API Reference

| Method | Endpoint                       | Description                                          |
| ------ | ------------------------------ | ---------------------------------------------------- |
| `POST` | `/api/auth/register`           | Register a new clinician/user.                       |
| `POST` | `/api/auth/login`              | Obtain a JWT token.                                  |
| `GET`  | `/api/auth/me`                 | Return the currently‑authenticated user.             |
| `POST` | `/api/predict`                 | Single‑patient prediction (JSON body).               |
| `POST` | `/api/predict/batch`           | CSV/Excel batch prediction (multipart).              |
| `GET`  | `/api/predictions`             | Paginated list / search of a user's predictions.     |
| `GET`  | `/api/predictions/{id}`        | Detailed prediction (owner‑only).                    |
| `GET`  | `/api/predictions/{id}/report` | PDF report download (owner‑only).                    |
| `GET`  | `/api/dashboard/stats`         | Summary numbers for the dashboard.                   |
| `GET`  | `/api/dashboard/charts`        | Data for visualizations.                             |
| `GET`  | `/api/model/info`              | Model metadata (name, version, training date, etc.). |
| `GET`  | `/api/model/metrics`           | Full evaluation metrics (protected).                 |
| `GET`  | `/api/model/features`          | Feature list and count.                              |
| `GET`  | `/api/health`                  | Simple health‑check endpoint.                        |

All endpoints return JSON with a consistent schema; error responses include an `error` field and appropriate HTTP status codes.

---

## License & Contributions

This project is provided under the **MIT License**. Contributions are welcome – feel free to open pull requests or issues.

---

## Contact

For questions or collaboration, reach out to the repository maintainer at `maintainer@agdpm.org`.
