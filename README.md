# DataPilot_AI# DataPilot AI – AI-Powered Data Science Copilot

An AI-powered Data Science Copilot that helps users explore datasets, perform automated analysis, generate insights, interact with data using natural language, and build machine learning models.

## Overview

DataPilot AI is a full-stack application designed to simplify data science workflows. Users can upload CSV and Excel datasets, explore their data, generate visualizations, ask questions in natural language, and train machine learning models.

The application combines Python-based data analysis, Generative AI, Retrieval-Augmented Generation (RAG), and machine learning in one interactive dashboard.

## Features

### Dataset Management
- Upload CSV, XLS, and XLSX files.
- Automatic dataset inspection.
- Column and data-type identification.
- Dataset metadata generation.

### Exploratory Data Analysis
- Automated exploratory data analysis.
- Descriptive statistics.
- Missing-value and duplicate detection.
- Correlation analysis.
- Outlier detection.
- Interactive data visualizations.

### AI Assistant
- Ask questions about uploaded datasets using natural language.
- Perform statistical calculations.
- Analyze numerical and categorical columns.
- Execute Python-based analysis tools.
- Generate data-driven explanations and insights.

### Retrieval-Augmented Generation (RAG)
- Dataset-specific document retrieval.
- Vector database integration.
- Semantic search using embeddings.
- Retrieval evaluation and threshold calibration.

### Machine Learning
- Classification and regression workflows.
- Automated model comparison.
- Model evaluation and performance metrics.
- Model saving and prediction.
- SHAP-based model explainability.

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | Python, FastAPI |
| Generative AI | Google Gemini |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| RAG | ChromaDB, Sentence Transformers |
| Visualizations | Plotly |
| API Testing | FastAPI Swagger UI |

## Project Structure

```text
DataPilot_AI/
│
├── backend/
│   └── app/
│       ├── routes/
│       ├── services/
│       └── main.py
│
├── frontend/
│   └── src/
│       ├── components/
│       ├── App.jsx
│       └── App.css
│
├── src/
│   ├── analysis_tools.py
│   ├── data_inspection.py
│   ├── eda.py
│   ├── llm_tool_service.py
│   ├── tool_router.py
│   ├── rag_retriever.py
│   ├── rag_vector_store.py
│   └── ml_workflow.py
│
├── tests/
│
├── data/
│
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/aswathimv/DataPilot_AI.git
cd DataPilot_AI
```

### 2. Backend setup

Use Python 3.12.

```bash
python -m venv ai_copilot_312
```

Activate the environment on Windows:

```powershell
.\ai_copilot_312\Scripts\Activate.ps1
```

Install the backend dependencies using the project's dependency file.

Configure your Gemini API key in the environment file expected by the application:

```env
GEMINI_API_KEY=your_api_key_here
```

Never commit your actual API key.

### 3. Start the backend

```powershell
cd backend
$env:PYTHONPATH = (Resolve-Path ..).Path
python -m uvicorn app.main:app --reload
```

Backend:

`http://localhost:8000`

API documentation:

`http://localhost:8000/docs`

### 4. Frontend setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

## Project Goals

DataPilot AI aims to make data science more accessible by combining automated analytics, conversational AI, machine learning, and explainable predictions into a single application.

## Project Status

Currently under active development. Features and integrations are being continuously improved.

## Author

**Aswathi MV**

GitHub: https://github.com/aswathimv

LinkedIn: https://linkedin.com/in/aswathi-mv1
