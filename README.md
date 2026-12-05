# ✦ DataPilot AI
### AI-Powered Data Science Copilot

DataPilot AI is an intelligent, interactive data science platform that helps users explore datasets, perform statistical analysis, generate insights, and build machine learning models using AI-powered assistance.

Built with **Python, FastAPI, React, Gemini, and Retrieval-Augmented Generation (RAG)**, the platform aims to simplify the data science workflow through an intuitive dashboard and reusable analytical tools.

---

## 🚀 Features

### 1. Dataset Management
- Upload CSV, XLSX, and XLS datasets.
- Inspect dataset dimensions and column information.
- Preview uploaded data.
- Identify missing values and duplicate records.
- Support multiple datasets through dataset-specific storage.

### 2. Automated Exploratory Data Analysis
- Numerical and categorical analysis.
- Descriptive statistics.
- Missing-value analysis.
- Duplicate detection.
- Outlier detection.
- Correlation analysis.
- Automated EDA insights and visualizations.

### 3. AI Data Science Assistant
- Ask questions about uploaded datasets using natural language.
- Generate statistical summaries and analytical insights.
- Perform calculations using Python analysis tools.
- Analyze numerical and categorical columns.
- Support date and datetime-related analysis.
- Use Gemini for AI-powered responses.

### 4. Retrieval-Augmented Generation (RAG)
- Dataset-specific document generation.
- Text embeddings using Sentence Transformers.
- Vector storage using ChromaDB.
- Similarity-based document retrieval.
- Retrieval evaluation and threshold calibration.

### 5. Machine Learning
- Classification and regression workflows.
- AI-assisted target-column recommendations.
- Data preprocessing and feature preparation.
- Model training and comparison.
- Cross-validation and model evaluation.
- Model persistence and prediction workflows.

### 6. Model Explainability
- SHAP-based feature importance.
- Model interpretation.
- Feature contribution analysis.

### 7. Interactive Dashboard
- React-based frontend.
- Dark-themed interface.
- Dataset explorer.
- Automated EDA.
- Visualization dashboard.
- Machine learning workspace.
- AI assistant interface.

---

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Backend | FastAPI |
| Frontend | React, Vite, JavaScript, CSS |
| AI / LLM | Google Gemini |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainability | SHAP |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| API Server | Uvicorn |
| Version Control | Git, GitHub |

---

## 🏗️ Project Architecture

```text
DataPilot_AI/
│
├── backend/
│   └── app/
│       ├── routes/
│       │   ├── chat.py
│       │   ├── dataset.py
│       │   └── ml.py
│       │
│       ├── services/
│       │   └── dataset_service.py
│       │
│       └── main.py
│
├── frontend/
│   ├── public/
│   └── src/
│       ├── components/
│       ├── App.jsx
│       ├── App.css
│       └── main.jsx
│
├── src/
│   ├── analysis_tools.py
│   ├── data_cleaning.py
│   ├── data_inspection.py
│   ├── eda.py
│   ├── llm_service.py
│   ├── llm_tool_service.py
│   ├── ml_workflow.py
│   ├── ml_preprocessing.py
│   ├── ml_evaluation.py
│   ├── ml_explainability.py
│   ├── rag_retriever.py
│   ├── rag_embedding.py
│   ├── rag_vector_store.py
│   └── tool_router.py
│
├── tests/
│
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Node.js and npm
- Git
- Google Gemini API key

### 1. Clone the repository

```bash
git clone https://github.com/aswathimv/DataPilot_AI.git
cd DataPilot_AI
```

### 2. Backend setup

Create and activate a Python virtual environment:

```powershell
py -3.12 -m venv ai_copilot_312
.\ai_copilot_312\Scripts\Activate.ps1
```

Install the backend dependencies using the project's dependency list.

Configure your Gemini API key in a root `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Keep your API key private. Never commit your `.env` file.

### 3. Start the backend

```powershell
cd backend
$env:PYTHONPATH = (Resolve-Path ..).Path
python -m uvicorn app.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 4. Frontend setup

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

---

## 🧪 Testing

The project includes tests covering areas such as:

- Dataset analysis and validation.
- Machine learning preprocessing and workflows.
- Model predictions and evaluation.
- RAG retrieval and threshold calibration.
- Analysis tool routing.
- Dataset metadata.

Run the relevant tests from the project root using:

```bash
python -m pytest
```

---

## 📌 Project Status

DataPilot AI is an actively developed project.

Core dataset processing, exploratory analysis, AI-assisted analytical tools, RAG infrastructure, and reusable machine learning workflows have been implemented.

Further work includes completing frontend/backend integration, refining retrieval configuration, expanding end-to-end testing, and finalizing data-cleaning and validation reporting.

---

## 🎯 Project Vision

The goal of DataPilot AI is to bring multiple stages of the data science lifecycle into one intelligent workspace.

From uploading a dataset to understanding patterns, generating insights, training predictive models, and interpreting results, DataPilot AI aims to make data science workflows more accessible and efficient.

---

## 👩‍💻 Author

**Aswathi MV**

- GitHub: [@aswathimv](https://github.com/aswathimv)
- LinkedIn: [Aswathi MV](https://linkedin.com/in/aswathi-mv1)

---

*DataPilot AI — Explore Data. Discover Insights. Build Intelligence.*
