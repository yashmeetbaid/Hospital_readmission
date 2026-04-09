# 🏥 Hospital Readmission Risk Intelligence System

An **LLM-augmented, explainable clinical AI platform** for predicting 30-day hospital readmission risk. Combines XGBoost + SHAP explainability with RAG-grounded LLM reasoning, multi-agent analysis, and a full Streamlit dashboard.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Streamlit Application (app/)                  │
│  Overview · Patient Risk · Performance · XAI · RAG · What-If · Bias │
└───────────────────────────────┬─────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────┐
│                   Multi-Agent Orchestrator                       │
│  RiskAgent · ExplanationAgent · RAGAgent · BiasAgent             │
└──────┬──────────────┬──────────────┬──────────────┬─────────────┘
       │              │              │              │
  ┌────▼────┐   ┌─────▼─────┐  ┌────▼────┐   ┌────▼────┐
  │  Models  │   │Explainabil│  │   RAG   │   │   LLM   │
  │ XGBoost  │   │   SHAP    │  │  FAISS  │   │ LangChn │
  │  LogReg  │   │ TreeExp.  │  │SentTrns │   │ OpenAI  │
  └────┬────┘   └─────┬─────┘  └────┬────┘   └─────────┘
       │              │              │
┌──────▼──────────────▼──────────────▼──────────────────────────┐
│                     src/ Core Pipeline                          │
│  ingestion · preprocessing · models · explainability           │
│  rag · llm · agents · analysis                                 │
└──────────────────────────┬─────────────────────────────────────┘
                           │
                  UCI Diabetes Dataset
               (130-US Hospitals, ~101K records)
```

### Key Capabilities

| Capability | Implementation |
|---|---|
| Risk Prediction | XGBoost (primary) + Logistic Regression (baseline) |
| Explainability | SHAP TreeExplainer — global + per-patient local attribution |
| RAG Retrieval | FAISS IndexFlatIP + sentence-transformers/all-MiniLM-L6-v2 |
| LLM Reasoning | LangChain LCEL chains → OpenAI gpt-4o-mini (or HuggingFace) |
| What-If Analysis | 5 preset clinical scenarios + custom feature sliders |
| Bias Analysis | Subgroup AUC/F1/PPR/equalised-odds across race, gender, age |
| Error Analysis | FP/FN profiling with feature patterns and subgroup breakdown |

---

## Project Structure

```
hospital_readmission_system/
├── run_pipeline.py          # ← Start here: end-to-end pipeline runner
├── requirements.txt
├── .env.example
│
├── config/
│   ├── config.yaml          # All configuration (models, RAG, LLM, paths)
│   └── logging_config.yaml
│
├── src/
│   ├── ingestion/           # Data download, validation
│   │   ├── data_loader.py
│   │   ├── data_validator.py
│   │   └── __init__.py      # IngestionPipeline
│   │
│   ├── preprocessing/       # Feature engineering, encoding, scaling
│   │   ├── feature_engineering.py
│   │   ├── encoder.py
│   │   ├── scaler.py
│   │   └── __init__.py      # PreprocessingPipeline
│   │
│   ├── models/              # Training, evaluation, registry
│   │   ├── baseline_model.py
│   │   ├── advanced_model.py
│   │   ├── model_trainer.py
│   │   ├── model_evaluator.py
│   │   ├── model_registry.py
│   │   └── __init__.py      # ModelPipeline
│   │
│   ├── explainability/      # SHAP explanations and feature importance
│   │   ├── shap_explainer.py
│   │   ├── feature_importance.py
│   │   └── __init__.py      # ExplainabilityPipeline
│   │
│   ├── rag/                 # Patient embedding and similarity search
│   │   ├── embedder.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   └── __init__.py      # RAGPipeline
│   │
│   ├── llm/                 # LLM client, prompt templates, LangChain chains
│   │   ├── llm_client.py
│   │   ├── prompt_templates.py
│   │   ├── chain_builder.py
│   │   └── __init__.py      # LLMLayer
│   │
│   ├── agents/              # Multi-agent system
│   │   ├── _base.py         # AgentResult dataclass
│   │   ├── risk_agent.py
│   │   ├── explanation_agent.py
│   │   ├── rag_agent.py
│   │   ├── bias_agent.py
│   │   ├── orchestrator.py  # AgentOrchestrator
│   │   └── __init__.py
│   │
│   ├── analysis/            # What-if, error analysis, fairness
│   │   ├── whatif_analyzer.py
│   │   ├── error_analysis.py
│   │   ├── bias_fairness.py
│   │   └── __init__.py      # AnalysisPipeline
│   │
│   └── utils/
│       ├── config_loader.py
│       ├── logger.py
│       └── helpers.py
│
├── app/
│   ├── main.py              # Streamlit entry point + Overview page
│   ├── theme.py             # Global CSS, colours, styled components
│   ├── components/
│   │   ├── sidebar.py
│   │   ├── charts.py
│   │   └── patient_card.py
│   └── pages/
│       ├── 01_patient_risk.py
│       ├── 02_model_performance.py
│       ├── 03_explainability.py
│       ├── 04_rag_insights.py
│       ├── 05_whatif_analysis.py
│       └── 06_bias_fairness.py
│
├── data/                    # Created automatically at runtime
│   ├── raw/
│   ├── processed/
│   ├── models/
│   ├── embeddings/
│   ├── plots/
│   └── reports/
│
└── tests/
    ├── test_ingestion.py
    ├── test_preprocessing.py
    ├── test_models.py
    ├── test_explainability.py
    ├── test_rag.py
    ├── test_agents.py
    ├── test_analysis.py
    └── conftest.py
```

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd hospital_readmission_system

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the full pipeline

```bash
python run_pipeline.py
```

This will:
- Download the UCI Diabetes dataset (~101K records)
- Preprocess and split data (70/10/20 train/val/test)
- Train XGBoost and Logistic Regression models
- Compute global SHAP values
- Build the FAISS patient similarity index
- Run error and bias analysis reports

### 4. Launch the Streamlit app

```bash
streamlit run app/main.py
```

Navigate to `http://localhost:8501`

---

## Configuration

All settings are in `config/config.yaml`. Key sections:

```yaml
# LLM provider (openai or huggingface)
llm:
  provider: openai
  model: gpt-4o-mini
  temperature: 0.3
  max_tokens: 1000

# RAG settings
rag:
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
  top_k_similar: 5
  index_sample_size: 5000   # patients to index (cap for memory)

# Model settings
models:
  advanced:
    name: xgboost
    n_estimators: 500
    learning_rate: 0.05
  threshold: 0.5

# Agent toggles
agents:
  enable_rag_agent: true
  enable_bias_agent: true
```

---

## Pipeline Runner Reference

```bash
# All stages (default)
python run_pipeline.py

# Specific stages only
python run_pipeline.py --stages ingest preprocess train

# Skip RAG build (faster)
python run_pipeline.py --skip-stages rag

# Force retrain even if models/index exist
python run_pipeline.py --force-retrain

# Launch app only
python run_pipeline.py --stages app

# Dry run — print plan only
python run_pipeline.py --dry-run
```

**Stages:** `ingest` → `preprocess` → `train` → `explain` → `rag` → `analysis` → `app`

---

## Application Pages

| Page | Description |
|---|---|
| **Overview** | KPI summary, navigation guide, system status |
| **Patient Risk** | Select any test patient, run inference, get LLM explanation + care-coordinator narrative |
| **Model Performance** | ROC/PR curves, confusion matrix, threshold sensitivity, model comparison |
| **Explainability** | Global SHAP importance by feature and clinical group; local signed contribution bars per patient |
| **RAG Insights** | Retrieve K similar historical patients from FAISS; LLM reasons over real clinical evidence |
| **What-If Analysis** | Simulate 5 preset clinical interventions or custom feature changes; sensitivity sweep charts |
| **Bias & Fairness** | Subgroup AUC/F1/PPR across race, gender, age; equalised odds analysis; LLM fairness commentary |

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Single module
pytest tests/test_models.py -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes (if using OpenAI) | OpenAI API key for LLM chains |
| `HUGGINGFACE_API_TOKEN` | Optional | For HuggingFace provider |
| `LANGCHAIN_TRACING_V2` | Optional | Enable LangSmith tracing |
| `LANGCHAIN_API_KEY` | Optional | LangSmith API key |

LLM features degrade gracefully if no key is set — predictions, SHAP, RAG retrieval, and all charts remain fully functional without an LLM API key. Only the natural language explanations are disabled.

---

## Dataset

**UCI ML Repository — Diabetes 130-US Hospitals (1999–2008)**
- ID: 296
- Records: ~101,766 diabetic patient encounters
- Features: 50 (demographics, admission details, diagnoses, medications, lab results)
- Target: Binary readmission within 30 days (`<30` → 1, else → 0)
- Positive class rate: ~11%

Automatically downloaded on first run via `ucimlrepo` with a fallback to direct ZIP URL.

---

## Key Design Decisions

**Fit-only-on-train:** The preprocessing pipeline (encoder, scaler) is fitted exclusively on training data and applied to val/test — no leakage.

**Model registry:** All trained models are versioned with timestamps in `data/models/model_manifest.json`. The best-performing XGBoost is automatically promoted to `production`.

**Graceful degradation:** Every agent wraps its LLM call in `safe_invoke()`. If the API is unavailable, SHAP data is displayed directly. The app is fully usable without an API key.

**RAG subsampling:** The FAISS index caps at `rag.index_sample_size` patients (default 5,000) to keep memory bounded. Adjust in `config.yaml` for larger indexes.

**SHAP backend:** Uses `matplotlib Agg` backend throughout — safe for Streamlit's server environment.

---

## ⚠️ Clinical Disclaimer

This system is **decision support only**. All predictions and LLM-generated explanations must be reviewed by qualified clinicians before influencing patient care decisions. The model was trained on historical administrative data and may not generalise to all clinical settings.
