#!/usr/bin/env python3
"""
run_pipeline.py
---------------
Top-level end-to-end pipeline runner for the Hospital Readmission
Risk Intelligence System.

Stages (all optional via CLI flags):
  1. ingest       — Download UCI dataset, validate, cache to data/raw/
  2. preprocess   — Feature engineering, encode, scale, split to data/processed/
  3. train        — Cross-validate, train XGBoost + Logistic Regression, evaluate
  4. explain      — Compute global SHAP values and save plots
  5. rag          — Build and save FAISS patient similarity index
  6. analysis     — Run error analysis and bias/fairness report on test set
  7. app          — Launch the Streamlit application

Usage:
    # Full pipeline (all stages)
    python run_pipeline.py

    # Specific stages only
    python run_pipeline.py --stages ingest preprocess train

    # Skip RAG (faster iteration)
    python run_pipeline.py --skip-stages rag

    # Launch app only (pipeline already run)
    python run_pipeline.py --stages app

    # Force retrain even if saved models exist
    python run_pipeline.py --force-retrain

    # Dry run (print plan without executing)
    python run_pipeline.py --dry-run
"""

import argparse
import sys
import time
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.utils.logger import get_logger
from src.utils.helpers import ensure_dir, timer, set_seed
from src.utils.config_loader import get, get_path

log = get_logger("run_pipeline")

# ── Stage registry ────────────────────────────────────────────────────────────
ALL_STAGES = ["ingest", "preprocess", "train", "explain", "rag", "analysis", "app"]


# ══════════════════════════════════════════════════════════════════════════════
# Stage Implementations
# ══════════════════════════════════════════════════════════════════════════════

def stage_ingest() -> dict:
    """
    Stage 1 — Data Ingestion
    Downloads the UCI Diabetes 130-US Hospitals dataset, validates it,
    and caches the raw CSV to data/raw/.
    """
    log.info("=" * 60)
    log.info("STAGE 1: Data Ingestion")
    log.info("=" * 60)

    from src.ingestion import IngestionPipeline

    pipeline = IngestionPipeline()
    result   = pipeline.run()

    df = result["df"]
    log.info(f"Dataset shape:      {df.shape}")
    log.info(f"Target distribution:\n{df[get('data.target_column', 'readmitted')].value_counts().to_string()}")
    log.info("Stage 1 complete ✓")
    return result


def stage_preprocess(ingest_result: dict, force: bool = False) -> dict:
    """
    Stage 2 — Preprocessing
    Feature engineering → encoding → scaling → stratified train/val/test split.
    Saves processed CSVs to data/processed/.
    """
    log.info("=" * 60)
    log.info("STAGE 2: Preprocessing")
    log.info("=" * 60)

    from src.preprocessing import PreprocessingPipeline
    import pandas as pd

    processed_dir = get_path("data.processed_dir")
    x_train_path  = processed_dir / "X_train.csv"

    if x_train_path.exists() and not force:
        log.info("Processed data found on disk — loading (use --force-retrain to redo).")
        X_train = pd.read_csv(processed_dir / "X_train.csv")
        X_val   = pd.read_csv(processed_dir / "X_val.csv")
        X_test  = pd.read_csv(processed_dir / "X_test.csv")
        y_train = pd.read_csv(processed_dir / "y_train.csv").squeeze()
        y_val   = pd.read_csv(processed_dir / "y_val.csv").squeeze()
        y_test  = pd.read_csv(processed_dir / "y_test.csv").squeeze()
    else:
        pipeline = PreprocessingPipeline()
        X_train, X_val, X_test, y_train, y_val, y_test = pipeline.fit_transform(
            ingest_result["df"]
        )
        pipeline.save(path="data/preprocessing")
        log.info("Preprocessing pipeline saved.")

    from src.utils.helpers import clean_column_names
    X_train = clean_column_names(X_train)
    X_val   = clean_column_names(X_val)
    X_test  = clean_column_names(X_test)
    log.info(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    log.info(f"Features: {X_train.shape[1]}")
    log.info(f"Train positive rate: {y_train.mean():.3f}")
    log.info("Stage 2 complete ✓")

    return dict(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
    )


def stage_train(preproc_result: dict, force: bool = False) -> dict:
    """
    Stage 3 — Model Training & Evaluation
    Runs cross-validation, trains final XGBoost and Logistic Regression models,
    evaluates on the test set, and saves to the model registry.
    """
    log.info("=" * 60)
    log.info("STAGE 3: Model Training & Evaluation")
    log.info("=" * 60)

    from src.models import ModelPipeline
    from src.models.model_registry import ModelRegistry

    X_train = preproc_result["X_train"]
    X_val   = preproc_result["X_val"]
    X_test  = preproc_result["X_test"]
    y_train = preproc_result["y_train"]
    y_val   = preproc_result["y_val"]
    y_test  = preproc_result["y_test"]

    from src.models.advanced_model  import AdvancedModel
    from src.models.baseline_model  import BaselineModel
    from src.models.model_evaluator import ModelEvaluator

    adv  = AdvancedModel()
    adv.fit(X_train, y_train)

    base = BaselineModel()
    base.fit(X_train, y_train)

    ev = ModelEvaluator()
    adv_proba  = adv.predict_proba(X_test)
    base_proba = base.predict_proba(X_test)
    adv_metrics  = ev.evaluate(y_test, adv_proba,  model_name="XGBoost")
    base_metrics = ev.evaluate(y_test, base_proba, model_name="LogisticRegression")

    result = {
        "models":     {"advanced": adv, "baseline": base},
        "evaluation": {"advanced": adv_metrics, "baseline": base_metrics},
    }

    evaluation = result.get("evaluation", {})
    comparison = result.get("comparison")
    if comparison is not None:
        log.info(f"\nModel Comparison:\n{comparison.to_string()}")

    log.info("Stage 3 complete ✓")
    return result


def stage_explain(train_result: dict, preproc_result: dict) -> dict:
    """
    Stage 4 — Explainability
    Computes global SHAP values and saves summary + bar plots to data/plots/.
    """
    log.info("=" * 60)
    log.info("STAGE 4: Explainability (Global SHAP)")
    log.info("=" * 60)

    from src.explainability import ExplainabilityPipeline

    models   = train_result.get("models", {})
    adv_model= models.get("advanced")

    if adv_model is None:
        log.warning("No advanced model found — skipping explainability stage.")
        return {}

    X_train  = preproc_result["X_train"]
    plots_dir= get_path("data.plots_dir") if hasattr(get_path, "__call__") else \
               ROOT / "data" / "plots"
    ensure_dir(plots_dir)

    xai = ExplainabilityPipeline()
    xai.fit(adv_model.model, X_train)

    global_imp = xai.global_importance()
    if global_imp is not None:
        top_features = global_imp.importance_df.head(10) if hasattr(global_imp, "importance_df") \
                       else global_imp.head(10)
        log.info(f"Top 10 features:\n{top_features.to_string()}")

    # Save plots
    try:
        summary_fig = xai.plot_summary(save_path=plots_dir / "shap_summary.png")
        bar_fig     = xai.plot_bar(save_path=plots_dir / "shap_bar.png")
        log.info(f"SHAP plots saved to {plots_dir}")
    except Exception as e:
        log.warning(f"Plot saving failed: {e}")

    log.info("Stage 4 complete ✓")
    return {"xai_pipeline": xai}


def stage_rag(preproc_result: dict, force: bool = False) -> dict:
    """
    Stage 5 — RAG Index Build
    Encodes training patients via sentence-transformers and builds FAISS index.
    """
    log.info("=" * 60)
    log.info("STAGE 5: RAG Index Build")
    log.info("=" * 60)

    from src.rag import RAGPipeline

    rag = RAGPipeline()

    if rag.retriever.vector_store.index_exists() and not force:
        log.info("FAISS index found on disk — skipping build (use --force-retrain to rebuild).")
        rag.load()
        log.info(f"Index loaded: {rag.n_indexed:,} patients indexed.")
        return {"rag_pipeline": rag}

    X_train   = preproc_result["X_train"]
    sample_cap= get("rag.index_sample_size", 5000)
    log.info(f"Building FAISS index from {len(X_train):,} training patients (cap: {sample_cap:,})...")

    rag.build(X_train, sample_size=sample_cap)
    log.info(f"Index built: {rag.n_indexed:,} patients indexed.")
    log.info("Stage 5 complete ✓")
    return {"rag_pipeline": rag}


def stage_analysis(train_result: dict, preproc_result: dict) -> dict:
    """
    Stage 6 — Error & Bias Analysis
    Runs FP/FN error analysis and subgroup fairness analysis on the test set.
    Saves text reports to data/reports/.
    """
    log.info("=" * 60)
    log.info("STAGE 6: Error & Bias Analysis")
    log.info("=" * 60)

    import json
    from src.analysis import AnalysisPipeline

    models    = train_result.get("models", {})
    adv_model = models.get("advanced")
    if adv_model is None:
        log.warning("No model found — skipping analysis stage.")
        return {}

    X_test  = preproc_result["X_test"]
    y_test  = preproc_result["y_test"]
    y_proba = adv_model.predict_proba(X_test)

    reports_dir = ROOT / "data" / "reports"
    ensure_dir(reports_dir)

    analysis = AnalysisPipeline(model=adv_model)

    # Error analysis (no LLM during pipeline run)
    log.info("Running error analysis...")
    error_report = analysis.error_analysis(
        X_test=X_test, y_test=y_test, y_proba=y_proba,
        model_name="XGBoost", generate_llm=False,
    )
    stats = error_report.get("overall_stats", {})
    log.info(
        f"  FP: {stats.get('n_fp', 0)} ({stats.get('fp_rate', 0):.1%})  "
        f"FN: {stats.get('n_fn', 0)} ({stats.get('fn_rate', 0):.1%})"
    )

    # Fairness analysis
    log.info("Running fairness analysis...")
    fairness_report = analysis.fairness_analysis(
        y_test=y_test, y_proba=y_proba, demo_df=X_test,
    )
    for col, summary in fairness_report.get("disparity_summary", {}).items():
        log.info(
            f"  {col.upper()} — AUC gap: {summary.get('auc_gap', 0):.4f} "
            f"| Concern: {summary.get('fairness_concern', '—')}"
        )

    # Save overall stats
    summary_path = reports_dir / "pipeline_analysis_summary.json"
    try:
        with open(summary_path, "w") as f:
            json.dump({
                "error_stats":       stats,
                "disparity_summary": {
                    col: {k: str(v) for k, v in s.items()}
                    for col, s in fairness_report.get("disparity_summary", {}).items()
                },
            }, f, indent=2)
        log.info(f"Analysis summary saved to {summary_path}")
    except Exception as e:
        log.warning(f"Could not save analysis summary: {e}")

    log.info("Stage 6 complete ✓")
    return {"analysis_pipeline": analysis}


def stage_app():
    """
    Stage 7 — Launch Streamlit App
    Starts the Streamlit application.
    """
    log.info("=" * 60)
    log.info("STAGE 7: Launching Streamlit App")
    log.info("=" * 60)
    import subprocess
    app_path = ROOT / "app" / "main.py"
    log.info(f"Starting: streamlit run {app_path}")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)],
        check=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# CLI & Orchestration
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hospital Readmission Risk System — Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--stages", nargs="+", choices=ALL_STAGES,
        default=ALL_STAGES,
        help="Stages to run (default: all)",
    )
    parser.add_argument(
        "--skip-stages", nargs="+", choices=ALL_STAGES,
        default=[],
        metavar="STAGE",
        help="Stages to skip",
    )
    parser.add_argument(
        "--force-retrain", action="store_true",
        help="Ignore cached artefacts and rerun from scratch",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print execution plan without running anything",
    )
    return parser.parse_args()


def print_banner():
    print("\n" + "═" * 62)
    print("  🏥  Hospital Readmission Risk Intelligence System")
    print("       Pipeline Runner")
    print("═" * 62 + "\n")


def main():
    args   = parse_args()
    stages = [s for s in args.stages if s not in args.skip_stages]

    print_banner()
    log.info(f"Stages to run: {stages}")
    log.info(f"Force retrain: {args.force_retrain}")
    log.info(f"Random seed:   {args.seed}")

    if args.dry_run:
        print("\n📋 Dry Run — Execution Plan:")
        for i, s in enumerate(stages, 1):
            print(f"  {i}. {s}")
        print("\nNo stages executed. Remove --dry-run to run the pipeline.")
        return

    set_seed(args.seed)
    pipeline_start = time.time()

    ingest_result  = {}
    preproc_result = {}
    train_result   = {}

    try:
        if "ingest" in stages:
            with timer("Ingestion"):
                ingest_result = stage_ingest()

        if "preprocess" in stages:
            with timer("Preprocessing"):
                preproc_result = stage_preprocess(ingest_result, force=args.force_retrain)

        if "train" in stages:
            with timer("Training"):
                train_result = stage_train(preproc_result, force=args.force_retrain)

        if "explain" in stages and preproc_result and train_result:
            with timer("Explainability"):
                stage_explain(train_result, preproc_result)

        if "rag" in stages and preproc_result:
            with timer("RAG Index"):
                stage_rag(preproc_result, force=args.force_retrain)

        if "analysis" in stages and train_result and preproc_result:
            with timer("Analysis"):
                stage_analysis(train_result, preproc_result)

        if "app" in stages:
            stage_app()

    except KeyboardInterrupt:
        log.warning("\nPipeline interrupted by user.")
        sys.exit(0)
    except Exception as e:
        log.error(f"Pipeline failed at stage: {e}", exc_info=True)
        sys.exit(1)

    total = time.time() - pipeline_start
    log.info("=" * 62)
    log.info(f"✅  Pipeline complete — total elapsed: {total:.1f}s")
    log.info("=" * 62)
    log.info("To launch the app:  streamlit run app/main.py")


if __name__ == "__main__":
    main()
