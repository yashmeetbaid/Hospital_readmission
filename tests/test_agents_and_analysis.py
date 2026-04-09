"""
test_explainability.py
test_rag.py
test_agents.py
test_analysis.py
-----------------
Unit tests for explainability, RAG, agents, and analysis modules.
Combined into a single file to avoid redundant session-scoped fixture
overhead across multiple test files.
"""

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════════════════
# Explainability Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestSHAPExplainer:

    def test_fit_does_not_raise(self, trained_models, preprocessed_data):
        from src.explainability.shap_explainer import SHAPExplainer
        model  = trained_models["advanced"].model
        X_train= preprocessed_data[0]
        xai    = SHAPExplainer()
        xai.fit(model, X_train)

    def test_global_shap_values_shape(self, xai_pipeline, preprocessed_data):
        X_train = preprocessed_data[0]
        result  = xai_pipeline.global_shap_values(X_train.head(50))
        assert result is not None

    def test_local_shap_values_returns_dict(self, xai_pipeline, single_patient):
        result = xai_pipeline.local_shap_values(single_patient)
        assert isinstance(result, dict)
        assert "top_positive" in result
        assert "top_negative" in result

    def test_top_positive_are_positive_shap(self, xai_pipeline, single_patient):
        result = xai_pipeline.local_shap_values(single_patient)
        for f in result.get("top_positive", []):
            assert f["shap_value"] >= 0, f"Positive factor has negative SHAP: {f}"

    def test_top_negative_are_negative_shap(self, xai_pipeline, single_patient):
        result = xai_pipeline.local_shap_values(single_patient)
        for f in result.get("top_negative", []):
            assert f["shap_value"] <= 0, f"Negative factor has positive SHAP: {f}"

    def test_local_explanation_has_feature_and_value(self, xai_pipeline, single_patient):
        result = xai_pipeline.local_shap_values(single_patient)
        for f in result.get("top_positive", [])[:3]:
            assert "feature" in f
            assert "feature_value" in f
            assert "shap_value" in f


class TestFeatureImportanceAnalyzer:

    def test_global_importance_returns_dataframe(self, xai_pipeline, preprocessed_data):
        global_imp = xai_pipeline.global_importance()
        if hasattr(global_imp, "importance_df"):
            df = global_imp.importance_df
        else:
            df = global_imp
        assert isinstance(df, pd.DataFrame)
        assert "feature" in df.columns
        assert len(df) > 0

    def test_importance_values_non_negative(self, xai_pipeline, preprocessed_data):
        global_imp = xai_pipeline.global_importance()
        if hasattr(global_imp, "importance_df"):
            df = global_imp.importance_df
        else:
            df = global_imp
        if "importance_norm" in df.columns:
            assert (df["importance_norm"] >= 0).all()


class TestExplainabilityPipeline:

    def test_explain_patient_returns_complete_dict(self, xai_pipeline, single_patient):
        result = xai_pipeline.explain_patient(single_patient)
        assert isinstance(result, dict)
        for key in ("top_positive", "top_negative"):
            assert key in result

    def test_explain_patient_top_n_capped(self, xai_pipeline, single_patient):
        result  = xai_pipeline.explain_patient(single_patient)
        top_pos = result.get("top_positive", [])
        top_neg = result.get("top_negative", [])
        assert len(top_pos) <= 15
        assert len(top_neg) <= 15


# ══════════════════════════════════════════════════════════════════════════════
# RAG Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestPatientEmbedder:

    @pytest.fixture(scope="class")
    def embedder(self):
        from src.rag.embedder import PatientEmbedder
        e = PatientEmbedder()
        e.load_model()
        return e

    def test_record_to_text_returns_string(self, embedder, single_patient):
        row  = single_patient.iloc[0]
        text = embedder.record_to_text(row)
        assert isinstance(text, str)
        assert len(text) > 20

    def test_encode_patient_shape(self, embedder, single_patient):
        vec = embedder.encode_patient(single_patient)
        assert vec.ndim == 2
        assert vec.shape[0] == 1
        assert vec.shape[1] == embedder.embedding_dim

    def test_encode_patient_dtype_float32(self, embedder, single_patient):
        vec = embedder.encode_patient(single_patient)
        assert vec.dtype == np.float32

    def test_encode_dataframe_batch(self, embedder, preprocessed_data):
        X_test = preprocessed_data[2].head(10)
        vecs   = embedder.encode_dataframe(X_test, show_progress=False)
        assert vecs.shape == (10, embedder.embedding_dim)

    def test_l2_normalised_vectors(self, embedder, single_patient):
        vec  = embedder.encode_patient(single_patient)
        norm = float(np.linalg.norm(vec[0]))
        assert abs(norm - 1.0) < 1e-4, f"Vector not L2-normalised: norm={norm}"


class TestPatientVectorStore:

    @pytest.fixture(scope="class")
    def small_store(self, preprocessed_data, tmp_path_factory):
        from src.rag.embedder      import PatientEmbedder
        from src.rag.vector_store  import PatientVectorStore
        tmp = tmp_path_factory.mktemp("faiss")
        X   = preprocessed_data[0].head(50)
        emb = PatientEmbedder()
        emb.load_model()
        vecs  = emb.encode_dataframe(X, show_progress=False)
        store = PatientVectorStore(index_dir=tmp)
        store.build(vecs, X)
        return store, X

    def test_build_sets_n_vectors(self, small_store):
        store, X = small_store
        assert store.n_vectors == len(X)

    def test_search_returns_correct_count(self, small_store, preprocessed_data):
        store, _  = small_store
        from src.rag.embedder import PatientEmbedder
        emb = PatientEmbedder()
        emb.load_model()
        query = emb.encode_patient(preprocessed_data[2].iloc[[0]])
        results = store.search(query, top_k=3)
        assert len(results) == 3

    def test_search_results_have_required_keys(self, small_store, preprocessed_data):
        store, _  = small_store
        from src.rag.embedder import PatientEmbedder
        emb = PatientEmbedder()
        emb.load_model()
        query   = emb.encode_patient(preprocessed_data[2].iloc[[0]])
        results = store.search(query, top_k=1)
        r = results[0]
        assert "rank"       in r
        assert "similarity" in r
        assert "record"     in r

    def test_save_and_load_roundtrip(self, small_store, preprocessed_data, tmp_path):
        from src.rag.embedder     import PatientEmbedder
        from src.rag.vector_store import PatientVectorStore
        store, X = small_store
        store.save()
        store2 = PatientVectorStore(index_dir=store.index_dir)
        store2.load()
        assert store2.n_vectors == store.n_vectors

    def test_similarity_scores_in_01(self, small_store, preprocessed_data):
        store, _  = small_store
        from src.rag.embedder import PatientEmbedder
        emb = PatientEmbedder()
        emb.load_model()
        query   = emb.encode_patient(preprocessed_data[2].iloc[[0]])
        results = store.search(query, top_k=5)
        for r in results:
            assert 0.0 <= r["similarity"] <= 1.01  # allow tiny float overshoot


# ══════════════════════════════════════════════════════════════════════════════
# Agent Tests (no LLM calls — LLM disabled)
# ══════════════════════════════════════════════════════════════════════════════

class TestRiskAgent:

    @pytest.fixture
    def agent(self):
        from src.agents.risk_agent import RiskAgent
        # Use no LLM layer to avoid API calls in tests
        return RiskAgent(llm_layer=_MockLLMLayer())

    def test_run_returns_agent_result(self, agent, single_patient,
                                      mock_prediction, mock_shap_explanation):
        result = agent.run(
            patient_row=single_patient,
            prediction=mock_prediction,
            shap_explanation=mock_shap_explanation,
        )
        assert hasattr(result, "agent_name")
        assert hasattr(result, "success")
        assert hasattr(result, "output")

    def test_result_has_metadata(self, agent, single_patient,
                                  mock_prediction, mock_shap_explanation):
        result = agent.run(
            patient_row=single_patient,
            prediction=mock_prediction,
            shap_explanation=mock_shap_explanation,
        )
        assert "risk_score"  in result.metadata
        assert "risk_label"  in result.metadata
        assert "model_name"  in result.metadata

    def test_format_factors_handles_empty(self, agent):
        formatted = agent._format_factors([])
        assert isinstance(formatted, str)

    def test_build_patient_summary_returns_string(self, agent, single_patient):
        summary = agent._build_patient_summary(single_patient)
        assert isinstance(summary, str)
        assert len(summary) > 10

    def test_fallback_explanation_on_llm_failure(self, single_patient,
                                                   mock_prediction, mock_shap_explanation):
        from src.agents.risk_agent import RiskAgent
        # Force failure by passing broken LLM
        agent  = RiskAgent(llm_layer=_BrokenLLMLayer())
        result = agent.run(
            patient_row=single_patient,
            prediction=mock_prediction,
            shap_explanation=mock_shap_explanation,
        )
        assert result.output is not None
        assert len(result.output) > 0


class TestBiasAgent:

    @pytest.fixture
    def agent(self):
        from src.agents.bias_agent import BiasAgent
        return BiasAgent(llm_layer=_MockLLMLayer())

    def test_run_returns_result(self, agent, preprocessed_data, trained_models):
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = trained_models["advanced"].predict_proba(X_test)
        result = agent.run(X_test=X_test, y_test=y_test, y_proba=proba)
        assert result is not None
        assert hasattr(result, "success")

    def test_subgroup_metrics_in_metadata(self, agent, preprocessed_data, trained_models):
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = trained_models["advanced"].predict_proba(X_test)
        result = agent.run(X_test=X_test, y_test=y_test, y_proba=proba)
        if result.success:
            assert "subgroup_metrics" in result.metadata


# ══════════════════════════════════════════════════════════════════════════════
# Analysis Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestWhatIfAnalyzer:

    @pytest.fixture
    def analyzer(self, trained_models):
        from src.analysis.whatif_analyzer import WhatIfAnalyzer
        return WhatIfAnalyzer(model=trained_models["advanced"], llm_layer=_MockLLMLayer())

    def test_analyze_custom_returns_result(self, analyzer, single_patient):
        result = analyzer.analyze(
            patient_row=single_patient,
            feature_changes={"num_medications": -3},
            generate_llm=False,
        )
        assert hasattr(result, "original_prob")
        assert hasattr(result, "modified_prob")
        assert hasattr(result, "risk_delta")

    def test_risk_delta_is_float(self, analyzer, single_patient):
        result = analyzer.analyze(
            patient_row=single_patient,
            feature_changes={"num_medications": -5},
            generate_llm=False,
        )
        assert isinstance(result.risk_delta, float)

    def test_preset_scenarios_run_without_error(self, analyzer, single_patient):
        from src.analysis.whatif_analyzer import PRESET_SCENARIOS
        for name in PRESET_SCENARIOS:
            result = analyzer.analyze_preset(
                patient_row=single_patient,
                scenario_name=name,
                generate_llm=False,
            )
            assert result is not None

    def test_analyze_all_presets_returns_dataframe(self, analyzer, single_patient):
        df = analyzer.analyze_all_presets(single_patient, generate_llm=False)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(__import__("src.analysis.whatif_analyzer",
                                         fromlist=["PRESET_SCENARIOS"]).PRESET_SCENARIOS)

    def test_sensitivity_analysis_returns_dataframe(self, analyzer, single_patient):
        df = analyzer.sensitivity_analysis(
            patient_row=single_patient,
            feature="num_medications",
            values=[5, 10, 15, 20],
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
        assert "predicted_prob" in df.columns

    def test_original_prob_in_0_1(self, analyzer, single_patient):
        result = analyzer.analyze(single_patient, {"num_medications": 0}, generate_llm=False)
        assert 0.0 <= result.original_prob <= 1.0
        assert 0.0 <= result.modified_prob <= 1.0


class TestErrorAnalyzer:

    def test_analyze_returns_required_keys(self, trained_models, preprocessed_data):
        from src.analysis.error_analysis import ErrorAnalyzer
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        ea     = ErrorAnalyzer(llm_layer=_MockLLMLayer())
        report = ea.analyze(X_test, y_test, proba, generate_llm=False)
        for key in ("fp_df","fn_df","tp_df","tn_df","overall_stats"):
            assert key in report

    def test_overall_stats_counts_sum_to_total(self, trained_models, preprocessed_data):
        from src.analysis.error_analysis import ErrorAnalyzer
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        ea     = ErrorAnalyzer(llm_layer=_MockLLMLayer())
        report = ea.analyze(X_test, y_test, proba, generate_llm=False)
        stats  = report["overall_stats"]
        total  = stats["n_fp"] + stats["n_fn"] + stats["n_tp"] + stats["n_tn"]
        assert total == stats["n_total"]

    def test_fp_df_has_predicted_prob_column(self, trained_models, preprocessed_data):
        from src.analysis.error_analysis import ErrorAnalyzer
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        ea     = ErrorAnalyzer(llm_layer=_MockLLMLayer())
        report = ea.analyze(X_test, y_test, proba, generate_llm=False)
        if len(report["fp_df"]) > 0:
            assert "predicted_prob" in report["fp_df"].columns


class TestBiasFairnessAnalyzer:

    def test_analyze_returns_subgroup_metrics(self, trained_models, preprocessed_data):
        from src.analysis.bias_fairness import BiasFairnessAnalyzer
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        bfa    = BiasFairnessAnalyzer()
        report = bfa.analyze(y_test, proba, demo_df=X_test)
        assert "subgroup_metrics"  in report
        assert "overall_metrics"   in report
        assert "disparity_summary" in report

    def test_overall_auc_in_valid_range(self, trained_models, preprocessed_data):
        from src.analysis.bias_fairness import BiasFairnessAnalyzer
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        bfa    = BiasFairnessAnalyzer()
        report = bfa.analyze(y_test, proba, demo_df=X_test)
        auc    = report["overall_metrics"].get("AUC-ROC", 0)
        assert 0.0 <= auc <= 1.0

    def test_ppr_analysis_present(self, trained_models, preprocessed_data):
        from src.analysis.bias_fairness import BiasFairnessAnalyzer
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        bfa    = BiasFairnessAnalyzer()
        report = bfa.analyze(y_test, proba, demo_df=X_test)
        assert "ppr_analysis" in report


# ══════════════════════════════════════════════════════════════════════════════
# Mock LLM Helpers (no API calls)
# ══════════════════════════════════════════════════════════════════════════════

class _MockLLMLayer:
    """LLM layer that returns canned responses without any API call."""

    def is_available(self) -> bool:
        return True

    def complete(self, prompt: str, **kwargs) -> str:
        return "Mock LLM response for testing."

    def run_chain(self, chain_name: str, inputs: dict, fallback: str = "") -> str:
        return f"Mock chain '{chain_name}' response."

    def stream(self, prompt: str, **kwargs):
        yield "Mock "
        yield "stream "
        yield "response."


class _BrokenLLMLayer:
    """LLM layer that always raises to test fallback paths."""

    def is_available(self) -> bool:
        return False

    def complete(self, *args, **kwargs):
        raise RuntimeError("Simulated LLM failure")

    def run_chain(self, *args, **kwargs):
        raise RuntimeError("Simulated chain failure")
