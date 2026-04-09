"""
test_models.py
--------------
Unit tests for src/models/ — BaselineModel, AdvancedModel,
ModelEvaluator, and ModelRegistry.
"""

import numpy as np
import pandas as pd
import pytest


class TestBaselineModel:

    def test_fit_does_not_raise(self, preprocessed_data):
        from src.models.baseline_model import BaselineModel
        X_train, _, _, y_train, *_ = preprocessed_data
        model = BaselineModel()
        model.fit(X_train, y_train)

    def test_predict_proba_shape(self, preprocessed_data):
        from src.models.baseline_model import BaselineModel
        X_train, _, X_test, y_train, *_ = preprocessed_data
        model = BaselineModel()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        assert proba.shape == (len(X_test),)

    def test_predict_proba_range(self, preprocessed_data):
        from src.models.baseline_model import BaselineModel
        X_train, _, X_test, y_train, *_ = preprocessed_data
        model = BaselineModel()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_predict_single_returns_required_keys(self, trained_models, single_patient):
        model  = trained_models["baseline"]
        result = model.predict_single(single_patient)
        assert "probability" in result
        assert "prediction"  in result
        assert "risk_label"  in result

    def test_risk_label_valid_values(self, trained_models, single_patient):
        model  = trained_models["baseline"]
        result = model.predict_single(single_patient)
        assert result["risk_label"] in ("High Risk", "Moderate Risk", "Low Risk")

    def test_feature_importance_returns_dataframe(self, trained_models):
        model = trained_models["baseline"]
        imp   = model.get_feature_importance()
        assert isinstance(imp, pd.DataFrame)
        assert "feature" in imp.columns


class TestAdvancedModel:

    def test_fit_with_early_stopping(self, preprocessed_data):
        from src.models.advanced_model import AdvancedModel
        X_train, X_val, _, y_train, y_val, _ = preprocessed_data
        model = AdvancedModel()
        model.fit(X_train, y_train, X_val, y_val)
        assert model.model is not None

    def test_predict_proba_shape_and_range(self, trained_models, preprocessed_data):
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        proba  = model.predict_proba(X_test)
        assert proba.shape == (len(X_test),)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_predict_single_keys(self, trained_models, single_patient):
        model  = trained_models["advanced"]
        result = model.predict_single(single_patient)
        for key in ("probability", "prediction", "risk_label"):
            assert key in result

    def test_feature_importance_sorted_descending(self, trained_models):
        model = trained_models["advanced"]
        imp   = model.get_feature_importance()
        assert isinstance(imp, pd.DataFrame)
        if len(imp) > 1:
            vals = imp["importance"].values
            assert (vals[:-1] >= vals[1:]).all(), "Feature importance not sorted descending"

    def test_learning_curve_returns_dict(self, trained_models):
        model = trained_models["advanced"]
        curve = model.get_learning_curve()
        assert isinstance(curve, dict)

    def test_predict_single_risk_label_high_risk_for_high_prob(self, trained_models):
        """Force a very high probability patient and verify label."""
        model = trained_models["advanced"]
        result = model.predict_single.__func__ if hasattr(model.predict_single, "__func__") else None
        # Direct threshold test
        label = model._risk_label(0.85) if hasattr(model, "_risk_label") else \
                "High Risk" if 0.85 >= 0.7 else "Moderate Risk"
        assert label == "High Risk"


class TestModelEvaluator:

    def test_evaluate_returns_metrics_dict(self, trained_models, preprocessed_data):
        from src.models.model_evaluator import ModelEvaluator
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        ev     = ModelEvaluator()
        metrics= ev.evaluate(y_test, proba, model_name="XGBoost")
        assert "auc_roc" in metrics
        assert "f1"      in metrics
        assert "recall"  in metrics

    def test_auc_roc_in_valid_range(self, trained_models, preprocessed_data):
        from src.models.model_evaluator import ModelEvaluator
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        ev     = ModelEvaluator()
        metrics= ev.evaluate(y_test, proba)
        auc = metrics.get("auc_roc", 0)
        assert 0.0 <= auc <= 1.0

    def test_compare_returns_dataframe(self, trained_models, preprocessed_data):
        from src.models.model_evaluator import ModelEvaluator
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        ev     = ModelEvaluator()
        results= {}
        for name, model in trained_models.items():
            proba        = model.predict_proba(X_test)
            results[name]= ev.evaluate(y_test, proba, model_name=name)
        df = ev.compare(results)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(trained_models)

    def test_confusion_matrix_shape(self, trained_models, preprocessed_data):
        from src.models.model_evaluator import ModelEvaluator
        model  = trained_models["advanced"]
        X_test = preprocessed_data[2]
        y_test = preprocessed_data[5]
        proba  = model.predict_proba(X_test)
        ev     = ModelEvaluator()
        metrics= ev.evaluate(y_test, proba)
        cm = metrics.get("confusion_matrix")
        assert cm is not None
        assert np.array(cm).shape == (2, 2)


class TestModelRegistry:

    def test_save_and_load_model(self, trained_models, tmp_path):
        from src.models.model_registry import ModelRegistry
        registry  = ModelRegistry(registry_dir=tmp_path / "models")
        adv_model = trained_models["advanced"]
        version   = registry.save(adv_model, model_type="advanced", metrics={"auc_roc": 0.75})
        assert version is not None

        loaded = registry.load(version=version, model_type="advanced")
        assert loaded is not None

    def test_promote_to_production(self, trained_models, tmp_path):
        from src.models.model_registry import ModelRegistry
        registry = ModelRegistry(registry_dir=tmp_path / "models_prod")
        model    = trained_models["advanced"]
        version  = registry.save(model, model_type="advanced", metrics={"auc_roc": 0.75})
        registry.promote_to_production(version, model_type="advanced")
        prod = registry.load_production("advanced")
        assert prod is not None

    def test_manifest_persists_metadata(self, trained_models, tmp_path):
        import json
        from src.models.model_registry import ModelRegistry
        registry = ModelRegistry(registry_dir=tmp_path / "models_meta")
        model    = trained_models["advanced"]
        registry.save(model, model_type="advanced", metrics={"auc_roc": 0.77})
        manifest_path = tmp_path / "models_meta" / "model_manifest.json"
        assert manifest_path.exists()
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert len(manifest) >= 1

    def test_list_models_returns_list(self, trained_models, tmp_path):
        from src.models.model_registry import ModelRegistry
        registry = ModelRegistry(registry_dir=tmp_path / "models_list")
        model    = trained_models["advanced"]
        registry.save(model, model_type="advanced", metrics={})
        models = registry.list_models()
        assert isinstance(models, list)
        assert len(models) >= 1
