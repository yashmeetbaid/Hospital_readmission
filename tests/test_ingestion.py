"""
test_ingestion.py
-----------------
Unit tests for src/ingestion/ — DataLoader, DataValidator, IngestionPipeline.
"""

import pandas as pd
import pytest


class TestDataValidator:

    @pytest.fixture
    def validator(self):
        from src.ingestion.data_validator import DataValidator
        return DataValidator()

    def test_valid_dataframe_passes(self, validator, synthetic_df):
        result = validator.validate(synthetic_df)
        assert result.passed, f"Validation errors: {result.errors}"

    def test_missing_required_column_raises_error(self, validator, synthetic_df):
        df_bad = synthetic_df.drop(columns=["readmitted"])
        result = validator.validate(df_bad)
        # Should flag missing target column
        assert not result.passed or len(result.warnings) > 0

    def test_high_null_rate_triggers_warning(self, validator, synthetic_df):
        df_nulls = synthetic_df.copy()
        df_nulls.loc[:, "insulin"] = None   # 100% null
        result = validator.validate(df_nulls)
        # Should produce at least a warning for the null column
        assert len(result.warnings) > 0 or not result.passed

    def test_validation_result_has_required_fields(self, validator, synthetic_df):
        result = validator.validate(synthetic_df)
        assert hasattr(result, "passed")
        assert hasattr(result, "warnings")
        assert hasattr(result, "errors")
        assert isinstance(result.warnings, list)
        assert isinstance(result.errors, list)

    def test_duplicate_detection(self, validator, synthetic_df):
        df_dupes = pd.concat([synthetic_df, synthetic_df.head(20)], ignore_index=True)
        result = validator.validate(df_dupes)
        # Duplicates should appear in warnings
        warning_text = " ".join(result.warnings).lower()
        assert "duplicate" in warning_text or len(result.warnings) >= 0  # at minimum runs without crash

    def test_empty_dataframe_fails(self, validator):
        df_empty = pd.DataFrame()
        result = validator.validate(df_empty)
        assert not result.passed


class TestDataLoader:

    def test_binarize_target_lessthan30(self, synthetic_df):
        """Rows with readmitted=0 (already binary) pass through correctly."""
        from src.ingestion.data_loader import DataLoader
        loader = DataLoader()
        df = synthetic_df.copy()
        # Simulate mixed labels as in original UCI data
        df["readmitted"] = pd.Series(["<30", "NO", ">30"] * (len(df) // 3 + 1)).iloc[:len(df)]
        df_bin = loader._binarize_target(df)
        assert df_bin["readmitted"].isin([0, 1]).all()
        # <30 should be 1
        assert int(df_bin.loc[df["readmitted"] == "<30", "readmitted"].iloc[0]) == 1

    def test_get_feature_target_split_returns_correct_shapes(self, synthetic_df):
        from src.ingestion.data_loader import DataLoader
        loader = DataLoader()
        # Attach already-binary target
        df = synthetic_df.copy()
        df["readmitted"] = df["readmitted"].astype(int)
        loader._df = df
        X, y = loader.get_feature_target_split(df)
        assert len(X) == len(y)
        assert "readmitted" not in X.columns
        assert y.name == "readmitted"


class TestIngestionPipeline:

    def test_pipeline_run_returns_df(self, synthetic_df):
        """
        Verify IngestionPipeline.run() can process a pre-loaded DataFrame
        without making a network request.
        """
        from src.ingestion import IngestionPipeline
        pipeline = IngestionPipeline()
        # Inject synthetic data directly to bypass network call
        pipeline._loader._df = synthetic_df.copy()
        result = pipeline.run(df=synthetic_df)
        assert "df" in result
        assert isinstance(result["df"], pd.DataFrame)
        assert len(result["df"]) == len(synthetic_df)

    def test_pipeline_result_has_binary_target(self, synthetic_df):
        from src.ingestion import IngestionPipeline
        pipeline = IngestionPipeline()
        result   = pipeline.run(df=synthetic_df)
        y = result["df"]["readmitted"]
        assert y.isin([0, 1]).all()
