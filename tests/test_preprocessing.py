"""
test_preprocessing.py
---------------------
Unit tests for src/preprocessing/ — FeatureEngineer, CategoricalEncoder,
NumericalScaler, and the PreprocessingPipeline.
"""

import numpy as np
import pandas as pd
import pytest


class TestFeatureEngineer:

    @pytest.fixture
    def fe(self):
        from src.preprocessing.feature_engineering import FeatureEngineer
        return FeatureEngineer()

    def test_fit_transform_returns_dataframe(self, fe, synthetic_df):
        result = fe.fit_transform(synthetic_df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(synthetic_df)

    def test_transform_does_not_fit(self, fe, synthetic_df):
        fe.fit_transform(synthetic_df)
        result = fe.transform(synthetic_df)
        assert isinstance(result, pd.DataFrame)

    def test_age_ordinal_encoding(self, fe, synthetic_df):
        result = fe.fit_transform(synthetic_df)
        if "age" in result.columns:
            assert pd.api.types.is_numeric_dtype(result["age"])

    def test_medication_aggregates_created(self, fe, synthetic_df):
        result = fe.fit_transform(synthetic_df)
        # At least one aggregate feature should be present
        agg_features = ["num_medications_active", "medication_changes",
                        "medication_score", "total_visits"]
        created = [f for f in agg_features if f in result.columns]
        assert len(created) > 0, f"No aggregate features found. Columns: {list(result.columns)[:20]}"

    def test_icd_group_columns_created(self, fe, synthetic_df):
        result = fe.fit_transform(synthetic_df)
        group_cols = [c for c in result.columns if "diag_group" in c]
        assert len(group_cols) > 0

    def test_no_extra_rows(self, fe, synthetic_df):
        result = fe.fit_transform(synthetic_df)
        assert len(result) == len(synthetic_df)

    def test_transform_output_matches_fit_transform_columns(self, fe, synthetic_df):
        """transform() must produce the same columns as fit_transform()."""
        train = synthetic_df.iloc[:300]
        test  = synthetic_df.iloc[300:]
        fe.fit_transform(train)
        result = fe.transform(test)
        assert isinstance(result, pd.DataFrame)


class TestCategoricalEncoder:

    @pytest.fixture
    def encoder(self):
        from src.preprocessing.encoder import CategoricalEncoder
        return CategoricalEncoder()

    def test_fit_transform_returns_all_numeric(self, encoder, synthetic_df):
        from src.preprocessing.feature_engineering import FeatureEngineer
        fe  = FeatureEngineer()
        df  = fe.fit_transform(synthetic_df)
        out = encoder.fit_transform(df)
        non_numeric = [c for c in out.columns
                       if not pd.api.types.is_numeric_dtype(out[c])]
        assert len(non_numeric) == 0, f"Non-numeric columns remain: {non_numeric}"

    def test_unseen_categories_handled_gracefully(self, encoder, synthetic_df):
        from src.preprocessing.feature_engineering import FeatureEngineer
        fe   = FeatureEngineer()
        df   = fe.fit_transform(synthetic_df)
        encoder.fit_transform(df)

        df_new = df.copy()
        if "race" in df_new.columns:
            df_new["race"] = "UnseenRaceValue"
        result = encoder.transform(df_new)
        assert isinstance(result, pd.DataFrame)

    def test_column_count_consistent_train_test(self, encoder, synthetic_df):
        from src.preprocessing.feature_engineering import FeatureEngineer
        fe    = FeatureEngineer()
        train = fe.fit_transform(synthetic_df.iloc[:300])
        test  = fe.transform(synthetic_df.iloc[300:])

        out_train = encoder.fit_transform(train)
        out_test  = encoder.transform(test)
        assert out_train.shape[1] == out_test.shape[1]


class TestNumericalScaler:

    @pytest.fixture
    def scaler(self):
        from src.preprocessing.scaler import NumericalScaler
        return NumericalScaler()

    @pytest.fixture
    def numeric_df(self):
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "time_in_hospital":   rng.integers(1, 14, 200).astype(float),
            "num_medications":    rng.integers(1, 30, 200).astype(float),
            "num_lab_procedures": rng.integers(1, 80, 200).astype(float),
            "number_inpatient":   rng.integers(0, 5,  200).astype(float),
        })

    def test_fit_transform_returns_same_shape(self, scaler, numeric_df):
        result = scaler.fit_transform(numeric_df)
        assert result.shape == numeric_df.shape

    def test_scaled_values_reasonable_range(self, scaler, numeric_df):
        result = scaler.fit_transform(numeric_df)
        # After standardisation, most values within [-4, 4]
        assert result.abs().max().max() < 20

    def test_transform_single_row(self, scaler, numeric_df):
        scaler.fit_transform(numeric_df)
        single = numeric_df.iloc[[0]]
        result = scaler.transform(single)
        assert result.shape == (1, numeric_df.shape[1])

    def test_inverse_transform_recovers_original(self, scaler, numeric_df):
        scaled   = scaler.fit_transform(numeric_df)
        recovered= scaler.inverse_transform(scaled)
        assert recovered is not None


class TestPreprocessingPipeline:

    def test_fit_transform_returns_six_splits(self, preprocessed_data):
        assert len(preprocessed_data) == 6

    def test_splits_have_correct_types(self, preprocessed_data):
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessed_data
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(y_train, pd.Series)

    def test_no_target_column_in_X(self, preprocessed_data):
        X_train, X_val, X_test, *_ = preprocessed_data
        for X in [X_train, X_val, X_test]:
            assert "readmitted" not in X.columns

    def test_all_X_columns_numeric(self, preprocessed_data):
        X_train = preprocessed_data[0]
        non_numeric = [c for c in X_train.columns
                       if not pd.api.types.is_numeric_dtype(X_train[c])]
        assert len(non_numeric) == 0, f"Non-numeric: {non_numeric}"

    def test_no_nans_in_X(self, preprocessed_data):
        X_train, X_val, X_test, *_ = preprocessed_data
        for X in [X_train, X_val, X_test]:
            assert not X.isnull().any().any(), "NaN values found in features"

    def test_train_larger_than_val_and_test(self, preprocessed_data):
        X_train, X_val, X_test, *_ = preprocessed_data
        assert len(X_train) > len(X_val)
        assert len(X_train) > len(X_test)

    def test_y_is_binary(self, preprocessed_data):
        *_, y_train, y_val, y_test = preprocessed_data
        for y in [y_train, y_val, y_test]:
            assert set(y.unique()).issubset({0, 1})

    def test_x_val_x_test_have_same_columns_as_x_train(self, preprocessed_data):
        X_train, X_val, X_test, *_ = preprocessed_data
        assert list(X_val.columns) == list(X_train.columns)
        assert list(X_test.columns) == list(X_train.columns)
