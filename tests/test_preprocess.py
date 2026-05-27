import pytest
import pandas as pd

from scripts.preprocess import clean_amount, preprocess_transactions, scale_features


# ─── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def numeric_df():
    return pd.DataFrame({
        'date': ['2023-01-01', '2023-01-02', '2023-01-03'],
        'amount': [100.0, 200.0, 300.0],
        'merchant': ['Store A', 'Store B', 'Store C'],
    })


@pytest.fixture
def symbol_amount_df():
    return pd.DataFrame({
        'date': ['2023-01-01', '2023-01-02', '2023-01-03'],
        'amount': ['$100.50', '€200.00', '£300.75'],
        'merchant': ['Store A', 'Store B', 'Store C'],
    })


@pytest.fixture
def nan_df():
    return pd.DataFrame({
        'date': ['2023-01-01', None, '2023-01-03'],
        'amount': [100.0, None, 300.0],
        'merchant': ['Store A', 'Store B', None],
    })


@pytest.fixture
def empty_df():
    return pd.DataFrame(columns=['date', 'amount', 'merchant'])


# ─── scale_features ────────────────────────────────────────────────────────────

class TestScaleFeatures:

    def test_returns_dataframe_and_scaler(self, numeric_df):
        scaled, scaler = scale_features(numeric_df, ['amount'])
        assert isinstance(scaled, pd.DataFrame)
        assert scaler is not None

    def test_standard_scaler_mean_near_zero(self, numeric_df):
        scaled, _ = scale_features(numeric_df, ['amount'])
        assert abs(scaled['amount'].mean()) < 1e-10

    def test_standard_scaler_unit_variance(self, numeric_df):
        scaled, _ = scale_features(numeric_df, ['amount'])
        # population std (ddof=0) produced by StandardScaler should equal 1.0
        assert abs(scaled['amount'].std(ddof=0) - 1.0) < 1e-10

    def test_minmax_scaler_min_is_zero(self, numeric_df):
        scaled, _ = scale_features(numeric_df, ['amount'], scaler_type='minmax')
        assert scaled['amount'].min() == pytest.approx(0.0)

    def test_minmax_scaler_max_is_one(self, numeric_df):
        scaled, _ = scale_features(numeric_df, ['amount'], scaler_type='minmax')
        assert scaled['amount'].max() == pytest.approx(1.0)

    def test_empty_dataframe_returns_empty_and_none(self, empty_df):
        scaled, scaler = scale_features(empty_df, ['amount'])
        assert scaled.empty
        assert scaler is None

    def test_original_dataframe_not_mutated(self, numeric_df):
        original = numeric_df['amount'].copy()
        scale_features(numeric_df, ['amount'])
        pd.testing.assert_series_equal(numeric_df['amount'], original)

    def test_invalid_scaler_type_raises_value_error(self, numeric_df):
        with pytest.raises(ValueError, match="Unknown scaler_type"):
            scale_features(numeric_df, ['amount'], scaler_type='robust')

    def test_non_scaled_columns_unchanged(self):
        df = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [10.0, 20.0, 30.0]})
        scaled, _ = scale_features(df, ['a'])
        pd.testing.assert_series_equal(scaled['b'], df['b'])

    def test_multiple_columns_scaled_together(self):
        df = pd.DataFrame({'x': [1.0, 2.0, 3.0], 'y': [10.0, 20.0, 30.0]})
        scaled, _ = scale_features(df, ['x', 'y'])
        assert abs(scaled['x'].mean()) < 1e-10
        assert abs(scaled['y'].mean()) < 1e-10

    def test_identical_values_produce_zeros(self):
        # Zero-variance feature: StandardScaler centres to 0 with scale set to 1
        df = pd.DataFrame({'amount': [5.0, 5.0, 5.0]})
        scaled, _ = scale_features(df, ['amount'])
        assert (scaled['amount'] == pytest.approx(0.0)).all()

    def test_returned_scaler_can_transform_new_data(self, numeric_df):
        _, scaler = scale_features(numeric_df, ['amount'])
        new = pd.DataFrame({'amount': [150.0]})
        transformed = scaler.transform(new[['amount']])
        assert transformed.shape == (1, 1)

    def test_output_shape_matches_input(self, numeric_df):
        scaled, _ = scale_features(numeric_df, ['amount'])
        assert scaled.shape == numeric_df.shape


# ─── clean_amount ──────────────────────────────────────────────────────────────

class TestCleanAmount:

    def test_removes_dollar_sign(self):
        df = pd.DataFrame({'amount': ['$100.50']})
        result = clean_amount(df)
        assert result['amount'].iloc[0] == pytest.approx(100.50)

    def test_removes_multiple_currency_symbols(self, symbol_amount_df):
        result = clean_amount(symbol_amount_df)
        assert list(result['amount']) == pytest.approx([100.50, 200.00, 300.75])

    def test_numeric_strings_pass_through(self):
        df = pd.DataFrame({'amount': ['100.0', '200.0']})
        result = clean_amount(df)
        assert list(result['amount']) == pytest.approx([100.0, 200.0])

    def test_numeric_floats_pass_through(self):
        df = pd.DataFrame({'amount': [100.0, 200.0]})
        result = clean_amount(df)
        assert list(result['amount']) == pytest.approx([100.0, 200.0])

    def test_non_numeric_becomes_nan(self):
        df = pd.DataFrame({'amount': ['abc', 'xyz']})
        result = clean_amount(df)
        assert result['amount'].isna().all()

    def test_empty_dataframe_returns_empty(self, empty_df):
        result = clean_amount(empty_df)
        assert result.empty

    def test_original_not_mutated(self, symbol_amount_df):
        original = symbol_amount_df['amount'].copy()
        clean_amount(symbol_amount_df)
        pd.testing.assert_series_equal(symbol_amount_df['amount'], original)

    def test_mixed_valid_and_invalid(self):
        df = pd.DataFrame({'amount': ['$50.00', 'bad', '£75.00']})
        result = clean_amount(df)
        assert result['amount'].iloc[0] == pytest.approx(50.00)
        assert pd.isna(result['amount'].iloc[1])
        assert result['amount'].iloc[2] == pytest.approx(75.00)


# ─── preprocess_transactions ───────────────────────────────────────────────────

class TestPreprocessTransactions:

    def test_returns_dataframe(self, tmp_path, numeric_df):
        csv = tmp_path / 'txn.csv'
        numeric_df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert isinstance(result, pd.DataFrame)

    def test_date_column_is_datetime(self, tmp_path, numeric_df):
        csv = tmp_path / 'txn.csv'
        numeric_df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert pd.api.types.is_datetime64_any_dtype(result['date'])

    def test_amount_is_numeric_after_symbol_cleaning(self, tmp_path, symbol_amount_df):
        csv = tmp_path / 'txn.csv'
        symbol_amount_df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert pd.api.types.is_float_dtype(result['amount'])

    def test_amount_values_correct_after_cleaning(self, tmp_path, symbol_amount_df):
        csv = tmp_path / 'txn.csv'
        symbol_amount_df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert list(result['amount']) == pytest.approx([100.50, 200.00, 300.75])

    def test_dropna_removes_incomplete_rows(self, tmp_path, nan_df):
        csv = tmp_path / 'txn.csv'
        nan_df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert result.isnull().sum().sum() == 0
        assert len(result) < len(nan_df)

    def test_empty_csv_returns_empty_dataframe(self, tmp_path):
        csv = tmp_path / 'empty.csv'
        pd.DataFrame(columns=['date', 'amount', 'merchant']).to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert result.empty

    def test_all_nan_rows_produce_empty_result(self, tmp_path):
        df = pd.DataFrame({'date': [None], 'amount': [None], 'merchant': [None]})
        csv = tmp_path / 'all_nan.csv'
        df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert result.empty

    def test_valid_rows_fully_preserved(self, tmp_path, numeric_df):
        csv = tmp_path / 'txn.csv'
        numeric_df.to_csv(csv, index=False)
        result = preprocess_transactions(str(csv))
        assert len(result) == len(numeric_df)
