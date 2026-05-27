import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def preprocess_transactions(filepath):
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df['amount'] = df['amount'].replace(r'[^\d.]', '', regex=True)
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
    df = df.dropna()
    return df


def clean_amount(df):
    """Remove non-numeric characters from the amount column and convert to float."""
    result = df.copy()
    result['amount'] = result['amount'].replace(r'[^\d.]', '', regex=True)
    result['amount'] = pd.to_numeric(result['amount'], errors='coerce')
    return result


def scale_features(df, columns, scaler_type='standard'):
    """Scale numeric columns using StandardScaler or MinMaxScaler.

    Returns (scaled_df, fitted_scaler). Returns (empty_df copy, None) for empty input.
    """
    if df.empty:
        return df.copy(), None

    if scaler_type == 'standard':
        scaler = StandardScaler()
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(
            f"Unknown scaler_type: '{scaler_type}'. Use 'standard' or 'minmax'."
        )

    result = df.copy()
    result[columns] = scaler.fit_transform(df[columns])
    return result, scaler
