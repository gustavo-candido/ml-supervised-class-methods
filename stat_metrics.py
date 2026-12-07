from pathlib import Path
import pandas as pd

def mean(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].mean()


def variance(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].var()


def std(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].std()


def minimum(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].min()


def median(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].median()


def maximum(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].max()


def summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "mean": mean(df, columns),
        "variance": variance(df, columns),
        "std": std(df, columns),
        "min": minimum(df, columns),
        "median": median(df, columns),
        "max": maximum(df, columns),
    })


def classDistribution(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return pd.DataFrame({
        "count": df[target].value_counts(),
        "proportion": df[target].value_counts(normalize=True),
    })
