"""Feature preprocessing pipeline for ZI-GMR-Lap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


@dataclass
class PreprocessArtifacts:
    """Stores a fitted transformer and the resulting feature names."""

    transformer: ColumnTransformer
    feature_names: list[str]


def _safe_existing(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    """Filter *cols* to those that actually exist in *df*."""
    return [c for c in cols if c in df.columns]


def build_feature_transformer(
    df: pd.DataFrame,
    count_columns: list[str],
    duration_columns: list[str],
    categorical_columns: list[str],
    exclude_columns: list[str],
) -> ColumnTransformer:
    """Build a sklearn ``ColumnTransformer`` for the manuscript's preprocessing.

    * Count columns: ``log(1+x)`` → z-score
    * Duration columns: ``sqrt`` → z-score
    * Other numeric columns: z-score
    * Categorical columns: one-hot encoding
    """
    used_exclude = set(_safe_existing(df, exclude_columns))
    count_columns = [c for c in _safe_existing(df, count_columns) if c not in used_exclude]
    duration_columns = [c for c in _safe_existing(df, duration_columns) if c not in used_exclude]
    categorical_columns = [
        c for c in _safe_existing(df, categorical_columns) if c not in used_exclude
    ]

    handled = set(count_columns) | set(duration_columns) | set(categorical_columns) | used_exclude
    passthrough_numeric = [
        c
        for c in df.columns
        if c not in handled and pd.api.types.is_numeric_dtype(df[c])
    ]

    count_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("log1p", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    duration_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("sqrt", FunctionTransformer(np.sqrt, validate=False, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if count_columns:
        transformers.append(("count", count_pipe, count_columns))
    if duration_columns:
        transformers.append(("duration", duration_pipe, duration_columns))
    if passthrough_numeric:
        transformers.append(("numeric", numeric_pipe, passthrough_numeric))
    if categorical_columns:
        transformers.append(("categorical", cat_pipe, categorical_columns))

    if not transformers:
        raise ValueError("No feature columns available after exclusions.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def fit_transform_features(
    df: pd.DataFrame,
    count_columns: list[str],
    duration_columns: list[str],
    categorical_columns: list[str],
    exclude_columns: list[str],
) -> tuple[np.ndarray, PreprocessArtifacts]:
    """Fit the preprocessing pipeline on *df* and return the transformed matrix."""
    transformer = build_feature_transformer(
        df, count_columns, duration_columns, categorical_columns, exclude_columns
    )
    # Cast numeric columns to float to avoid dtype mismatch in SimpleImputer
    df_copy = df.copy()
    for col in df_copy.columns:
        if pd.api.types.is_numeric_dtype(df_copy[col]):
            df_copy[col] = df_copy[col].astype(float)
    x = transformer.fit_transform(df_copy)
    feature_names = list(transformer.get_feature_names_out())
    return np.asarray(x, dtype=float), PreprocessArtifacts(
        transformer=transformer, feature_names=feature_names
    )


def transform_features(df: pd.DataFrame, artifacts: PreprocessArtifacts) -> np.ndarray:
    """Apply a previously fitted pipeline to new data."""
    df_copy = df.copy()
    for col in df_copy.columns:
        if pd.api.types.is_numeric_dtype(df_copy[col]):
            df_copy[col] = df_copy[col].astype(float)
    return np.asarray(artifacts.transformer.transform(df_copy), dtype=float)
