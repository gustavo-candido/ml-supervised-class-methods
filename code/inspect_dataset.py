import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import stat_metrics
from paths import outputTo

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

RANDOM_STATE = 42
QUICK_MODEL_SAMPLE = 20000
MAX_CATEGORIES_SHOWN = 10


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def featureTypes(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def printOverview(df: pd.DataFrame, target: str) -> None:
    section("Overview")
    print(f"rows: {len(df)}")
    print(f"columns: {df.shape[1]} ({df.shape[1] - 1} features + target '{target}')")
    print(f"duplicated rows: {df.duplicated().sum()} ({df.duplicated().mean():.1%})")


def printMissing(df: pd.DataFrame) -> None:
    section("Missing values")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("none")
        return
    print(pd.DataFrame({"count": missing, "proportion": missing / len(df)}).round(4))


def printClasses(df: pd.DataFrame, target: str) -> None:
    section("Target classes")
    distribution = stat_metrics.classDistribution(df, target)
    print(distribution.round(4))
    counts = distribution["count"]
    print(f"\nnumber of classes: {len(counts)}")
    print(f"majority / minority ratio: {counts.max() / counts.min():.1f}")


def printFeatureTypes(X: pd.DataFrame) -> None:
    numeric, categorical = featureTypes(X)
    section("Feature types")
    print(f"numeric: {len(numeric)}")
    print(f"categorical: {len(categorical)}")
    for column in categorical:
        values = X[column].value_counts()
        shown = ", ".join(map(str, values.index[:MAX_CATEGORIES_SHOWN]))
        suffix = ", ..." if len(values) > MAX_CATEGORIES_SHOWN else ""
        print(f"  {column}: {len(values)} values ({shown}{suffix})")


def printNumericSummary(X: pd.DataFrame) -> None:
    numeric, _ = featureTypes(X)
    if not numeric:
        return
    section("Numeric summary")
    summary = stat_metrics.summary(X, numeric)
    summary["distinct"] = X[numeric].nunique()
    print(summary.round(3))


def printCorrelations(X: pd.DataFrame, y: pd.Series) -> None:
    numeric, _ = featureTypes(X)
    if not numeric or y.nunique() > 2:
        return
    positiveClass = y.value_counts().index[-1]
    section(f"Correlation with target (numeric features, '{positiveClass}' = 1)")
    encoded = (y == positiveClass).astype(int)
    correlations = X[numeric].corrwith(encoded).sort_values(key=abs, ascending=False)
    print(correlations.round(3))


def buildQuickModel(X: pd.DataFrame) -> Pipeline:
    numeric, categorical = featureTypes(X)
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("logistic", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def printQuickModel(X: pd.DataFrame, y: pd.Series) -> None:
    section(f"Quick model (3-fold CV, up to {QUICK_MODEL_SAMPLE} rows, macro F1)")
    if len(X) > QUICK_MODEL_SAMPLE:
        X = X.sample(QUICK_MODEL_SAMPLE, random_state=RANDOM_STATE)
        y = y.loc[X.index]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "always majority class": DummyClassifier(strategy="most_frequent"),
        "logistic regression": buildQuickModel(X),
    }
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=folds, scoring="f1_macro")
        print(f"{name:>22}: {scores.mean():.4f} (std {scores.std():.4f})")


def keepTopClasses(df: pd.DataFrame, target: str, count: int) -> pd.DataFrame:
    top = df[target].value_counts().index[:count]
    return df[df[target].isin(top)]


def main():
    parser = argparse.ArgumentParser(description="Quick inspection of a candidate dataset.")
    parser.add_argument("path", type=Path)
    parser.add_argument("target")
    parser.add_argument("--drop", nargs="*", default=[], help="columns to ignore")
    parser.add_argument("--top-classes", type=int, help="keep only the N most frequent classes")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.path)
    missingColumns = [c for c in [args.target, *args.drop] if c not in df.columns]
    if missingColumns:
        parser.error(f"columns not found: {missingColumns}. Available: {df.columns.tolist()}")

    df = df.drop(columns=args.drop)
    if args.top_classes:
        df = keepTopClasses(df, args.target, args.top_classes)
    X, y = df.drop(columns=args.target), df[args.target]

    with outputTo("inspect", args.path.stem):
        printOverview(df, args.target)
        printMissing(df)
        printClasses(df, args.target)
        printFeatureTypes(X)
        printNumericSummary(X)
        printCorrelations(X, y)
        if not args.skip_model:
            printQuickModel(X, y)


if __name__ == "__main__":
    main()
