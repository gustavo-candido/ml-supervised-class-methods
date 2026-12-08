import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PARAM_GRID = {
    "logistic__C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
}


def buildLogisticSearch(folds: int = 5, randomState: int = 42) -> GridSearchCV:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    return GridSearchCV(
        pipeline,
        PARAM_GRID,
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=randomState),
        scoring="f1",
        n_jobs=-1,
    )


def trainLogistic(
    X: pd.DataFrame,
    y: pd.Series,
    folds: int = 5,
    randomState: int = 42,
) -> GridSearchCV:
    search = buildLogisticSearch(folds, randomState)
    search.fit(X, y)
    return search
