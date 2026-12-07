import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PARAM_GRIDS = {
    "linear": {
        "svc__C": [0.01, 0.1, 1, 10],
    },
    "rbf": {
        "svc__C": [0.1, 1, 10],
        "svc__gamma": ["scale", 0.01, 0.1],
    },
}

def buildSvmSearch(kernel: str, folds: int = 5) -> GridSearchCV:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel=kernel, class_weight="balanced")),
    ])
    return GridSearchCV(
        pipeline,
        PARAM_GRIDS[kernel],
        cv=folds,
        scoring="f1",
        n_jobs=-1,
    )

def trainSvm(
        kernel: str,
        X: pd.DataFrame,
        y: pd.Series,
        folds: int = 5
    ) -> GridSearchCV:
    search = buildSvmSearch(kernel, folds)
    search.fit(X, y)
    return search
