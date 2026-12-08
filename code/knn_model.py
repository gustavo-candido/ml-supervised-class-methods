import pandas as pd
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

K_VALUES = [1, 5, 15, 51, 101, 201, 501, 1001, 1501, 2001, 3001]


def paramGrid(trainingSize: int, folds: int) -> dict:
    largestFoldSize = trainingSize - trainingSize // folds
    return {"estimator__knn__n_neighbors": [k for k in K_VALUES if k < largestFoldSize]}


def buildKnnSearch(
    threshold: float,
    trainingSize: int,
    folds: int = 5,
    randomState: int = 42,
) -> GridSearchCV:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    model = FixedThresholdClassifier(pipeline, threshold=threshold, response_method="predict_proba")
    return GridSearchCV(
        model,
        paramGrid(trainingSize, folds),
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=randomState),
        scoring="f1",
        n_jobs=-1,
        return_train_score=True,
    )


def trainKnn(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    folds: int = 5,
    randomState: int = 42,
) -> GridSearchCV:
    search = buildKnnSearch(threshold, len(X), folds, randomState)
    search.fit(X, y)
    return search


def scoresByK(search: GridSearchCV) -> pd.DataFrame:
    results = search.cv_results_
    return pd.DataFrame({
        "k": results["param_estimator__knn__n_neighbors"],
        "train f1": results["mean_train_score"],
        "cv f1": results["mean_test_score"],
        "cv f1 std": results["std_test_score"],
    }).set_index("k")
