from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from pca_projection import (
    FIGURES_DIR,
    componentLoadings,
    explainedVariance,
    fitPca,
    plotDecisionBoundaries,
    plotProjection,
    projectDataset,
)
import knn_model
import logistic_model
import stat_metrics
import svm_model

TARGET = "Diabetes_binary"
DATASET_PATH = Path("data/diabetes.csv")
SVM_SAMPLE_SIZE = 10000
KNN_SAMPLE_SIZE = SVM_SAMPLE_SIZE
RANDOM_STATE = 42

def readDataset(
    path: Path,
    split: bool = False,
    trainSize: float = 0.8,
) -> list[pd.DataFrame]:
    data = pd.read_csv(path)

    if not split:
        return [data, data.iloc[0:0]]

    training, test = train_test_split(
        data,
        train_size=trainSize,
        stratify=data[TARGET],
        random_state=RANDOM_STATE,
    )
    return [training, test]


def stratifiedSample(df: pd.DataFrame, size: int) -> pd.DataFrame:
    sample, _ = train_test_split(
        df,
        train_size=size,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )
    return sample


def evaluate(yTrue: pd.Series, yPred: np.ndarray, positiveLabel: int = 1) -> dict:
    return {
        "accuracy": accuracy_score(yTrue, yPred),
        "precision": precision_score(yTrue, yPred, pos_label=positiveLabel, zero_division=0),
        "recall": recall_score(yTrue, yPred, pos_label=positiveLabel, zero_division=0),
        "f1": f1_score(yTrue, yPred, pos_label=positiveLabel, zero_division=0),
        "confusion_matrix": confusion_matrix(yTrue, yPred),
    }


def formatRatio(part: int, total: int) -> str:
    if total == 0:
        return f"{part} of 0 (n/a)"
    return f"{part} of {total} ({part / total:.1%})"


def printEvaluation(metrics: dict) -> None:
    for name in ["accuracy", "precision", "recall", "f1"]:
        print(f"{name:>9}: {metrics[name]:.4f}")

    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    matrix = pd.DataFrame(
        [[f"TN {tn}", f"FP {fp}"], [f"FN {fn}", f"TP {tp}"]],
        index=["actual 0", "actual 1"],
        columns=["predicted 0", "predicted 1"],
    )
    print("\nConfusion matrix:")
    print(matrix)

    print("\nSummary:")
    print(f"  positives found:            {formatRatio(tp, tp + fn)}")
    print(f"  positives missed:           {formatRatio(fn, tp + fn)}")
    print(f"  correct positive alerts:    {formatRatio(tp, tp + fp)}")
    print(f"  false alarms on negatives:  {formatRatio(fp, tn + fp)}")


def predictAlwaysNegative(features: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(features), dtype=int)


def splitFeatures(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=TARGET), df[TARGET]


def runSvm(training: pd.DataFrame, test: pd.DataFrame) -> None:
    XTrain, yTrain = splitFeatures(stratifiedSample(training, SVM_SAMPLE_SIZE))
    XTest, yTest = splitFeatures(test)

    for kernel in ["linear", "rbf"]:
        search = svm_model.trainSvm(kernel, XTrain, yTrain)
        printSearch(f"SVM ({kernel})", search, XTest, yTest)


def test():
    data, _ = readDataset(DATASET_PATH)
    columns = data.columns.drop(TARGET).tolist()

    print("Summary Statistics:")
    print(stat_metrics.summary(data, columns))

    print("\nClass distribution:")
    print(stat_metrics.classDistribution(data, TARGET))

    yPred = predictAlwaysNegative(data.drop(columns=TARGET))

    print("\nBaseline:")
    printEvaluation(evaluate(data[TARGET], yPred))

    training, test = readDataset(DATASET_PATH, split=True)
    runSvm(training, test)

def printSearch(title: str, search, X: pd.DataFrame, y: pd.Series) -> None:
    print(f"\n{title}")
    print(f"best params: {search.best_params_}")
    print(f"cv f1: {search.best_score_}")
    printEvaluation(evaluate(y, search.predict(X)))


def runLogistic(training: pd.DataFrame, test: pd.DataFrame) -> None:
    XTrain, yTrain = splitFeatures(training)
    XTest, yTest = splitFeatures(test)

    search = logistic_model.trainLogistic(XTrain, yTrain)
    printSearch("Logistic regression", search, XTest, yTest)


def runPcaModels(training: pd.DataFrame, test: pd.DataFrame, data: pd.DataFrame) -> None:
    XTrain, yTrain = splitFeatures(training)
    XTest, yTest = splitFeatures(test)
    X, y = splitFeatures(data)

    pca = fitPca(XTrain)
    variance = explainedVariance(pca)

    print(f"Explained variance: {variance.round(4)} (total {variance.sum():.4f})")
    print("\nLoadings:")
    print(componentLoadings(pca, XTrain.columns.tolist()).round(2))

    projected = projectDataset(pca, X)
    plotProjection(projected, y, variance, FIGURES_DIR / "pca_projection.png")

    XSample, ySample = splitFeatures(stratifiedSample(training, SVM_SAMPLE_SIZE))
    PSample = projectDataset(pca, XSample)
    PTrain = projectDataset(pca, XTrain)
    PTest = projectDataset(pca, XTest)

    models = {}
    for kernel in ["linear", "rbf"]:
        search = svm_model.trainSvm(kernel, PSample, ySample)
        printSearch(f"SVM PCA ({kernel})", search, PTest, yTest)
        models[f"SVM {kernel}"] = search

    search = logistic_model.trainLogistic(PTrain, yTrain)
    printSearch("Logistic regression PCA", search, PTest, yTest)
    models["Regressão logística"] = search

    plotDecisionBoundaries(
        models,
        projected,
        y,
        variance,
        FIGURES_DIR / "pca_boundaries.png",
        marginModels=("SVM linear", "SVM rbf"),
    )


def runKnn(training: pd.DataFrame, test: pd.DataFrame) -> None:
    sample = stratifiedSample(training, KNN_SAMPLE_SIZE)
    XTrain, yTrain = splitFeatures(sample)
    XTest, yTest = splitFeatures(test)

    threshold = yTrain.mean()
    search = knn_model.trainKnn(XTrain, yTrain, threshold)

    print(f"\nkNN (threshold {threshold:.4f})")
    print(knn_model.scoresByK(search).round(4))

    printSearch("kNN on training sample", search, XTrain, yTrain)
    printSearch("kNN on test", search, XTest, yTest)


def main():
    training, test = readDataset(DATASET_PATH, split=True)
    data, _ = readDataset(DATASET_PATH)
    # runLogistic(training, test)
    # runPcaModels(training, test, data)
    runKnn(training, test)


if __name__ == "__main__":
    main()
