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
from pca_projection import (
    FIGURES_DIR,
    componentLoadings,
    explainedVariance,
    fitPca,
    plotDecisionBoundaries,
    plotProjection,
    projectDataset,
)
import logistic_model
import stat_metrics
import svm_model

TARGET = "Diabetes_binary"
DATASET_PATH = Path("data/diabetes.csv")
SVM_SAMPLE_SIZE = 10000

def readDataset(
    path: Path,
    split: bool = False,
    trainSize: float = 0.8,
) -> list[pd.DataFrame]:
    data = pd.read_csv(path)

    if not split:
        return [data, data.iloc[0:0]]

    # TODO: Swap to random split:
    n = int(len(data) * trainSize)
    training = data.iloc[:n]
    test = data.iloc[n:]
    return [training, test]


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
    # TODO: Swap to random sample of training data:
    XTrain, yTrain = splitFeatures(training.iloc[:SVM_SAMPLE_SIZE])
    XTest, yTest = splitFeatures(test)

    for kernel in ["linear", "rbf"]:
        search = svm_model.trainSvm(kernel, XTrain, yTrain)
        print(f"\nSVM ({kernel})")
        print(f"best params: {search.best_params_}")
        print(f"cv f1: {search.best_score_}")
        printEvaluation(evaluate(yTest, search.predict(XTest)))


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

def runSvmPca(training: pd.DataFrame, test: pd.DataFrame, data: pd.DataFrame) -> None:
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

    # TODO: Swap to random sample of training data:
    PTrain = projectDataset(pca, XTrain.iloc[:SVM_SAMPLE_SIZE])
    PTest = projectDataset(pca, XTest)

    models = {}
    for kernel in ["linear", "rbf"]:
        search = svm_model.trainSvm(kernel, PTrain, yTrain.iloc[:SVM_SAMPLE_SIZE])
        print(f"\nSVM PCA ({kernel})")
        print(f"best params: {search.best_params_}")
        print(f"cv f1: {search.best_score_}")
        printEvaluation(evaluate(yTest, search.predict(PTest)))
        models[f"SVM {kernel}"] = search

    plotDecisionBoundaries(models, projected, y, variance, FIGURES_DIR / "svm_pca_boundary.png")


def runLogistic(training: pd.DataFrame, test: pd.DataFrame, data: pd.DataFrame) -> None:
    XTrain, yTrain = splitFeatures(training)
    XTest, yTest = splitFeatures(test)
    X, y = splitFeatures(data)

    search = logistic_model.trainLogistic(XTrain, yTrain)
    print("\nLogistic regression")
    print(f"best params: {search.best_params_}")
    print(f"cv f1: {search.best_score_}")
    printEvaluation(evaluate(yTest, search.predict(XTest)))

    pca = fitPca(XTrain)
    PTrain = projectDataset(pca, XTrain)
    PTest = projectDataset(pca, XTest)

    pcaSearch = logistic_model.trainLogistic(PTrain, yTrain)
    print("\nLogistic regression PCA")
    print(f"best params: {pcaSearch.best_params_}")
    print(f"cv f1: {pcaSearch.best_score_}")
    printEvaluation(evaluate(yTest, pcaSearch.predict(PTest)))

    plotDecisionBoundaries(
        {"Regressão logística": pcaSearch},
        projectDataset(pca, X),
        y,
        explainedVariance(pca),
        FIGURES_DIR / "logistic_pca_boundary.png",
        showMargin=False,
    )


def main():
    training, test = readDataset(DATASET_PATH, split=True)
    data, _ = readDataset(DATASET_PATH)
    runLogistic(training, test, data)


if __name__ == "__main__":
    main()
