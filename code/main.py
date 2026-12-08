import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import knn_model
import logistic_model
import stat_metrics
import svm_model
from paths import DATA_DIR, outputDir, outputTo
from pca_projection import (
    componentLoadings,
    explainedVariance,
    fitPca,
    plotDecisionBoundaries,
    plotProjection,
    projectDataset,
)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

SVM_SAMPLE_SIZE = 10000
KNN_SAMPLE_SIZE = SVM_SAMPLE_SIZE
RANDOM_STATE = 42


@dataclass(frozen=True)
class Dataset:
    name: str
    path: Path
    target: str
    plotGridSize: int
    plotMinPerCell: int


DATASETS = {
    "diabetes": Dataset("diabetes", DATA_DIR / "diabetes.csv", "Diabetes_binary", plotGridSize=50, plotMinPerCell=20),
    "rice": Dataset("rice", DATA_DIR / "rice.csv", "Class", plotGridSize=25, plotMinPerCell=3),
}
METHODS = ["stats", "svm", "logistic", "knn", "pca"]


def readDataset(
    dataset: Dataset,
    split: bool = False,
    trainSize: float = 0.8,
) -> list[pd.DataFrame]:
    data = pd.read_csv(dataset.path)

    if not split:
        return [data, data.iloc[0:0]]

    training, test = train_test_split(
        data,
        train_size=trainSize,
        stratify=data[dataset.target],
        random_state=RANDOM_STATE,
    )
    return [training, test]


def stratifiedSample(df: pd.DataFrame, target: str, size: int) -> pd.DataFrame:
    if size >= len(df):
        return df
    sample, _ = train_test_split(
        df,
        train_size=size,
        stratify=df[target],
        random_state=RANDOM_STATE,
    )
    return sample


def splitFeatures(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=target), df[target]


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


def printSearch(title: str, search, X: pd.DataFrame, y: pd.Series) -> None:
    print(f"\n{title}")
    print(f"best params: {search.best_params_}")
    print(f"cv f1: {search.best_score_}")
    printEvaluation(evaluate(y, search.predict(X)))


def predictAlwaysNegative(features: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(features), dtype=int)


def runStats(dataset: Dataset, data: pd.DataFrame, test: pd.DataFrame) -> None:
    columns = data.columns.drop(dataset.target).tolist()

    print("\nSummary statistics:")
    print(stat_metrics.summary(data, columns))

    print("\nClass distribution:")
    print(stat_metrics.classDistribution(data, dataset.target))

    XTest, yTest = splitFeatures(test, dataset.target)
    print("\nBaseline (always predicts 0) on test:")
    printEvaluation(evaluate(yTest, predictAlwaysNegative(XTest)))


def runSvm(dataset: Dataset, training: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    sample = stratifiedSample(training, dataset.target, SVM_SAMPLE_SIZE)
    XTrain, yTrain = splitFeatures(sample, dataset.target)
    XTest, yTest = splitFeatures(test, dataset.target)

    print(f"\nSVM training size: {len(sample)}")
    predictions = {}
    for kernel, name in [("linear", "SVM linear"), ("rbf", "SVM RBF")]:
        search = svm_model.trainSvm(kernel, XTrain, yTrain)
        printSearch(f"SVM ({kernel})", search, XTest, yTest)
        predictions[name] = search.predict(XTest)
    return predictions


def runLogistic(dataset: Dataset, training: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    XTrain, yTrain = splitFeatures(training, dataset.target)
    XTest, yTest = splitFeatures(test, dataset.target)

    search = logistic_model.trainLogistic(XTrain, yTrain)
    printSearch("Logistic regression", search, XTest, yTest)
    return {"Regressão logística": search.predict(XTest)}


def runKnn(dataset: Dataset, training: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    sample = stratifiedSample(training, dataset.target, KNN_SAMPLE_SIZE)
    XTrain, yTrain = splitFeatures(sample, dataset.target)
    XTest, yTest = splitFeatures(test, dataset.target)

    threshold = yTrain.mean()
    search = knn_model.trainKnn(XTrain, yTrain, threshold)

    print(f"\nkNN (training size {len(sample)}, threshold {threshold:.4f})")
    print(knn_model.scoresByK(search).round(4))

    printSearch("kNN on training sample", search, XTrain, yTrain)
    printSearch("kNN on test", search, XTest, yTest)
    return {"kNN": search.predict(XTest)}


def runPcaModels(dataset: Dataset, training: pd.DataFrame, test: pd.DataFrame, data: pd.DataFrame) -> None:
    XTrain, yTrain = splitFeatures(training, dataset.target)
    XTest, yTest = splitFeatures(test, dataset.target)
    X, y = splitFeatures(data, dataset.target)

    pca = fitPca(XTrain)
    variance = explainedVariance(pca)

    print(f"\nExplained variance: {variance.round(4)} (total {variance.sum():.4f})")
    print("\nLoadings:")
    print(componentLoadings(pca, XTrain.columns.tolist()).round(2))

    projected = projectDataset(pca, X)
    plotProjection(
        projected,
        y,
        variance,
        outputDir("pca") / f"{dataset.name}_pca_projection.png",
        gridSize=dataset.plotGridSize,
        minPerCell=dataset.plotMinPerCell,
    )

    XSample, ySample = splitFeatures(stratifiedSample(training, dataset.target, SVM_SAMPLE_SIZE), dataset.target)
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
        outputDir("pca") / f"{dataset.name}_pca_boundaries.png",
        gridSize=dataset.plotGridSize,
        minPerCell=dataset.plotMinPerCell,
        marginModels=("SVM linear", "SVM rbf"),
    )


def main():
    parser = argparse.ArgumentParser(description="Runs the classification methods on a dataset.")
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()

    dataset = DATASETS[args.dataset]
    training, test = readDataset(dataset, split=True)
    data, _ = readDataset(dataset)
    runners = {
        "stats": lambda: runStats(dataset, data, test),
        "svm": lambda: runSvm(dataset, training, test),
        "logistic": lambda: runLogistic(dataset, training, test),
        "knn": lambda: runKnn(dataset, training, test),
        "pca": lambda: runPcaModels(dataset, training, test, data),
    }

    for method in args.methods:
        with outputTo(method, dataset.name):
            print(f"Dataset: {dataset.name} (training {len(training)}, test {len(test)})")
            runners[method]()


if __name__ == "__main__":
    main()
