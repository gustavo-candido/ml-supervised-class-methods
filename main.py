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
import stat_metrics

TARGET = "Diabetes_binary"
DATASET_PATH = Path("data/diabetes.csv")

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


def printEvaluation(metrics: dict) -> None:
    for name in ["accuracy", "precision", "recall", "f1"]:
        print(f"{name}: {metrics[name]}")
    print(metrics["confusion_matrix"])


def predictAlwaysNegative(features: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(features), dtype=int)


def main():
    data, _ = readDataset(DATASET_PATH)
    columns = data.columns.drop(TARGET).tolist()

    print("Summary Statistics:")
    print(stat_metrics.summary(data, columns))

    print("\nClass distribution:")
    print(stat_metrics.classDistribution(data, TARGET))

    yPred = predictAlwaysNegative(data.drop(columns=TARGET))

    print("\nBaseline:")
    printEvaluation(evaluate(data[TARGET], yPred))


if __name__ == "__main__":
    main()
