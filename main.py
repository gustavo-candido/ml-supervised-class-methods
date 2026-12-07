from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import pandas as pd
import stat_metrics

TARGET = "Diabetes_binary"

def readDataset(
    path: Path,
    split: bool = True,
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



def main():
    training, test = readDataset(Path("data/diabetes.csv"), trainSize=0.8)
    data = pd.concat([training, test])

    columns = training.columns.drop(TARGET).tolist()
    data_stats = stat_metrics.summary(data, columns)

    print("Summary Statistics (training):")
    print(data_stats)


if __name__ == "__main__":
    main()
