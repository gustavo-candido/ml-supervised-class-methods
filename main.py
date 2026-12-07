from pathlib import Path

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


def main():
    training, test = readDataset(Path("data/diabetes.csv"), trainSize=0.8)
    data = pd.concat([training, test])

    columns = training.columns.drop(TARGET).tolist()
    data_stats = stat_metrics.summary(data, columns)

    print("Summary Statistics (training):")
    print(data_stats)


if __name__ == "__main__":
    main()
