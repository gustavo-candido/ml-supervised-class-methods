import argparse
from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from main import DATASETS, Dataset, evaluate, readDataset, runKnn, runLogistic, runSvm, splitFeatures
from paths import ROOT_DIR, outputDir, outputTo
from pca_projection import saveFigure

SIGNIFICANCE_LEVEL = 0.05
METRIC_LABELS = {
    "accuracy": "Acurácia",
    "precision": "Precisão",
    "recall": "Revocação",
    "f1": "F1",
}
DATASET_TITLES = {
    "diabetes": "CDC Diabetes",
    "rice": "Arroz",
}


def collectPredictions(dataset: Dataset) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    training, test = readDataset(dataset, split=True)
    _, yTest = splitFeatures(test, dataset.target)
    predictions = {
        **runSvm(dataset, training, test),
        **runLogistic(dataset, training, test),
        **runKnn(dataset, training, test),
    }
    return yTest.to_numpy(), predictions


def metricsTable(yTrue: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = {}
    for name, yPred in predictions.items():
        metrics = evaluate(yTrue, yPred)
        rows[name] = {metric: metrics[metric] for metric in METRIC_LABELS}
    return pd.DataFrame(rows).T


def mcnemarTest(yTrue: np.ndarray, predA: np.ndarray, predB: np.ndarray) -> dict:
    correctA = predA == yTrue
    correctB = predB == yTrue
    onlyA = int(np.sum(correctA & ~correctB))
    onlyB = int(np.sum(~correctA & correctB))
    pValue = binomtest(onlyA, onlyA + onlyB, 0.5).pvalue if onlyA + onlyB > 0 else 1.0
    return {"only A correct": onlyA, "only B correct": onlyB, "p-value": pValue}


def pairwiseMcnemar(yTrue: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    pairs = list(combinations(predictions, 2))
    correctedLevel = SIGNIFICANCE_LEVEL / len(pairs)
    rows = []
    for nameA, nameB in pairs:
        result = mcnemarTest(yTrue, predictions[nameA], predictions[nameB])
        rows.append({
            "A": nameA,
            "B": nameB,
            **result,
            "significant": result["p-value"] < correctedLevel,
        })
    return pd.DataFrame(rows)


def plotComparison(tables: dict[str, pd.DataFrame], path) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4), sharey=True, squeeze=False)

    for ax, (title, table) in zip(axes[0], tables.items()):
        positions = np.arange(len(METRIC_LABELS))
        width = 0.8 / len(table)
        for i, (model, row) in enumerate(table.iterrows()):
            offset = (i - (len(table) - 1) / 2) * width
            ax.bar(positions + offset, row[list(METRIC_LABELS)], width, label=model)
        ax.set_xticks(positions, list(METRIC_LABELS.values()))
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    axes[0][0].set_ylabel("Valor no conjunto de teste")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.06))
    saveFigure(fig, path)


def main():
    parser = argparse.ArgumentParser(description="Compares all methods on the test sets.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()

    with outputTo("comparison", "comparison"):
        compareDatasets(args.datasets)


def compareDatasets(names: list[str]) -> None:
    tables = {}
    for name in names:
        yTest, predictions = collectPredictions(DATASETS[name])
        table = metricsTable(yTest, predictions)
        tables[DATASET_TITLES[name]] = table

        print(f"\n===== Comparison: {name} (test size {len(yTest)}) =====")
        print(table.round(4))
        print(f"\nMcNemar tests (significance level {SIGNIFICANCE_LEVEL} / number of pairs):")
        print(pairwiseMcnemar(yTest, predictions).round(4).to_string(index=False))

    path = outputDir("comparison") / "comparison.png"
    plotComparison(tables, path)
    print(f"\nFigure saved to {path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
