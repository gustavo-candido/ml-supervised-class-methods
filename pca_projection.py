from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FIGURES_DIR = Path("figures")
COMPONENT_NAMES = ["PC1", "PC2"]

def fitPca(X: pd.DataFrame, components: int = 2) -> Pipeline:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=components)),
    ])
    return pipeline.fit(X)


def projectDataset(pca: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    names = [f"PC{i + 1}" for i in range(pca.named_steps["pca"].n_components_)]
    return pd.DataFrame(pca.transform(X), columns=names, index=X.index)


def explainedVariance(pca: Pipeline) -> np.ndarray:
    return pca.named_steps["pca"].explained_variance_ratio_


def componentLoadings(pca: Pipeline, featureNames: list[str]) -> pd.DataFrame:
    components = pca.named_steps["pca"].components_
    names = [f"PC{i + 1}" for i in range(len(components))]
    return pd.DataFrame(components.T, index=featureNames, columns=names)


def axisLabel(name: str, variance: float) -> str:
    return f"{name} ({variance:.1%} da variância)"


def drawClassRate(
    ax: plt.Axes,
    projected: pd.DataFrame,
    y: pd.Series,
    extent: tuple[float, float, float, float],
    gridSize: int,
    minPeoplePerCell: int,
):
    return ax.hexbin(
        projected[COMPONENT_NAMES[0]], projected[COMPONENT_NAMES[1]], C=y,
        reduce_C_function=np.mean, gridsize=gridSize, extent=extent,
        mincnt=minPeoplePerCell, vmin=0, vmax=1, cmap="RdYlBu_r",
    )


def projectionExtent(projected: pd.DataFrame) -> tuple[float, float, float, float]:
    x1, x2 = projected[COMPONENT_NAMES[0]], projected[COMPONENT_NAMES[1]]
    return (x1.min(), x1.max(), x2.min(), x2.max())


def plotProjection(
    projected: pd.DataFrame,
    y: pd.Series,
    variance: np.ndarray,
    path: Path,
    gridSize: int = 50,
    minPeoplePerCell: int = 20,
) -> None:
    extent = projectionExtent(projected)
    x1, x2 = projected[COMPONENT_NAMES[0]], projected[COMPONENT_NAMES[1]]

    fig, (axCount, axRate) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)

    counts = axCount.hexbin(x1, x2, gridsize=gridSize, extent=extent, mincnt=1, norm=LogNorm(), cmap="Greys")
    fig.colorbar(counts, ax=axCount, label="Número de pessoas")
    axCount.set_title("Densidade dos dados")

    rates = drawClassRate(axRate, projected, y, extent, gridSize, minPeoplePerCell)
    fig.colorbar(rates, ax=axRate, label="Proporção da classe 1")
    axRate.set_title(f"Proporção da classe 1 (células com ≥ {minPeoplePerCell} pessoas)")

    for ax in (axCount, axRate):
        ax.set_xlabel(axisLabel(COMPONENT_NAMES[0], variance[0]))
    axCount.set_ylabel(axisLabel(COMPONENT_NAMES[1], variance[1]))

    saveFigure(fig, path)


def decisionGrid(
    model,
    extent: tuple[float, float, float, float],
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g1, g2 = np.meshgrid(
        np.linspace(extent[0], extent[1], resolution),
        np.linspace(extent[2], extent[3], resolution),
    )
    points = pd.DataFrame({COMPONENT_NAMES[0]: g1.ravel(), COMPONENT_NAMES[1]: g2.ravel()})
    return g1, g2, model.decision_function(points).reshape(g1.shape)


def plotDecisionBoundaries(
    models: dict,
    projected: pd.DataFrame,
    y: pd.Series,
    variance: np.ndarray,
    path: Path,
    gridSize: int = 50,
    minPeoplePerCell: int = 20,
    resolution: int = 300,
    marginModels: tuple[str, ...] = (),
) -> None:
    extent = projectionExtent(projected)
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.5), sharex=True, sharey=True, squeeze=False)

    for ax, (name, model) in zip(axes[0], models.items()):
        rates = drawClassRate(ax, projected, y, extent, gridSize, minPeoplePerCell)
        g1, g2, scores = decisionGrid(model, extent, resolution)
        ax.contourf(g1, g2, scores, levels=[0, np.inf], colors="black", alpha=0.12)
        ax.contour(g1, g2, scores, levels=[0], colors="black", linewidths=1.5)
        if name in marginModels:
            ax.contour(g1, g2, scores, levels=[-1, 1], colors="black", linewidths=0.8, linestyles="dashed")
        ax.set_title(name)
        ax.set_xlabel(axisLabel(COMPONENT_NAMES[0], variance[0]))

    axes[0][0].set_ylabel(axisLabel(COMPONENT_NAMES[1], variance[1]))
    axes[0][0].legend(handles=boundaryLegend(len(marginModels) > 0), loc="lower left", fontsize=8)
    fig.colorbar(rates, ax=axes[0].tolist(), label="Proporção da classe 1")
    saveFigure(fig, path)


def boundaryLegend(showMargin: bool) -> list:
    handles = [Line2D([], [], color="black", linewidth=1.5, label="Fronteira")]
    if showMargin:
        handles.append(Line2D([], [], color="black", linewidth=0.8, linestyle="dashed", label="Margem"))
    handles.append(Patch(facecolor="black", alpha=0.12, label="Previsto como classe 1"))
    return handles


def saveFigure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
