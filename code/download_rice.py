from pathlib import Path

import kagglehub
import pandas as pd
from scipy.io import arff

from paths import DATA_DIR

KAGGLE_DATASET = "muratkokludataset/rice-dataset-commeo-and-osmancik"
CSV_PATH = DATA_DIR / "rice.csv"
READERS = {
    ".csv": pd.read_csv,
    ".xlsx": pd.read_excel,
    ".arff": lambda path: decodeBytes(pd.DataFrame(arff.loadarff(path)[0])),
}


def decodeBytes(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.decode("utf-8")
    return df


def findDataFile(folder: Path) -> Path:
    for extension in READERS:
        files = sorted(folder.rglob(f"*{extension}"))
        if files:
            return files[0]
    raise FileNotFoundError(f"no {list(READERS)} file found in {folder}")


def downloadRice() -> pd.DataFrame:
    folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    dataFile = findDataFile(folder)
    print(f"Reading {dataFile}")
    return READERS[dataFile.suffix](dataFile)


def saveCsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main():
    df = downloadRice()
    saveCsv(df, CSV_PATH)
    print(f"{len(df)} rows x {df.shape[1]} columns saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
