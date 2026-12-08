from pathlib import Path
from sklearn.datasets import fetch_openml

from paths import DATA_DIR

OPENML_ID = 46841
CSV_PATH = DATA_DIR / "diabetes.csv"

def downloadCsv():
    data = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="liac-arff")
    df = data.frame
    s = "Diabetes_binary"
    if s not in df.columns:
        df = data.data.copy()
        df[s] = data.target
    return df

def saveCsv(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main():
    df = downloadCsv()
    saveCsv(df, CSV_PATH)


if __name__ == "__main__":
    main()
