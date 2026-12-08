import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def outputDir(method: str) -> Path:
    directory = OUTPUTS_DIR / method
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextmanager
def outputTo(method: str, name: str):
    path = outputDir(method) / f"{name}.txt"
    with path.open("w") as file, redirect_stdout(file):
        yield
    print(f"{method}: output saved to {path.relative_to(ROOT_DIR)}", file=sys.stderr)
