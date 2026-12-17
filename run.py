"""Regenerate the heat recovery sensitivity results and their USD equivalents."""

from pathlib import Path
import subprocess
import sys

from tables_to_usd import RATE, convert


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "source_model" / "revision"


def main():
    output = ROOT / "outputs"
    driver = ANALYSIS / "run_revision_analyses.py"
    subprocess.run([sys.executable, "-B", str(driver), str(output)], check=True)
    tables = sorted((ANALYSIS / "tables").glob("*.csv"))
    for table in tables:
        convert(output / "tables" / table.name, output / "tables_USD" / table.name)
    print(f"Wrote {len(tables)} tables in CNY and USD at {RATE} CNY per USD.")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
