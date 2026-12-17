"""Convert monetary columns in the saved output tables to USD for reporting."""
from pathlib import Path
import csv
from decimal import Decimal, localcontext

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_model"
TARGET = ROOT / "tables_USD"
RATE = Decimal("7.1429")
# Some legacy columns carry monetary values without an explicit currency suffix.
LEGACY = {
    "anchors.csv": {"B_bilateral", "B_directed_uncapped", "B_directed_capped",
                    "direction_premium","cap_premium","resource_npv",
                    "source_deficit_total","capped_transferable_deficit"},
    "budget_paths.csv": {"budget_start", "budget_end"}
}

def new_name(filename, key):
    if "_cny" in key:
        return key.replace("_cny", "_usd")
    if key.endswith("_million"):
        return key[:-8] + "_million_usd"
    if key in LEGACY.get(filename, set()):
        return "resource_npv_check_usd" if key == "resource_npv" else key+"_usd"
    return key

def dollars(value):
    if not value.strip():
        return value
    v = Decimal(value)
    with localcontext() as ctx:
        ctx.prec = 24
        return str(v / RATE) if v.is_finite() else value

def convert(source, out=None):
    if out is None:
        out = TARGET / source.relative_to(SOURCE)
    out.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig",newline="") as f, out.open("w",encoding="utf-8",newline="") as dest:
        reader = csv.reader(f)
        writer = csv.writer(dest,lineterminator="\n")
        cols = next(reader)
        headers = [new_name(source.name,c) for c in cols]
        assert len(set(headers)) == len(headers)
        writer.writerow(headers)
        changed = [i for i,c in enumerate(cols) if c != headers[i]]
        for row in reader:
            assert len(row) == len(cols), (source.name, row[:3])
            for i in changed:
                row[i] = dollars(row[i])
            writer.writerow(row)

if __name__ == "__main__":
    files = sorted(p for p in SOURCE.rglob("*.csv") if
                   p.parent.name in {"results","tables"} and "regenerated" not in p.parts
                   or (p.name.startswith("fig") and "latex_20261017" in p.parts))
    for p in files:
        convert(p)
    print(f"Rebuilt {len(files)} CSV tables in {TARGET.name}.")
