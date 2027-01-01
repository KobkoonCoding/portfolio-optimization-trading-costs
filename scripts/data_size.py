"""How large the raw data are, for the texts: results/data_size.json. Needs data/raw/signals.parquet (python reproduce.py download)."""
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    file = pq.ParquetFile(ROOT / "data" / "raw" / "signals.parquet")
    table = file.read(columns=["permno", "yyyymm"])
    span = pc.min_max(table["yyyymm"]).as_py()
    out = {"rows": len(table), "millions": len(table) / 1e6, "stocks": pc.count_distinct(table["permno"]).as_py(), "signals": file.metadata.num_columns - 2,
           "first_year": span["min"] // 100, "last_year": span["max"] // 100}
    (ROOT / "results" / "data_size.json").write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")
    print(out)
