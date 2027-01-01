"""Download the public data. Nothing is redistributed with this repository.

  python scripts/download.py            monthly portfolios, archived releases, Fama-French (about 190 MB)
  python scripts/download.py --signals  also the firm-level signals used for turnover (1.9 GB)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HF = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve"
FF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
LATEST = "Data-Release-2026.10"
ALT, OP = "Portfolios/Full Sets Alt", "Portfolios/Full Sets OP"

LATEST_FILES = {
    "SignalDoc.csv": "SignalDoc.csv",
    "op_wide.parquet": f"{OP}/PredictorLSretWide.parquet",
    "placebo.parquet": f"{OP}/PlaceboPortsFull.parquet",
    "me20.parquet": f"{ALT}/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet",
    "vwforce.parquet": f"{ALT}/PredictorAltPorts_LiqScreen_VWforce.parquet",
}
VINTAGES = ("2025.10", "2024.10", "2023.08", "2022.03")
VINTAGE_FILES = {k: v for k, v in LATEST_FILES.items() if k != "placebo.parquet"}
FIRST_VINTAGE = {
    "op_wide.parquet": "Portfolios/Full_Sets_Main/PredictorLSretWide.parquet",
    "me20.parquet": "Portfolios/Full_Sets_Extended/CheckPredictorLS_LiqScreen_ME_gt_NYSE20pct.parquet",
    "vwforce.parquet": "Portfolios/Full_Sets_Extended/CheckPredictorLS_LiqScreen_VWforce.parquet",
}


def jobs(signals: bool) -> dict[Path, str]:
    out = {RAW / k: f"{HF}/{LATEST}/{quote(v)}" for k, v in LATEST_FILES.items()}
    for vintage in VINTAGES:
        out |= {RAW / "vintages" / vintage / k: f"{HF}/{vintage}/{quote(v)}" for k, v in VINTAGE_FILES.items()}
    out |= {RAW / "vintages" / "2021.03" / k: f"{HF}/2021.03/{quote(v)}" for k, v in FIRST_VINTAGE.items()}
    out[RAW / "vintages" / "2025.10" / "op_ports.parquet"] = f"{HF}/2025.10/{quote(OP + '/PredictorPortsFull.parquet')}"
    for name in ("F-F_Research_Data_5_Factors_2x3", "F-F_Momentum_Factor", "F-F_Research_Data_Factors"):
        out[RAW / f"{name}_CSV.zip"] = f"{FF}/{name}_CSV.zip"
    if signals:
        out[RAW / "signals.parquet"] = f"{HF}/{LATEST}/{quote('Firm Level Characteristics/signed_predictors_dl_wide.parquet')}"
    return out


def get(path: Path, url: str) -> None:
    """Try four times with longer and longer pauses. The French library is often slow for a minute."""
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=120) as reply:
                reply.raise_for_status()
                with open(part, "wb") as handle:
                    for chunk in reply.iter_content(1 << 20):
                        handle.write(chunk)
            part.replace(path)
            return
        except requests.RequestException as error:
            problem = error
            if attempt < 3:
                time.sleep(5 * 3**attempt)
    raise SystemExit(f"could not download {path.name} from {url}: {type(problem).__name__}. Run this script again later; finished files are kept.")


def fetch(path: Path, url: str) -> tuple[str, int, str]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        get(path, url)
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return path.relative_to(RAW).as_posix(), path.stat().st_size, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signals", action="store_true")
    todo = jobs(parser.parse_args().signals)
    with cf.ThreadPoolExecutor(6) as pool:
        rows = sorted(pool.map(lambda kv: fetch(*kv), todo.items()))
    known = ROOT / "scripts" / "data_sha256.json"
    old = json.loads(known.read_text()) if known.exists() else {}
    changed = [name for name, _, digest in rows if old.get(name, digest) != digest]
    known.write_text(json.dumps(old | {name: digest for name, _, digest in rows if name not in old}, indent=1))
    for name, size, _ in rows:
        print(f"{size / 1e6:9.1f} MB  {name}")
    if changed:
        raise SystemExit(f"these files differ from the ones used in the paper run: {changed}")


if __name__ == "__main__":
    main()
