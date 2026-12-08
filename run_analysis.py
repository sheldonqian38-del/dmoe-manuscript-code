"""Run one documented DMoE manuscript analysis."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ANALYSES = {
    "primary": ("primary.py", True),
    "baselines": ("baseline_comparators.py", False),
    "standalone": ("standalone_comparators.py", True),
    "cross-strain": ("cross_strain_ablation.py", True),
    "shap": ("shap_analysis.py", True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=ANALYSES)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the three authorized trial workbooks.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Local root for analysis outputs.")
    parser.add_argument("--ha-features", type=Path,
                        help="Approved precomputed strain-by-year sequence feature CSV.")
    parser.add_argument("--sheet", help="Optional workbook sheet name override.")
    args = parser.parse_args()

    script, uses_ha = ANALYSES[args.analysis]
    input_dir = args.data_dir.resolve()
    for year in (2012, 2014, 2015):
        if not (input_dir / f"{year}.xlsx").is_file():
            parser.error(f"Missing required input workbook: {year}.xlsx")
    if uses_ha and (args.ha_features is None or not args.ha_features.is_file()):
        parser.error("This analysis requires --ha-features pointing to an approved CSV.")

    output_dir = args.output_dir.resolve() / args.analysis
    env = {**os.environ, "DMOE_DATA_DIR": str(input_dir),
           "DMOE_OUTPUT_DIR": str(output_dir)}
    if args.ha_features is not None:
        env["DMOE_HA_FEATURES"] = str(args.ha_features.resolve())
    if args.sheet is not None:
        env["DMOE_SHEET"] = args.sheet
    source = Path(__file__).resolve().parent / "src" / script
    completed = subprocess.run([sys.executable, str(source)], env=env, check=False)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
