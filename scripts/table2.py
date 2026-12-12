"""Recompute the results table from the stored per-question outcomes. No model or database needed."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.stats import paired_bootstrap  # noqa: E402

COLUMNS = [("qwen", "bird_dev"), ("luna", "bird_dev"), ("qwen", "kaggledbqa"), ("luna", "kaggledbqa")]
HEADERS = ["BIRD Qwen", "BIRD Luna", "Kaggle Qwen", "Kaggle Luna"]
ROWS = ["evidence", "ddl", "db-probe", "dbdescgen", "m-schema", "m-schema+db-probe", "rows3", "codes"]


def outcomes(model, dataset, method):
    path = ROOT / "results" / "predictions" / f"{model}__{dataset}__{method}.jsonl"
    return [json.loads(line)["ex"] for line in path.read_text().splitlines()]


def main():
    print("Execution accuracy (%)\n")
    print("| Condition | " + " | ".join(HEADERS) + " |\n|---|" + "---:|" * 4)
    for row in ROWS:
        cells = [outcomes(*col, row) for col in COLUMNS]
        print(f"| {row} | " + " | ".join(f"{100 * sum(c) / len(c):.1f}" for c in cells) + " |")
    print("\nDB-Probe minus each condition (points, 95% paired bootstrap interval)\n")
    print("| Compared with | " + " | ".join(HEADERS) + " |\n|---|" + "---:|" * 4)
    for row in ROWS:
        if row == "db-probe":
            continue
        cells = [paired_bootstrap(outcomes(*col, "db-probe"), outcomes(*col, row)) for col in COLUMNS]
        print(f"| {row} | " + " | ".join(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]" for m, lo, hi in cells) + " |")


if __name__ == "__main__":
    main()
