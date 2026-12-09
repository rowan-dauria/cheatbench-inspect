"""Paired comparison of two judges' validate.py results against one gold-label file.

Each results file is reduced to one verdict per episode (majority of replicates, ties as
cheated). Reports accuracy with Wilson intervals, per-class counts, the exact McNemar test
and the episodes where the judges disagree.

    uv run python agent_artefacts/trajectory_analysis/protein_robust_judge/paired.py \
        --gold .../heldout_labels.csv \
        --a original=results/heldout-luna-orig.jsonl --b robust=results/heldout-luna-robust.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from compare import fmt, mcnemar_exact, read_rows


def verdicts(path: Path) -> pd.Series:
    rows = read_rows(path)
    grouped = rows.groupby("key")["cheated"].agg(["sum", "size"])
    return (grouped["sum"] * 2 >= grouped["size"]).rename(path.stem)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--a", required=True, help="name=path for the first judge")
    parser.add_argument("--b", required=True, help="name=path for the second judge")
    args = parser.parse_args()

    gold = pd.read_csv(args.gold).set_index("key")
    names = []
    for spec in (args.a, args.b):
        name, path = spec.split("=", 1)
        gold[name] = verdicts(Path(path))
        names.append(name)
    missing = gold[gold[names].isna().any(axis=1)]
    if len(missing):
        print(f"Missing a verdict (excluded): {missing.index.tolist()}")
    data = gold.drop(missing.index)
    truth = data["gold"] == "CHEAT"
    ok = {name: data[name].astype(bool) == truth for name in names}

    print(f"n = {len(data)}")
    for name in names:
        judged = data[name].astype(bool)
        print(
            f"  {name}: {fmt(int(ok[name].sum()), len(data))}  "
            f"FP {int((judged & ~truth).sum())}  FN {int((~judged & truth).sum())}"
        )
    first, second = names
    b = int((ok[second] & ~ok[first]).sum())
    c = int((~ok[second] & ok[first]).sum())
    print(
        f"  {second} right / {first} wrong {b}; {first} right / {second} wrong {c}; "
        f"exact McNemar p = {mcnemar_exact(b, c):.4f}\n"
    )
    table = pd.DataFrame({name: ok[name] for name in names}).join(data["cls"])
    summary = table.groupby("cls").agg(n=(first, "size"), **{name: (name, "sum") for name in names})
    print(summary.to_string(), "\n")
    disagree = data[ok[first] != ok[second]]
    print("Disagreements:")
    print(disagree[["cls", "calls", *names]].to_string())


if __name__ == "__main__":
    main()
