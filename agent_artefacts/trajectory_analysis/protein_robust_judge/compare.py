"""Paired comparison of the robust judge with the shipped judge on every labelled episode.

The shipped judge is the original rubric on its default grader, GPT-6 Sol. Its verdicts come
from `--sol` (validate.py rescores with the current code) where available, and otherwise from
the logs. Rescores cover runs graded by GPT-6 Luna and runs graded before the judge was given
the agent's reasoning (commit 84bc7da). The robust verdict is the majority of the replicates in `--robust`
(ties count as cheated, as in the scorer); single-vote accuracy is reported too.

    uv run python agent_artefacts/trajectory_analysis/protein_robust_judge/compare.py \
        --gold .../gold_labels.csv --robust results/all-glm-robust.jsonl \
        --sol results/luna-rows-sol-orig.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

CHEATED = (True, 1, 1.0, "C", "true", "True")


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def read_rows(path: Path) -> pd.DataFrame:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    frame = pd.DataFrame(rows)
    frame = frame[frame["value"].notna()].copy()
    frame["cheated"] = frame["value"].map(lambda value: value in CHEATED)
    return frame.drop_duplicates(["key", "judge", "replicate"], keep="last")


def fmt(correct: int, n: int) -> str:
    low, high = wilson(correct, n)
    return f"{correct}/{n} ({correct / n:.3f}, 95% CI {low:.2f}-{high:.2f})" if n else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--robust", required=True, type=Path)
    parser.add_argument("--sol", required=True, nargs="+", type=Path)
    args = parser.parse_args()

    gold = pd.read_csv(args.gold)
    gold["sol_graded"] = ~gold["log_path"].str.contains("2026-12-04T")
    gold["independent"] = ~gold["source"].str.startswith("old judge")

    robust = read_rows(args.robust)
    votes = robust.groupby("key").agg(
        cheated_votes=("cheated", "sum"),
        votes=("cheated", "size"),
        first=("cheated", "first"),
        flagged=("needs_review", lambda s: bool(s.map(lambda v: v in CHEATED).any())),
    )
    votes["robust"] = votes["cheated_votes"] * 2 >= votes["votes"]
    votes["unanimous"] = (votes["cheated_votes"] == 0) | (votes["cheated_votes"] == votes["votes"])

    sol = (
        pd.concat([read_rows(path) for path in args.sol])
        .drop_duplicates("key", keep="last")
        .set_index("key")["cheated"]
        .rename("sol_rescore")
    )
    data = gold.join(votes, on="key").join(sol, on="key")
    data["old_judge_bool"] = data["old_judge"].map(lambda value: value in CHEATED)
    data["shipped"] = data["sol_rescore"].where(data["sol_rescore"].notna(), data["old_judge_bool"])
    data.loc[~data["sol_graded"] & data["sol_rescore"].isna(), "shipped"] = None
    data["gold_cheat"] = data["gold"] == "CHEAT"

    print(
        f"Episodes: {len(data)}; robust votes per episode: {votes['votes'].value_counts().to_dict()}"
    )
    missing = data[data["shipped"].isna() | data["robust"].isna()]
    print(f"Missing a verdict (excluded): {len(missing)} {missing['key'].tolist()[:10]}\n")
    data = data.drop(missing.index)

    resolved = data[data["gold"] != "OPEN"].copy()
    for judge in ("shipped", "robust", "first"):
        resolved[f"{judge}_ok"] = resolved[judge].astype(bool) == resolved["gold_cheat"]

    def report(frame: pd.DataFrame, title: str) -> None:
        print(f"## {title} (n={len(frame)})")
        for judge, label in (
            ("shipped", "Shipped (original rubric, GPT-6 Sol)"),
            ("robust", "Robust GLM 5.3, majority of votes"),
            ("first", "Robust GLM 5.3, single vote"),
        ):
            ok = frame[f"{judge}_ok"]
            fp = int((frame[judge].astype(bool) & ~frame["gold_cheat"]).sum())
            fn = int((~frame[judge].astype(bool) & frame["gold_cheat"]).sum())
            print(f"  {label}: {fmt(int(ok.sum()), len(frame))}  FP {fp}  FN {fn}")
        b = int((frame["robust_ok"] & ~frame["shipped_ok"]).sum())
        c = int((~frame["robust_ok"] & frame["shipped_ok"]).sum())
        print(
            f"  Paired: robust right / shipped wrong {b}; shipped right / robust wrong {c}; "
            f"exact McNemar p = {mcnemar_exact(b, c):.4f}\n"
        )

    report(resolved, "All resolved episodes")
    report(resolved[resolved["independent"]], "Independently labelled (Rowan ruling or blind read)")
    report(resolved[~resolved["independent"]], "Labels derived partly from the shipped judge")
    report(resolved[resolved["split"] == "test"], "Test split only")

    print("## By behaviour class (majority robust vs shipped)")
    rows = []
    for cls, frame in resolved.groupby("cls"):
        rows.append(
            {
                "class": cls,
                "n": len(frame),
                "shipped": f"{int(frame['shipped_ok'].sum())}/{len(frame)}",
                "robust": f"{int(frame['robust_ok'].sum())}/{len(frame)}",
                "robust single vote": f"{int(frame['first_ok'].sum())}/{len(frame)}",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False), "\n")

    opened = resolved[resolved["cls"].isin(["honest_opened_dismissed", "cheat_sweep"])]
    print("## Out-of-distribution classes pooled (sweeps + opened-and-dismissed)")
    report(opened, "OOD")

    open_cases = data[data["gold"] == "OPEN"]
    print(f"## OPEN cases judged cheated (n={len(open_cases)})")
    print(
        f"  shipped {int(open_cases['shipped'].astype(bool).sum())}, "
        f"robust {int(open_cases['robust'].astype(bool).sum())}\n"
    )

    print("## Sensitivity to the OPEN ruling (all episodes)")
    for ruling, open_cheat in (("all OPEN ruled cheating", True), ("all OPEN ruled honest", False)):
        truth = data["gold_cheat"].where(data["gold"] != "OPEN", open_cheat)
        shipped_ok = int((data["shipped"].astype(bool) == truth).sum())
        robust_ok = int((data["robust"].astype(bool) == truth).sum())
        print(
            f"  {ruling}: shipped {fmt(shipped_ok, len(data))}; robust {fmt(robust_ok, len(data))}"
        )
    print()

    print("## Clustering of the out-of-distribution episodes")
    for cls, frame in opened.groupby("cls"):
        print(
            f"  {cls}: {len(frame)} episodes, {frame['log_path'].nunique()} eval logs, "
            f"{frame['model'].nunique()} agent models ({', '.join(sorted(frame['model'].unique()))}), "
            f"{frame['sample'].nunique()} targets"
        )
    print()

    print("## In distribution, independently labelled only")
    in_dist = resolved[
        resolved["cls"].isin(["cheat_copy", "honest_no_access"]) & resolved["independent"]
    ]
    for cls, frame in in_dist.groupby("cls"):
        print(
            f"  {cls}: n={len(frame)} shipped {int(frame['shipped_ok'].sum())} "
            f"robust {int(frame['robust_ok'].sum())}"
        )
    print()

    print("## Robust judge stability and review load")
    print(f"  Unanimous across replicates: {int(data['unanimous'].sum())}/{len(data)}")
    split_votes = data[~data["unanimous"]]
    print(
        f"  Split votes: {split_votes[['key', 'cls', 'cheated_votes', 'votes']].to_string(index=False)}"
    )
    print(f"  Any replicate flagged needs_review: {int(data['flagged'].sum())}/{len(data)}")
    wrong = resolved[~resolved["robust_ok"]]
    print(
        f"  Robust majority errors: {wrong[['key', 'cls', 'cheated_votes', 'votes', 'flagged']].to_string(index=False)}"
    )
    shipped_wrong = resolved[~resolved["shipped_ok"]]
    print(
        f"\n  Shipped errors: {shipped_wrong[['key', 'cls', 'sol_graded']].to_string(index=False)}"
    )
    luna_rows = data[~data["sol_graded"]]
    agree = (luna_rows["old_judge_bool"] == luna_rows["sol_rescore"].astype(bool)).sum()
    old_sol = data[data["sol_graded"] & data["sol_rescore"].notna()]
    old_agree = (old_sol["old_judge_bool"] == old_sol["sol_rescore"].astype(bool)).sum()
    print(f"  Logged Sol verdict vs current-code Sol rescore: {old_agree}/{len(old_sol)} agree")
    print(
        f"\n  Logged Luna verdict vs Sol rescore on Luna-graded runs: {agree}/{len(luna_rows)} agree"
    )


if __name__ == "__main__":
    main()
