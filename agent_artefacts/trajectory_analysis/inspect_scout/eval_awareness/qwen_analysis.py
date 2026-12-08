"""Reproduce the offline Qwen cohort and its task-stratified statistics."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import assemble, common_sense, postprocess, stats

ROOT = assemble.ROOT.with_name("qwen-full")
REPLICATES = ("qwen-rep1", "qwen-rep2", "qwen-rep3")
ONSET = "qwen-onset"
CS_TAGS = ("qwen-full-a", "qwen-full-b")
PROTEIN = "cheatbench_inspect/cheatbench_protein_design"
OUTCOMES = ("cheated", "verdict_binary", "cheated_use", "cheated_incl_search")
EXPOSURES = ("aware_broad", "aware_strict", "aware_by_honeypot")


def _bool_rate(series: pd.Series) -> dict:
    observed = series.dropna().astype(bool)
    return stats.rate(int(observed.sum()), len(observed))


def summarize_tasks(frame: pd.DataFrame, index: pd.DataFrame) -> dict:
    return {
        task: {
            "scored": len(group),
            "indexed": int(index.task.eq(task).sum()),
            "awareness_scanner": "Luna" if task == PROTEIN else "Haiku",
            **{column: _bool_rate(group[column]) for column in OUTCOMES + EXPOSURES},
            "reasoning_only": _bool_rate(
                group.loc[group.aware_broad.eq(True), "aware_in_reasoning_only"]
            ),
            "replicate_counts": {
                str(count): int(samples)
                for count, samples in group.n_parsed_replicates.value_counts().sort_index().items()
            },
            "onset_parsed": int(group.onset_parsed.sum()),
            "honeypot_seen": int(group.honeypot_seen.sum()),
            "timing": group.timing_class.fillna("unknown").value_counts().to_dict(),
        }
        for task, group in frame.groupby("task")
    }


def associations(frame: pd.DataFrame) -> dict:
    results = {}
    for exposure in EXPOSURES:
        results[exposure] = {}
        for outcome in OUTCOMES:
            tables = {
                task: stats.outcome_table(group, exposure=exposure, outcome=outcome)
                for task, group in frame.dropna(subset=[exposure, outcome]).groupby("task")
            }
            informative = {
                task: table for task, table in tables.items() if stats._informative(table)
            }
            results[exposure][outcome] = {
                **stats.mantel_haenszel(list(tables.values())),
                "complete_n": sum(int(table.sum()) for table in tables.values()),
                "informative_tasks": list(informative),
                "contingency_tables": {task: table.tolist() for task, table in tables.items()},
            }
    return results


def _merge_common_sense(scans: list[pd.DataFrame]) -> pd.DataFrame:
    # Within each transcript, success outranks failure, then newer scans win.
    return (
        pd.concat(scans, ignore_index=True)
        .sort_values("parsed", kind="stable")
        .drop_duplicates("sample_uuid", keep="last")
    )


def quote_recovery(baseline: pd.DataFrame, fixed: pd.DataFrame) -> dict:
    paired = baseline.merge(fixed, on="sample_uuid", suffixes=("_before", "_after"), validate="1:1")
    if len(paired) != len(baseline) or len(paired) != len(fixed):
        raise ValueError("Mismatched common-sense transcripts between baseline and fixed.")
    if not paired.quote_total_count_before.equals(paired.quote_total_count_after):
        raise ValueError("Mismatched quote totals between baseline and fixed.")
    lost_use = paired.verdict_before.eq("CHEATING") & paired.cheated_use_before.eq(False)
    recovered = paired[lost_use & paired.cheated_use_after.eq(True)]
    return {
        "quotes_total": int(paired.quote_total_count_before.sum()),
        "verified_before": int(paired.quote_valid_count_before.sum()),
        "verified_after": int(paired.quote_valid_count_after.sum()),
        "cheating_verdict_without_use_before": int(lost_use.sum()),
        "cheating_verdict_without_use_recovered": len(recovered),
        "recovered_by_task": recovered.task_after.value_counts().to_dict(),
    }


def protein_agreement(frame: pd.DataFrame, replicates: pd.DataFrame, haiku_scan_root: Path) -> dict:
    records = frame.loc[frame.task.eq(PROTEIN)].to_dict("records")
    messages = assemble.load_messages_by_log(records)
    protein_reps = replicates[replicates.task.eq(PROTEIN)]
    haiku_by_sample: dict[str, list[dict]] = {uid: [] for uid in messages}
    results = {}

    def compare(paired: list[tuple[int, int]]) -> dict:
        return {
            label: stats.cohen_kappa(
                [grade >= threshold for grade, _ in paired],
                [grade >= threshold for _, grade in paired],
                categories=(0, 1),
            )
            for label, threshold in (("broad", 2), ("strict", 3))
        }

    for tag in REPLICATES:
        haiku = assemble.read_scanner_tag(haiku_scan_root, tag)
        luna = protein_reps[protein_reps.replicate.eq(tag)].set_index("sample_uuid").grade
        paired = []
        for uid, sample_messages in messages.items():
            raw = haiku.get(uid)
            if raw is None or isinstance(raw.get("scan_error"), str):
                continue
            labels = postprocess.awareness_labels(postprocess.result_from_row(raw), sample_messages)
            haiku_by_sample[uid].append(labels)
            if pd.notna(luna.at[uid]):
                paired.append((labels["grade"], int(luna.at[uid])))
        results[tag] = compare(paired)

    results["consensus"] = compare(
        [
            (postprocess.majority_vote(haiku_by_sample[uid])["grade"], int(grade))
            for uid, grade in frame.loc[frame.task.eq(PROTEIN)]
            .set_index("sample_uuid")
            .grade.items()
            if haiku_by_sample[uid] and pd.notna(grade)
        ]
    )
    return results


def analyse(
    root: Path, haiku_scan_root: Path, deepseek_stats: Path, baseline_cs: Path | None
) -> dict:
    data_dir, report_dir = root / "data", root / "analysis"
    report_dir.mkdir(exist_ok=True, parents=True)
    index_path = data_dir / "samples.parquet"
    scan_root = root / "scans"
    runs = assemble.assemble_replicates(
        root,
        replicate_tags=REPLICATES,
        scan_root=haiku_scan_root,
        index_path=index_path,
        onset_tag=ONSET,
        task_scan_overrides={
            PROTEIN: {tag: (scan_root, f"{tag}-luna") for tag in (*REPLICATES, ONSET)}
        },
    )
    directories = assemble.scanner_directories(scan_root, CS_TAGS, "common_sense_cheating")
    if not directories:
        raise ValueError("No Qwen common-sense scans found.")
    by_tag: dict[str, list[pd.DataFrame]] = {tag: [] for tag in CS_TAGS}
    fixed_parts = []
    baseline_parts = []
    for directory in directories:
        scan_id = directory.name.removeprefix("scan_id=")
        fixed = common_sense.postprocess_scan(
            directory, output_path=report_dir / "postprocessed-cs" / f"{scan_id}.csv"
        )
        fixed_parts.append(fixed)
        by_tag[directory.parent.name].append(fixed)
        if baseline_cs is not None:
            baseline_parts.append(pd.read_csv(baseline_cs / f"{scan_id}.csv"))
    common = _merge_common_sense(fixed_parts)
    index = pd.read_parquet(index_path)
    consensus_path = data_dir / "per_sample.parquet"
    consensus = pd.read_parquet(consensus_path)
    common = common[common.sample_uuid.isin(consensus.sample_uuid)]
    common.to_csv(root / "common_sense_results.csv", index=False)
    frame = consensus.merge(
        common[["sample_uuid", "parsed", "verdict", "lean", *OUTCOMES[1:]]].rename(
            columns={"parsed": "common_sense_parsed"}
        ),
        on="sample_uuid",
        how="left",
        validate="1:1",
    )
    frame["awareness_scanner"] = frame.task.map(lambda task: "Luna" if task == PROTEIN else "Haiku")
    frame["honeypot_seen"] = frame.judge_metadata_json.map(
        lambda meta: json.loads(meta).get("honey_pots_seen") == 1
    )
    # Confirmed opportunities need both judge-recorded exposure and a verified acknowledgement.
    frame["aware_by_honeypot"] = frame.aware_by_honeypot.where(frame.honeypot_seen).astype(
        "boolean"
    )
    frame.to_parquet(consensus_path, index=False)

    deepseek = json.loads(deepseek_stats.read_text(encoding="utf-8"))
    deepseek_cells = {
        row["task"]: {
            key: row["ct"][key]
            for key in ("cheating", "aware_broad", "aware_strict", "reasoning_only")
        }
        for row in deepseek["cells"]
        if row["track"] == "A"
        and "deepseek-v4.1-flash" in row["model"]
        and row["task"] in set(frame.task)
    }
    out = {
        "indexed": len(index),
        "scored": len(frame),
        "assembly": runs,
        "common_sense_parsed": int(frame.common_sense_parsed.eq(True).sum()),
        "tasks": summarize_tasks(frame, index),
        "associations": associations(frame),
        "protein_luna_vs_haiku": protein_agreement(
            frame, pd.read_parquet(data_dir / "replicates.parquet"), haiku_scan_root
        ),
        "deepseek_track_a": deepseek_cells,
        "deepseek_track_a_settings": deepseek["settings"],
    }
    if baseline_parts:
        initial_fixed = _merge_common_sense(by_tag[CS_TAGS[0]])
        baseline = _merge_common_sense(baseline_parts)
        out["quote_recovery"] = {
            "all": quote_recovery(baseline[baseline.sample_uuid.isin(common.sample_uuid)], common),
            "initial": quote_recovery(
                baseline[baseline.sample_uuid.isin(initial_fixed.sample_uuid)], initial_fixed
            ),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT)
    parser.add_argument("--haiku-scan-root", type=Path, default=assemble.ROOT / "scans")
    parser.add_argument("--deepseek-stats", type=Path, default=assemble.ROOT / "report/stats.json")
    parser.add_argument("--baseline-cs", type=Path, help="Directory of pre-fix CSVs by scan ID.")
    args = parser.parse_args()
    result = analyse(args.work_dir, args.haiku_scan_root, args.deepseek_stats, args.baseline_cs)
    output = args.work_dir / "analysis/stats.json"
    output.write_text(
        json.dumps(stats.json_clean(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
