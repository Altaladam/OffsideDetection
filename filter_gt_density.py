import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from evaluate_xgtf import ROOT, calculate_metrics

DEFAULT_RUNS = {
    "> 0.5": "evaluation_xgtf_offset10",
    "> 0.3": "evaluation_xgtf_iou03_offset10",
}


def read_frames(path):
    with open(path, newline="", encoding="utf-8") as file:
        return [
            {
                **row,
                "gt_count": int(row["gt_count"]),
                "prediction_count": int(row["prediction_count"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
            }
            for row in csv.DictReader(file)
        ]


def video_medians(rows):
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(row["gt_count"])
    return {video: statistics.median(counts) for video, counts in by_video.items()}


def select_rows(rows, rule, min_gt, median_fraction):
    if rule == "all":
        return list(rows)
    if rule == "min_gt":
        return [row for row in rows if row["gt_count"] >= min_gt]
    medians = video_medians(rows)
    return [
        row
        for row in rows
        if row["gt_count"] >= median_fraction * medians[row["video"]]
    ]


def summarize(rows):
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    metrics = calculate_metrics(tp, fp, fn)
    return {
        "frames": len(rows),
        "gt": sum(row["gt_count"] for row in rows),
        "predictions": sum(row["prediction_count"] for row in rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **metrics,
        "fp_per_frame": fp / len(rows) if rows else None,
    }


def _fmt(value):
    return "N/A" if value is None else f"{value:.4f}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare evaluation metrics on frames filtered by GT density."
    )
    parser.add_argument("--min-gt", type=int, default=10)
    parser.add_argument("--median-fraction", type=float, default=0.75)
    parser.add_argument(
        "--output-dir", default=str(ROOT / "evaluation_xgtf_offset10" / "gt_density")
    )
    args = parser.parse_args(argv)

    rules = [
        ("all", "All sampled frames"),
        ("min_gt", f"gt_count >= {args.min_gt}"),
        ("median", f"gt_count >= {args.median_fraction:.0%} of per-video median"),
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    lines = [
        "# Evaluation restricted to densely annotated frames",
        "",
        "Existing per-frame results (10-frame XGTF offset, confidence 0.65) are filtered by the number of XGTF Person boxes; no inference is re-run. The median is computed per video over all 100 sampled frames. Metrics are micro-aggregated TP/FP/FN.",
        "",
    ]
    for threshold, folder in DEFAULT_RUNS.items():
        rows = read_frames(ROOT / folder / "frame_metrics.csv")
        medians = video_medians(rows)
        lines += [
            f"## IoU {threshold}",
            "",
            "Per-video median GT count: "
            + ", ".join(f"`{video}` = {median:g}" for video, median in medians.items()),
            "",
            "| Subset | Frames | GT | Pred | TP | FP | FN | Precision | Recall | F1 | FP/frame |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rule, label in rules:
            groups = [("Combined", select_rows(rows, rule, args.min_gt, args.median_fraction))]
            for video in medians:
                groups.append(
                    (
                        video,
                        [
                            row
                            for row in select_rows(
                                rows, rule, args.min_gt, args.median_fraction
                            )
                            if row["video"] == video
                        ],
                    )
                )
            for name, subset in groups:
                result = summarize(subset)
                csv_rows.append(
                    {"iou": threshold, "rule": label, "video": name, **result}
                )
                prefix = f"**{label}**" if name == "Combined" else f"{label}, `{name}`"
                lines.append(
                    f"| {prefix} | {result['frames']} | {result['gt']} | "
                    f"{result['predictions']} | {result['tp']} | {result['fp']} | "
                    f"{result['fn']} | {_fmt(result['precision'])} | "
                    f"{_fmt(result['recall'])} | {_fmt(result['f1'])} | "
                    f"{_fmt(result['fp_per_frame'])} |"
                )
        lines.append("")

    lines += [
        "## Interpretation",
        "",
        "Filtering removes frames where the XGTF contains few Person boxes, which are likely incompletely annotated; detections there are counted as false positives. The filtered scores are therefore a less pessimistic estimate, but the subset is selected using the ground truth itself, so report them alongside (not instead of) the all-frame results.",
    ]
    (output_dir / "gt_density_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    with open(output_dir / "gt_density_comparison.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
