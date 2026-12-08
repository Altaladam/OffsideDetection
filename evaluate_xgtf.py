import argparse
import csv
import hashlib
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import torch
import ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "player_detection11" / "weights" / "best.pt"
DEFAULT_OUTPUT_DIR = ROOT / "evaluation_xgtf_offset10"
DEFAULT_FRAME_STEP = 30
DEFAULT_XGTF_FRAME_OFFSET = 10
DEFAULT_CONFIDENCE = 0.65
DEFAULT_NMS_IOU = 0.7
DEFAULT_MATCH_IOU = 0.5
DEFAULT_IMAGE_SIZE = 640
PLAYER_CLASS_NAMES = {"player", "person"}


@dataclass
class XgtfAnnotations:
    boxes_by_frame: dict
    metadata_frame_count: Optional[int]
    source_filename: Optional[str]
    person_track_count: int
    invalid_bbox_count: int


def _local_name(tag):
    return tag.rsplit("}", 1)[-1]


def parse_xgtf(path):
    """Read Person/LOCATION bounding boxes from a VIPER XGTF file."""
    root = ET.parse(path).getroot()
    boxes_by_frame = {}
    person_track_count = 0
    invalid_bbox_count = 0
    metadata_frame_count = None
    source_filename = None

    for element in root.iter():
        if _local_name(element.tag) == "sourcefile":
            source_filename = element.attrib.get("filename")
            break

    for element in root.iter():
        if _local_name(element.tag) == "attribute" and element.attrib.get("name") == "NUMFRAMES":
            for value in element:
                if _local_name(value.tag) == "dvalue" and "value" in value.attrib:
                    metadata_frame_count = int(value.attrib["value"])
                    break

    for obj in root.iter():
        if (
            _local_name(obj.tag) != "object"
            or obj.attrib.get("name", "").casefold() != "person"
        ):
            continue

        person_track_count += 1
        for attribute in obj:
            if (
                _local_name(attribute.tag) != "attribute"
                or attribute.attrib.get("name") != "LOCATION"
            ):
                continue

            for box in attribute:
                if _local_name(box.tag) != "bbox":
                    continue
                try:
                    start_frame, end_frame = map(
                        int,
                        box.attrib["framespan"].split(":"),
                    )
                    x = float(box.attrib["x"])
                    y = float(box.attrib["y"])
                    width = float(box.attrib["width"])
                    height = float(box.attrib["height"])
                except (KeyError, ValueError) as error:
                    raise ValueError(
                        f"Invalid Person LOCATION bbox in {path}: {box.attrib}"
                    ) from error

                if start_frame < 0 or end_frame < start_frame:
                    raise ValueError(
                        f"Invalid bbox framespan in {path}: {box.attrib.get('framespan')}"
                    )
                if (
                    not all(math.isfinite(value) for value in (x, y, width, height))
                    or width <= 0
                    or height <= 0
                ):
                    invalid_bbox_count += 1
                    continue

                xyxy = [x, y, x + width, y + height]
                for frame_index in range(start_frame, end_frame + 1):
                    boxes_by_frame.setdefault(frame_index, []).append(xyxy)

    return XgtfAnnotations(
        boxes_by_frame=boxes_by_frame,
        metadata_frame_count=metadata_frame_count,
        source_filename=source_filename,
        person_track_count=person_track_count,
        invalid_bbox_count=invalid_bbox_count,
    )


def box_iou(box_a, box_b):
    """Calculate continuous-coordinate IoU for xyxy boxes."""
    intersection_width = max(
        0.0,
        min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]),
    )
    intersection_height = max(
        0.0,
        min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]),
    )
    intersection = intersection_width * intersection_height
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(gt_boxes, predictions, iou_threshold=DEFAULT_MATCH_IOU):
    """Return TP, FP, FN using maximum-cardinality one-to-one IoU matching."""
    overlaps = [
        [box_iou(prediction["box"], gt_box) for gt_box in gt_boxes]
        for prediction in predictions
    ]
    candidates = [
        sorted(
            (
                gt_index
                for gt_index, iou in enumerate(prediction_overlaps)
                if iou > iou_threshold
            ),
            key=lambda gt_index: (-prediction_overlaps[gt_index], gt_index),
        )
        for prediction_overlaps in overlaps
    ]
    gt_to_prediction = {}

    def assign(prediction_index, visited_gt):
        for gt_index in candidates[prediction_index]:
            if gt_index in visited_gt:
                continue
            visited_gt.add(gt_index)
            previous_prediction = gt_to_prediction.get(gt_index)
            if previous_prediction is None or assign(previous_prediction, visited_gt):
                gt_to_prediction[gt_index] = prediction_index
                return True
        return False

    prediction_order = sorted(
        range(len(predictions)),
        key=lambda index: (-predictions[index]["confidence"], index),
    )
    for prediction_index in prediction_order:
        assign(prediction_index, set())

    true_positives = len(gt_to_prediction)
    false_positives = len(predictions) - true_positives
    false_negatives = len(gt_boxes) - true_positives
    return true_positives, false_positives, false_negatives


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_metrics(true_positives, false_positives, false_negatives):
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positives_per_frame": None,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_player_class_ids(model):
    names = model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    class_ids = [
        int(class_id)
        for class_id, class_name in items
        if str(class_name).casefold() in PLAYER_CLASS_NAMES
    ]
    if not class_ids:
        raise ValueError(
            "The detector has no 'player' or 'person' class; "
            f"model classes are {names!r}"
        )
    return class_ids


def _predict_players(model, class_ids, frame, args):
    result = model.predict(
        frame,
        conf=args.confidence,
        iou=args.nms_iou,
        imgsz=args.image_size,
        device=args.device,
        classes=class_ids,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    return [
        {"box": box.astype(float).tolist(), "confidence": float(confidence)}
        for box, confidence in zip(boxes, confidences)
    ]


def _evaluate_pair(video_path, xgtf_path, model, class_ids, args):
    annotations = parse_xgtf(xgtf_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    expected_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_records = []
    sampled_frame_indices = []
    frame_index = 0
    inference_seconds = 0.0
    try:
        while True:
            readable, frame = capture.read()
            if not readable:
                break

            if frame_index % args.frame_step == 0:
                inference_start = time.perf_counter()
                predictions = _predict_players(model, class_ids, frame, args)
                inference_seconds += time.perf_counter() - inference_start
                xgtf_frame_index = frame_index + args.xgtf_frame_offset
                gt_boxes = annotations.boxes_by_frame.get(xgtf_frame_index, [])
                tp, fp, fn = match_detections(
                    gt_boxes,
                    predictions,
                    args.match_iou,
                )
                metrics = calculate_metrics(tp, fp, fn)
                sampled_frame_indices.append(frame_index)
                frame_records.append(
                    {
                        "video": video_path.name,
                        "xgtf": xgtf_path.name,
                        "frame_index_zero_based": frame_index,
                        "frame_number_one_based": frame_index + 1,
                        "xgtf_frame_index_zero_based": xgtf_frame_index,
                        "gt_count": len(gt_boxes),
                        "prediction_count": len(predictions),
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        **metrics,
                    }
                )
            frame_index += 1
    finally:
        capture.release()

    if frame_index == 0:
        raise RuntimeError(f"No video frames could be decoded: {video_path}")

    tp = sum(record["tp"] for record in frame_records)
    fp = sum(record["fp"] for record in frame_records)
    fn = sum(record["fn"] for record in frame_records)
    metrics = calculate_metrics(tp, fp, fn)
    metrics["false_positives_per_frame"] = fp / len(frame_records)
    sampled_gt_count = sum(record["gt_count"] for record in frame_records)
    sampled_annotated_frames = sum(record["gt_count"] > 0 for record in frame_records)
    predicted_count = sum(record["prediction_count"] for record in frame_records)
    gt_boxes_beyond_video = sum(
        len(boxes)
        for index, boxes in annotations.boxes_by_frame.items()
        if index >= frame_index + args.xgtf_frame_offset
    )
    gt_boxes_before_video_mapping = sum(
        len(boxes)
        for index, boxes in annotations.boxes_by_frame.items()
        if index < args.xgtf_frame_offset
    )
    summary = {
        "video": video_path.name,
        "xgtf": xgtf_path.name,
        "xgtf_source_filename": annotations.source_filename,
        "video_frames_decoded": frame_index,
        "video_frames_reported": expected_frame_count,
        "xgtf_metadata_frames": annotations.metadata_frame_count,
        "xgtf_frame_offset": args.xgtf_frame_offset,
        "sampled_frames": len(frame_records),
        "sampled_frames_with_person_gt": sampled_annotated_frames,
        "person_tracks_in_xgtf": annotations.person_track_count,
        "invalid_gt_boxes_excluded": annotations.invalid_bbox_count,
        "sampled_gt_boxes": sampled_gt_count,
        "predictions": predicted_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **metrics,
        "gt_boxes_before_video_mapping": gt_boxes_before_video_mapping,
        "gt_boxes_beyond_video": gt_boxes_beyond_video,
        "inference_seconds": inference_seconds,
    }
    return summary, frame_records, sampled_frame_indices


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _format_metric(value):
    return "N/A" if value is None else f"{value:.4f}"


def _write_report(path, summaries, args, weights_path, weights_sha256, elapsed_seconds):
    lines = [
        "# XGTF player-detection evaluation",
        "",
        "## Protocol",
        "",
        "- Ground truth is parsed from VIPER XGTF `object name=\"Person\"` entries and their `LOCATION` bounding boxes. `BALL` objects are excluded.",
        "- The XGTF class is the generic `Person` class and does not distinguish players from officials; all annotated people are evaluated against the custom detector's `player` class.",
        "- XGTF boxes (`x`, `y`, `width`, `height`) are converted to continuous-coordinate `[x1, y1, x2, y2]` boxes without resizing or clipping.",
        f"- Decoded video frames are sampled at zero-based indices `0, {args.frame_step}, 2*{args.frame_step}, ...`. Video frame `i` is compared with XGTF frame `i + {args.xgtf_frame_offset}`.",
        "- A detection is a true positive only when it is assigned one-to-one to a ground-truth box with IoU strictly greater than the configured threshold. Matching maximizes the number of valid one-to-one assignments; ties prefer larger IoU.",
        "- Precision, recall, and F1 are micro-aggregated from total TP/FP/FN over sampled frames. False positives per frame is total FP divided by the number of decoded sampled frames.",
        "- A sampled frame with no valid XGTF Person box is treated as an empty-ground-truth frame. If such a frame is unlabeled rather than genuinely person-free, its detections may be counted as false positives.",
        "- XGTF Person boxes with non-finite coordinates or non-positive width/height are excluded and counted in the per-video summary.",
        "",
        "## Detector configuration",
        "",
        f"- Weights: `{weights_path}`",
        f"- SHA-256: `{weights_sha256}`",
        f"- Confidence threshold: `{args.confidence}`",
        f"- Ultralytics NMS IoU threshold: `{args.nms_iou}`",
        f"- Evaluation IoU threshold: `> {args.match_iou}`",
        f"- Inference image size: `{args.image_size}`",
        f"- Device: `{args.device}`",
        f"- Ultralytics: `{ultralytics.__version__}`; PyTorch: `{torch.__version__}`; OpenCV: `{cv2.__version__}`",
        f"- Wall-clock time through inference and result preparation: `{elapsed_seconds:.2f} s`",
        "",
        "## Results",
        "",
        "| Video | Samples | Samples with GT | GT boxes | Predictions | TP | FP | FN | Precision | Recall | F1 | FP/frame |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        formatted_row = dict(row)
        formatted_row.update(
            precision=_format_metric(row["precision"]),
            recall=_format_metric(row["recall"]),
            f1=_format_metric(row["f1"]),
            fp_per_frame=_format_metric(row["false_positives_per_frame"]),
        )
        lines.append(
            "| {video} | {sampled_frames} | {sampled_frames_with_person_gt} | "
            "{sampled_gt_boxes} | {predictions} | {tp} | {fp} | {fn} | "
            "{precision} | {recall} | {f1} | {fp_per_frame} |".format(
                **formatted_row,
            )
        )

    total_tp = sum(row["tp"] for row in summaries)
    total_fp = sum(row["fp"] for row in summaries)
    total_fn = sum(row["fn"] for row in summaries)
    total_frames = sum(row["sampled_frames"] for row in summaries)
    aggregate = calculate_metrics(total_tp, total_fp, total_fn)
    aggregate_fp_per_frame = total_fp / total_frames if total_frames else None
    lines.extend(
        [
            "",
            f"**Combined micro-average:** TP={total_tp}, FP={total_fp}, FN={total_fn}; "
            f"precision={_format_metric(aggregate['precision'])}, "
            f"recall={_format_metric(aggregate['recall'])}, "
            f"F1={_format_metric(aggregate['f1'])}, "
            f"FP/frame={_format_metric(aggregate_fp_per_frame)} "
            f"across {total_frames} sampled frames.",
            "",
            "## Coverage and interpretation",
            "",
        ]
    )
    for row in summaries:
        lines.append(
            f"- `{row['video']}`: video decoded frames={row['video_frames_decoded']} "
            f"(container-reported={row['video_frames_reported']}), XGTF NUMFRAMES="
            f"{row['xgtf_metadata_frames']}, sampled person-annotated frames="
            f"{row['sampled_frames_with_person_gt']}/{row['sampled_frames']}, "
            f"XGTF frame offset={row['xgtf_frame_offset']}, annotated boxes outside "
            f"the mapped video range (before/after)="
            f"{row['gt_boxes_before_video_mapping']}/{row['gt_boxes_beyond_video']}, "
            f"invalid GT boxes excluded="
            f"{row['invalid_gt_boxes_excluded']}."
        )
    lines.extend(
        [
            "",
            "The XGTF metadata frame count is not identical to the decoded AVI frame count in these files. Evaluation uses the actual decoded AVI length and the configured video-to-XGTF frame offset; annotations outside the mapped range are excluded. The default 10-frame offset was checked against multiple annotated frames in each supplied clip and is documented in `temporal_alignment_validation.md`; confirm it when evaluating a different source. Results are frame-sampled detection metrics, not tracking metrics or continuous-video metrics. The detector's confidence threshold, image size, NMS policy, frame interval, coordinate convention, matching rule, frame offset, and model checksum are recorded above for reproducibility.",
            "",
            "## Output files",
            "",
            "- Reproduce the current default pairs with `python evaluate_xgtf.py`; future pairs can be supplied using repeated `--video` and `--xgtf` arguments.",
            "- `summary.csv`: aggregate metrics per video/XGTF pair.",
            "- `frame_metrics.csv`: per-sampled-frame TP/FP/FN and metrics.",
            "- `sampled_frames.txt`: explicit sampled frame indices for each video.",
            "- Coordinate/resolution checks and ten visual overlays are documented in `coordinate_overlay_validation.md`; regenerate the default overlay set with `python visualize_xgtf_overlays.py`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _default_pairs(root):
    pairs = []
    for xgtf_path in sorted(root.glob("eval_*.xgtf")):
        video_path = xgtf_path.with_suffix(".avi")
        if video_path.is_file():
            pairs.append((video_path, xgtf_path))
    return pairs


def _resolve_path(path):
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate custom player detections against VIPER XGTF annotations."
    )
    parser.add_argument("--video", action="append", help="Video path; repeat with --xgtf.")
    parser.add_argument("--xgtf", action="append", help="XGTF path; repeat with --video.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--frame-step", type=int, default=DEFAULT_FRAME_STEP)
    parser.add_argument(
        "--xgtf-frame-offset",
        type=int,
        default=DEFAULT_XGTF_FRAME_OFFSET,
        help=(
            "Compare video frame i with XGTF frame i + offset "
            f"(default: {DEFAULT_XGTF_FRAME_OFFSET})."
        ),
    )
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    parser.add_argument("--match-iou", type=float, default=DEFAULT_MATCH_IOU)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    if args.frame_step <= 0:
        parser.error("--frame-step must be positive")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if not 0 <= args.nms_iou <= 1 or not 0 <= args.match_iou <= 1:
        parser.error("IoU thresholds must be between 0 and 1")
    if args.image_size <= 0:
        parser.error("--image-size must be positive")

    if args.video or args.xgtf:
        if not args.video or not args.xgtf or len(args.video) != len(args.xgtf):
            parser.error("Provide the same number of --video and --xgtf arguments")
        pairs = [
            (_resolve_path(video), _resolve_path(xgtf))
            for video, xgtf in zip(args.video, args.xgtf)
        ]
    else:
        pairs = _default_pairs(ROOT)

    if not pairs:
        parser.error(
            "No matching eval_*.avi/eval_*.xgtf pairs found; pass --video and --xgtf."
        )
    for video_path, xgtf_path in pairs:
        if not video_path.is_file():
            parser.error(f"Video does not exist: {video_path}")
        if not xgtf_path.is_file():
            parser.error(f"XGTF file does not exist: {xgtf_path}")

    weights_path = _resolve_path(args.weights)
    if not weights_path.is_file():
        parser.error(f"Model weights do not exist: {weights_path}")
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_start = time.perf_counter()
    weights_sha256 = _sha256(weights_path)
    model = YOLO(str(weights_path))
    class_ids = _load_player_class_ids(model)
    summaries = []
    frame_records = []
    sampled_frame_lines = [
        "# Video frame indices are zero-based; displayed video frame number is one-based.",
        "video\tvideo_frame_index_zero_based\tvideo_frame_number_one_based\txgtf_frame_index_zero_based",
    ]

    for video_path, xgtf_path in pairs:
        print(f"Evaluating {video_path.name} against {xgtf_path.name}...")
        summary, rows, sampled_indices = _evaluate_pair(
            video_path,
            xgtf_path,
            model,
            class_ids,
            args,
        )
        summaries.append(summary)
        frame_records.extend(rows)
        sampled_frame_lines.extend(
            f"{video_path.name}\t{index}\t{index + 1}\t"
            f"{index + args.xgtf_frame_offset}"
            for index in sampled_indices
        )
        print(
            f"  TP={summary['tp']} FP={summary['fp']} FN={summary['fn']} "
            f"P={_format_metric(summary['precision'])} "
            f"R={_format_metric(summary['recall'])} "
            f"F1={_format_metric(summary['f1'])} "
            f"FP/frame={_format_metric(summary['false_positives_per_frame'])}"
        )

    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "frame_metrics.csv", frame_records)
    (output_dir / "sampled_frames.txt").write_text(
        "\n".join(sampled_frame_lines) + "\n",
        encoding="utf-8",
    )
    elapsed_seconds = time.perf_counter() - run_start
    _write_report(
        output_dir / "report.md",
        summaries,
        args,
        weights_path.relative_to(ROOT) if weights_path.is_relative_to(ROOT) else weights_path,
        weights_sha256,
        elapsed_seconds,
    )
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
