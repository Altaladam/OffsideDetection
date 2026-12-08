import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from evaluate_xgtf import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MATCH_IOU,
    DEFAULT_NMS_IOU,
    DEFAULT_WEIGHTS,
    ROOT,
    _load_player_class_ids,
    _predict_players,
    match_detections,
    parse_xgtf,
)


def select_overlay_frames(candidate_indices, count):
    candidates = sorted(set(candidate_indices))
    if not candidates:
        raise ValueError("No sampled frames with Person ground truth are available.")
    if count <= 0:
        raise ValueError("Overlay count must be positive.")
    selected_positions = np.linspace(
        0,
        len(candidates) - 1,
        num=min(count, len(candidates)),
        dtype=int,
    )
    return [candidates[position] for position in selected_positions]


def _draw_box(image, box, color, label):
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
    text_y = max(y1 - 8, 24)
    cv2.putText(
        image,
        label,
        (max(0, x1), text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        label,
        (max(0, x1), text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def _resolve_path(path):
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Draw XGTF and custom YOLO boxes on the same sampled video frames."
    )
    parser.add_argument("--video", default="eval_middle.avi")
    parser.add_argument("--xgtf", default="eval_middle.xgtf")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "evaluation_xgtf" / "overlays_eval_middle"),
    )
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--frame-step", type=int, default=30)
    parser.add_argument("--xgtf-frame-offset", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    parser.add_argument("--match-iou", type=float, default=DEFAULT_MATCH_IOU)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    if args.frame_step <= 0:
        parser.error("--frame-step must be positive")

    video_path = _resolve_path(args.video)
    xgtf_path = _resolve_path(args.xgtf)
    weights_path = _resolve_path(args.weights)
    output_dir = _resolve_path(args.output_dir)
    for path in (video_path, xgtf_path, weights_path):
        if not path.is_file():
            parser.error(f"Required file does not exist: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    annotations = parse_xgtf(xgtf_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    candidate_indices = []
    decoded_frame_count = 0
    while True:
        readable, _ = capture.read()
        if not readable:
            break
        if (
            decoded_frame_count % args.frame_step == 0
            and annotations.boxes_by_frame.get(
                decoded_frame_count + args.xgtf_frame_offset
            )
        ):
            candidate_indices.append(decoded_frame_count)
        decoded_frame_count += 1
    capture.release()

    sampled_indices = select_overlay_frames(candidate_indices, args.count)
    model = YOLO(str(weights_path))
    class_ids = _load_player_class_ids(model)
    overlay_images = []
    metric_rows = []

    for frame_index in sampled_indices:
        capture = cv2.VideoCapture(str(video_path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        readable, frame = capture.read()
        capture.release()
        if not readable:
            raise RuntimeError(
                f"Could not decode selected frame {frame_index} from {video_path}"
            )

        predictions = _predict_players(model, class_ids, frame, args)
        xgtf_frame_index = frame_index + args.xgtf_frame_offset
        gt_boxes = annotations.boxes_by_frame.get(xgtf_frame_index, [])
        tp, fp, fn = match_detections(gt_boxes, predictions, args.match_iou)
        overlay = frame.copy()

        for box_index, box in enumerate(gt_boxes, start=1):
            _draw_box(overlay, box, (0, 255, 0), f"GT {box_index}")
        for prediction_index, prediction in enumerate(predictions, start=1):
            _draw_box(
                overlay,
                prediction["box"],
                (0, 0, 255),
                f"YOLO {prediction_index} {prediction['confidence']:.2f}",
            )

        summary = (
            f"Video frame {frame_index} (display {frame_index + 1}), "
            f"XGTF frame {xgtf_frame_index} | "
            f"GT {len(gt_boxes)} YOLO {len(predictions)} | TP {tp} FP {fp} FN {fn}"
        )
        cv2.putText(
            overlay,
            summary,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            summary,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        output_path = output_dir / f"frame_{frame_index:06d}.jpg"
        if not cv2.imwrite(str(output_path), overlay):
            raise RuntimeError(f"Could not write overlay image: {output_path}")
        overlay_images.append((frame_index, overlay))
        metric_rows.append(
            {
                "frame_index_zero_based": frame_index,
                "frame_number_one_based": frame_index + 1,
                "xgtf_frame_index_zero_based": xgtf_frame_index,
                "frame_width": frame_width,
                "frame_height": frame_height,
                "gt_count": len(gt_boxes),
                "prediction_count": len(predictions),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "overlay_file": output_path.name,
            }
        )

    tile_width = 640
    tile_height = int(round(tile_width * frame_height / frame_width))
    columns = 2
    rows = (len(overlay_images) + columns - 1) // columns
    contact_sheet = np.zeros(
        (rows * tile_height, columns * tile_width, 3),
        dtype=np.uint8,
    )
    for tile_index, (_, image) in enumerate(overlay_images):
        resized = cv2.resize(image, (tile_width, tile_height))
        row, column = divmod(tile_index, columns)
        y1 = row * tile_height
        x1 = column * tile_width
        contact_sheet[y1 : y1 + tile_height, x1 : x1 + tile_width] = resized

    contact_sheet_path = output_dir / "contact_sheet.jpg"
    if not cv2.imwrite(str(contact_sheet_path), contact_sheet):
        raise RuntimeError(f"Could not write contact sheet: {contact_sheet_path}")
    with open(output_dir / "overlay_metrics.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    print(
        f"Created {len(overlay_images)} overlays for {video_path.name} "
        f"({frame_width}x{frame_height}); contact sheet: {contact_sheet_path}"
    )
    print(
        f"Detector: {weights_path.name}; confidence={args.confidence}; "
        f"NMS IoU={args.nms_iou}; image size={args.image_size}; "
        f"Ultralytics={ultralytics.__version__}; PyTorch={torch.__version__}"
    )


if __name__ == "__main__":
    main()
