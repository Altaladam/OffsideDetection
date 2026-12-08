from ultralytics import YOLO
import numpy as np
import os
import cv2
import json
import shutil
from pathlib import Path
from SoccerNet.Downloader import SoccerNetDownloader

class YOLOSegmentation:
    DEFAULT_MODEL_NAME = "yolo11l-seg.pt"
    DEFAULT_SOCCERNET_DIR = "dataset/SoccerNet"

    def __init__(self, model_path: str = None, device: str = "cpu", conf_threshold: float = 0.3):
        self.model_path = model_path or self.DEFAULT_MODEL_NAME
        self.model = YOLO(self.model_path)
        self.model.to(device)
        self.conf_threshold = conf_threshold
        self.names = self.model.names
    
    
    
    @staticmethod
    def download_soccernet_data(local_directory: str = None, password: str = None):
        local_directory = local_directory or YOLOSegmentation.DEFAULT_SOCCERNET_DIR
        os.makedirs(local_directory, exist_ok=True)

        downloader = SoccerNetDownloader(LocalDirectory=local_directory)
        if password is not None:
            downloader.password = password
        
        print(f"Downloading SoccerNet bounding box annotations...")
        
        # Download bounding box annotations
        try:
            downloader.downloadDataTask(task="tracking", split=["train", "test", "challenge"])
            print(f"Downloaded tracking annotations")
        except Exception as e:
            print(f"Could not download tracking task: {e}")
        
        # try:
        #     downloader.downloadDataTask(task="tracking-2023", split=["train", "test", "challenge"])
        #     print(f"Downloaded tracking-2023 annotations")
        # except Exception as e:
        #     print(f"Could not download tracking-2023 task: {e}")

        print(f"SoccerNet data downloaded to {local_directory}")
        return local_directory

    def _get_target_class_ids(self):
        # Return class IDs for players and balls based on the loaded model names.
        target_ids = {"player": [], "ball": []}
        for class_id, class_name in self.names.items():
            normalized = class_name.lower()
            if normalized in {"player", "person"}:
                target_ids["player"].append(class_id)
            elif normalized in {"ball", "sports ball", "soccer ball"}:
                target_ids["ball"].append(class_id)
        return target_ids

    def detect_players_and_ball(self, frame, conf_threshold: float = None):
        """
        Run inference on a frame and return player and ball detections.
        Returns a dictionary with keys: players, balls, and all_detections.
        """
        conf_threshold = conf_threshold if conf_threshold is not None else self.conf_threshold
        results = self.model(frame, conf=conf_threshold, verbose=False)
        result = results[0]

        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.zeros((0, 4), dtype=np.float32)
        conf = boxes.conf.cpu().numpy() if len(boxes) else np.zeros((0,), dtype=np.float32)
        cls = boxes.cls.cpu().numpy().astype(int) if len(boxes) else np.zeros((0,), dtype=int)

        target_ids = self._get_target_class_ids()
        players = []
        balls = []
        all_detections = []

        for box, score, class_id in zip(xyxy, conf, cls):
            if score < conf_threshold:
                continue

            class_name = self.names.get(class_id, str(class_id))
            detection = {
                "xyxy": box.tolist(),
                "confidence": float(score),
                "class_id": int(class_id),
                "class_name": class_name,
            }
            all_detections.append(detection)

            if class_id in target_ids["player"]:
                players.append(detection)
            elif class_id in target_ids["ball"]:
                balls.append(detection)

        return {
            "players": players,
            "balls": balls,
            "all_detections": all_detections,
        }

    def annotate_frame(self, frame, detections, box_color=(0, 255, 0), text_color=(255, 255, 255)):
        """Draw bounding boxes for player and ball detections."""
        annotated = frame.copy()
        for det in detections.get("all_detections", []):
            x1, y1, x2, y2 = map(int, det["xyxy"])
            class_name = det["class_name"]
            conf = det["confidence"]
            if det in detections.get("players", []):
                color = (0, 255, 0)
            elif det in detections.get("balls", []):
                color = (0, 120, 255)
            else:
                color = box_color
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"{class_name} {conf:.2f}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                2,
            )
        return annotated

    @staticmethod
    def convert_soccernet_to_yolo(soccernet_dir: str = None, output_dir: str = "dataset/player_detection",
                                  frame_width: int = None, frame_height: int = None, frame_step: int = 5):
        """Convert MOT gt.txt annotations to YOLO labels paired with real SoccerNet frames."""
        soccernet_dir = Path(soccernet_dir or YOLOSegmentation.DEFAULT_SOCCERNET_DIR)
        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        converted_count = 0
        total_boxes = 0
        gt_files = list(soccernet_dir.rglob("gt/gt.txt"))
        print(f"Found {len(gt_files)} MOT annotation files in {soccernet_dir}")

        for gt_file in gt_files:
            match_dir = gt_file.parent.parent
            match_name = match_dir.name
            source_frames = match_dir / "img1"
            if not source_frames.exists():
                print(f"Missing real frames: {source_frames}")
                continue

            frame_boxes = {}
            try:
                with open(gt_file, "r") as f:
                    for line in f:
                        parts = line.strip().split(",")
                        if len(parts) < 6:
                            continue
                        frame_id = int(parts[0])
                        x, y, w, h = map(float, parts[2:6])
                        if w <= 0 or h <= 0:
                            continue
                        frame_boxes.setdefault(frame_id, []).append((x, y, x + w, y + h))

                for frame_id in sorted(frame_boxes):
                    if frame_id % frame_step != 0:
                        continue

                    source_image = source_frames / f"{frame_id:06d}.jpg"
                    if not source_image.exists():
                        continue

                    frame = cv2.imread(str(source_image))
                    if frame is None:
                        continue
                    actual_height, actual_width = frame.shape[:2]
                    width = frame_width or actual_width
                    height = frame_height or actual_height

                    image_name = f"{match_name}_frame_{frame_id:06d}.jpg"
                    label_name = f"{match_name}_frame_{frame_id:06d}.txt"
                    shutil.copy2(source_image, images_dir / image_name)

                    frame_has_boxes = False
                    with open(labels_dir / label_name, "w") as label_file:
                        for x1, y1, x2, y2 in frame_boxes[frame_id]:
                            x1 = max(0, min(x1, actual_width))
                            x2 = max(0, min(x2, actual_width))
                            y1 = max(0, min(y1, actual_height))
                            y2 = max(0, min(y2, actual_height))
                            if x1 >= x2 or y1 >= y2:
                                continue

                            x_center = ((x1 + x2) / 2.0) / actual_width
                            y_center = ((y1 + y2) / 2.0) / actual_height
                            norm_width = (x2 - x1) / actual_width
                            norm_height = (y2 - y1) / actual_height
                            label_file.write(
                                f"0 {x_center:.6f} {y_center:.6f} "
                                f"{norm_width:.6f} {norm_height:.6f}\n"
                            )
                            total_boxes += 1
                            frame_has_boxes = True

                    if not frame_has_boxes:
                        (labels_dir / label_name).unlink(missing_ok=True)
                        (images_dir / image_name).unlink(missing_ok=True)
                    else:
                        converted_count += 1

            except Exception as e:
                print(f"Error processing {gt_file}: {e}")

        print(f"Converted {converted_count} real frames with {total_boxes} player boxes")
        return str(output_dir), converted_count, total_boxes

    @staticmethod
    def create_minimal_test_data(output_dir: str = "dataset/yolo_player_dataset", num_samples: int = 50):
        """
        Create minimal test dataset for debugging/quick testing.
        Generates synthetic images with random player annotations.
        """
        output_dataset = Path(output_dir)
        print(f"Creating minimal test dataset with {num_samples} samples...")
        
        for split in ["train", "val", "test"]:
            (output_dataset / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
        
        # Split data
        train_count = int(0.7 * num_samples)
        val_count = int(0.15 * num_samples)
        
        sample_idx = 0
        for split, count in [("train", train_count), ("val", val_count), ("test", num_samples - train_count - val_count)]:
            for i in range(count):
                # Create synthetic image
                img = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
                img_path = output_dataset / "images" / split / f"sample_{sample_idx}.jpg"
                cv2.imwrite(str(img_path), img)
                
                # Create label with random player box
                label_path = output_dataset / "labels" / split / f"sample_{sample_idx}.txt"
                with open(label_path, 'w') as f:
                    # Random center coordinates and size
                    x_center = np.random.uniform(0.1, 0.9)
                    y_center = np.random.uniform(0.1, 0.9)
                    width = np.random.uniform(0.05, 0.3)
                    height = np.random.uniform(0.1, 0.4)
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                
                sample_idx += 1
        
        print(f"Created minimal test dataset at {output_dataset}")
        return str(output_dataset)

    @staticmethod
    def generate_synthetic_images(labels_dir: str, images_dir: str, width: int = 1280, height: int = 720):
        raise RuntimeError("Synthetic image generation is disabled. Prepare real SoccerNet frames instead.")

    @staticmethod
    def create_training_dataset(converted_data_dir: str, output_dataset_dir: str = "dataset/yolo_player_dataset",
                               generate_images: bool = False):
        """Create train/val/test splits using real images paired with YOLO labels."""
        converted_dir = Path(converted_data_dir)
        output_dataset = Path(output_dataset_dir)

        for split in ["train", "val", "test"]:
            images_split = output_dataset / "images" / split
            labels_split = output_dataset / "labels" / split
            if images_split.exists():
                shutil.rmtree(images_split)
            if labels_split.exists():
                shutil.rmtree(labels_split)
            images_split.mkdir(parents=True, exist_ok=True)
            labels_split.mkdir(parents=True, exist_ok=True)

        for old_cache in (output_dataset / "labels").glob("*.cache"):
            old_cache.unlink(missing_ok=True)

        all_labels = sorted((converted_dir / "labels").glob("*.txt"))
        all_images = {p.stem: p for p in (converted_dir / "images").glob("*.jpg")}
        paired = [(label, all_images[label.stem]) for label in all_labels if label.stem in all_images]

        print(f"Found {len(paired)} real image/label pairs")
        if not paired:
            print("No paired real frames found. Run frame conversion first.")
            return str(output_dataset)

        total = len(paired)
        train_count = int(0.70 * total)
        val_count = int(0.15 * total)

        for idx, (label_file, image_file) in enumerate(paired):
            if idx < train_count:
                split = "train"
            elif idx < train_count + val_count:
                split = "val"
            else:
                split = "test"

            shutil.copy2(image_file, output_dataset / "images" / split / image_file.name)
            shutil.copy2(label_file, output_dataset / "labels" / split / label_file.name)

        print(f"Dataset splits: {train_count} train, {val_count} val, {total - train_count - val_count} test")
        print(f"Dataset structure created at {output_dataset}")
        return str(output_dataset)

    @staticmethod
    def create_data_yaml(dataset_dir: str, output_yaml: str = "data_player.yaml"):
        # Create data.yaml configuration for YOLO training.
        dataset_path = Path(dataset_dir).resolve()
        yaml_content = f"""path: {dataset_path}
train: images/train
val: images/val
test: images/test

nc: 1
names: ['player']
"""
        
        output_path = Path(output_yaml)
        with open(output_path, 'w') as f:
            f.write(yaml_content)
        
        print(f"Created data.yaml at {output_path}")
        return str(output_path)

    @staticmethod
    def train_on_soccernet(soccernet_dir: str = None, epochs: int = 50, batch_size: int = 8, 
                          device: str = "0", img_size: int = 416, use_test_data: bool = False,
                          skip_preparation: bool = False, quick_mode: bool = False, model_size: str = "l",
                          resume_from: str = None):
        """
        Train a custom YOLO model on SoccerNet player detection data.
        
        Args:
            soccernet_dir: Path to SoccerNet dataset directory
            epochs: Number of training epochs
            batch_size: Batch size for training
            device: CUDA device ID (e.g., "0") or "cpu"
            img_size: Input image size for YOLO
            use_test_data: If True, create minimal test data instead of using SoccerNet
            skip_preparation: If True, skip conversion and dataset creation (use existing dataset)
            quick_mode: If True, use smaller model and fewer epochs for fast training
            model_size: YOLO model size - 's' (small), 'm' (medium), 'l' (large) [default: l]
            resume_from: Path to last.pt checkpoint, or None to start a new run
        
        Returns:
            Trained model path
        """
        # Quick mode overrides for fast training. Resume restores the original run settings.
        if quick_mode and not resume_from:
            epochs = 10
            batch_size = 16
            img_size = 320
            model_size = "s"  # Use small model
            print("\nQuick mode: Using small model, 10 epochs, 320px images, batch 16")
            print("             (Expected time: 30 minutes - 1 hour on GPU)\n")
        print("\n" + "="*70)
        if skip_preparation:
            print("YOLO Player Detection Training (Existing Dataset)")
        else:
            print("YOLO Player Detection Training")
        print("="*70)
        
        # Step 0: Check if using test data or SoccerNet data
        if skip_preparation:
            # Use existing dataset directly
            print("\nUsing existing dataset (skipping preparation)...")
            dataset_dir = "dataset/yolo_player_dataset"
            if not Path(dataset_dir).exists():
                print(f"Dataset not found at {dataset_dir}")
                print(f"Run without --skip-prep first to create the dataset")
                return None
        elif use_test_data:
            print("\n[0/3] Creating minimal test dataset for debugging...")
            dataset_dir = YOLOSegmentation.create_minimal_test_data(num_samples=100)
        else:
            # Step 1: Convert SoccerNet annotations to YOLO format
            print("\n[1/4] Converting SoccerNet annotations to YOLO format...")
            converted_dir, frame_count, box_count = YOLOSegmentation.convert_soccernet_to_yolo(
                soccernet_dir=soccernet_dir,
                output_dir="dataset/player_detection"
            )
            
            if frame_count == 0:
                print("\nERROR: No frames were converted!")
                print("This likely means SoccerNet data wasn't downloaded properly.")
                print("\nTroubleshooting:")
                print("  1. Check that 'dataset/SoccerNet' directory exists")
                print("  2. Check that it contains subdirectories like 'train', 'test', 'challenge'")
                print("  3. Check that gt/gt.txt and img1/*.jpg exist in each match folder")
                print("\nTo use minimal test data instead: python yolo_segmentation.py test")
                return None
            
            print(f"     Converted {frame_count} frames with {box_count} player boxes")

            # Step 2: Create training dataset structure using real frames
            print("\n[2/4] Creating training dataset structure with real SoccerNet frames...")
            dataset_dir = YOLOSegmentation.create_training_dataset(
                converted_data_dir=converted_dir,
                output_dataset_dir="dataset/yolo_player_dataset",
                generate_images=False
            )

        verification_samples, verification_errors = YOLOSegmentation.verify_dataset(
            dataset_dir=dataset_dir,
            sample_count=100,
            output_dir="dataset/label_verification"
        )
        if verification_samples == 0:
            print("ERROR: No valid image/label pairs found in the dataset.")
            return None
        
        # Step 3 (or 1 if skipped prep): Create data.yaml
        step_num = "3/4" if not skip_preparation else "1/2"
        print(f"\n[{step_num}] Creating data.yaml configuration...")
        data_yaml = YOLOSegmentation.create_data_yaml(
            dataset_dir=dataset_dir,
            output_yaml="data_player.yaml"
        )
        
        # Step 4 (or 2 if skipped prep): Train YOLO model
        step_num = "4/4" if not skip_preparation else "2/2"
        print(f"\n[{step_num}] Training YOLO model...")
        print(f"     Model: yolo11{model_size}, Epochs: {epochs}, Batch: {batch_size}, Image size: {img_size}")
        print(f"     Device: {device}")
        
        # Resume from a saved Ultralytics checkpoint, or start a new model.
        if resume_from:
            checkpoint_path = Path(resume_from)
            if not checkpoint_path.exists():
                print(f"ERROR: Resume checkpoint not found: {checkpoint_path}")
                return None
            print(f"Resuming training from: {checkpoint_path}")
            model = YOLO(str(checkpoint_path))
            results = model.train(resume=True)
        else:
            model_name = f"yolo11{model_size}.pt"  # e.g., yolo11s.pt, yolo11m.pt, yolo11l.pt
            model = YOLO(model_name)
            results = model.train(
                data=data_yaml,
                epochs=epochs,
                imgsz=img_size,
                batch=batch_size,
                device=device,
                patience=3 if quick_mode else 5,
                save=True,
                project="runs/detect",
                name="player_detection",
                pretrained=True,
                optimizer="SGD",
                hsv_h=0.015,
                mosaic=0.5 if quick_mode else 1.0
            )
        
        print("\nTraining completed!")
        print(f"Results saved to: {results.save_dir}")
        
        # Return path to best model
        best_model_path = Path(results.save_dir) / "weights" / "best.pt"
        print(f"Best model saved to: {best_model_path}")
        print("="*70)
        
        return str(best_model_path)

    @staticmethod
    def resume_training(checkpoint_path: str = None):
        """Resume an interrupted Ultralytics training run from a last.pt checkpoint."""
        if checkpoint_path:
            resolved_checkpoint = Path(checkpoint_path)
        else:
            checkpoints = list(Path("runs/detect").rglob("weights/last.pt"))
            if not checkpoints:
                print("ERROR: No last.pt checkpoint found under runs/detect")
                return None
            resolved_checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)

        print(f"Using checkpoint: {resolved_checkpoint}")
        return YOLOSegmentation.train_on_soccernet(
            skip_preparation=True,
            resume_from=str(resolved_checkpoint)
        )

    @staticmethod
    def verify_dataset(dataset_dir: str, sample_count: int = 100, output_dir: str = "dataset/label_verification"):
        """Verify image/label pairs and save random samples with drawn bounding boxes."""
        dataset_path = Path(dataset_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        pairs = []
        for split in ("train", "val", "test"):
            labels_dir = dataset_path / "labels" / split
            images_dir = dataset_path / "images" / split
            for label_file in labels_dir.glob("*.txt"):
                image_file = images_dir / f"{label_file.stem}.jpg"
                if image_file.exists():
                    pairs.append((image_file, label_file))

        if not pairs:
            return 0, 0

        import random
        samples = random.sample(pairs, min(sample_count, len(pairs)))
        empty_labels = 0
        invalid_labels = 0

        for index, (image_file, label_file) in enumerate(samples):
            frame = cv2.imread(str(image_file))
            if frame is None:
                continue
            height, width = frame.shape[:2]
            lines = label_file.read_text().strip().splitlines()
            if not lines:
                empty_labels += 1

            for line in lines:
                values = line.split()
                if len(values) != 5:
                    invalid_labels += 1
                    continue
                _, x, y, w, h = map(float, values)
                x1 = int((x - w / 2) * width)
                y1 = int((y - h / 2) * height)
                x2 = int((x + w / 2) * width)
                y2 = int((y + h / 2) * height)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.imwrite(str(output_path / f"verify_{index:04d}.jpg"), frame)

        print(f"Verified {len(samples)} samples; empty={empty_labels}, invalid={invalid_labels}")
        print(f"Visual verification images: {output_path}")
        return len(samples), empty_labels + invalid_labels


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        # Training mode with SoccerNet data
        print("YOLO Training with SoccerNet Data")
        print("-" * 60)
        
        # Check for --quick flag
        quick_mode = "--quick" in sys.argv
        
        # Download SoccerNet data if password provided (and not empty)
        if len(sys.argv) > 2 and sys.argv[2] and sys.argv[2].strip() and sys.argv[2] != "--quick":
            password = sys.argv[2]
            print(f"\nDownloading SoccerNet data (password provided)...")
            YOLOSegmentation.download_soccernet_data(password=password)
        else:
            print("\nUsing existing SoccerNet data...")
        
        # Train model
        epochs = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "--quick" else (10 if quick_mode else 50)
        batch_size = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "--quick" else (16 if quick_mode else 16)
        device = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "--quick" else "0"
        
        best_model = YOLOSegmentation.train_on_soccernet(
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            use_test_data=False,
            quick_mode=quick_mode
        )
        if best_model:
            print(f"\nTraining complete! Best model: {best_model}")
        
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        # Quick test with minimal synthetic data
        print("YOLO Training with Minimal Test Data")
        print("-" * 60)
        print("This uses synthetic data for quick testing/debugging.\n")
        
        epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 8
        device = sys.argv[4] if len(sys.argv) > 4 else "0"
        
        best_model = YOLOSegmentation.train_on_soccernet(
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            use_test_data=True
        )
        if best_model:
            print(f"\nTest training complete! Model: {best_model}")
        
    elif len(sys.argv) > 1 and sys.argv[1] == "download":
        # Download only
        password = sys.argv[2] if len(sys.argv) > 2 else None
        print("Downloading SoccerNet Data")
        print("-" * 60)
        if not password:
            print("ERROR: Password required for download")
            print("Usage: python yolo_segmentation.py download <password>")
        else:
            YOLOSegmentation.download_soccernet_data(password=password)
            print("Download complete!")
        
    elif len(sys.argv) > 1 and sys.argv[1] == "train-existing":
        # Training on existing dataset (skip conversion and image generation)
        print("YOLO Training with Existing Dataset (Fast Mode)")
        print("-" * 60)
        
        # Check for --quick flag
        quick_mode = "--quick" in sys.argv
        
        epochs = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "--quick" else (10 if quick_mode else 50)
        batch_size = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "--quick" else (16 if quick_mode else 8)
        device = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "--quick" else "0"
        
        best_model = YOLOSegmentation.train_on_soccernet(
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            skip_preparation=True,
            quick_mode=quick_mode
        )
        if best_model:
            print(f"\nTraining complete! Best model: {best_model}")

    elif len(sys.argv) > 1 and sys.argv[1] == "resume":
        checkpoint = sys.argv[2] if len(sys.argv) > 2 else None
        print("YOLO Training Resume")
        print("-" * 60)

        best_model = YOLOSegmentation.resume_training(checkpoint)
        if best_model:
            print(f"\nResume complete! Best model: {best_model}")
        
    else:
        # Help
        print("\nUsage:")
        print("  Download SoccerNet data:")
        print("    python yolo_segmentation.py download <password>")
        print("\n  Train on SoccerNet data (full pipeline, first run):")
        print("    python yolo_segmentation.py train [password] [epochs] [batch_size] [device] [--quick]")
        print("    python yolo_segmentation.py train '' 50 8 0          # Full: 10+ hours")
        print("    python yolo_segmentation.py train --quick             # Quick: 30-60 mins")
        print("\n  Train on existing dataset (after first run, skips conversion/image gen):")
        print("    python yolo_segmentation.py train-existing [epochs] [batch_size] [device] [--quick]")
        print("    python yolo_segmentation.py train-existing 100 8 0   # Full: 5+ hours")
        print("    python yolo_segmentation.py train-existing --quick    # Quick: 30-60 mins")
        print("\n  Quick test with synthetic data:")
        print("    python yolo_segmentation.py test [epochs] [batch_size] [device]")
        print("    python yolo_segmentation.py test 5 8 0")
        print("\nQuick mode details:")
        print("  --quick flag uses preset parameters:")
        print("    - Small model (yolo11s)")
        print("    - 10 epochs")
        print("    - 320x320 images (vs 416x416)")
        print("    - Batch 16")
        print("\nExample workflow:")
        print("  First run (full pipeline):")
        print("    1. python yolo_segmentation.py download <your-password>")
        print("    2. python yolo_segmentation.py train '' 50 8 0")
        print("\n  Subsequent runs (skip conversion/image generation):")
        print("    python yolo_segmentation.py train-existing 100 8 0")
        print("    or faster:")
        print("    python yolo_segmentation.py train-existing --quick")
        print("\n  Resume interrupted training:")
        print("    python yolo_segmentation.py resume")
        print("    python yolo_segmentation.py resume <path-to-last.pt>")
        print("\n  Resume training:")
        print("    python yolo_segmentation.py resume")
        print("    python yolo_segmentation.py resume <path-to-last.pt>")
        print("\nFor quick testing (no SoccerNet data needed):")
        print("  python yolo_segmentation.py test 5 8 0")
