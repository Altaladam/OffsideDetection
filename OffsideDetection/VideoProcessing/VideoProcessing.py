import os
import cv2
import numpy as np
from VideoProcessing.yolo_segmentation import YOLOSegmentation
import supervision as sv
import json


class VideoProcessing():
    OFFSIDE_TOLERANCE_PX = 15
    BLACK_REFEREE_MAX_VALUE = 80
    KMEANS_FALLBACK_DISTANCE = 50
    CLUSTER_COLORS = (
        (255, 0, 0),      # Team 1
        (255, 255, 255),  # Team 2
        (0, 165, 255),    # Referee
    )
    TEAM_ACCENT_COLOR = (0, 255, 255)
    INCONCLUSIVE_COLOR = (255, 0, 255)
    BALL_COLOR = (0, 255, 0)

    @staticmethod
    def YOLO(
        video=None,
        start_frame=0,
        frame_count=None,
        output_dir=None,
        show=True,
        calibration_file="pitch_calibration.json",
    ):
        """Run the offside pipeline.

        With the defaults it behaves as before (live windows). With
        ``show=False`` it runs headless, optionally saving the annotated frames
        to ``output_dir``, and returns a list with per-frame statistics.
        """
        #video = video or f"eval_left.avi"
        video = f"FULL MATCH! - White Ensign vs Hashtag United [3N7BkyuEBAw].mp4"
        #video = video or f"hashtag_united_short.mp4"
        
        cap = cv2.VideoCapture(video)
        frame_stats = []
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
        
        # Set video start frame
        if start_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        CUSTOM_MODEL_PATH = "runs/detect/player_detection11/weights/best.pt"
        CONF_THRESHOLD = 0.65
        yolo_detector = YOLOSegmentation(
            model_path=CUSTOM_MODEL_PATH,
            device="cuda",
            conf_threshold=CONF_THRESHOLD,
        )
        ball_detector = YOLOSegmentation(
            model_path="yolo11l-seg.pt",
            device="cuda",
            conf_threshold=0.15,
        )
        #YOLOSegmentation.download_soccernet_data(local_directory="dataset/SoccerNet", password="s0cc3rn3t")

        # Get the first frame for pitch corner calibration
        ret, frame = cap.read()
        if not ret:
            print("Failed to read video.")
            return frame_stats

        # Try to load saved calibration, otherwise manual calibration
        corners, use_enhanced = VideoProcessing.load_or_calibrate_corners(frame, calibration_file)
        if corners is None or len(corners) < 4:
            print("Calibration failed.")
            return frame_stats
        print(f"Using pitch calibration: {len(corners)} points ({('Enhanced' if use_enhanced else 'Basic')} mode)")
        
        if use_enhanced and len(corners) == 8:
            # Enhanced calibration with 8 points for better accuracy
            pitch_points = VideoProcessing.get_enhanced_pitch_points()
        else:
            # Basic 4-corner calibration - horizontal pitch (width=800, height=500)
            pitch_points = [(0, 0), (800, 0), (800, 500), (0, 500)]
        
        # Define known team colors in HSV

        # Colors for FULL MATCH! - White Ensign vs Hashtag United [3N7BkyuEBAw].mp4
        team1_hsv = np.array([45, 120, 170])
        team2_hsv = np.array([90, 100, 140])
        referee_hsv = np.array([0, 30, 60])     # Black/dark colors for referee

        # Colors for the eval_*.avi clips
        #team1_hsv = np.array([73, 88, 98])
        #team2_hsv = np.array([70, 70, 155])
        #referee_hsv = np.array([20, 174, 135])

        # Initialize ByteTrack tracker for smooth player trajectories
        byte_tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=90,             # Keep track alive for 90 frames (3 seconds at 30fps) when lost
            minimum_matching_threshold=0.7,
            frame_rate=30                     # Assumed frame rate
        )
        
        # Store team assignments per track_id for consistency
        track_team_assignments = {}  # {track_id: team_label}
        
        # Camera motion estimation variables
        prev_gray = None
        camera_to_current = np.eye(3, dtype=np.float32)
        
        # Feature detector for camera motion estimation (using ORB for speed)
        feature_detector = cv2.ORB_create(nfeatures=500)
        
        # Feature matcher
        bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        frame_number = 0

        while True:
            
            # For testing and comparison - pause after 1000 frames
            # p += 1
            # if p == 330:
            #     cv2.waitKey(0)
            
            if not ret or (frame_count is not None and frame_number >= frame_count):
                break
            frame_number += 1
            
            frame_motion_transform = np.eye(3, dtype=np.float32)

            # Camera motion estimation
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_gray is not None:
                # Detect features in both frames
                kp1, des1 = feature_detector.detectAndCompute(prev_gray, None)
                kp2, des2 = feature_detector.detectAndCompute(curr_gray, None)
                
                if des1 is not None and des2 is not None and len(des1) > 10 and len(des2) > 10:
                    # Match features
                    matches = bf_matcher.match(des1, des2)
                    
                    if len(matches) > 10:
                        # Sort matches by distance
                        matches = sorted(matches, key=lambda x: x.distance)
                        
                        # Use top 50% of matches
                        good_matches = matches[:len(matches)//2]
                        
                        if len(good_matches) >= 4:
                            # Extract matched keypoints
                            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                            
                            # Estimate affine transformation (camera motion)
                            transform_matrix, _ = cv2.estimateAffinePartial2D(
                                src_pts, dst_pts, 
                                method=cv2.RANSAC, 
                                ransacReprojThreshold=3.0
                            )
                            
                            if transform_matrix is not None:
                                # Convert 2x3 affine to 3x3 homogeneous
                                frame_motion_transform = np.vstack(
                                    [transform_matrix, [0, 0, 1]]
                                ).astype(np.float32)

            camera_to_current = frame_motion_transform @ camera_to_current
            
            prev_gray = curr_gray.copy()

            #Generic YOLOv11 detection code
            
            # results = model(frame)
            # boxes = results[0].boxes
            # mask = boxes.conf.cpu().numpy() > CONF_THRESHOLD
            # filtered_boxes = boxes[mask]
            
            # # Convert YOLO detections to supervision Detections format for ByteTrack
            # if len(filtered_boxes) > 0:
            #     xyxy = filtered_boxes.xyxy.cpu().numpy()
            #     conf = filtered_boxes.conf.cpu().numpy()
            #     cls = filtered_boxes.cls.cpu().numpy() if filtered_boxes.cls is not None else np.zeros(len(conf))
                
            #     detections = sv.Detections(
            #         xyxy=xyxy,
            #         confidence=conf,
            #         class_id=cls.astype(int)
            #     )

            #Custom trained YOLOv11 segmentation model

            detections = yolo_detector.detect_players_and_ball(frame)
            players = detections["players"]  # Only use this
            balls = ball_detector.detect_players_and_ball(frame)["balls"]
            
            # Convert YOLO detections to supervision Detections format for ByteTrack
            if len(players) > 0:
                xyxy = np.array([d['xyxy'] for d in players], dtype=np.float32)
                conf = np.array([d['confidence'] for d in players], dtype=np.float32)
                cls = [d['class_id'] if d['class_id'] is not None else 0 for d in players]
                
                detections = sv.Detections(
                    xyxy=xyxy,
                    confidence=conf,
                    class_id=np.array(cls).astype(int)
                )
                # Comment until here to use generic YOLOv11 detections instead of custom model
                
                # Update tracker with detections
                tracked_detections = byte_tracker.update_with_detections(detections)
            else:
                tracked_detections = sv.Detections.empty()

            avg_hsvs = []
            player_centers = []
            track_ids = []
            
            for i in range(len(tracked_detections)):
                x1, y1, x2, y2 = map(int, tracked_detections.xyxy[i])
                track_id = tracked_detections.tracker_id[i] if tracked_detections.tracker_id is not None else i
                
                h, w = y2 - y1, x2 - x1
                if h <= 0 or w <= 0:
                    continue
                cy1 = y1 + int(0.2 * h)
                cy2 = y2 - int(0.2 * h)
                cx1 = x1 + int(0.2 * w)
                cx2 = x2 - int(0.2 * w)
                roi = frame[cy1:cy2, cx1:cx2]
                if roi.size == 0:
                    continue
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                avg_hsv = np.mean(hsv_roi.reshape(-1, 3), axis=0)
                avg_hsvs.append(avg_hsv)
                
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                player_centers.append(center)
                track_ids.append(track_id)

            offside_assessments = {}
            offside_lines = {}
            pitch_to_image = None
            mapped_points = []
            final_labels = []
            cluster_colors = VideoProcessing.CLUSTER_COLORS

            if avg_hsvs:
                final_labels = VideoProcessing.color_based_team_assignment_with_referee(
                    avg_hsvs,
                    team1_hsv,
                    team2_hsv,
                    referee_hsv,
                    track_ids,
                )

                # Homography: Map player centers to 2D pitch
                if len(player_centers) > 0:
                    current_corners = VideoProcessing.transform_corners(
                        corners,
                        camera_to_current,
                    )
                    H, _ = cv2.findHomography(
                        current_corners,
                        np.array(pitch_points, dtype=np.float32),
                    )
                    pts = np.array(player_centers, dtype=np.float32).reshape(-1, 1, 2)
                    mapped = cv2.perspectiveTransform(pts, H)
                    pitch_to_image = np.linalg.inv(H)
                    mapped_points = [tuple(map(int, pt[0])) for pt in mapped]
                    
                    pitch_width, pitch_height = 800, 500
                    # Clamp positions to pitch boundaries
                    display_positions = []
                    for (x, y) in mapped_points:
                        x = max(0, min(pitch_width - 1, x))
                        y = max(0, min(pitch_height - 1, y))
                        display_positions.append((x, y))
                    
                    offside_assessments = VideoProcessing.get_offside_assessments(
                        display_positions,
                        final_labels,
                    )

            for i in range(len(track_ids)):
                if i >= len(tracked_detections):
                    break
                x1, y1, x2, y2 = map(int, tracked_detections.xyxy[i])
                track_id = track_ids[i]
                cluster = final_labels[i] if i < len(final_labels) else 0
                
                # Store team assignment for this track
                if track_id not in track_team_assignments:
                    track_team_assignments[track_id] = cluster
                else:
                    # Use stored team assignment for consistency (with some smoothing)
                    if cluster != 2:  # Don't override with referee
                        track_team_assignments[track_id] = cluster
                    if cluster != 2:
                        cluster = track_team_assignments[track_id]
                
                assessment = offside_assessments.get(i)
                if cluster == 2:
                    color = cluster_colors[2]
                    text = f"#{track_id} REFEREE"
                    detail = None
                elif assessment is not None and assessment["status"] in {"high", "low"}:
                    color = (0, 0, 255)
                    team_tag = "T1" if cluster == 0 else "T2"
                    text = f"#{track_id} {team_tag} OFFSIDE"
                    detail = f"distance past line: {assessment['margin_px']:.0f} px"
                elif assessment is not None:
                    color = VideoProcessing.INCONCLUSIVE_COLOR
                    text = f"#{track_id} INCONCLUSIVE"
                    detail = (
                        f"line margin: {assessment['margin_px']:+.0f} px "
                        #f"(tolerance +/-{VideoProcessing.OFFSIDE_TOLERANCE_PX} px)"
                    )
                else:
                    color = cluster_colors[cluster % len(cluster_colors)]
                    team_name = "TEAM 1 <-" if cluster == 0 else "TEAM 2 ->"
                    text = f"#{track_id} {team_name}"
                    detail = None
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if cluster == 0:
                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y1),
                        VideoProcessing.TEAM_ACCENT_COLOR,
                        1,
                    )
                label_y = max(y1 - 25, 20)
                cv2.putText(frame, text, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                if detail is not None:
                    cv2.putText(
                        frame,
                        detail,
                        (x1, label_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        color,
                        1,
                    )

            for ball in balls:
                x1, y1, x2, y2 = map(int, ball["xyxy"])
                ball_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                color = VideoProcessing.BALL_COLOR
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, ball_center, 4, color, -1)
                cv2.putText(
                    frame,
                    f"Ball {ball['confidence']:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            # Draw the 2D pitch and mapped player positions
            if len(mapped_points) > 0:
                pitch_width, pitch_height = 800, 500  # horizontal pitch
                pitch_img = np.ones((pitch_height, pitch_width, 3), dtype=np.uint8) * 30  # dark background

                # Draw pitch outline
                cv2.rectangle(pitch_img, (0, 0), (pitch_width-1, pitch_height-1), (0, 255, 0), 2)
                # Draw center line (vertical for horizontal pitch)
                cv2.line(pitch_img, (pitch_width//2, 0), (pitch_width//2, pitch_height), (0, 255, 0), 1)
                # Draw center circle
                cv2.circle(pitch_img, (pitch_width//2, pitch_height//2), 60, (0, 255, 0), 1)

                # Use the display positions directly
                display_points = display_positions
                
                # Draw mapped player positions
                for i, pt in enumerate(display_points):
                    cluster = final_labels[i] if final_labels else 0
                    assessment = offside_assessments.get(i)
                    if assessment is not None and assessment["status"] == "inconclusive":
                        cv2.circle(
                            pitch_img,
                            pt,
                            10,
                            VideoProcessing.INCONCLUSIVE_COLOR,
                            -1,
                        )
                    elif assessment is not None:
                        cv2.circle(pitch_img, pt, 10, (0, 0, 255), -1)  # Red for offside
                    else:
                        color = cluster_colors[cluster % len(cluster_colors)]
                        cv2.circle(pitch_img, pt, 10, color, -1)
                        if cluster == 0:
                            cv2.circle(pitch_img, pt, 4, VideoProcessing.TEAM_ACCENT_COLOR, -1)

                if show:
                    cv2.imshow("2D Pitch", pitch_img)

            team1_count = sum(1 for label in final_labels if label == 0)
            team2_count = sum(1 for label in final_labels if label == 1)
            referee_count = sum(1 for label in final_labels if label == 2)
            offside_status = [a["status"] for a in offside_assessments.values()]
            offside_count = sum(1 for status in offside_status if status in {"high", "low"})
            inconclusive_count = offside_status.count("inconclusive")
            frame_stats.append({
                "video_frame": start_frame + frame_number - 1,
                "detected_players": len(players),
                "tracked_players": len(track_ids),
                "team1": team1_count,
                "team2": team2_count,
                "referee": referee_count,
                "offside": offside_count,
                "offside_team1": sum(
                    1 for i, a in offside_assessments.items()
                    if a["status"] in {"high", "low"} and final_labels[i] == 0
                ),
                "offside_team2": sum(
                    1 for i, a in offside_assessments.items()
                    if a["status"] in {"high", "low"} and final_labels[i] == 1
                ),
                "inconclusive": inconclusive_count,
            })

            frame_label = f"Frame {frame_number}"
            summary_label = (
                f"Players: {len(track_ids)} (T1 {team1_count}, T2 {team2_count}, "
                f"ref {referee_count}) | Offside: {offside_count} | "
                f"Inconclusive: {inconclusive_count}"
            )
            cv2.putText(frame, summary_label, (15, 105), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, summary_label, (15, 105), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                frame_label,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                frame_label,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if output_dir is not None:
                cv2.imwrite(
                    os.path.join(output_dir, f"frame_{start_frame + frame_number - 1:06d}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
            if show:
                scale = 0.8
                display_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                cv2.imshow("YOLOv11 Detection", display_frame)
                key = cv2.waitKey(30)
                if key == 27:
                    break
                if key == ord('c'):
                    cv2.waitKey(0)  # Pause until next key press for debugging
            # Read next frame
            ret, frame = cap.read()

        cap.release()
        if show:
            cv2.destroyAllWindows()
        return frame_stats

    @staticmethod
    def get_offside_lines(display_positions, team_labels):
        lines = {}
        for attacking_team in (0, 1):
            defending_x = [
                display_positions[i][0]
                for i, label in enumerate(team_labels)
                if label == 1 - attacking_team and i < len(display_positions)
            ]
            if len(defending_x) < 2:
                continue

            defending_x.sort()
            if attacking_team == 0:
                lines[attacking_team] = float(defending_x[1])
            else:
                lines[attacking_team] = float(defending_x[-2])
        return lines

    @staticmethod
    def get_offside_assessments(display_positions, team_labels):
        """Classify current-frame line margins using a heuristic pixel tolerance."""
        assessments = {}
        tolerance_px = VideoProcessing.OFFSIDE_TOLERANCE_PX
        offside_lines = VideoProcessing.get_offside_lines(
            display_positions,
            team_labels,
        )

        for attacking_team, defender_line_x in offside_lines.items():
            attacking_indices = [
                i for i, label in enumerate(team_labels)
                if label == attacking_team and i < len(display_positions)
            ]
            if not attacking_indices:
                continue

            for i in attacking_indices:
                player_x = display_positions[i][0]
                if attacking_team == 0:
                    margin_px = defender_line_x - player_x
                else:
                    margin_px = player_x - defender_line_x

                if abs(margin_px) <= tolerance_px:
                    status = "inconclusive"
                elif margin_px <= tolerance_px:
                    continue
                elif margin_px >= 2 * tolerance_px:
                    status = "high"
                else:
                    status = "low"

                assessments[i] = {
                    "status": status,
                    "margin_px": float(margin_px),
                }

        return assessments

    @staticmethod
    def transform_corners(corners, transform):
        points = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(points, transform).reshape(-1, 2)
    
    @staticmethod
    def load_or_calibrate_corners(frame, calibration_file):
        """
        Loads saved calibration or prompts user for manual calibration.
        Supports both basic 4-point and enhanced 8-point calibration.
        
        Args:
        - frame: First video frame for calibration
        - calibration_file: JSON file to save/load corner positions
        
        Returns:
        - Tuple: (List of calibration points, use_enhanced flag)
        """
        # Try loading saved calibration
        if os.path.exists(calibration_file):
            try:
                with open(calibration_file, 'r') as f:
                    data = json.load(f)
                    corners = [tuple(pt) for pt in data['corners']]
                    use_enhanced = data.get('enhanced', False)
                print(f"Loaded saved calibration from {calibration_file}")
                print(f"  Mode: {'Enhanced (8-point)' if use_enhanced else 'Basic (4-point)'}")
                print("  Delete this file to recalibrate")
                return corners, use_enhanced
            except Exception as e:
                print(f"Could not load calibration: {e}")
        
        # No saved calibration - offer calibration options
        print("\n" + "="*70)
        print("PITCH CALIBRATION REQUIRED")
        print("="*70)
        print("Choose calibration method:")
        print("  1. ENHANCED (Recommended) - 8 points for accurate transformation")
        print("     Better handles perspective distortion and player positioning")
        print("  2. BASIC - 4 corners (simpler but less accurate)")
        print("="*70)
        
        # Ask user for preference
        choice = input("Enter choice (1 for Enhanced, 2 for Basic) [1]: ").strip()
        use_enhanced = choice != "2"
        
        if use_enhanced:
            print("\n" + "="*70)
            print("ENHANCED 8-POINT CALIBRATION")
            print("="*70)
            print("Click 8 points on the pitch in this order:")
            print("  1. Top-Left corner")
            print("  2. Top-Center (middle of top edge)")
            print("  3. Top-Right corner")
            print("  4. Middle-Left (center of left edge)")
            print("  5. Middle-Right (center of right edge)")
            print("  6. Bottom-Left corner")
            print("  7. Bottom-Center (middle of bottom edge)")
            print("  8. Bottom-Right corner")
            print("="*70 + "\n")
            
            corners = VideoProcessing.get_points_from_user(
                frame.copy(), 
                num_points=8, 
                window_name="Enhanced Calibration - Click 8 Points"
            )
            
            if len(corners) != 8:
                print("Enhanced calibration failed, falling back to basic mode")
                use_enhanced = False
        
        if not use_enhanced:
            print("\n" + "="*70)
            print("BASIC 4-POINT CALIBRATION")
            print("="*70)
            print("Click 4 corner points:")
            print("  1. Top-Left corner")
            print("  2. Top-Right corner")
            print("  3. Bottom-Right corner")
            print("  4. Bottom-Left corner")
            print("="*70 + "\n")
            
            corners = VideoProcessing.get_points_from_user(
                frame.copy(), 
                num_points=4, 
                window_name="Basic Calibration - Click 4 Corners"
            )
        
        if len(corners) >= 4:
            # Save calibration for future use
            try:
                with open(calibration_file, 'w') as f:
                    json.dump({
                        'corners': corners,
                        'enhanced': use_enhanced
                    }, f, indent=2)
                print(f" Calibration saved to {calibration_file}")
                print(f"  Delete this file to recalibrate next time")
            except Exception as e:
                print(f" Could not save calibration: {e}")
        
        return corners, use_enhanced
    
    @staticmethod
    def get_enhanced_pitch_points():
        """
        Returns 8 reference points on the 2D pitch for enhanced calibration.
        These correspond to the 8 points the user clicks in enhanced mode.
        
        Points are arranged to match the calibration order:
        Top: TL, TC, TR
        Middle: ML, MR
        Bottom: BL, BC, BR
        
        Horizontal pitch layout (width=800, height=500).
        """
        pitch_width, pitch_height = 800, 500
        return [
            (0, 0),                          # 1. Top-Left
            (pitch_width // 2, 0),           # 2. Top-Center
            (pitch_width, 0),                # 3. Top-Right
            (0, pitch_height // 2),          # 4. Middle-Left
            (pitch_width, pitch_height // 2),# 5. Middle-Right
            (0, pitch_height),               # 6. Bottom-Left
            (pitch_width // 2, pitch_height),# 7. Bottom-Center
            (pitch_width, pitch_height)      # 8. Bottom-Right
        ]
    
    @staticmethod
    def detect_pitch_corners(frame):
        """
        Attempts automatic pitch corner detection using visible pitch lines.
        Less reliable when corners aren't visible - use load_or_calibrate_corners() instead.
        
        Returns the four corners as a list of (x, y) tuples or None if detection fails.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150, apertureSize=3)

        # Detect lines with lower thresholds to catch more pitch markings
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=150, maxLineGap=50)
        if lines is None:
            return None

        # Collect all line endpoints
        points = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            points.append((x1, y1))
            points.append((x2, y2))

        if len(points) < 4:
            return None
            
        points = np.array(points)
        hull = cv2.convexHull(points)
        
        if len(hull) < 4:
            return None

        # Approximate hull to 4 points (corners)
        epsilon = 0.1 * cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, epsilon, True)
        
        if len(approx) != 4:
            # Fallback: take 4 extreme points
            try:
                from scipy.spatial import ConvexHull
                hull_indices = ConvexHull(points).vertices
                if len(hull_indices) >= 4:
                    approx = points[hull_indices][:4]
                else:
                    return None
            except:
                return None

        corners = [tuple(pt[0]) if isinstance(pt[0], np.ndarray) else tuple(pt) for pt in approx]
        return corners

    @staticmethod
    def sort_corners(pts):
        # Sort corners: top-left, top-right, bottom-right, bottom-left
        pts = np.array(pts)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        return [
            tuple(pts[np.argmin(s)]),      # top-left
            tuple(pts[np.argmin(diff)]),   # top-right
            tuple(pts[np.argmax(s)]),      # bottom-right
            tuple(pts[np.argmax(diff)])    # bottom-left
        ]
    
    @staticmethod
    def color_based_team_assignment_with_referee(
        avg_hsvs,
        team1_hsv,
        team2_hsv,
        referee_hsv,
        track_ids=None,
    ):
        """
        Assigns players to team 1, team 2, or the orange referee.

        Args:
        - avg_hsvs: List of average HSV colors for each player.
        - team1_hsv, team2_hsv, referee_hsv: Reference colors in HSV.
        - track_ids: List of tracker IDs for each player (for console output).

        Returns:
        - List of team assignments: 0=team 1, 1=team 2, 2=referee.
        """
        team_indices = []
        team_colors = []
        final_labels = [None] * len(avg_hsvs)

        for i, player_hsv in enumerate(avg_hsvs):
            d_team1 = np.linalg.norm(player_hsv - team1_hsv)
            d_team2 = np.linalg.norm(player_hsv - team2_hsv)
            d_ref = np.linalg.norm(player_hsv - referee_hsv)

            hue, saturation, value = player_hsv
            is_orange_referee = (
                5 <= hue <= 25
                and saturation >= 120
                and value >= 80
                and d_ref < min(d_team1, d_team2)
            )
            is_black_referee = (
                value <= VideoProcessing.BLACK_REFEREE_MAX_VALUE
                and d_ref < min(d_team1, d_team2)
            )

            if is_orange_referee or is_black_referee:
                assigned_label = 2
                assigned_to = "orange referee" if is_orange_referee else "black referee"
            else:
                team_indices.append(i)
                team_colors.append(player_hsv)
                continue

            display_id = track_ids[i] if track_ids is not None else i
            print(
                f"Player #{display_id}: HSV={player_hsv}, Sat={saturation:.0f}, "
                f"Val={value:.0f}, team 1={d_team1:.1f}, "
                f"team 2={d_team2:.1f}, referee={d_ref:.1f} -> {assigned_to}"
            )

            final_labels[i] = assigned_label

        team_labels = VideoProcessing.color_based_team_assignment(
            team_colors,
            team1_hsv,
            team2_hsv,
        )
        for index, label in zip(team_indices, team_labels):
            final_labels[index] = label

        for i, player_hsv in zip(team_indices, team_colors):
            d_team1 = np.linalg.norm(player_hsv - team1_hsv)
            d_team2 = np.linalg.norm(player_hsv - team2_hsv)
            d_ref = np.linalg.norm(player_hsv - referee_hsv)
            display_id = track_ids[i] if track_ids is not None else i
            assigned_to = "team 1" if final_labels[i] == 0 else "team 2"
            print(
                f"Player #{display_id}: HSV={player_hsv}, team 1={d_team1:.1f}, "
                f"team 2={d_team2:.1f}, referee={d_ref:.1f} -> {assigned_to}"
            )
        return final_labels
    
    @staticmethod
    def color_based_team_assignment(avg_hsvs, team1_hsv, team2_hsv):
        """Use reference colors normally and k-means when they poorly fit the frame."""
        if len(avg_hsvs) == 0:
            return []

        colors = np.asarray(avg_hsvs, dtype=np.float32)
        team1_hsv = np.asarray(team1_hsv, dtype=np.float32)
        team2_hsv = np.asarray(team2_hsv, dtype=np.float32)
        distances = np.stack(
            (
                np.linalg.norm(colors - team1_hsv, axis=1),
                np.linalg.norm(colors - team2_hsv, axis=1),
            ),
            axis=1,
        )
        reference_labels = np.argmin(distances, axis=1)

        if len(colors) < 2 or np.all(np.min(distances, axis=1) <= VideoProcessing.KMEANS_FALLBACK_DISTANCE):
            return reference_labels.tolist()

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2,
        )
        _, cluster_labels, centers = cv2.kmeans(
            colors,
            2,
            None,
            criteria,
            10,
            cv2.KMEANS_PP_CENTERS,
        )
        direct_cost = (
            np.linalg.norm(centers[0] - team1_hsv)
            + np.linalg.norm(centers[1] - team2_hsv)
        )
        swapped_cost = (
            np.linalg.norm(centers[0] - team2_hsv)
            + np.linalg.norm(centers[1] - team1_hsv)
        )
        cluster_to_team = np.array([0, 1] if direct_cost <= swapped_cost else [1, 0])
        return cluster_to_team[cluster_labels.flatten()].tolist()
    
        
    def get_points_from_user(image, num_points=4, window_name="Select Points"):
        points = []

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < num_points:
                points.append((x, y))
                cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
                cv2.imshow(window_name, image)

        clone = image.copy()
        cv2.imshow(window_name, clone)
        cv2.setMouseCallback(window_name, mouse_callback)

        print(f"Please click {num_points} points on the image window...")
        while len(points) < num_points:
            cv2.waitKey(1)
        cv2.destroyWindow(window_name)
        return points