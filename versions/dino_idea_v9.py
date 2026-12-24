import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from torchvision import transforms
import math
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import time

# --- Constants ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Navigation Parameters
SAFE_DISTANCE = 30  # Minimum distance to maintain from pipes (pixels)
WAYPOINT_THRESHOLD = 30  # Distance to consider waypoint reached
LOOKAHEAD_DISTANCE = 100  # How far ahead to plan path
CHANNEL_WIDTH_ESTIMATE = 80  # Estimated channel width in pixels

# Vision Parameters
MIN_PIPE_AREA = 500  # Minimum area to consider as valid pipe
MAX_PIPE_ASPECT_RATIO = 5.0  # Max height/width ratio for pipes
SIM_THRESHOLD = 0.75  # DINO similarity threshold
IOU_THRESHOLD = 0.3  # IoU threshold for tracking
TEMPORAL_THRESHOLD = 15  # Frames to keep tracks alive

# Optical Flow Parameters
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


@dataclass
class Pipe:
    """Enhanced pipe representation with tracking and flow data"""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    confidence: float
    area: float
    color: str  # 'red' or 'white'
    side: str  # 'left', 'right', or 'center'
    distance_estimate: float
    dino_feature: Optional[np.ndarray] = None
    flow_vector: Optional[Tuple[float, float]] = None
    track_id: Optional[int] = None
    velocity: Optional[Tuple[float, float]] = None


class KalmanTracker:
    """Enhanced Kalman filter for pipe tracking with velocity"""

    def __init__(self, initial_bbox):
        # State: [x, y, vx, vy, w, h]
        self.kf = cv2.KalmanFilter(6, 4)

        # Measurement matrix (we observe x, y, w, h)
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Transition matrix (constant velocity model)
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 1, 0, 0, 0],
                [0, 1, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Process noise
        self.kf.processNoiseCov = np.eye(6, dtype=np.float32) * 0.1

        # Measurement noise
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1.0

        # Error covariance
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 1000.0

        # Initialize state
        x1, y1, x2, y2 = initial_bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1

        self.kf.statePre = np.array([cx, cy, 0, 0, w, h], dtype=np.float32)
        self.kf.statePost = np.array([cx, cy, 0, 0, w, h], dtype=np.float32)

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 1

    def update(self, bbox):
        """Update Kalman filter with new measurement"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1

        measurement = np.array([cx, cy, w, h], dtype=np.float32)
        self.kf.correct(measurement)

    def predict(self):
        """Predict next state"""
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        return self.get_state()

    def get_state(self):
        """Get current state as bounding box"""
        state = self.kf.statePost
        cx, cy, w, h = state[0], state[1], state[4], state[5]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

    def get_velocity(self):
        """Get current velocity estimate"""
        state = self.kf.statePost
        return (state[2], state[3])


class MultiSensorFusion:
    """Fusion system combining YOLO, DINO, Optical Flow, and Kalman filtering"""

    def __init__(self, model_path):
        # Load models
        self.yolo_model = YOLO(model_path)
        self.dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.dino_model.eval().to(device)

        # DINO preprocessing
        self.dino_transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )

        # Tracking state
        self.trackers = {}
        self.next_id = 1
        self.dino_features = defaultdict(lambda: deque(maxlen=10))

        # Optical flow state
        self.prev_gray = None
        self.prev_points = None
        self.tracks = []

        # Navigation state
        self.navigation_history = deque(maxlen=50)
        self.confidence_scores = {"yolo": 0, "dino": 0, "flow": 0, "kalman": 0}

        # Camera parameters
        self.focal_length = 500
        self.real_pipe_diameter = 0.2

    def extract_dino_features(self, crop):
        """Extract DINO features from image crop"""
        if crop.size == 0:
            return None
        try:
            with torch.no_grad():
                inp = self.dino_transform(crop).unsqueeze(0).to(device)
                feat = self.dino_model(inp)
                return feat.squeeze().cpu().numpy()
        except Exception as e:
            print(f"DINO feature extraction error: {e}")
            return None

    def compute_dino_similarity(self, feat1, feat2):
        """Compute cosine similarity between DINO features"""
        if feat1 is None or feat2 is None:
            return 0.0
        return np.dot(feat1, feat2) / (
            np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-8
        )

    def update_optical_flow(self, frame):
        """Update optical flow tracking"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_vectors = []

        if self.prev_gray is not None and self.prev_points is not None:
            # Calculate optical flow
            next_points, status, error = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_points, None, **LK_PARAMS
            )

            # Select good points
            good_new = next_points[status == 1]
            good_old = self.prev_points[status == 1]

            # Calculate flow vectors
            for i, (new, old) in enumerate(zip(good_new, good_old)):
                flow_vec = (new[0] - old[0], new[1] - old[1])
                flow_vectors.append(flow_vec)

            self.prev_points = good_new.reshape(-1, 1, 2) if len(good_new) > 0 else None

        self.prev_gray = gray.copy()
        return flow_vectors

    def detect_pipes_yolo(self, frame):
        """Detect pipes using YOLO"""
        detections = self.yolo_model(frame)[0]
        pipes = []

        frame_height, frame_width = frame.shape[:2]

        for det in detections.boxes.data:
            x1, y1, x2, y2, conf, cls = det.tolist()
            label = self.yolo_model.names[int(cls)]

            if label not in ["salom_red_distant", "salom_red_closeup"]:
                continue

            bbox = (x1, y1, x2, y2)
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            area = (x2 - x1) * (y2 - y1)

            if area < MIN_PIPE_AREA:
                continue

            # Extract DINO features
            crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
            dino_feature = self.extract_dino_features(crop)

            # Estimate distance
            bbox_height = y2 - y1
            distance = (self.real_pipe_diameter * self.focal_length) / max(
                bbox_height, 1
            )

            # Classify position
            third = frame_width / 3
            if center[0] < third:
                side = "left"
            elif center[0] > 2 * third:
                side = "right"
            else:
                side = "center"

            color = "red" if "red" in label else "white"

            pipe = Pipe(
                bbox=bbox,
                center=center,
                confidence=conf,
                area=area,
                color=color,
                side=side,
                distance_estimate=distance,
                dino_feature=dino_feature,
            )

            pipes.append(pipe)

        return pipes

    def update_tracking(self, pipes, frame):
        """Update tracking using Kalman filters and DINO re-identification"""
        # Predict all existing trackers
        predicted_boxes = []
        active_tracker_ids = list(self.trackers.keys())

        for track_id in active_tracker_ids:
            tracker = self.trackers[track_id]
            pred_box = tracker.predict()
            predicted_boxes.append(pred_box)

            # Remove dead tracks
            if tracker.time_since_update > TEMPORAL_THRESHOLD:
                del self.trackers[track_id]
                if track_id in self.dino_features:
                    del self.dino_features[track_id]

        # Re-update active tracker list
        active_tracker_ids = [tid for tid in active_tracker_ids if tid in self.trackers]
        predicted_boxes = predicted_boxes[: len(active_tracker_ids)]

        if not pipes:
            return []

        # Create cost matrices for Hungarian assignment
        detection_boxes = [p.bbox for p in pipes]
        detection_features = [p.dino_feature for p in pipes]

        # Stage 1: IoU-based matching
        iou_matrix = self.compute_iou_matrix(predicted_boxes, detection_boxes)
        matches_iou = []
        unmatched_tracks = list(range(len(active_tracker_ids)))
        unmatched_dets = list(range(len(pipes)))

        if iou_matrix.size > 0:
            track_indices, det_indices = linear_sum_assignment(1 - iou_matrix)
            for t_idx, d_idx in zip(track_indices, det_indices):
                if (
                    t_idx < len(predicted_boxes)
                    and d_idx < len(detection_boxes)
                    and iou_matrix[t_idx, d_idx] > IOU_THRESHOLD
                ):
                    matches_iou.append((t_idx, d_idx))
                    if t_idx in unmatched_tracks:
                        unmatched_tracks.remove(t_idx)
                    if d_idx in unmatched_dets:
                        unmatched_dets.remove(d_idx)

        # Stage 2: DINO feature-based matching for unmatched
        matches_dino = []
        if unmatched_tracks and unmatched_dets:
            similarity_matrix = self.compute_dino_similarity_matrix(
                [active_tracker_ids[i] for i in unmatched_tracks],
                [detection_features[i] for i in unmatched_dets],
            )

            if similarity_matrix.size > 0:
                track_indices, det_indices = linear_sum_assignment(
                    1 - similarity_matrix
                )
                for t_idx, d_idx in zip(track_indices, det_indices):
                    if (
                        t_idx < len(unmatched_tracks)
                        and d_idx < len(unmatched_dets)
                        and similarity_matrix[t_idx, d_idx] > SIM_THRESHOLD
                    ):
                        orig_t_idx = unmatched_tracks[t_idx]
                        orig_d_idx = unmatched_dets[d_idx]
                        matches_dino.append((orig_t_idx, orig_d_idx))

        # Update matched tracks
        all_matches = matches_iou + matches_dino
        for t_idx, d_idx in all_matches:
            if t_idx < len(active_tracker_ids) and d_idx < len(pipes):
                track_id = active_tracker_ids[t_idx]
                pipe = pipes[d_idx]

                # Update Kalman filter
                self.trackers[track_id].update(pipe.bbox)

                # Update DINO features
                if pipe.dino_feature is not None:
                    self.dino_features[track_id].append(pipe.dino_feature)

                # Add tracking info to pipe
                pipe.track_id = track_id
                pipe.velocity = self.trackers[track_id].get_velocity()

        # Create new tracks for unmatched detections
        matched_det_indices = [d_idx for _, d_idx in all_matches]
        for d_idx, pipe in enumerate(pipes):
            if d_idx not in matched_det_indices:
                # Create new tracker
                new_tracker = KalmanTracker(pipe.bbox)
                track_id = self.next_id
                self.next_id += 1

                self.trackers[track_id] = new_tracker
                if pipe.dino_feature is not None:
                    self.dino_features[track_id].append(pipe.dino_feature)

                pipe.track_id = track_id
                pipe.velocity = (0, 0)

        return pipes

    def compute_iou_matrix(self, boxes1, boxes2):
        """Compute IoU matrix between two sets of boxes"""
        if not boxes1 or not boxes2:
            return np.array([])

        matrix = np.zeros((len(boxes1), len(boxes2)))
        for i, box1 in enumerate(boxes1):
            for j, box2 in enumerate(boxes2):
                matrix[i, j] = self.compute_iou(box1, box2)
        return matrix

    def compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        x1, y1, x2, y2 = box1
        x1_p, y1_p, x2_p, y2_p = box2

        xi1 = max(x1, x1_p)
        yi1 = max(y1, y1_p)
        xi2 = min(x2, x2_p)
        yi2 = min(y2, y2_p)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0

        intersect = (xi2 - xi1) * (yi2 - yi1)
        union = (x2 - x1) * (y2 - y1) + (x2_p - x1_p) * (y2_p - y1_p) - intersect
        return intersect / union if union > 0 else 0

    def compute_dino_similarity_matrix(self, track_ids, detection_features):
        """Compute DINO similarity matrix"""
        if not track_ids or not detection_features:
            return np.array([])

        matrix = np.zeros((len(track_ids), len(detection_features)))
        for i, track_id in enumerate(track_ids):
            if track_id in self.dino_features and self.dino_features[track_id]:
                # Use average of recent features
                track_features = list(self.dino_features[track_id])
                avg_feature = np.mean(track_features, axis=0)

                for j, det_feature in enumerate(detection_features):
                    if det_feature is not None:
                        similarity = self.compute_dino_similarity(
                            avg_feature, det_feature
                        )
                        matrix[i, j] = similarity

        return matrix

    def fuse_navigation_estimates(self, pipes, flow_vectors, frame):
        """Fuse all sensor inputs for robust navigation"""
        frame_height, frame_width = frame.shape[:2]

        # YOLO-based navigation
        yolo_target, yolo_confidence = self.compute_yolo_navigation(pipes, frame_width)

        # Tracking-based navigation (uses Kalman predictions)
        tracking_target, tracking_confidence = self.compute_tracking_navigation(
            pipes, frame_width
        )

        # Flow-based navigation
        flow_target, flow_confidence = self.compute_flow_navigation(
            flow_vectors, frame_width
        )

        # DINO-based confidence weighting
        dino_confidence = self.compute_dino_confidence(pipes)

        # Weighted fusion
        total_weight = (
            yolo_confidence + tracking_confidence + flow_confidence + dino_confidence
        )

        if total_weight > 0:
            fused_target = (
                yolo_target * yolo_confidence
                + tracking_target * tracking_confidence
                + flow_target * flow_confidence
                + yolo_target * dino_confidence  # DINO reinforces YOLO
            ) / total_weight

            fused_confidence = total_weight / 4.0  # Normalize
        else:
            fused_target = frame_width / 2
            fused_confidence = 0.1

        # Update confidence scores for monitoring
        self.confidence_scores = {
            "yolo": yolo_confidence,
            "tracking": tracking_confidence,
            "flow": flow_confidence,
            "dino": dino_confidence,
            "fused": fused_confidence,
        }

        return fused_target, fused_confidence

    def compute_yolo_navigation(self, pipes, frame_width):
        """Compute navigation target from YOLO detections"""
        if not pipes:
            return frame_width / 2, 0.0

        # Find best gap between pipes
        pipes_sorted = sorted(pipes, key=lambda p: p.center[0])
        best_gap_center = frame_width / 2
        best_gap_width = 0

        # Check gaps between pipes
        for i in range(len(pipes_sorted) - 1):
            left_pipe = pipes_sorted[i]
            right_pipe = pipes_sorted[i + 1]

            gap_start = left_pipe.bbox[2]
            gap_end = right_pipe.bbox[0]
            gap_width = gap_end - gap_start
            gap_center = (gap_start + gap_end) / 2

            if gap_width > best_gap_width and gap_width > SAFE_DISTANCE * 2:
                best_gap_width = gap_width
                best_gap_center = gap_center

        confidence = min(1.0, best_gap_width / 100.0)  # Normalize confidence
        return best_gap_center, confidence

    def compute_tracking_navigation(self, pipes, frame_width):
        """Compute navigation target from tracking predictions"""
        tracked_pipes = [p for p in pipes if p.track_id is not None]
        if not tracked_pipes:
            return frame_width / 2, 0.0

        # Use velocity predictions for future positions
        predicted_positions = []
        for pipe in tracked_pipes:
            if pipe.velocity:
                future_x = pipe.center[0] + pipe.velocity[0] * 5  # 5 frame prediction
                predicted_positions.append(future_x)

        if predicted_positions:
            # Find safest path considering predicted positions
            predicted_positions.sort()
            best_gap = frame_width / 2

            # Simple gap finding in predicted positions
            for i in range(len(predicted_positions) - 1):
                gap_center = (predicted_positions[i] + predicted_positions[i + 1]) / 2
                gap_width = predicted_positions[i + 1] - predicted_positions[i]
                if gap_width > SAFE_DISTANCE * 2:
                    best_gap = gap_center
                    break

            confidence = len(tracked_pipes) / max(len(pipes), 1)
            return best_gap, confidence

        return frame_width / 2, 0.0

    def compute_flow_navigation(self, flow_vectors, frame_width):
        """Compute navigation target from optical flow"""
        if not flow_vectors:
            return frame_width / 2, 0.0

        # Analyze flow patterns to identify obstacles
        avg_flow_x = np.mean([f[0] for f in flow_vectors])
        flow_consistency = 1.0 - np.std([f[0] for f in flow_vectors]) / max(
            abs(avg_flow_x), 1
        )

        # Simple flow-based navigation (avoid areas with strong flow)
        target = frame_width / 2 - avg_flow_x * 10  # Oppose flow direction
        target = np.clip(target, 0, frame_width)

        confidence = max(0, min(1.0, flow_consistency))
        return target, confidence

    def compute_dino_confidence(self, pipes):
        """Compute confidence based on DINO feature quality"""
        if not pipes:
            return 0.0

        feature_count = sum(1 for p in pipes if p.dino_feature is not None)
        return feature_count / len(pipes)

    def process_frame(self, frame):
        """Main processing pipeline"""
        # 1. YOLO detection
        pipes = self.detect_pipes_yolo(frame)

        # 2. Update optical flow
        flow_vectors = self.update_optical_flow(frame)

        # 3. Update tracking with Kalman + DINO
        pipes = self.update_tracking(pipes, frame)

        # 4. Fuse all estimates
        target_x, confidence = self.fuse_navigation_estimates(
            pipes, flow_vectors, frame
        )

        # 5. Generate navigation commands
        frame_height, frame_width = frame.shape[:2]
        heading_error = (
            (target_x - frame_width / 2) * 60 / frame_width
        )  # Convert to degrees

        # Determine speed based on confidence and obstacle proximity
        min_distance = (
            min([p.distance_estimate for p in pipes]) if pipes else float("inf")
        )

        if confidence < 0.3 or min_distance < 1.0:
            speed = 0.1  # Very slow when uncertain or close to obstacles
        elif confidence < 0.6:
            speed = 0.3  # Medium speed
        else:
            speed = 0.5  # Normal speed

        # Determine command
        if abs(heading_error) < 5:
            command = "STRAIGHT"
        elif heading_error < 0:
            command = "LEFT"
        else:
            command = "RIGHT"

        nav_commands = {
            "command": command,
            "heading_error": heading_error,
            "target_x": target_x,
            "confidence": confidence,
            "speed": speed,
            "pipes_detected": len(pipes),
            "tracked_pipes": len([p for p in pipes if p.track_id is not None]),
            "flow_vectors": len(flow_vectors),
            "sensor_confidences": self.confidence_scores.copy(),
            "min_distance": min_distance,
            "message": f"{command} - Confidence: {confidence:.2f}, Error: {heading_error:.1f}°",
        }

        return pipes, nav_commands

    def visualize_multi_sensor(self, frame, pipes, nav_commands):
        """Comprehensive visualization of all sensor inputs"""
        vis_frame = frame.copy()
        frame_height, frame_width = frame.shape[:2]

        # Draw detected pipes with tracking info
        for pipe in pipes:
            x1, y1, x2, y2 = [int(coord) for coord in pipe.bbox]

            # Color based on tracking status and sensor
            if pipe.track_id is not None:
                color = (0, 255, 0)  # Green for tracked
                label = f"T{pipe.track_id}"
            else:
                color = (0, 0, 255)  # Red for new detection
                label = "NEW"

            # Draw bounding box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

            # Draw tracking info
            cv2.putText(
                vis_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
            )

            # Draw velocity vector if available
            if pipe.velocity and pipe.track_id is not None:
                vx, vy = pipe.velocity
                end_x = int(pipe.center[0] + vx * 10)
                end_y = int(pipe.center[1] + vy * 10)
                cv2.arrowedLine(
                    vis_frame,
                    (int(pipe.center[0]), int(pipe.center[1])),
                    (end_x, end_y),
                    (255, 255, 0),
                    2,
                )

        # Draw optical flow vectors
        if hasattr(self, "prev_points") and self.prev_points is not None:
            for point in self.prev_points:
                cv2.circle(
                    vis_frame,
                    (int(point[0][0]), int(point[0][1])),
                    3,
                    (255, 0, 255),
                    -1,
                )

        # Draw navigation target and confidence
        target_x = int(nav_commands.get("target_x", frame_width / 2))
        confidence = nav_commands.get("confidence", 0)

        # Target line with confidence-based color
        target_color = (0, int(255 * confidence), int(255 * (1 - confidence)))
        cv2.line(vis_frame, (target_x, 0), (target_x, frame_height), target_color, 3)
        cv2.circle(vis_frame, (target_x, frame_height // 2), 15, target_color, -1)

        # Draw center line
        cv2.line(
            vis_frame,
            (frame_width // 2, 0),
            (frame_width // 2, frame_height),
            (255, 255, 255),
            1,
        )

        # Comprehensive info display
        sensor_confs = nav_commands.get("sensor_confidences", {})
        info_lines = [
            f"Command: {nav_commands.get('command', 'UNKNOWN')}",
            f"Heading: {nav_commands.get('heading_error', 0):.1f}° | Speed: {nav_commands.get('speed', 0):.1f}",
            f"Confidence: {confidence:.2f} | Distance: {nav_commands.get('min_distance', 0):.1f}m",
            f"Pipes: {nav_commands.get('pipes_detected', 0)} | Tracked: {nav_commands.get('tracked_pipes', 0)}",
            f"Flow Points: {nav_commands.get('flow_vectors', 0)}",
            f"YOLO: {sensor_confs.get('yolo', 0):.2f} | Track: {sensor_confs.get('tracking', 0):.2f}",
            f"Flow: {sensor_confs.get('flow', 0):.2f} | DINO: {sensor_confs.get('dino', 0):.2f}",
            nav_commands.get("message", "No data"),
        ]

        for i, line in enumerate(info_lines):
            cv2.putText(
                vis_frame,
                line,
                (10, 25 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        # Draw confidence bar
        bar_width = int(200 * confidence)
        cv2.rectangle(
            vis_frame,
            (10, frame_height - 30),
            (10 + bar_width, frame_height - 10),
            (0, 255, 0),
            -1,
        )
        cv2.rectangle(
            vis_frame,
            (10, frame_height - 30),
            (210, frame_height - 10),
            (255, 255, 255),
            2,
        )

        return vis_frame


def run_multi_sensor_navigation(video_path, model_path):
    """Main navigation loop with multi-sensor fusion"""
    fusion_system = MultiSensorFusion(model_path)
    cap = cv2.VideoCapture(video_path)

    print("🚁 Starting Multi-Sensor Fusion AUV Navigation...")
    print("📊 System Components: YOLOv11 + DINOv2 + Optical Flow + Kalman Filter")
    print("🎮 Controls: 'q' to quit, 's' to save, 'r' to reset, 'p' to pause")

    frame_count = 0
    paused = False

    # Performance metrics
    processing_times = deque(maxlen=30)

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame with timing
            start_time = time.time()
            pipes, nav_commands = fusion_system.process_frame(frame)
            processing_time = time.time() - start_time
            processing_times.append(processing_time)

            # Visualize results
            vis_frame = fusion_system.visualize_multi_sensor(frame, pipes, nav_commands)

            # Add performance metrics
            avg_fps = (
                1.0 / (sum(processing_times) / len(processing_times))
                if processing_times
                else 0
            )
            cv2.putText(
                vis_frame,
                f"FPS: {avg_fps:.1f} | Frame: {frame_count}",
                (10, vis_frame.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            # Safety warnings
            if nav_commands.get("confidence", 0) < 0.3:
                cv2.putText(
                    vis_frame,
                    "⚠️ LOW CONFIDENCE - REDUCE SPEED",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            if nav_commands.get("min_distance", float("inf")) < 1.5:
                cv2.putText(
                    vis_frame,
                    "⚠️ OBSTACLE CLOSE - EMERGENCY SLOW",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

        # Display frame
        cv2.imshow("Multi-Sensor AUV Navigation", vis_frame if not paused else frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            timestamp = int(time.time())
            cv2.imwrite(f"nav_frame_{timestamp}.jpg", vis_frame)
            print(f"Saved navigation frame at timestamp {timestamp}")
        elif key == ord("r"):
            fusion_system = MultiSensorFusion(model_path)
            print("🔄 System reset - all tracking cleared")
        elif key == ord("p"):
            paused = not paused
            print("⏸️ Paused" if paused else "▶️ Resumed")

        # Log critical navigation events
        if not paused:
            confidence = nav_commands.get("confidence", 0)
            command = nav_commands.get("command", "UNKNOWN")

            if frame_count % 30 == 0:  # Log every 30 frames
                sensor_status = nav_commands.get("sensor_confidences", {})
                print(
                    f"F{frame_count:04d}: {command} | Conf:{confidence:.2f} | "
                    f"YOLO:{sensor_status.get('yolo', 0):.2f} | "
                    f"Track:{sensor_status.get('tracking', 0):.2f} | "
                    f"Flow:{sensor_status.get('flow', 0):.2f} | "
                    f"DINO:{sensor_status.get('dino', 0):.2f}"
                )

            # Emergency warnings
            if confidence < 0.2:
                print(f"⚠️  CRITICAL: Very low confidence at frame {frame_count}")

            frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

    # Final statistics
    total_time = sum(processing_times) if processing_times else 0
    avg_fps = len(processing_times) / total_time if total_time > 0 else 0

    print(f"\n📊 Navigation Session Complete:")
    print(f"   Frames processed: {frame_count}")
    print(f"   Average FPS: {avg_fps:.1f}")
    print(f"   Active trackers: {len(fusion_system.trackers)}")
    print(f"   Total tracks created: {fusion_system.next_id - 1}")


def run_sensor_diagnostics(video_path, model_path):
    """Diagnostic mode to test individual sensor components"""
    fusion_system = MultiSensorFusion(model_path)
    cap = cv2.VideoCapture(video_path)

    print("🔧 Running Sensor Diagnostics...")

    diagnostics = {
        "yolo_detections": 0,
        "dino_extractions": 0,
        "flow_points": 0,
        "kalman_updates": 0,
        "tracking_matches": 0,
    }

    frame_count = 0

    while cap.isOpened() and frame_count < 100:  # Test first 100 frames
        ret, frame = cap.read()
        if not ret:
            break

        # Test YOLO
        pipes = fusion_system.detect_pipes_yolo(frame)
        diagnostics["yolo_detections"] += len(pipes)

        # Test DINO
        dino_count = sum(1 for p in pipes if p.dino_feature is not None)
        diagnostics["dino_extractions"] += dino_count

        # Test Optical Flow
        flow_vectors = fusion_system.update_optical_flow(frame)
        diagnostics["flow_points"] += len(flow_vectors)

        # Test Tracking
        tracked_pipes = fusion_system.update_tracking(pipes, frame)
        kalman_updates = sum(1 for p in tracked_pipes if p.track_id is not None)
        diagnostics["kalman_updates"] += kalman_updates

        frame_count += 1

        if frame_count % 20 == 0:
            print(
                f"  Frame {frame_count}: YOLO:{len(pipes)} | DINO:{dino_count} | "
                f"Flow:{len(flow_vectors)} | Tracks:{kalman_updates}"
            )

    cap.release()

    print(f"\n🔧 Diagnostic Results (over {frame_count} frames):")
    print(
        f"   YOLO detections: {diagnostics['yolo_detections']} (avg: {diagnostics['yolo_detections'] / frame_count:.1f}/frame)"
    )
    print(
        f"   DINO extractions: {diagnostics['dino_extractions']} (success rate: {diagnostics['dino_extractions'] / max(diagnostics['yolo_detections'], 1) * 100:.1f}%)"
    )
    print(
        f"   Optical flow points: {diagnostics['flow_points']} (avg: {diagnostics['flow_points'] / frame_count:.1f}/frame)"
    )
    print(
        f"   Kalman updates: {diagnostics['kalman_updates']} (avg: {diagnostics['kalman_updates'] / frame_count:.1f}/frame)"
    )
    print(f"   Active trackers: {len(fusion_system.trackers)}")

    # Health check
    print(f"\n🏥 System Health:")
    yolo_health = (
        "✅ GOOD" if diagnostics["yolo_detections"] > frame_count * 0.5 else "⚠️ LOW"
    )
    dino_health = (
        "✅ GOOD"
        if diagnostics["dino_extractions"] > diagnostics["yolo_detections"] * 0.8
        else "⚠️ LOW"
    )
    flow_health = (
        "✅ GOOD" if diagnostics["flow_points"] > frame_count * 10 else "⚠️ LOW"
    )

    print(f"   YOLO Performance: {yolo_health}")
    print(f"   DINO Performance: {dino_health}")
    print(f"   Optical Flow: {flow_health}")


def run_performance_benchmark(video_path, model_path):
    """Benchmark system performance and identify bottlenecks"""
    fusion_system = MultiSensorFusion(model_path)
    cap = cv2.VideoCapture(video_path)

    print("⚡ Running Performance Benchmark...")

    # Timing components
    times = {
        "yolo": [],
        "dino": [],
        "flow": [],
        "tracking": [],
        "fusion": [],
        "total": [],
    }

    frame_count = 0

    while cap.isOpened() and frame_count < 50:  # Benchmark 50 frames
        ret, frame = cap.read()
        if not ret:
            break

        total_start = time.time()

        # YOLO timing
        yolo_start = time.time()
        pipes = fusion_system.detect_pipes_yolo(frame)
        times["yolo"].append(time.time() - yolo_start)

        # DINO timing (included in YOLO)
        dino_time = sum(times["yolo"][-1:])  # Approximate
        times["dino"].append(dino_time)

        # Flow timing
        flow_start = time.time()
        flow_vectors = fusion_system.update_optical_flow(frame)
        times["flow"].append(time.time() - flow_start)

        # Tracking timing
        track_start = time.time()
        tracked_pipes = fusion_system.update_tracking(pipes, frame)
        times["tracking"].append(time.time() - track_start)

        # Fusion timing
        fusion_start = time.time()
        target_x, confidence = fusion_system.fuse_navigation_estimates(
            tracked_pipes, flow_vectors, frame
        )
        times["fusion"].append(time.time() - fusion_start)

        times["total"].append(time.time() - total_start)

        frame_count += 1

        if frame_count % 10 == 0:
            avg_total = sum(times["total"][-10:]) / 10
            print(f"  Frame {frame_count}: {1 / avg_total:.1f} FPS")

    cap.release()

    # Performance analysis
    print(f"\n⚡ Performance Analysis (over {frame_count} frames):")
    for component, timing_list in times.items():
        if timing_list:
            avg_time = sum(timing_list) / len(timing_list)
            max_time = max(timing_list)
            print(
                f"   {component.upper()}: {avg_time * 1000:.1f}ms avg, {max_time * 1000:.1f}ms max"
            )

    # Bottleneck identification
    avg_times = {k: sum(v) / len(v) for k, v in times.items() if v}
    bottleneck = max(avg_times.items(), key=lambda x: x[1])

    print(f"\n🎯 Bottleneck: {bottleneck[0].upper()} ({bottleneck[1] * 1000:.1f}ms)")
    print(f"   Recommended optimizations:")

    if bottleneck[0] == "yolo":
        print("   - Use smaller YOLOv11 model (n instead of s/m)")
        print("   - Reduce input resolution")
        print("   - Use GPU acceleration")
    elif bottleneck[0] == "dino":
        print("   - Cache DINO features")
        print("   - Reduce feature extraction frequency")
        print("   - Use smaller DINO model")
    elif bottleneck[0] == "tracking":
        print("   - Reduce number of active tracks")
        print("   - Optimize Hungarian algorithm")
        print("   - Use simpler similarity metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-Sensor Fusion AUV Navigation System"
    )
    parser.add_argument(
        "--mode",
        choices=["navigate", "diagnostic", "benchmark"],
        required=True,
        help="Mode: 'navigate' for real-time, 'diagnostic' for testing, 'benchmark' for performance",
    )
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model", required=True, help="Path to YOLO model")

    args = parser.parse_args()

    print(f"🚀 Multi-Sensor Fusion AUV Navigation System")
    print(f"🔧 Mode: {args.mode.upper()}")
    print(f"📹 Video: {args.video}")
    print(f"🤖 Model: {args.model}")
    print(f"💻 Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    if args.mode == "navigate":
        run_multi_sensor_navigation(args.video, args.model)
    elif args.mode == "diagnostic":
        run_sensor_diagnostics(args.video, args.model)
    elif args.mode == "benchmark":
        run_performance_benchmark(args.video, args.model)
