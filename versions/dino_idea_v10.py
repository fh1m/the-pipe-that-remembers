import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from torchvision import transforms
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional
import time

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Navigation parameters
SAFE_DISTANCE = 200  # Pixels to maintain from obstacles
FRAME_CENTER_TOLERANCE = 30  # Acceptable deviation from center
MIN_GAP_WIDTH = 120  # Minimum gap width to navigate through

# Detection parameters
MIN_PIPE_AREA = 800
MAX_TRACKING_AGE = 20  # Frames before dropping track
SIMILARITY_THRESHOLD = 0.9

# Optical flow parameters
FLOW_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


@dataclass
class Pipe:
    """Simplified pipe representation"""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    confidence: float
    color: str  # 'red' or 'white'
    distance: float
    feature: Optional[np.ndarray] = None
    track_id: Optional[int] = None


class SimpleKalman:
    """Lightweight Kalman filter for pipe tracking"""

    def __init__(self, bbox):
        # State: [x, y, vx, vy]
        self.state = np.array(
            [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, 0, 0], dtype=np.float32
        )
        self.covariance = np.eye(4, dtype=np.float32) * 1000
        self.process_noise = np.eye(4, dtype=np.float32) * 0.1
        self.measurement_noise = np.eye(2, dtype=np.float32) * 10
        self.age = 0
        self.hits = 1

    def predict(self):
        """Predict next state"""
        # Simple constant velocity model
        F = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )

        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + self.process_noise
        self.age += 1
        return self.state[:2]  # Return x, y position

    def update(self, measurement):
        """Update with measurement [x, y]"""
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)

        y = measurement - H @ self.state  # Innovation
        S = H @ self.covariance @ H.T + self.measurement_noise  # Innovation covariance
        K = self.covariance @ H.T @ np.linalg.inv(S)  # Kalman gain

        self.state = self.state + K @ y
        self.covariance = (np.eye(4) - K @ H) @ self.covariance
        self.hits += 1
        self.age = 0


class RobustNavigator:
    """Streamlined multi-sensor navigation system"""

    def __init__(self, model_path):
        # Load models
        self.yolo = YOLO(model_path)
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.dino.eval().to(device)

        # DINO preprocessing
        self.dino_transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )

        # State management
        self.trackers = {}
        self.next_id = 1
        self.prev_gray = None
        self.flow_points = None

        # Navigation history for smoothing
        self.nav_history = deque(maxlen=5)

        # Camera calibration
        self.focal_length = 500
        self.real_pipe_diameter = 0.2  # meters

    def extract_features(self, crop):
        """Extract DINO features from image crop"""
        if crop.size == 0:
            return None
        try:
            with torch.no_grad():
                tensor = self.dino_transform(crop).unsqueeze(0).to(device)
                features = self.dino(tensor).squeeze().cpu().numpy()
                return features / np.linalg.norm(features)  # Normalize
        except:
            return None

    def detect_pipes(self, frame):
        """Primary YOLO detection with feature extraction"""
        results = self.yolo(frame)[0]
        pipes = []

        h, w = frame.shape[:2]

        for detection in results.boxes.data:
            x1, y1, x2, y2, conf, cls = detection.tolist()

            # Filter detections
            area = (x2 - x1) * (y2 - y1)
            if area < MIN_PIPE_AREA or conf < 0.5:
                continue

            # Extract features
            crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
            feature = self.extract_features(crop)

            # Estimate distance
            pipe_height = y2 - y1
            distance = (self.real_pipe_diameter * self.focal_length) / max(
                pipe_height, 1
            )

            # Determine color from class name
            class_name = self.yolo.names[int(cls)]
            color = "red" if "red" in class_name.lower() else "white"

            pipe = Pipe(
                bbox=(x1, y1, x2, y2),
                center=((x1 + x2) / 2, (y1 + y2) / 2),
                confidence=conf,
                color=color,
                distance=distance,
                feature=feature,
            )
            pipes.append(pipe)

        return pipes

    def update_optical_flow(self, frame):
        """Update optical flow tracking points"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_info = {"vectors": [], "points": []}

        if self.prev_gray is not None:
            if self.flow_points is not None and len(self.flow_points) > 0:
                # Track existing points
                new_points, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, self.flow_points, None, **FLOW_PARAMS
                )

                # Keep good points and calculate flow
                good_new = new_points[status == 1]
                good_old = self.flow_points[status == 1]

                if len(good_new) > 0:
                    flow_vectors = good_new - good_old
                    flow_info["vectors"] = flow_vectors
                    flow_info["points"] = good_new
                    self.flow_points = good_new.reshape(-1, 1, 2)
                else:
                    self.flow_points = None

            # Add new points if we have too few
            if self.flow_points is None or len(self.flow_points) < 50:
                corners = cv2.goodFeaturesToTrack(gray, 100, 0.01, 10)
                if corners is not None:
                    if self.flow_points is not None:
                        self.flow_points = np.vstack([self.flow_points, corners])
                    else:
                        self.flow_points = corners

        self.prev_gray = gray.copy()
        return flow_info

    def track_pipes(self, pipes):
        """Update tracking using Kalman filters and feature matching"""
        if not pipes:
            # Age existing trackers
            dead_ids = []
            for track_id, tracker in self.trackers.items():
                tracker.predict()
                if tracker.age > MAX_TRACKING_AGE:
                    dead_ids.append(track_id)

            for track_id in dead_ids:
                del self.trackers[track_id]
            return []

        # Predict all trackers
        predictions = {}
        for track_id, tracker in list(self.trackers.items()):
            pred_pos = tracker.predict()
            predictions[track_id] = pred_pos

            # Remove old trackers
            if tracker.age > MAX_TRACKING_AGE:
                del self.trackers[track_id]
                if track_id in predictions:
                    del predictions[track_id]

        # Match detections to trackers
        matched_pairs = []
        unmatched_detections = list(range(len(pipes)))

        for track_id, pred_pos in predictions.items():
            best_match = None
            best_distance = float("inf")

            for i, pipe in enumerate(pipes):
                if i not in unmatched_detections:
                    continue

                # Distance matching
                distance = np.linalg.norm(np.array(pipe.center) - pred_pos)

                # Feature matching if available
                feature_sim = 0
                if pipe.feature is not None and hasattr(
                    self.trackers[track_id], "last_feature"
                ):
                    if self.trackers[track_id].last_feature is not None:
                        feature_sim = np.dot(
                            pipe.feature, self.trackers[track_id].last_feature
                        )

                # Combined score (distance + feature similarity)
                score = distance - feature_sim * 50  # Favor feature similarity

                if score < best_distance and distance < 100:  # Max association distance
                    best_distance = score
                    best_match = i

            if best_match is not None:
                matched_pairs.append((track_id, best_match))
                unmatched_detections.remove(best_match)

        # Update matched trackers
        for track_id, detection_idx in matched_pairs:
            pipe = pipes[detection_idx]
            self.trackers[track_id].update(np.array(pipe.center))
            if pipe.feature is not None:
                self.trackers[track_id].last_feature = pipe.feature
            pipe.track_id = track_id

        # Create new trackers for unmatched detections
        for detection_idx in unmatched_detections:
            pipe = pipes[detection_idx]
            new_tracker = SimpleKalman(pipe.bbox)
            if pipe.feature is not None:
                new_tracker.last_feature = pipe.feature

            track_id = self.next_id
            self.next_id += 1
            self.trackers[track_id] = new_tracker
            pipe.track_id = track_id

        return pipes

    def compute_navigation(self, pipes, flow_info, frame_shape):
        """Robust navigation using optical flow with YOLO/Kalman verification"""
        h, w = frame_shape[:2]
        frame_center = w / 2

        # Primary navigation: Optical flow analysis
        flow_target = self.navigate_by_flow(flow_info, w)

        # Secondary navigation: Pipe gap analysis
        gap_target = self.navigate_by_gaps(pipes, w)

        # Tertiary navigation: Tracking prediction
        track_target = self.navigate_by_tracking(w)

        # Confidence calculation
        flow_confidence = min(1.0, len(flow_info.get("vectors", [])) / 50.0)
        gap_confidence = 1.0 if pipes else 0.2
        track_confidence = min(1.0, len(self.trackers) / 3.0)

        # Weighted fusion with optical flow priority
        weights = [0.5, 0.3, 0.2]  # Flow, gaps, tracking
        targets = [flow_target, gap_target, track_target]
        confidences = [flow_confidence, gap_confidence, track_confidence]

        # Normalize weights by confidence
        weighted_confidences = [w * c for w, c in zip(weights, confidences)]
        total_weight = sum(weighted_confidences)

        if total_weight > 0:
            final_target = (
                sum(t * wc for t, wc in zip(targets, weighted_confidences))
                / total_weight
            )
            final_confidence = total_weight / sum(weights)
        else:
            final_target = frame_center
            final_confidence = 0.1

        # Smooth navigation
        self.nav_history.append(final_target)
        smoothed_target = sum(self.nav_history) / len(self.nav_history)

        # Generate commands
        error = smoothed_target - frame_center
        heading_error = (error / w) * 60  # Convert to degrees

        # Determine safety and commands
        min_distance = min([p.distance for p in pipes]) if pipes else float("inf")
        obstacle_close = min_distance < 1.5

        # Speed control based on confidence and proximity
        if obstacle_close or final_confidence < 0.3:
            speed = 0.1  # Emergency slow
        elif final_confidence < 0.6:
            speed = 0.3  # Cautious
        else:
            speed = 0.6  # Normal

        # Direction commands
        if abs(heading_error) < 5:
            command = "STRAIGHT"
        elif heading_error < -10:
            command = "HARD_LEFT"
        elif heading_error < 0:
            command = "LEFT"
        elif heading_error > 10:
            command = "HARD_RIGHT"
        else:
            command = "RIGHT"

        return {
            "command": command,
            "heading_error": heading_error,
            "target_x": smoothed_target,
            "confidence": final_confidence,
            "speed": speed,
            "obstacle_distance": min_distance,
            "flow_confidence": flow_confidence,
            "gap_confidence": gap_confidence,
            "track_confidence": track_confidence,
            "emergency": obstacle_close or final_confidence < 0.2,
        }

    def navigate_by_flow(self, flow_info, frame_width):
        """Navigation based on optical flow patterns"""
        vectors = flow_info.get("vectors", [])
        if len(vectors) == 0:
            return frame_width / 2

        # Analyze flow patterns
        flow_x = [v[0] for v in vectors]
        flow_y = [v[1] for v in vectors]

        # Find areas with minimal flow (potential gaps)
        avg_flow_magnitude = np.mean([np.linalg.norm(v) for v in vectors])

        # Navigate away from high flow areas (obstacles)
        if len(flow_x) > 10:
            left_flow = np.mean(
                [
                    f
                    for i, f in enumerate(flow_x)
                    if flow_info["points"][i][0] < frame_width / 3
                ]
            )
            right_flow = np.mean(
                [
                    f
                    for i, f in enumerate(flow_x)
                    if flow_info["points"][i][0] > 2 * frame_width / 3
                ]
            )

            # Prefer direction with less flow disturbance
            if abs(left_flow) < abs(right_flow):
                return frame_width * 0.3  # Go left
            else:
                return frame_width * 0.7  # Go right

        return frame_width / 2

    def navigate_by_gaps(self, pipes, frame_width):
        """Navigation based on detected pipe gaps"""
        if not pipes:
            return frame_width / 2

        # Sort pipes by x-coordinate
        sorted_pipes = sorted(pipes, key=lambda p: p.center[0])

        # Find largest gap
        gaps = []

        # Gap before first pipe
        if sorted_pipes[0].bbox[0] > MIN_GAP_WIDTH:
            gaps.append((0, sorted_pipes[0].bbox[0], sorted_pipes[0].bbox[0] / 2))

        # Gaps between pipes
        for i in range(len(sorted_pipes) - 1):
            gap_start = sorted_pipes[i].bbox[2]
            gap_end = sorted_pipes[i + 1].bbox[0]
            gap_width = gap_end - gap_start

            if gap_width > MIN_GAP_WIDTH:
                gap_center = (gap_start + gap_end) / 2
                gaps.append((gap_start, gap_end, gap_center))

        # Gap after last pipe
        if frame_width - sorted_pipes[-1].bbox[2] > MIN_GAP_WIDTH:
            gap_center = (sorted_pipes[-1].bbox[2] + frame_width) / 2
            gaps.append((sorted_pipes[-1].bbox[2], frame_width, gap_center))

        if gaps:
            # Choose the widest gap closest to center
            best_gap = min(gaps, key=lambda g: abs(g[2] - frame_width / 2))
            return best_gap[2]

        return frame_width / 2

    def navigate_by_tracking(self, frame_width):
        """Navigation based on tracking predictions"""
        if not self.trackers:
            return frame_width / 2

        # Predict future positions of tracked pipes
        future_positions = []
        for tracker in self.trackers.values():
            if tracker.hits > 3:  # Only use stable tracks
                # Predict 5 frames ahead
                future_x = tracker.state[0] + tracker.state[2] * 5
                future_positions.append(future_x)

        if future_positions:
            # Find center of largest gap in future positions
            future_positions.sort()
            max_gap = 0
            best_center = frame_width / 2

            for i in range(len(future_positions) - 1):
                gap_width = future_positions[i + 1] - future_positions[i]
                if gap_width > max_gap:
                    max_gap = gap_width
                    best_center = (future_positions[i] + future_positions[i + 1]) / 2

            return best_center

        return frame_width / 2

    def process_frame(self, frame):
        """Main processing pipeline"""
        # 1. Detect pipes with YOLO + DINO
        pipes = self.detect_pipes(frame)

        # 2. Update optical flow
        flow_info = self.update_optical_flow(frame)

        # 3. Update tracking
        tracked_pipes = self.track_pipes(pipes)

        # 4. Compute navigation
        nav_commands = self.compute_navigation(tracked_pipes, flow_info, frame.shape)

        return tracked_pipes, flow_info, nav_commands

    def visualize(self, frame, pipes, flow_info, nav_commands):
        """Streamlined visualization"""
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]

        # Draw pipes with tracking
        for pipe in pipes:
            x1, y1, x2, y2 = [int(x) for x in pipe.bbox]

            # Color based on tracking
            if pipe.track_id:
                color = (0, 255, 0) if pipe.color == "red" else (0, 255, 255)
                label = f"T{pipe.track_id}"
            else:
                color = (0, 0, 255)
                label = "NEW"

            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                vis_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
            )

        # Draw optical flow
        flow_points = flow_info.get("points", [])
        for point in flow_points:
            cv2.circle(vis_frame, (int(point[0]), int(point[1])), 2, (255, 0, 255), -1)

        # Draw navigation target
        target_x = int(nav_commands["target_x"])
        confidence = nav_commands["confidence"]

        # Target line with confidence-based color
        target_color = (0, int(255 * confidence), int(255 * (1 - confidence)))
        cv2.line(vis_frame, (target_x, 0), (target_x, h), target_color, 3)

        # Center line
        cv2.line(vis_frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

        # Status display
        status_lines = [
            f"CMD: {nav_commands['command']} | SPD: {nav_commands['speed']:.1f}",
            f"ERR: {nav_commands['heading_error']:.1f}° | CONF: {confidence:.2f}",
            f"PIPES: {len(pipes)} | TRACKS: {len([p for p in pipes if p.track_id])}",
            f"FLOW: {len(flow_points)} | DIST: {nav_commands['obstacle_distance']:.1f}m",
        ]

        if nav_commands.get("emergency", False):
            status_lines.insert(0, "⚠️ EMERGENCY MODE ⚠️")

        for i, line in enumerate(status_lines):
            color = (0, 0, 255) if i == 0 and "EMERGENCY" in line else (255, 255, 255)
            cv2.putText(
                vis_frame,
                line,
                (10, 25 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        # Confidence bar
        bar_width = int(200 * confidence)
        cv2.rectangle(
            vis_frame, (10, h - 30), (10 + bar_width, h - 10), (0, 255, 0), -1
        )
        cv2.rectangle(vis_frame, (10, h - 30), (210, h - 10), (255, 255, 255), 2)

        return vis_frame


def run_navigation(video_path, model_path):
    """Main navigation loop"""
    navigator = RobustNavigator(model_path)
    cap = cv2.VideoCapture(video_path)

    print("🚁 Starting Robust AUV Navigation System")
    print("🎯 Optical Flow Primary | YOLO+Kalman Verification | DINO Features")
    print("🎮 Controls: 'q' quit | 's' save | 'r' reset | 'p' pause")

    frame_count = 0
    paused = False

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            pipes, flow_info, nav_commands = navigator.process_frame(frame)

            # Visualize
            vis_frame = navigator.visualize(frame, pipes, flow_info, nav_commands)

            # Emergency warnings
            if nav_commands.get("emergency", False):
                cv2.putText(
                    vis_frame,
                    "EMERGENCY STOP",
                    (vis_frame.shape[1] // 2 - 100, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3,
                )

        # Display
        cv2.imshow("AUV Navigation", vis_frame if not paused else frame)

        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite(f"nav_frame_{int(time.time())}.jpg", vis_frame)
            print("Frame saved")
        elif key == ord("r"):
            navigator = RobustNavigator(model_path)
            print("System reset")
        elif key == ord("p"):
            paused = not paused
            print("Paused" if paused else "Resumed")

        if not paused:
            # Logging
            if frame_count % 30 == 0:
                cmd = nav_commands["command"]
                conf = nav_commands["confidence"]
                dist = nav_commands["obstacle_distance"]
                print(
                    f"F{frame_count:04d}: {cmd} | Conf:{conf:.2f} | Dist:{dist:.1f}m | Pipes:{len(pipes)}"
                )

            frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Navigation complete: {frame_count} frames processed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robust AUV Navigation System")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model", required=True, help="Path to YOLO model")

    args = parser.parse_args()

    print("🚀 Robust Multi-Sensor AUV Navigation")
    print(f"📹 Video: {args.video}")
    print(f"🤖 Model: {args.model}")
    print(f"💻 Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    run_navigation(args.video, args.model)
