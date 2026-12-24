import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from torchvision import transforms
import os
import pickle
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import time

# --- Constants ---
SIM_THRESHOLD = 0.9  # Cosine similarity threshold for re-identification
TEMPORAL_THRESHOLD = (
    50  # Number of frames to keep object in memory after last detection
)
MEMORY_SIZE = 100  # Maximum number of features to store per object
IOU_THRESHOLD = 0.8  # IoU threshold for motion-based matching
MAX_DISTANCE = 200  # Maximum pixel distance for motion prediction
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURE_DB_PATH = "feature_db.pkl"

# --- Model Loading ---
dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
dino_model.eval().to(device)
yolo_model = YOLO(
    "best.pt"
)  # Replace with your model path

# --- Preprocessing ---
transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)


# --- Kalman Filter Implementation ---
class KalmanBoxTracker:
    """Kalman filter for 2D bounding box tracking"""

    count = 0

    def __init__(self, bbox):
        # State: [x_center, y_center, width, height, dx, dy, dw, dh]
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )

        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Process noise
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 0.1

        # Measurement noise
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1.0

        # Error covariance
        self.kf.errorCovPost = np.eye(8, dtype=np.float32) * 1000.0

        # Initialize state
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1

        self.kf.statePre = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float32)
        self.kf.statePost = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float32)

        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 1

    def update(self, bbox):
        """Update the Kalman filter with a new detection"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1

        measurement = np.array([cx, cy, w, h], dtype=np.float32)
        self.kf.correct(measurement)

    def predict(self):
        """Predict the next state and return predicted bounding box"""
        if self.kf.statePost[2] + self.kf.statePost[6] <= 0:
            self.kf.statePost[6] = 0
        if self.kf.statePost[3] + self.kf.statePost[7] <= 0:
            self.kf.statePost[7] = 0

        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        return self.get_state()

    def get_state(self):
        """Get the current bounding box estimate"""
        state = self.kf.statePost
        cx, cy, w, h = state[0], state[1], state[2], state[3]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


# --- Re-ID Feature Management ---
class ReIDFeatureBank:
    """Manages re-identification features for tracked objects"""

    def __init__(self, max_features=50):
        self.features = defaultdict(lambda: deque(maxlen=max_features))
        self.confidences = defaultdict(lambda: deque(maxlen=max_features))

    def add_feature(self, track_id, feature, confidence):
        """Add a feature vector for a track"""
        self.features[track_id].append(feature)
        self.confidences[track_id].append(confidence)

    def get_average_feature(self, track_id):
        """Get weighted average feature for a track"""
        if track_id not in self.features or len(self.features[track_id]) == 0:
            return None

        features = np.array(list(self.features[track_id]))
        confidences = np.array(list(self.confidences[track_id]))

        # Weight by confidence
        weights = confidences / np.sum(confidences)
        return np.average(features, axis=0, weights=weights)

    def compute_similarity_matrix(self, track_ids, detection_features):
        """Compute similarity matrix between tracks and detections"""
        if not track_ids or len(detection_features) == 0:
            return np.array([])

        track_features = []
        valid_track_ids = []

        for track_id in track_ids:
            avg_feature = self.get_average_feature(track_id)
            if avg_feature is not None:
                track_features.append(avg_feature)
                valid_track_ids.append(track_id)

        if len(track_features) == 0:
            return np.array([])

        # Compute cosine similarity matrix
        track_features = np.array(track_features)
        detection_features = np.array(detection_features)

        # Normalize features
        track_norm = np.linalg.norm(track_features, axis=1, keepdims=True)
        det_norm = np.linalg.norm(detection_features, axis=1, keepdims=True)

        # Avoid division by zero
        track_features = track_features / (track_norm + 1e-8)
        detection_features = detection_features / (det_norm + 1e-8)

        # Compute similarities (convert to distances for Hungarian algorithm)
        similarities = np.dot(track_features, detection_features.T)
        return 1.0 - similarities  # Convert to distance


# --- Utility Functions ---
def get_feature_vector(crop):
    """Extract DINO feature vector from crop"""
    with torch.no_grad():
        inp = transform(crop).unsqueeze(0).to(device)
        feat = dino_model(inp)
        return feat.squeeze().cpu().numpy()


def iou(bb1, bb2):
    """Calculate Intersection over Union (IoU) of two bounding boxes"""
    x1, y1, x2, y2 = bb1
    x1_p, y1_p, x2_p, y2_p = bb2

    xi1 = max(x1, x1_p)
    yi1 = max(y1, y1_p)
    xi2 = min(x2, x2_p)
    yi2 = min(y2, y2_p)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0
    else:
        intersect = (xi2 - xi1) * (yi2 - yi1)
        union = (x2 - x1) * (y2 - y1) + (x2_p - x1_p) * (y2_p - y1_p) - intersect
        return intersect / union


def compute_iou_matrix(tracks_boxes, detections_boxes):
    """Compute IoU matrix between predicted tracks and detections"""
    if len(tracks_boxes) == 0 or len(detections_boxes) == 0:
        return np.array([])

    iou_matrix = np.zeros((len(tracks_boxes), len(detections_boxes)))
    for i, track_box in enumerate(tracks_boxes):
        for j, det_box in enumerate(detections_boxes):
            iou_matrix[i, j] = iou(track_box, det_box)

    return iou_matrix


# --- Main Tracker Class ---
class AdvancedTracker:
    """Advanced tracker with Kalman filtering and Hungarian assignment"""

    def __init__(self):
        self.tracks = []
        self.reid_bank = ReIDFeatureBank()
        self.frame_count = 0
        self.next_id = 1

    def predict(self):
        """Predict all tracks to current frame"""
        predicted_boxes = []
        for track in self.tracks:
            bbox = track.predict()
            predicted_boxes.append(bbox)
        return predicted_boxes

    def update(self, detections):
        """Update tracker with new detections"""
        self.frame_count += 1

        # Get predictions
        predicted_boxes = self.predict()

        # Prepare detection data
        detection_boxes = [det["bbox"] for det in detections]
        detection_features = [det["feature"] for det in detections]
        detection_confidences = [det["confidence"] for det in detections]

        # Stage 1: Motion-based matching using IoU
        matches_motion = []
        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_detections = list(range(len(detections)))

        if len(predicted_boxes) > 0 and len(detection_boxes) > 0:
            iou_matrix = compute_iou_matrix(predicted_boxes, detection_boxes)

            # Use Hungarian algorithm for optimal assignment
            if iou_matrix.size > 0:
                # Convert IoU to cost (1 - IoU)
                cost_matrix = 1.0 - iou_matrix
                track_indices, det_indices = linear_sum_assignment(cost_matrix)

                for track_idx, det_idx in zip(track_indices, det_indices):
                    if iou_matrix[track_idx, det_idx] > IOU_THRESHOLD:
                        matches_motion.append((track_idx, det_idx))
                        unmatched_tracks.remove(track_idx)
                        unmatched_detections.remove(det_idx)

        # Stage 2: Re-identification based matching for unmatched tracks
        matches_reid = []
        if len(unmatched_tracks) > 0 and len(unmatched_detections) > 0:
            unmatched_track_ids = [self.tracks[i].id for i in unmatched_tracks]
            unmatched_det_features = [
                detection_features[i] for i in unmatched_detections
            ]

            similarity_matrix = self.reid_bank.compute_similarity_matrix(
                unmatched_track_ids, unmatched_det_features
            )

            if similarity_matrix.size > 0:
                track_indices, det_indices = linear_sum_assignment(similarity_matrix)

                # Collect valid matches first, then remove from unmatched lists
                valid_reid_matches = []
                for i, j in zip(track_indices, det_indices):
                    # Check bounds
                    if i >= len(unmatched_tracks) or j >= len(unmatched_detections):
                        continue

                    track_idx = unmatched_tracks[i]
                    det_idx = unmatched_detections[j]

                    # Check if similarity is above threshold
                    similarity = 1.0 - similarity_matrix[i, j]
                    if similarity > SIM_THRESHOLD:
                        valid_reid_matches.append((track_idx, det_idx, i, j))

                # Now safely remove matched items (in reverse order to maintain indices)
                matched_track_indices = []
                matched_det_indices = []

                for track_idx, det_idx, i, j in valid_reid_matches:
                    matches_reid.append((track_idx, det_idx))
                    matched_track_indices.append(i)
                    matched_det_indices.append(j)

                # Remove matched indices in descending order to maintain list integrity
                for i in sorted(matched_track_indices, reverse=True):
                    if i < len(unmatched_tracks):
                        unmatched_tracks.pop(i)

                for j in sorted(matched_det_indices, reverse=True):
                    if j < len(unmatched_detections):
                        unmatched_detections.pop(j)

        # Update matched tracks
        all_matches = matches_motion + matches_reid
        for track_idx, det_idx in all_matches:
            track = self.tracks[track_idx]
            detection = detections[det_idx]

            # Update Kalman filter
            track.update(detection["bbox"])

            # Update re-ID features
            self.reid_bank.add_feature(
                track.id, detection["feature"], detection["confidence"]
            )

        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            new_track = KalmanBoxTracker(detection["bbox"])
            new_track.id = self.next_id
            self.next_id += 1

            self.tracks.append(new_track)
            self.reid_bank.add_feature(
                new_track.id, detection["feature"], detection["confidence"]
            )

        # Remove dead tracks
        self.tracks = [
            track
            for track in self.tracks
            if track.time_since_update <= TEMPORAL_THRESHOLD
        ]

        return all_matches, matches_motion, matches_reid


# --- Record Mode ---
def run_record(video_path):
    cap = cv2.VideoCapture(video_path)
    feature_db = []
    frame_idx = 0

    print("📹 Recording features...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections = yolo_model(frame)[0]
        for det in detections.boxes.data:
            x1, y1, x2, y2, conf, cls = det.tolist()
            label = yolo_model.names[int(cls)]
            if label not in ["salom_red_distant", "salom_red_closeup"]:
                continue

            crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
            if crop.size == 0:
                continue

            feat = get_feature_vector(crop)
            feature_db.append(
                {
                    "feature": feat,
                    "frame_idx": frame_idx,
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                    "label": label,
                }
            )

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Processed {frame_idx} frames...")

    with open(FEATURE_DB_PATH, "wb") as f:
        pickle.dump(feature_db, f)
    print(f"[✓] Recorded features from {frame_idx} frames. Saved to {FEATURE_DB_PATH}")


# --- Track Mode ---
def run_track(video_path):
    if not os.path.exists(FEATURE_DB_PATH):
        print("❌ Feature DB not found. Run in `record` mode first.")
        return

    with open(FEATURE_DB_PATH, "rb") as f:
        saved_features = pickle.load(f)

    cap = cv2.VideoCapture(video_path)
    tracker = AdvancedTracker()
    frame_idx = 0

    print(
        "🎯 Starting advanced tracking with Kalman filter and Hungarian assignment..."
    )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Get detections
        detections = yolo_model(frame)[0]
        current_detections = []

        for det in detections.boxes.data:
            x1, y1, x2, y2, conf, cls = det.tolist()
            label = yolo_model.names[int(cls)]
            if label not in ["salom_red_distant", "salom_red_closeup"]:
                continue

            crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
            if crop.size == 0:
                continue

            feat = get_feature_vector(crop)
            current_detections.append(
                {
                    "feature": feat,
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                    "label": label,
                }
            )

        # Update tracker
        all_matches, motion_matches, reid_matches = tracker.update(current_detections)

        # Create track ID to match type mapping for safe visualization
        track_match_types = {}

        # Mark motion matches
        for track_idx, det_idx in motion_matches:
            if track_idx < len(tracker.tracks):
                track_id = tracker.tracks[track_idx].id
                track_match_types[track_id] = ("MOTION", (0, 255, 0))

        # Mark re-ID matches (overrides motion if both exist)
        for track_idx, det_idx in reid_matches:
            if track_idx < len(tracker.tracks):
                track_id = tracker.tracks[track_idx].id
                track_match_types[track_id] = ("RE-ID", (255, 0, 0))

        # Draw tracks
        for track in tracker.tracks:
            if track.time_since_update > 1:
                continue

            bbox = track.get_state()
            x1, y1, x2, y2 = bbox

            # Determine color and match type
            if track.id in track_match_types:
                match_type, color = track_match_types[track.id]
            elif track.hits == 1:  # New track
                match_type, color = "NEW", (0, 0, 255)
            else:
                match_type, color = "TRACK", (128, 128, 128)  # Gray for ongoing tracks

            # Draw bounding box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            # Draw track info
            text = f"ID:{track.id} ({match_type})"
            cv2.putText(
                frame,
                text,
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

            # Draw hit streak
            cv2.putText(
                frame,
                f"Hits:{track.hit_streak}",
                (int(x1), int(y2) + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

        # Display statistics
        stats = [
            f"Frame: {frame_idx}",
            f"Active Tracks: {len([t for t in tracker.tracks if t.time_since_update <= 1])}",
            f"Motion Matches: {len(motion_matches)}",
            f"Re-ID Matches: {len(reid_matches)}",
            f"New Tracks: {len([t for t in tracker.tracks if t.hits == 1])}",
        ]

        for i, stat in enumerate(stats):
            cv2.putText(
                frame,
                stat,
                (10, 30 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        cv2.imshow("Advanced Tracking", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):  # Reset tracker
            tracker = AdvancedTracker()
            print("  Tracker reset")

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[✓] Advanced tracking completed. Processed {frame_idx} frames.")


# --- CLI ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Advanced Object Tracking with Kalman Filter and Hungarian Assignment"
    )
    parser.add_argument(
        "--mode",
        choices=["record", "track"],
        required=True,
        help="Mode: 'record' to build feature database, 'track' to track objects",
    )
    parser.add_argument("--video", required=True, help="Path to input video")
    args = parser.parse_args()

    print(f"🚀 Starting advanced tracking in {args.mode} mode...")
    print(f"📊 Settings:")
    print(f"   - SIM_THRESHOLD: {SIM_THRESHOLD}")
    print(f"   - IOU_THRESHOLD: {IOU_THRESHOLD}")
    print(f"   - TEMPORAL_THRESHOLD: {TEMPORAL_THRESHOLD}")

    if args.mode == "record":
        run_record(args.video)
    elif args.mode == "track":
        run_track(args.video)
