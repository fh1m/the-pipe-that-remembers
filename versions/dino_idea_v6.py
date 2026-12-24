import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from torchvision import transforms
import os
import pickle
from collections import defaultdict, deque
import time

# --- Constants ---
SIM_THRESHOLD = 0.8  # Increased cosine similarity threshold
TEMPORAL_THRESHOLD = 5  # Number of frames to keep object in memory after last detection
MEMORY_SIZE = 30  # Maximum number of frames to store per object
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


# --- Temporal Memory Classes ---
class TemporalFeature:
    def __init__(self, feature, frame_idx, bbox, confidence):
        self.feature = feature
        self.frame_idx = frame_idx
        self.bbox = bbox
        self.confidence = confidence


class ObjectTracker:
    def __init__(self):
        self.temporal_memory = defaultdict(lambda: deque(maxlen=MEMORY_SIZE))
        self.last_seen = defaultdict(int)
        self.next_id = 1
        self.active_objects = set()

    def update_temporal_memory(self, obj_id, feature, frame_idx, bbox, confidence):
        """Update temporal memory for an object"""
        temp_feat = TemporalFeature(feature, frame_idx, bbox, confidence)
        self.temporal_memory[obj_id].append(temp_feat)
        self.last_seen[obj_id] = frame_idx
        self.active_objects.add(obj_id)

    def get_temporal_features(self, obj_id, current_frame):
        """Get recent features for an object within temporal threshold"""
        if obj_id not in self.temporal_memory:
            return []

        recent_features = []
        for temp_feat in self.temporal_memory[obj_id]:
            if current_frame - temp_feat.frame_idx <= TEMPORAL_THRESHOLD:
                recent_features.append(temp_feat)
        return recent_features

    def cleanup_inactive_objects(self, current_frame):
        """Remove objects that haven't been seen for too long"""
        inactive_objects = []
        for obj_id in list(self.active_objects):
            if current_frame - self.last_seen[obj_id] > TEMPORAL_THRESHOLD:
                inactive_objects.append(obj_id)
                self.active_objects.remove(obj_id)
        return inactive_objects

    def get_average_feature(self, obj_id, current_frame):
        """Get weighted average of recent features"""
        recent_features = self.get_temporal_features(obj_id, current_frame)
        if not recent_features:
            return None

        # Weight features by recency and confidence
        weighted_features = []
        total_weight = 0

        for temp_feat in recent_features:
            # Temporal weight (more recent = higher weight)
            temporal_weight = 1.0 / (1.0 + current_frame - temp_feat.frame_idx)
            # Confidence weight
            conf_weight = temp_feat.confidence
            # Combined weight
            weight = temporal_weight * conf_weight

            weighted_features.append(temp_feat.feature * weight)
            total_weight += weight

        if total_weight == 0:
            return recent_features[-1].feature  # Return most recent if weights are zero

        # Return weighted average
        return np.sum(weighted_features, axis=0) / total_weight


# --- Feature Helpers ---
def get_feature_vector(crop):
    with torch.no_grad():
        inp = transform(crop).unsqueeze(0).to(device)
        feat = dino_model(inp)
        return feat.squeeze().cpu().numpy()


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def temporal_cosine_similarity(current_feat, obj_tracker, obj_id, current_frame):
    """Calculate similarity using temporal memory"""
    avg_feature = obj_tracker.get_average_feature(obj_id, current_frame)
    if avg_feature is None:
        return 0.0
    return cosine_similarity(current_feat, avg_feature)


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
    tracker = ObjectTracker()
    frame_idx = 0

    # Initialize saved features if they're in old format
    if saved_features and isinstance(saved_features[0], np.ndarray):
        saved_features = [
            {"feature": feat, "frame_idx": i, "bbox": None, "confidence": 1.0}
            for i, feat in enumerate(saved_features)
        ]

    print("🎯 Starting tracking with temporal memory...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Cleanup inactive objects
        inactive = tracker.cleanup_inactive_objects(frame_idx)
        if inactive:
            print(f"  Cleaned up inactive objects: {inactive}")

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

        # Match detections with existing objects using temporal memory
        matched_objects = set()
        for detection in current_detections:
            feat = detection["feature"]
            bbox = detection["bbox"]
            conf = detection["confidence"]
            best_match_id = None
            best_similarity = 0

            # Check against active objects using temporal memory
            for obj_id in tracker.active_objects:
                similarity = temporal_cosine_similarity(
                    feat, tracker, obj_id, frame_idx
                )
                if similarity > SIM_THRESHOLD and similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = obj_id

            # If no match with active objects, check against saved features
            if best_match_id is None:
                for i, saved_feat_data in enumerate(saved_features):
                    similarity = cosine_similarity(feat, saved_feat_data["feature"])
                    if similarity > SIM_THRESHOLD and similarity > best_similarity:
                        best_similarity = similarity
                        best_match_id = (
                            i + 1000
                        )  # Offset to distinguish from temporal IDs

            # Assign ID
            if best_match_id is not None:
                obj_id = best_match_id
                matched_objects.add(obj_id)
            else:
                obj_id = tracker.next_id
                tracker.next_id += 1

            # Update temporal memory
            tracker.update_temporal_memory(obj_id, feat, frame_idx, bbox, conf)

            # Draw box and ID
            x1, y1, x2, y2 = bbox
            color = (0, 255, 0) if best_match_id is not None else (255, 0, 0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            # Display ID and similarity score
            text = f"ID:{obj_id}"
            if best_similarity > 0:
                text += f" ({best_similarity:.2f})"

            cv2.putText(
                frame,
                text,
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        # Display tracking statistics
        stats_text = f"Frame: {frame_idx} | Active Objects: {len(tracker.active_objects)} | Threshold: {SIM_THRESHOLD}"
        cv2.putText(
            frame,
            stats_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Tracking with Temporal Memory", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):  # Save current state
            print(f"  Saving temporal state at frame {frame_idx}")
            # Could implement state saving here

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[✓] Tracking completed. Processed {frame_idx} frames.")


# --- CLI ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enhanced Object Tracking with Temporal Memory"
    )
    parser.add_argument(
        "--mode",
        choices=["record", "track"],
        required=True,
        help="Mode: 'record' to build feature database, 'track' to track objects",
    )
    parser.add_argument("--video", required=True, help="Path to input video")
    args = parser.parse_args()

    print(f"🚀 Starting in {args.mode} mode...")
    print(
        f"📊 Settings: SIM_THRESHOLD={SIM_THRESHOLD}, TEMPORAL_THRESHOLD={TEMPORAL_THRESHOLD}"
    )

    if args.mode == "record":
        run_record(args.video)
    elif args.mode == "track":
        run_track(args.video)
