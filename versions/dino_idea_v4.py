import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from torchvision import transforms
import os
import pickle
from collections import defaultdict, deque

# --- Constants ---
SIM_THRESHOLD = 0.85
TEMPORAL_WINDOW = 5
FRAME_THRESHOLD = 3
FEATURE_DB_PATH = "feature_db.pkl"

# --- Device and Model Loading ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
dino_model.eval().to(device)
yolo_model = YOLO(
    "best.pt"
)

# --- Preprocessing ---
transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)


# --- Feature Helpers ---
def get_feature_vector(crop):
    with torch.no_grad():
        inp = transform(crop).unsqueeze(0).to(device)
        feat = dino_model(inp)
        return feat.squeeze().cpu().numpy()


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# --- Record Mode ---
def run_record(video_path):
    cap = cv2.VideoCapture(video_path)
    feature_db = []
    frame_idx = 0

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
            feature_db.append(feat)

        frame_idx += 1

    with open(FEATURE_DB_PATH, "wb") as f:
        pickle.dump(feature_db, f)
    print(f"[✓] Recorded features from {frame_idx} frames. Saved to {FEATURE_DB_PATH}")


# --- Track Mode with Temporal Memory ---
def run_track(video_path):
    if not os.path.exists(FEATURE_DB_PATH):
        print("❌ Feature DB not found. Run in `record` mode first.")
        return

    with open(FEATURE_DB_PATH, "rb") as f:
        saved_features = pickle.load(f)

    cap = cv2.VideoCapture(video_path)
    next_id = 1
    track_memory = {}  # ID -> {'features': deque, 'frames': int}
    unmatched_buffer = defaultdict(int)
    max_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections = yolo_model(frame)[0]
        current_frame_features = []

        for det in detections.boxes.data:
            x1, y1, x2, y2, conf, cls = det.tolist()
            label = yolo_model.names[int(cls)]
            if label not in ["salom_red_distant", "salom_red_closeup"]:
                continue

            crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
            if crop.size == 0:
                continue

            feat = get_feature_vector(crop)
            matched_id = None
            max_sim = -1

            for tid, data in track_memory.items():
                memory_feats = list(data["features"])
                avg_feat = np.mean(memory_feats, axis=0)
                sim = cosine_similarity(feat, avg_feat)
                if sim > SIM_THRESHOLD and sim > max_sim:
                    max_sim = sim
                    matched_id = tid

            if matched_id is not None:
                track_memory[matched_id]["features"].append(feat)
                if len(track_memory[matched_id]["features"]) > TEMPORAL_WINDOW:
                    track_memory[matched_id]["features"].popleft()
                track_memory[matched_id]["frames"] += 1
                unmatched_buffer[matched_id] = 0
                obj_id = matched_id
            else:
                max_id += 1
                track_memory[max_id] = {
                    "features": deque([feat], maxlen=TEMPORAL_WINDOW),
                    "frames": 1,
                }
                unmatched_buffer[max_id] = 0
                obj_id = max_id

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID:{obj_id}",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        # Cleanup lost tracks
        for tid in list(track_memory.keys()):
            unmatched_buffer[tid] += 1
            if unmatched_buffer[tid] > FRAME_THRESHOLD:
                del track_memory[tid]
                del unmatched_buffer[tid]

        cv2.imshow("Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# --- CLI ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["record", "track"], required=True)
    parser.add_argument("--video", required=True, help="Path to input video")
    args = parser.parse_args()

    if args.mode == "record":
        run_record(args.video)
    elif args.mode == "track":
        run_track(args.video)
