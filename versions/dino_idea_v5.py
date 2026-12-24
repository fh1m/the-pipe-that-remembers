import cv2
import torch
import numpy as np
import argparse
from ultralytics import YOLO
from dinov2.models.vision_transformer import vit_small
from dinov2.utils.transforms import image_transform
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer

device = "cuda" if torch.cuda.is_available() else "cpu"

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--video", type=str, help="Path to input video")
parser.add_argument("--weights", type=str, help="Path to YOLOv11 .pt model")
parser.add_argument("--mode", type=str, choices=["record", "track"], default="track")
args = parser.parse_args()

# Load YOLO model
model = YOLO(args.weights)
model.fuse()

# Load DINOv2 feature extractor
dino_model = vit_small(pretrained=True).to(device).eval()

# Dict to store tracked object feature vectors
feature_database = {}

# Tracker init
tracker = BYTETracker(track_thresh=0.5, match_thresh=0.8)


# Feature extractor
@torch.no_grad()
def extract_dino_features(frame, box):
    x1, y1, x2, y2 = map(int, box)
    cropped = frame[y1:y2, x1:x2]
    transformed = image_transform(cropped).unsqueeze(0).to(device)
    features = dino_model(transformed)
    return features.squeeze(0).cpu().numpy()


# Similarity check
def cosine_similarity(f1, f2):
    f1 = f1 / np.linalg.norm(f1)
    f2 = f2 / np.linalg.norm(f2)
    return np.dot(f1, f2)


# Main video stream
cap = cv2.VideoCapture(args.video if args.video else 0)

frame_id = 0
timer = Timer()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1
    timer.tic()

    detections = model(frame, conf=0.5)[0].boxes.cpu().numpy()
    boxes = []
    scores = []
    classes = []

    for box in detections:
        x1, y1, x2, y2 = box.xyxy[0]
        score = box.conf[0]
        cls = int(box.cls[0])
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        classes.append(cls)

    outputs = tracker.update(
        np.array(boxes), np.array(scores), frame.shape[:2], frame_id
    )

    for track in outputs:
        track_id = int(track.track_id)
        x, y, w, h = map(int, track.tlwh)
        x2, y2 = x + w, y + h

        # Get feature vector
        feat = extract_dino_features(frame, (x, y, x2, y2))

        if args.mode == "record":
            feature_database[track_id] = feat
        else:
            # Try to re-ID
            best_match = None
            max_sim = 0.0
            for db_id, db_feat in feature_database.items():
                sim = cosine_similarity(feat, db_feat)
                if sim > max_sim and sim > 0.8:
                    best_match = db_id
                    max_sim = sim

            # If matched, override ID
            if best_match:
                track_id = best_match

        # Draw
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"ID {track_id}",
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

    timer.toc()
    cv2.putText(
        frame,
        f"FPS: {timer.fps():.2f}",
        (30, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    cv2.imshow("Slalom Pipe Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
