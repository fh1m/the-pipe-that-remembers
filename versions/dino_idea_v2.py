import torch
import cv2
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from collections import defaultdict

# --- Load models ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load DINOv2 from torch.hub
dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
dino_model.eval().to(device)

# Load YOLO model
yolo_model = YOLO(
    "best.pt"
)  # Change path

# Preprocess transform
transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)

# --- Feature memory ---
class_id_map = []  # List of (id, feature_vector)
next_id = 1
SIM_THRESHOLD = 0.7


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def get_feature_vector(crop):
    with torch.no_grad():
        inp = transform(crop).unsqueeze(0).to(device)
        feat = dino_model(inp)
        return feat.squeeze().cpu().numpy()


def assign_id(feat_vector):
    global next_id
    for obj_id, existing_feat in class_id_map:
        if cosine_similarity(feat_vector, existing_feat) > SIM_THRESHOLD:
            return obj_id
    # New object
    class_id_map.append((next_id, feat_vector))
    next_id += 1
    return next_id - 1


# --- Video ---
video_path = "slalom.mkv"  # Change path
cap = cv2.VideoCapture(video_path)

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
        track_id = assign_id(feat)

        # Draw bounding box and ID only
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        cv2.putText(
            frame,
            f"ID:{track_id}",
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
