import cv2
import torch
import numpy as np
from ultralytics import YOLO
import torch.nn.functional as F

# Load YOLOv11 model
yolo_model = YOLO("yolo11n.pt")
yolo_model.fuse()

# Load DINOv2 model from torch hub
dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
dino_model.eval()


# Preprocessing function for DINOv2 using OpenCV crop
def preprocess_dino_opencv(crop):
    resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0)


# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

# Settings
conf_thres = 0.5
cv2.namedWindow("YOLOv11 + DINOv2", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLOv11 + DINOv2", 960, 720)
print("Press 'q' to quit | '+'/'-' to adjust confidence threshold")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLOv11 inference
    results = yolo_model.predict(source=frame, conf=conf_thres, verbose=False)[0]

    for det in results.boxes:
        x1, y1, x2, y2 = map(int, det.xyxy[0].tolist())
        conf = float(det.conf[0])
        cls_id = int(det.cls[0])
        label = yolo_model.names[cls_id]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{label} {conf:.2f}",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1,
        )

        # Crop for DINOv2
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # DINOv2 embedding
        inp = preprocess_dino_opencv(crop)
        with torch.no_grad():
            emb = dino_model(inp)
            emb = F.normalize(emb, dim=1)

        # Show embedding norm below box
        norm_val = emb.norm(p=2).item()
        cv2.putText(
            frame,
            f"Emb norm: {norm_val:.2f}",
            (x1, y2 + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
        )

    # Show confidence threshold on screen
    cv2.putText(
        frame,
        f"Conf Th: {conf_thres:.2f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    # Show output
    cv2.imshow("YOLOv11 + DINOv2", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key in (ord("+"), ord("=")):
        conf_thres = min(1.0, conf_thres + 0.05)
        print(f"Confidence threshold increased: {conf_thres:.2f}")
    elif key == ord("-"):
        conf_thres = max(0.05, conf_thres - 0.05)
        print(f"Confidence threshold decreased: {conf_thres:.2f}")

cap.release()
cv2.destroyAllWindows()
