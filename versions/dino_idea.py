import cv2
import torch
import torch.nn.functional as F
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image

# Load YOLOv11 (Nano)
model_yolo = YOLO("yolov8n.pt")  # Replace with your yolov11 if available

# Load DINOv2 (ViT-Small for speed)
dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
dino_model.eval()

# Preprocessing for DINO
preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet means
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

# Variables for recording and tracking
recording = False
tracking = False
collected_embeddings = []
identity_embedding = None
tracked_id = 1
similarity_threshold = 0.9  # adjust as needed

cap = cv2.VideoCapture(0)

print(
    "Press 'r' to toggle recording your identity; 't' to toggle tracking; 'q' to quit."
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model_yolo(frame, verbose=False)[0]

    for box in results.boxes:
        cls = int(box.cls.item())
        conf = float(box.conf.item())
        label = results.names[cls]

        if label == "person":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cropped = frame[y1:y2, x1:x2]
            if cropped.shape[0] == 0 or cropped.shape[1] == 0:
                continue

            # Preprocess for DINO
            crop_img = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            inp = preprocess(crop_img).unsqueeze(0)
            with torch.no_grad():
                emb = dino_model(inp)
                emb = F.normalize(emb, dim=1)

            # If we're recording identity, collect embeddings
            if recording:
                collected_embeddings.append(emb)
                cv2.putText(
                    frame,
                    "Recording...",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            # If tracking, compare to stored identity
            if tracking and identity_embedding is not None:
                sim = F.cosine_similarity(emb, identity_embedding).item()
                if sim > similarity_threshold:
                    cv2.putText(
                        frame,
                        f"ID {tracked_id} (sim={sim:.2f})",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                else:
                    cv2.putText(
                        frame,
                        f"Unknown (sim={sim:.2f})",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        1,
                    )
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    cv2.imshow("DINO Tracking", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("r"):
        recording = not recording
        print(f"[INFO] Recording mode: {recording}")
        if not recording and collected_embeddings:
            # Average all recorded embeddings
            identity_embedding = F.normalize(
                torch.mean(torch.stack(collected_embeddings), dim=0), dim=1
            )
            collected_embeddings.clear()
            print(f"[INFO] Identity embedding stored.")
    elif key == ord("t"):
        tracking = not tracking
        print(f"[INFO] Tracking mode: {tracking}")

cap.release()
cv2.destroyAllWindows()
