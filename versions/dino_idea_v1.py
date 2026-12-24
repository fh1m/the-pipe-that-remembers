import cv2, torch, numpy as np
import torch.nn.functional as F
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image

# Load your custom YOLO model
yolo = YOLO(
    "best.pt"
)  # salom_red_distant and salom_red_closeup

# Load DINOv2
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
dino.eval()

# Preprocess pipeline
preproc = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ]
)


def get_embedding(crop):
    img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    inp = preproc(img).unsqueeze(0)
    with torch.no_grad():
        emb = dino(inp)
        emb = F.normalize(emb, dim=1)
    return emb


def cosine_sim(a, b):
    return F.cosine_similarity(a, b, dim=1).item()


# Tracking memory
id_memory = {}  # class_name -> {"emb": tensor, "id": int}
next_id = 1
sim_threshold = 0.85

record_mode = False
tracking_mode = False
memory_class = None

cap = cv2.VideoCapture(
    "slalom.mkv"
)  # or use 0 for webcam
print("Press 'r' to record a target class, 't' to toggle tracking, 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, verbose=False)[0]
    boxes = results.boxes
    names = results.names

    for b in boxes:
        cls = int(b.cls[0].item())
        label = names[cls]
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        emb = get_embedding(crop)

        # If user is recording: choose which class you want
        if record_mode and memory_class == label:
            # Store new identity embedding
            id_memory[label] = {"emb": emb.clone(), "id": next_id}
            print(f"[INFO] Recorded identity for {label} id {next_id}")
            record_mode = False

        assigned_label = label

        if tracking_mode:
            mem = id_memory.get(label)
            if mem:
                sim = cosine_sim(emb, mem["emb"])
                if sim >= sim_threshold:
                    assigned_label = f"{label}-ID{mem['id']}"
                else:
                    assigned_label = f"{label}-unknown"
        # draw
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            assigned_label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255 if "ID" in assigned_label else 0, 0),
            2,
        )

    cv2.imshow("Persistent ReID Tracker", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("r"):
        record_mode = True
        memory_class = input("Enter class to record (e.g. salom_red_closeup): ")
        print(f"[INFO] Waiting to record {memory_class}")
    elif key == ord("t"):
        tracking_mode = not tracking_mode
        print(f"[INFO] Tracking mode: {tracking_mode}")

cap.release()
cv2.destroyAllWindows()
