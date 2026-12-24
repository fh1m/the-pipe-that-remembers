import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import time


class DINOv2WithDetection:
    def __init__(self):
        """
        Initialize both DINOv2 for feature extraction and YOLO for object detection.
        This gives us the best of both worlds: semantic understanding + precise localization.
        """
        print("Loading models...")

        # Load DINOv2 for feature extraction
        print("Loading DINOv2...")
        self.dinov2_model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
        )
        self.dinov2_model.eval()

        # Load YOLOv5 for object detection with bounding boxes
        print("Loading YOLOv5 for object detection...")
        self.yolo_model = torch.hub.load(
            "ultralytics/yolov5", "yolov5s", pretrained=True
        )
        self.yolo_model.eval()

        # Set up device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dinov2_model = self.dinov2_model.to(self.device)
        self.yolo_model = self.yolo_model.to(self.device)

        print(f"Models loaded on device: {self.device}")

        # DINOv2 preprocessing
        self.dinov2_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        # COCO class names for YOLO
        self.class_names = [
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "airplane",
            "bus",
            "train",
            "truck",
            "boat",
            "traffic light",
            "fire hydrant",
            "stop sign",
            "parking meter",
            "bench",
            "bird",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
            "backpack",
            "umbrella",
            "handbag",
            "tie",
            "suitcase",
            "frisbee",
            "skis",
            "snowboard",
            "sports ball",
            "kite",
            "baseball bat",
            "baseball glove",
            "skateboard",
            "surfboard",
            "tennis racket",
            "bottle",
            "wine glass",
            "cup",
            "fork",
            "knife",
            "spoon",
            "bowl",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
            "chair",
            "couch",
            "potted plant",
            "bed",
            "dining table",
            "toilet",
            "tv",
            "laptop",
            "mouse",
            "remote",
            "keyboard",
            "cell phone",
            "microwave",
            "oven",
            "toaster",
            "sink",
            "refrigerator",
            "book",
            "clock",
            "vase",
            "scissors",
            "teddy bear",
            "hair drier",
            "toothbrush",
        ]

    def extract_dinov2_features(self, image_pil):
        """Extract features from a PIL image using DINOv2."""
        with torch.no_grad():
            input_tensor = self.dinov2_transform(image_pil).unsqueeze(0).to(self.device)
            features = self.dinov2_model(input_tensor)
            return features.cpu().numpy().flatten()

    def detect_objects(self, frame):
        """
        Detect objects using YOLO and return bounding box information.
        Returns list of detections with bbox coordinates, confidence, and class.
        """
        # YOLO expects RGB format
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run YOLO detection
        with torch.no_grad():
            results = self.yolo_model(frame_rgb)

        # Parse results
        detections = []
        for *box, conf, cls in results.xyxy[0].cpu().numpy():
            if conf > 0.5:  # Confidence threshold
                x1, y1, x2, y2 = map(int, box)

                # Calculate center and area
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                width = x2 - x1
                height = y2 - y1
                area = width * height

                # Get class name
                class_name = (
                    self.class_names[int(cls)]
                    if int(cls) < len(self.class_names)
                    else f"class_{int(cls)}"
                )

                detection = {
                    "bbox": (x1, y1, x2, y2),
                    "center": (center_x, center_y),
                    "width": width,
                    "height": height,
                    "area": area,
                    "confidence": conf,
                    "class": class_name,
                    "class_id": int(cls),
                }
                detections.append(detection)

        return detections

    def analyze_detection_with_dinov2(self, frame, detection):
        """
        Extract DINOv2 features from a detected object's bounding box region.
        This gives us rich semantic understanding of what was detected.
        """
        x1, y1, x2, y2 = detection["bbox"]

        # Crop the detected region
        cropped = frame[y1:y2, x1:x2]

        if cropped.size == 0:  # Empty crop
            return None

        # Convert to PIL and extract features
        cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cropped_rgb)

        try:
            features = self.extract_dinov2_features(pil_image)
            return features
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on the frame."""
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            center_x, center_y = detection["center"]

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw center point
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)

            # Prepare label text
            label = f"{detection['class']}: {detection['confidence']:.2f}"
            area_text = f"Area: {detection['area']}"
            center_text = f"Center: ({center_x}, {center_y})"

            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(
                frame, (x1, y1 - 25), (x1 + label_size[0], y1), (0, 255, 0), -1
            )

            # Draw label text
            cv2.putText(
                frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )

            # Draw additional info near the bounding box
            cv2.putText(
                frame,
                area_text,
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                center_text,
                (x1, y2 + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

        return frame

    def print_detection_info(self, detections, frame_count):
        """Print detailed detection information to terminal."""
        if not detections:
            return

        print(f"\n=== Frame {frame_count} - {len(detections)} detections ===")
        for i, det in enumerate(detections):
            print(f"Detection {i + 1}:")
            print(f"  Class: {det['class']} (confidence: {det['confidence']:.3f})")
            print(
                f"  Bounding Box: ({det['bbox'][0]}, {det['bbox'][1]}) to ({det['bbox'][2]}, {det['bbox'][3]})"
            )
            print(f"  Center: ({det['center'][0]}, {det['center'][1]})")
            print(f"  Dimensions: {det['width']}x{det['height']} pixels")
            print(f"  Area: {det['area']} pixels²")
            print(
                f"  Position: x1={det['bbox'][0]}, y1={det['bbox'][1]}, x2={det['bbox'][2]}, y2={det['bbox'][3]}"
            )


def main():
    # Initialize the detection system
    detector = DINOv2WithDetection()

    # Initialize webcam
    print("Starting webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Set webcam properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nWebcam active!")
    print("- Bounding boxes will be drawn around detected objects")
    print("- Detection details will be printed to terminal")
    print("- Press 'q' to quit")
    print("- Press 'd' to toggle detailed DINOv2 analysis of detections")

    frame_count = 0
    detailed_analysis = False
    last_detection_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        current_time = time.time()

        # Run detection every few frames to maintain performance
        if current_time - last_detection_time > 1.0:  # Detect once per second
            try:
                # Detect objects with YOLO
                detections = detector.detect_objects(frame)

                # Print detection information to terminal
                if detections:
                    detector.print_detection_info(detections, frame_count)

                    # Optional: Detailed DINOv2 analysis of each detection
                    if detailed_analysis:
                        print("\n--- DINOv2 Feature Analysis ---")
                        for i, det in enumerate(detections):
                            features = detector.analyze_detection_with_dinov2(
                                frame, det
                            )
                            if features is not None:
                                print(f"  Detection {i + 1} ({det['class']}):")
                                print(f"    Feature vector length: {len(features)}")
                                print(
                                    f"    Feature statistics: mean={np.mean(features):.3f}, std={np.std(features):.3f}"
                                )
                                print(
                                    f"    Feature range: {np.min(features):.3f} to {np.max(features):.3f}"
                                )

                # Draw bounding boxes and info on frame
                frame = detector.draw_detections(frame, detections)

                last_detection_time = current_time

            except Exception as e:
                print(f"Detection error: {e}")

        # Add status information to frame
        status_text = f"Frame: {frame_count} | Detailed Analysis: {'ON' if detailed_analysis else 'OFF'}"
        cv2.putText(
            frame,
            status_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        # Show instructions
        cv2.putText(
            frame,
            "Press 'q' to quit, 'd' to toggle analysis",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        # Display the frame
        cv2.imshow("DINOv2 + YOLO Object Detection", frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            detailed_analysis = not detailed_analysis
            print(
                f"Detailed DINOv2 analysis: {'ENABLED' if detailed_analysis else 'DISABLED'}"
            )

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Detection session ended")


if __name__ == "__main__":
    main()
