import cv2
import torch
import numpy as np
import time


class SimpleObjectDetector:
    def __init__(self, confidence_threshold=0.5):
        """
        Initialize YOLO object detector for real-time bounding box detection.
        This is faster than the DINOv2 combination if you only need object detection.
        """
        print("Loading YOLOv5 model...")
        self.model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
        self.model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        self.confidence_threshold = confidence_threshold

        print(f"Model loaded on device: {self.device}")

        # COCO dataset class names (80 classes)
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

        # Colors for different classes (BGR format for OpenCV)
        np.random.seed(42)  # For consistent colors
        self.colors = np.random.randint(
            0, 255, size=(len(self.class_names), 3), dtype=int
        )

    def detect_objects(self, frame):
        """
        Detect objects in frame and return detailed information about each detection.
        """
        # Convert BGR to RGB for YOLO
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run inference
        with torch.no_grad():
            results = self.model(frame_rgb)

        # Parse detections
        detections = []
        for detection in results.xyxy[0].cpu().numpy():
            x1, y1, x2, y2, confidence, class_id = detection

            if confidence >= self.confidence_threshold:
                # Convert coordinates to integers
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                # Calculate derived information
                width = x2 - x1
                height = y2 - y1
                center_x = x1 + width // 2
                center_y = y1 + height // 2
                area = width * height

                # Get class information
                class_id = int(class_id)
                class_name = (
                    self.class_names[class_id]
                    if class_id < len(self.class_names)
                    else f"unknown_{class_id}"
                )

                detection_info = {
                    "bbox": (x1, y1, x2, y2),
                    "center": (center_x, center_y),
                    "width": width,
                    "height": height,
                    "area": area,
                    "confidence": confidence,
                    "class_name": class_name,
                    "class_id": class_id,
                    "color": tuple(map(int, self.colors[class_id % len(self.colors)])),
                }

                detections.append(detection_info)

        return detections

    def draw_detections(self, frame, detections):
        """
        Draw bounding boxes, labels, and additional information on the frame.
        """
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            center_x, center_y = det["center"]
            color = det["color"]

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw center point
            cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)

            # Draw center crosshair
            cv2.line(
                frame,
                (center_x - 10, center_y),
                (center_x + 10, center_y),
                (0, 0, 255),
                1,
            )
            cv2.line(
                frame,
                (center_x, center_y - 10),
                (center_x, center_y + 10),
                (0, 0, 255),
                1,
            )

            # Prepare label text
            main_label = f"{det['class_name']}: {det['confidence']:.2f}"

            # Calculate label background size
            (label_width, label_height), baseline = cv2.getTextSize(
                main_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            # Draw label background
            cv2.rectangle(
                frame, (x1, y1 - label_height - 10), (x1 + label_width, y1), color, -1
            )

            # Draw main label
            cv2.putText(
                frame,
                main_label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            # Draw additional information below the bounding box
            info_y = y2 + 15
            font_scale = 0.4
            font_color = (255, 255, 255)

            # Area information
            area_text = f"Area: {det['area']} px²"
            cv2.putText(
                frame,
                area_text,
                (x1, info_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                font_color,
                1,
            )

            # Center coordinates
            center_text = f"Center: ({center_x}, {center_y})"
            cv2.putText(
                frame,
                center_text,
                (x1, info_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                font_color,
                1,
            )

            # Dimensions
            dims_text = f"Size: {det['width']}×{det['height']}"
            cv2.putText(
                frame,
                dims_text,
                (x1, info_y + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                font_color,
                1,
            )

        return frame

    def print_detections(self, detections, frame_number):
        """
        Print detailed detection information to terminal in a formatted way.
        """
        if not detections:
            return

        print(f"\n{'=' * 60}")
        print(f"FRAME {frame_number} - {len(detections)} OBJECT(S) DETECTED")
        print(f"{'=' * 60}")

        for i, det in enumerate(detections, 1):
            print(f"\nDetection #{i}:")
            print(f"  Object: {det['class_name'].upper()}")
            print(
                f"  Confidence: {det['confidence']:.3f} ({det['confidence'] * 100:.1f}%)"
            )
            print(f"  Bounding Box:")
            print(f"    Top-left: ({det['bbox'][0]}, {det['bbox'][1]})")
            print(f"    Bottom-right: ({det['bbox'][2]}, {det['bbox'][3]})")
            print(
                f"    x1={det['bbox'][0]}, y1={det['bbox'][1]}, x2={det['bbox'][2]}, y2={det['bbox'][3]}"
            )
            print(f"  Center Point: ({det['center'][0]}, {det['center'][1]})")
            print(f"  Dimensions: {det['width']} × {det['height']} pixels")
            print(f"  Area: {det['area']:,} pixels²")
            print(f"  Class ID: {det['class_id']}")


def main():
    print("=== YOLO Object Detection with Bounding Boxes ===")
    print("This system will detect objects and show detailed information")

    # Initialize detector
    detector = SimpleObjectDetector(confidence_threshold=0.5)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot access webcam")
        return

    # Set webcam resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nControls:")
    print("  'q' - Quit")
    print("  'p' - Print current detections to terminal")
    print("  '+' - Increase confidence threshold")
    print("  '-' - Decrease confidence threshold")
    print("  's' - Save current frame with detections")

    frame_count = 0
    last_detection_time = time.time()
    detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error reading from webcam")
            break

        frame_count += 1
        current_time = time.time()

        # Run detection every 0.5 seconds for real-time performance
        if current_time - last_detection_time >= 0.5:
            try:
                detections = detector.detect_objects(frame)
                last_detection_time = current_time

                # Auto-print detections every 5 seconds if objects are found
                if (
                    detections and frame_count % 150 == 0
                ):  # Roughly every 5 seconds at 30fps
                    detector.print_detections(detections, frame_count)

            except Exception as e:
                print(f"Detection error: {e}")

        # Draw detections on frame
        if detections:
            frame = detector.draw_detections(frame, detections)

        # Add status information
        status_text = f"Frame: {frame_count} | Objects: {len(detections)} | Confidence: {detector.confidence_threshold:.2f}"
        cv2.putText(
            frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

        # Add instructions
        cv2.putText(
            frame,
            "Press 'q' to quit, 'p' to print detections",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        # Display frame
        cv2.imshow("YOLO Object Detection", frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            detector.print_detections(detections, frame_count)
        elif key == ord("+") or key == ord("="):
            detector.confidence_threshold = min(
                0.95, detector.confidence_threshold + 0.05
            )
            print(f"Confidence threshold: {detector.confidence_threshold:.2f}")
        elif key == ord("-"):
            detector.confidence_threshold = max(
                0.1, detector.confidence_threshold - 0.05
            )
            print(f"Confidence threshold: {detector.confidence_threshold:.2f}")
        elif key == ord("s"):
            filename = f"detection_frame_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved frame to {filename}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession ended. Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
