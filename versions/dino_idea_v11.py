import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional
import time

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Navigation parameters
SAFE_MARGIN = 15  # Pixels margin from pipe edges
MIN_GAP_WIDTH = 30  # Minimum navigable gap width
SLALOM_PATTERN_WIDTH = 40  # Width for slalom pattern detection

# Detection parameters
MIN_PIPE_AREA = 200
CONFIDENCE_THRESHOLD = 0.5

# Optical flow parameters
FLOW_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


@dataclass
class RedPipe:
    """Simplified red pipe representation"""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    width: float
    height: float
    confidence: float
    distance_estimate: float


class SlalomNavigator:
    """Simplified navigation system: YOLO + Optical Flow + Centroid Logic"""

    def __init__(self, model_path):
        # Load YOLO model
        self.yolo = YOLO(model_path)

        # Optical flow state
        self.prev_gray = None
        self.flow_points = None
        self.ego_motion = {"x": 0, "y": 0}  # Estimated ego motion

        # Navigation state
        self.slalom_state = "LEFT"  # Start by going left of first pipe
        self.nav_history = deque(maxlen=3)  # For smoothing
        self.pipe_sequence = deque(maxlen=5)  # Track pipe passing sequence

        # Camera parameters for distance estimation
        self.focal_length = 500
        self.real_pipe_diameter = 0.2  # meters

    def detect_red_pipes(self, frame):
        """Detect only red pipes using YOLO"""
        results = self.yolo(frame)[0]
        red_pipes = []

        for detection in results.boxes.data:
            x1, y1, x2, y2, conf, cls = detection.tolist()

            # Filter for red pipes only
            class_name = self.yolo.names[int(cls)]
            if "red" not in class_name.lower() or conf < CONFIDENCE_THRESHOLD:
                continue

            # Check minimum area
            area = (x2 - x1) * (y2 - y1)
            if area < MIN_PIPE_AREA:
                continue

            # Calculate properties
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            width = x2 - x1
            height = y2 - y1

            # Estimate distance based on pipe height
            distance = (self.real_pipe_diameter * self.focal_length) / max(height, 1)

            red_pipe = RedPipe(
                bbox=(x1, y1, x2, y2),
                center=center,
                width=width,
                height=height,
                confidence=conf,
                distance_estimate=distance,
            )
            red_pipes.append(red_pipe)

        return red_pipes

    def update_optical_flow(self, frame):
        """Track optical flow for ego motion estimation"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_data = {
            "good_tracks": 0,
            "ego_motion": {"x": 0, "y": 0},
            "flow_vectors": [],
        }

        if self.prev_gray is not None:
            if self.flow_points is not None and len(self.flow_points) > 0:
                # Calculate optical flow
                new_points, status, error = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, self.flow_points, None, **FLOW_PARAMS
                )

                # Filter good points
                good_new = new_points[status == 1]
                good_old = self.flow_points[status == 1]

                if len(good_new) > 5:  # Need minimum points for reliable estimation
                    # Calculate flow vectors
                    flow_vectors = good_new - good_old
                    flow_data["flow_vectors"] = flow_vectors
                    flow_data["good_tracks"] = len(good_new)

                    # Estimate ego motion (median flow to reduce outlier impact)
                    median_flow_x = np.median(flow_vectors[:, 0])
                    median_flow_y = np.median(flow_vectors[:, 1])

                    # Update ego motion estimate
                    self.ego_motion["x"] = median_flow_x
                    self.ego_motion["y"] = median_flow_y
                    flow_data["ego_motion"] = self.ego_motion.copy()

                    # Keep good points for next frame
                    self.flow_points = good_new.reshape(-1, 1, 2)
                else:
                    self.flow_points = None

            # Detect new corner points if we need more
            if self.flow_points is None or len(self.flow_points) < 30:
                corners = cv2.goodFeaturesToTrack(gray, 100, 0.01, 10)
                if corners is not None:
                    if self.flow_points is not None:
                        self.flow_points = np.vstack([self.flow_points, corners])
                    else:
                        self.flow_points = corners

        self.prev_gray = gray.copy()
        return flow_data

    def analyze_slalom_pattern(self, pipes, frame_width):
        """Analyze pipe layout and determine slalom navigation strategy"""
        if not pipes:
            return frame_width / 2, "STRAIGHT", 0.5

        # Sort pipes by distance (closest first) and then by x-position
        pipes_by_distance = sorted(pipes, key=lambda p: p.distance_estimate)
        closest_pipe = pipes_by_distance[0]

        # Determine target based on slalom state and pipe position
        target_x = frame_width / 2
        command = "STRAIGHT"
        confidence = 0.8

        # Slalom logic: alternate sides for each pipe
        pipe_center_x = closest_pipe.center[0]
        pipe_left_edge = closest_pipe.bbox[0]
        pipe_right_edge = closest_pipe.bbox[2]

        # Check if we're close enough to this pipe to pass it
        if closest_pipe.distance_estimate < 3.0:  # Within 3 meters
            # Determine which side to pass based on current slalom state
            if self.slalom_state == "LEFT":
                # Pass on the left side of the pipe
                target_x = pipe_left_edge - SAFE_MARGIN
                if target_x < SAFE_MARGIN:  # Too close to frame edge
                    target_x = SAFE_MARGIN
                command = "LEFT"

                # Check if we've passed this pipe (pipe moved to right side of frame)
                if pipe_center_x > frame_width * 0.7:
                    self.slalom_state = "RIGHT"  # Switch to right for next pipe

            else:  # slalom_state == 'RIGHT'
                # Pass on the right side of the pipe
                target_x = pipe_right_edge + SAFE_MARGIN
                if target_x > frame_width - SAFE_MARGIN:  # Too close to frame edge
                    target_x = frame_width - SAFE_MARGIN
                command = "RIGHT"

                # Check if we've passed this pipe (pipe moved to left side of frame)
                if pipe_center_x < frame_width * 0.3:
                    self.slalom_state = "LEFT"  # Switch to left for next pipe

        else:
            # Pipe is far, navigate towards appropriate side for current slalom state
            if self.slalom_state == "LEFT":
                target_x = pipe_center_x - SLALOM_PATTERN_WIDTH
                command = "LEFT"
            else:
                target_x = pipe_center_x + SLALOM_PATTERN_WIDTH
                command = "RIGHT"

        # Ensure target is within frame bounds
        target_x = max(SAFE_MARGIN, min(frame_width - SAFE_MARGIN, target_x))

        return target_x, command, confidence

    def integrate_optical_flow_correction(self, target_x, flow_data, frame_width):
        """Use optical flow to correct navigation based on actual movement"""
        ego_motion = flow_data.get("ego_motion", {"x": 0, "y": 0})

        # If we have reliable flow data, correct for ego motion
        if flow_data.get("good_tracks", 0) > 10:
            # If we're moving right but want to go left, increase left correction
            if ego_motion["x"] > 2 and target_x < frame_width / 2:
                target_x -= abs(ego_motion["x"]) * 2  # Stronger left correction

            # If we're moving left but want to go right, increase right correction
            elif ego_motion["x"] < -2 and target_x > frame_width / 2:
                target_x += abs(ego_motion["x"]) * 2  # Stronger right correction

            # Vertical motion correction (if moving up/down unexpectedly)
            if abs(ego_motion["y"]) > 3:
                # Reduce horizontal corrections when vertical motion is high
                frame_center = frame_width / 2
                target_x = target_x * 0.7 + frame_center * 0.3

        return target_x

    def compute_navigation_commands(self, pipes, flow_data, frame_shape):
        """Main navigation computation"""
        h, w = frame_shape[:2]
        frame_center = w / 2

        # 1. Analyze slalom pattern and get base target
        target_x, base_command, confidence = self.analyze_slalom_pattern(pipes, w)

        # 2. Apply optical flow corrections
        corrected_target_x = self.integrate_optical_flow_correction(
            target_x, flow_data, w
        )

        # 3. Smooth navigation using history
        self.nav_history.append(corrected_target_x)
        smoothed_target = sum(self.nav_history) / len(self.nav_history)

        # 4. Calculate heading error and commands
        heading_error = (smoothed_target - frame_center) / w * 60  # Convert to degrees

        # 5. Determine final command based on heading error
        if abs(heading_error) < 3:
            final_command = "STRAIGHT"
        elif abs(heading_error) < 8:
            final_command = "LEFT" if heading_error < 0 else "RIGHT"
        else:
            final_command = "HARD_LEFT" if heading_error < 0 else "HARD_RIGHT"

        # 6. Speed control based on situation
        min_distance = (
            min([p.distance_estimate for p in pipes]) if pipes else float("inf")
        )

        if min_distance < 1.0:
            speed = 0.1  # Very slow when very close
        elif min_distance < 2.0:
            speed = 0.3  # Moderate when close
        elif confidence < 0.5:
            speed = 0.4  # Cautious when uncertain
        else:
            speed = 0.6  # Normal speed

        # 7. Emergency detection
        emergency = (
            min_distance < 0.8
            or confidence < 0.3
            or flow_data.get("good_tracks", 0) < 5
        )

        return {
            "command": final_command,
            "base_command": base_command,
            "heading_error": heading_error,
            "target_x": smoothed_target,
            "confidence": confidence,
            "speed": speed,
            "slalom_state": self.slalom_state,
            "min_distance": min_distance,
            "ego_motion": flow_data.get("ego_motion", {"x": 0, "y": 0}),
            "flow_tracks": flow_data.get("good_tracks", 0),
            "emergency": emergency,
        }

    def process_frame(self, frame):
        """Main processing pipeline"""
        # 1. Detect red pipes
        red_pipes = self.detect_red_pipes(frame)

        # 2. Update optical flow
        flow_data = self.update_optical_flow(frame)

        # 3. Compute navigation
        nav_commands = self.compute_navigation_commands(
            red_pipes, flow_data, frame.shape
        )

        return red_pipes, flow_data, nav_commands

    def visualize(self, frame, pipes, flow_data, nav_commands):
        """Clean visualization of navigation state"""
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]

        # Draw detected red pipes with distance
        for pipe in pipes:
            x1, y1, x2, y2 = [int(x) for x in pipe.bbox]

            # Pipe bounding box (red for red pipes)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Distance and confidence
            label = f"D:{pipe.distance_estimate:.1f}m C:{pipe.confidence:.2f}"
            cv2.putText(
                vis_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

            # Draw center point
            cv2.circle(
                vis_frame,
                (int(pipe.center[0]), int(pipe.center[1])),
                5,
                (0, 0, 255),
                -1,
            )

        # Draw optical flow points
        if (
            flow_data.get("flow_vectors") is not None
            and len(flow_data["flow_vectors"]) > 0
        ):
            # Show flow tracks as small circles
            for vector in flow_data["flow_vectors"]:
                # Draw flow vector (scaled for visibility)
                start_point = tuple(map(int, vector))
                cv2.circle(vis_frame, start_point, 2, (255, 0, 255), -1)

        # Draw navigation target and path
        target_x = int(nav_commands["target_x"])
        confidence = nav_commands["confidence"]

        # Target line with confidence-based color
        target_color = (0, int(255 * confidence), int(255 * (1 - confidence)))
        cv2.line(vis_frame, (target_x, 0), (target_x, h), target_color, 3)
        cv2.circle(vis_frame, (target_x, h // 2), 10, target_color, -1)

        # Frame center line
        cv2.line(vis_frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

        # Slalom pattern indicator
        slalom_color = (
            (0, 255, 0) if nav_commands["slalom_state"] == "LEFT" else (255, 165, 0)
        )
        cv2.putText(
            vis_frame,
            f"SLALOM: {nav_commands['slalom_state']}",
            (w - 200, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            slalom_color,
            2,
        )

        # Status display
        status_lines = [
            f"CMD: {nav_commands['command']} | SPD: {nav_commands['speed']:.1f}",
            f"ERR: {nav_commands['heading_error']:.1f}° | CONF: {confidence:.2f}",
            f"PIPES: {len(pipes)} | DIST: {nav_commands['min_distance']:.1f}m",
            f"FLOW: {nav_commands['flow_tracks']} tracks | EGO: X:{nav_commands['ego_motion']['x']:.1f}",
            f"SLALOM: {nav_commands['slalom_state']} | TARGET: {target_x}",
        ]

        # Emergency warning
        if nav_commands.get("emergency", False):
            cv2.putText(
                vis_frame,
                "⚠️ EMERGENCY ⚠️",
                (w // 2 - 100, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            status_lines.insert(0, "EMERGENCY MODE ACTIVE")

        # Draw status
        for i, line in enumerate(status_lines):
            color = (0, 0, 255) if i == 0 and "EMERGENCY" in line else (255, 255, 255)
            cv2.putText(
                vis_frame,
                line,
                (10, 25 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        # Confidence and flow quality bars
        # Confidence bar
        conf_bar_width = int(150 * confidence)
        cv2.rectangle(
            vis_frame, (10, h - 40), (10 + conf_bar_width, h - 30), (0, 255, 0), -1
        )
        cv2.rectangle(vis_frame, (10, h - 40), (160, h - 30), (255, 255, 255), 1)
        cv2.putText(
            vis_frame,
            "CONF",
            (170, h - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        # Flow quality bar
        flow_quality = min(1.0, nav_commands["flow_tracks"] / 50.0)
        flow_bar_width = int(150 * flow_quality)
        cv2.rectangle(
            vis_frame, (10, h - 25), (10 + flow_bar_width, h - 15), (255, 0, 255), -1
        )
        cv2.rectangle(vis_frame, (10, h - 25), (160, h - 15), (255, 255, 255), 1)
        cv2.putText(
            vis_frame,
            "FLOW",
            (170, h - 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        return vis_frame


def run_slalom_navigation(video_path, model_path):
    """Main slalom navigation loop"""
    navigator = SlalomNavigator(model_path)
    cap = cv2.VideoCapture(video_path)

    print("🚁 Starting Simplified Slalom Navigation")
    print("🎯 YOLO Red Pipe Detection + Optical Flow + Centroid Logic")
    print("🎮 Controls: 'q' quit | 's' save | 'r' reset | 'p' pause")

    frame_count = 0
    paused = False

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            start_time = time.time()
            pipes, flow_data, nav_commands = navigator.process_frame(frame)
            process_time = time.time() - start_time

            # Visualize
            vis_frame = navigator.visualize(frame, pipes, flow_data, nav_commands)

            # Add FPS
            fps = 1.0 / process_time if process_time > 0 else 0
            cv2.putText(
                vis_frame,
                f"FPS: {fps:.1f}",
                (vis_frame.shape[1] - 100, vis_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

        # Display
        cv2.imshow("Slalom Navigation", vis_frame if not paused else frame)

        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite(f"slalom_frame_{int(time.time())}.jpg", vis_frame)
            print("Frame saved")
        elif key == ord("r"):
            navigator = SlalomNavigator(model_path)
            print("Navigation reset")
        elif key == ord("p"):
            paused = not paused
            print("Paused" if paused else "Resumed")

        if not paused:
            # Logging every 30 frames
            if frame_count % 30 == 0:
                cmd = nav_commands["command"]
                state = nav_commands["slalom_state"]
                conf = nav_commands["confidence"]
                dist = nav_commands["min_distance"]
                flow = nav_commands["flow_tracks"]
                print(
                    f"F{frame_count:04d}: {cmd} | {state} | Conf:{conf:.2f} | Dist:{dist:.1f}m | Flow:{flow}"
                )

            frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Slalom navigation complete: {frame_count} frames processed")


# Additional Computer Vision Techniques Suggestions
def suggest_cv_enhancements():
    """Suggestions for additional CV techniques"""
    suggestions = {
        "Most Valuable Removed Component": {
            "ByteTrack": "Most useful for maintaining pipe identity across frames",
            "Reason": "Slalom navigation benefits from knowing which pipe you've passed",
            "Alternative": "Simple centroid tracking with ID assignment",
        },
        "Recommended Additions": {
            "1. Template Matching": {
                "Purpose": "Verify pipe detections with template correlation",
                "Implementation": "cv2.matchTemplate() for red pipe verification",
                "Benefit": "Reduces false positives, robust to lighting changes",
            },
            "2. Contour Analysis": {
                "Purpose": "Analyze pipe shape and orientation",
                "Implementation": "cv2.findContours() + cv2.fitEllipse()",
                "Benefit": "Better distance estimation, pipe orientation detection",
            },
            "3. Color Space Analysis": {
                "Purpose": "Robust red pipe detection in varying lighting",
                "Implementation": "HSV color filtering + morphological operations",
                "Benefit": "Backup detection when YOLO fails",
            },
            "4. Horizon Line Detection": {
                "Purpose": "Maintain level flight orientation",
                "Implementation": "Hough Line Transform on water surface",
                "Benefit": "Prevents diving/surfacing during maneuvers",
            },
            "5. Simple Stereo Vision": {
                "Purpose": "Accurate distance measurement",
                "Implementation": "Dual camera setup with cv2.StereoBM()",
                "Benefit": "Precise 3D positioning for tight maneuvers",
            },
        },
        "Priority Implementation Order": [
            "1. ByteTrack (simplified)",
            "2. Color space filtering",
            "3. Contour analysis",
            "4. Template matching",
            "5. Horizon detection",
        ],
    }

    return suggestions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simplified Slalom AUV Navigation")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model", required=True, help="Path to YOLO model")
    parser.add_argument(
        "--suggestions", action="store_true", help="Show CV enhancement suggestions"
    )

    args = parser.parse_args()

    if args.suggestions:
        suggestions = suggest_cv_enhancements()
        print("\n🔧 Computer Vision Enhancement Suggestions:")
        for category, content in suggestions.items():
            print(f"\n{category}:")
            if isinstance(content, dict):
                for key, value in content.items():
                    print(f"  {key}: {value}")
            else:
                for item in content:
                    print(f"  {item}")
        print()

    print("🚀 Simplified Slalom Navigation System")
    print(f"📹 Video: {args.video}")
    print(f"🤖 Model: {args.model}")
    print(f"💻 Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    run_slalom_navigation(args.video, args.model)
