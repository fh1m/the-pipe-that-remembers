import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from torchvision import transforms
import math
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt

# --- Constants ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Navigation Parameters
SAFE_DISTANCE = 50  # Minimum distance to maintain from pipes (pixels)
WAYPOINT_THRESHOLD = 30  # Distance to consider waypoint reached
LOOKAHEAD_DISTANCE = 100  # How far ahead to plan path
CHANNEL_WIDTH_ESTIMATE = 200  # Estimated channel width in pixels

# Vision Parameters
MIN_PIPE_AREA = 500  # Minimum area to consider as valid pipe
MAX_PIPE_ASPECT_RATIO = 5.0  # Max height/width ratio for pipes


@dataclass
class Pipe:
    """Represents a detected pipe with navigation properties"""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    confidence: float
    area: float
    color: str  # 'red' or 'white'
    side: str  # 'left', 'right', or 'center'
    distance_estimate: float  # Estimated distance from camera


class NavigationState:
    """Tracks current navigation state and objectives"""

    def __init__(self):
        self.current_waypoint = None
        self.path_history = deque(maxlen=50)
        self.pipe_history = deque(maxlen=10)
        self.maneuver_state = "APPROACH"  # APPROACH, NAVIGATE, EXIT
        self.last_turn_direction = None
        self.consecutive_frames_no_detection = 0


class AUVNavigator:
    """Main navigation system for AUV slalom maneuvers"""

    def __init__(self, model_path):
        # Load YOLO model
        self.yolo_model = YOLO(model_path)

        # Navigation state
        self.nav_state = NavigationState()

        # Camera parameters (these should be calibrated for your camera)
        self.focal_length = 500  # Approximate focal length in pixels
        self.real_pipe_diameter = 0.2  # Real pipe diameter in meters

    def estimate_distance(self, bbox_height):
        """Estimate distance to pipe based on apparent size"""
        if bbox_height <= 0:
            return float("inf")
        # Simple pinhole camera model: distance = (real_size * focal_length) / pixel_size
        return (self.real_pipe_diameter * self.focal_length) / bbox_height

    def classify_pipe_position(self, center_x, frame_width):
        """Classify pipe position relative to AUV heading"""
        third = frame_width / 3
        if center_x < third:
            return "left"
        elif center_x > 2 * third:
            return "right"
        else:
            return "center"

    def process_detections(self, frame):
        """Process YOLO detections and extract navigation-relevant pipes"""
        detections = self.yolo_model(frame)[0]
        pipes = []

        frame_height, frame_width = frame.shape[:2]

        for det in detections.boxes.data:
            x1, y1, x2, y2, conf, cls = det.tolist()
            label = self.yolo_model.names[int(cls)]

            # Filter for relevant pipe detections
            if label not in ["salom_red_distant", "salom_red_closeup"]:
                continue

            # Calculate pipe properties
            bbox = (x1, y1, x2, y2)
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            area = (x2 - x1) * (y2 - y1)
            bbox_height = y2 - y1

            # Filter out noise (too small pipes or wrong aspect ratio)
            if area < MIN_PIPE_AREA:
                continue

            aspect_ratio = bbox_height / max(x2 - x1, 1)
            if aspect_ratio > MAX_PIPE_ASPECT_RATIO:
                continue

            # Estimate distance and classify position
            distance = self.estimate_distance(bbox_height)
            side = self.classify_pipe_position(center[0], frame_width)

            # Determine color (simplified - you might need better color detection)
            color = "red" if "red" in label else "white"

            pipe = Pipe(
                bbox=bbox,
                center=center,
                confidence=conf,
                area=area,
                color=color,
                side=side,
                distance_estimate=distance,
            )

            pipes.append(pipe)

        return pipes

    def find_navigation_gap(self, pipes, frame_width):
        """Find the optimal gap to navigate through"""
        if len(pipes) < 2:
            return frame_width / 2, "STRAIGHT"  # Go straight if insufficient pipes

        # Sort pipes by x-coordinate
        pipes_sorted = sorted(pipes, key=lambda p: p.center[0])

        # Find the largest gap between consecutive pipes
        best_gap_center = frame_width / 2
        best_gap_width = 0
        navigation_command = "STRAIGHT"

        # Check gap before first pipe
        if pipes_sorted[0].center[0] > SAFE_DISTANCE:
            gap_width = pipes_sorted[0].center[0]
            if gap_width > best_gap_width:
                best_gap_width = gap_width
                best_gap_center = gap_width / 2
                navigation_command = "LEFT"

        # Check gaps between pipes
        for i in range(len(pipes_sorted) - 1):
            left_pipe = pipes_sorted[i]
            right_pipe = pipes_sorted[i + 1]

            gap_start = left_pipe.bbox[2]  # right edge of left pipe
            gap_end = right_pipe.bbox[0]  # left edge of right pipe
            gap_width = gap_end - gap_start
            gap_center = (gap_start + gap_end) / 2

            if gap_width > best_gap_width and gap_width > SAFE_DISTANCE * 2:
                best_gap_width = gap_width
                best_gap_center = gap_center

                # Determine turn direction
                if gap_center < frame_width / 3:
                    navigation_command = "LEFT"
                elif gap_center > 2 * frame_width / 3:
                    navigation_command = "RIGHT"
                else:
                    navigation_command = "STRAIGHT"

        # Check gap after last pipe
        if (frame_width - pipes_sorted[-1].center[0]) > SAFE_DISTANCE:
            gap_width = frame_width - pipes_sorted[-1].center[0]
            if gap_width > best_gap_width:
                best_gap_width = gap_width
                best_gap_center = pipes_sorted[-1].center[0] + gap_width / 2
                navigation_command = "RIGHT"

        return best_gap_center, navigation_command

    def calculate_heading_error(self, target_x, frame_width):
        """Calculate heading error in degrees"""
        center_x = frame_width / 2
        pixel_error = target_x - center_x

        # Convert pixel error to angle (rough approximation)
        fov_horizontal = 60  # Assume 60-degree horizontal field of view
        angle_per_pixel = fov_horizontal / frame_width
        heading_error = pixel_error * angle_per_pixel

        return heading_error

    def generate_navigation_commands(self, pipes, frame):
        """Generate high-level navigation commands for AUV"""
        frame_height, frame_width = frame.shape[:2]

        if not pipes:
            self.nav_state.consecutive_frames_no_detection += 1
            if self.nav_state.consecutive_frames_no_detection > 10:
                return {
                    "command": "SEARCH",
                    "heading_error": 0,
                    "distance_to_obstacle": float("inf"),
                    "recommended_speed": 0.2,
                    "target_x": frame_width / 2,  # Default to center when no pipes
                    "pipes_detected": 0,
                    "message": "No pipes detected - entering search mode",
                }
        else:
            self.nav_state.consecutive_frames_no_detection = 0

        # Find navigation gap
        target_x, nav_command = self.find_navigation_gap(pipes, frame_width)

        # Calculate heading error
        heading_error = self.calculate_heading_error(target_x, frame_width)

        # Find closest obstacle
        min_distance = (
            min([p.distance_estimate for p in pipes]) if pipes else float("inf")
        )

        # Determine recommended speed based on proximity to obstacles
        if min_distance < 1.0:  # Very close
            recommended_speed = 0.1
        elif min_distance < 2.0:  # Close
            recommended_speed = 0.3
        else:  # Far
            recommended_speed = 0.5

        # Update navigation state
        self.nav_state.pipe_history.append(pipes)

        return {
            "command": nav_command,
            "heading_error": heading_error,
            "distance_to_obstacle": min_distance,
            "recommended_speed": recommended_speed,
            "target_x": target_x,
            "pipes_detected": len(pipes),
            "message": f"{nav_command} - Target at {target_x:.1f}px, Error: {heading_error:.1f}°",
        }

    def visualize_navigation(self, frame, pipes, nav_commands):
        """Visualize navigation information on frame"""
        frame_height, frame_width = frame.shape[:2]
        vis_frame = frame.copy()

        # Draw detected pipes with distance information
        for pipe in pipes:
            x1, y1, x2, y2 = [int(coord) for coord in pipe.bbox]

            # Color coding: Red for red pipes, Blue for white/other pipes
            color = (0, 0, 255) if pipe.color == "red" else (255, 0, 0)

            # Draw bounding box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

            # Draw pipe information
            info_text = f"{pipe.side} {pipe.distance_estimate:.1f}m"
            cv2.putText(
                vis_frame,
                info_text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        # Draw navigation target (with safe fallback)
        target_x = int(nav_commands.get("target_x", frame_width / 2))
        cv2.circle(vis_frame, (target_x, frame_height // 2), 10, (0, 255, 0), -1)
        cv2.line(vis_frame, (target_x, 0), (target_x, frame_height), (0, 255, 0), 2)

        # Draw center line
        center_x = frame_width // 2
        cv2.line(vis_frame, (center_x, 0), (center_x, frame_height), (255, 255, 255), 1)

        # Draw navigation information
        info_lines = [
            f"Command: {nav_commands.get('command', 'UNKNOWN')}",
            f"Heading Error: {nav_commands.get('heading_error', 0):.1f}°",
            f"Distance: {nav_commands.get('distance_to_obstacle', 0):.1f}m",
            f"Speed: {nav_commands.get('recommended_speed', 0):.1f}",
            f"Pipes: {nav_commands.get('pipes_detected', 0)}",
            nav_commands.get("message", "No navigation data"),
        ]

        for i, line in enumerate(info_lines):
            cv2.putText(
                vis_frame,
                line,
                (10, 30 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        # Draw safe zones
        safe_left = SAFE_DISTANCE
        safe_right = frame_width - SAFE_DISTANCE
        cv2.line(vis_frame, (safe_left, 0), (safe_left, frame_height), (255, 255, 0), 1)
        cv2.line(
            vis_frame, (safe_right, 0), (safe_right, frame_width), (255, 255, 0), 1
        )

        return vis_frame


def run_auv_navigation(video_path, model_path):
    """Main navigation loop"""
    navigator = AUVNavigator(model_path)
    cap = cv2.VideoCapture(video_path)

    print("🚁 Starting AUV Navigation System for Slalom Maneuvers...")
    print(
        "Controls: 'q' to quit, 's' to save current frame, 'r' to reset navigation state"
    )

    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process frame for navigation
        pipes = navigator.process_detections(frame)
        nav_commands = navigator.generate_navigation_commands(pipes, frame)

        # Visualize results
        vis_frame = navigator.visualize_navigation(frame, pipes, nav_commands)

        # Display frame
        cv2.imshow("AUV Navigation - Slalom Maneuver", vis_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite(f"navigation_frame_{frame_count}.jpg", vis_frame)
            print(f"Saved frame {frame_count}")
        elif key == ord("r"):
            navigator.nav_state = NavigationState()
            print("Navigation state reset")

        # Print navigation commands (these would be sent to AUV control system)
        if frame_count % 10 == 0:  # Print every 10 frames
            print(f"Frame {frame_count}: {nav_commands['message']}")

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Navigation completed. Processed {frame_count} frames.")


def run_static_analysis(video_path, model_path):
    """Analyze video to understand pipe patterns and channel structure"""
    navigator = AUVNavigator(model_path)
    cap = cv2.VideoCapture(video_path)

    pipe_positions = []
    frame_count = 0

    print("📊 Analyzing channel structure...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        pipes = navigator.process_detections(frame)
        for pipe in pipes:
            pipe_positions.append(
                {
                    "frame": frame_count,
                    "center_x": pipe.center[0],
                    "center_y": pipe.center[1],
                    "distance": pipe.distance_estimate,
                    "side": pipe.side,
                    "color": pipe.color,
                }
            )

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"  Analyzed {frame_count} frames...")

    cap.release()

    # Analyze patterns
    if pipe_positions:
        positions = np.array([[p["center_x"], p["center_y"]] for p in pipe_positions])

        print(f"\n📈 Channel Analysis Results:")
        print(f"  Total pipe detections: {len(pipe_positions)}")
        print(f"  Average pipe x-position: {np.mean(positions[:, 0]):.1f}")
        print(f"  Pipe position std dev: {np.std(positions[:, 0]):.1f}")
        print(
            f"  Channel width estimate: {np.max(positions[:, 0]) - np.min(positions[:, 0]):.1f}px"
        )

        # Count by sides
        left_count = sum(1 for p in pipe_positions if p["side"] == "left")
        right_count = sum(1 for p in pipe_positions if p["side"] == "right")
        center_count = sum(1 for p in pipe_positions if p["side"] == "center")

        print(
            f"  Pipe distribution - Left: {left_count}, Right: {right_count}, Center: {center_count}"
        )

    return pipe_positions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AUV Navigation System for Slalom Maneuvers"
    )
    parser.add_argument(
        "--mode",
        choices=["navigate", "analyze"],
        required=True,
        help="Mode: 'navigate' for real-time navigation, 'analyze' for channel analysis",
    )
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model", required=True, help="Path to YOLO model")

    args = parser.parse_args()

    if args.mode == "navigate":
        run_auv_navigation(args.video, args.model)
    elif args.mode == "analyze":
        run_static_analysis(args.video, args.model)
