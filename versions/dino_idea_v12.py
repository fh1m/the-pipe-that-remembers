def visualize(self, frame, pipes, flow_data, nav_commands):
    """Enhanced visualization with tracking and template info"""
    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]

    # Draw detected red pipes with tracking info
    for pipe in pipes:
        x1, y1, x2, y2 = [int(x) for x in pipe.bbox]

        # Color based on tracking status
        if pipe.track_id is not None:
            if pipe.track_id in self.passed_pipes:
                color = (128, 128, 128)  # Gray for passed pipes
                status = f"T{pipe.track_id}:PASSED"
            else:
                color = (0, 255, 0)  # Green for active tracked pipes
                status = f"T{pipe.track_id}:ACTIVE"
        else:
            color = (0, 0, 255)  # Red for untracked
            status = "UNTRACKED"

        # Draw bounding box
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

        # Enhanced label with template score
        template_info = (
            f"TM:{pipe.template_score:.2f}" if pipe.template_score else "TM:--"
        )
        label = f"{status} D:{pipe.distance_estimate:.1f}m {template_info}"
        cv2.putText(
            vis_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
        )

        # Draw center point
        cv2.circle(vis_frame, (int(pipe.center[0]), int(pipe.center[1])), 5, color, -1)

    # Draw optical flow points
    if flow_data.get("flow_vectors") is not None and len(flow_data["flow_vectors"]) > 0:
        for vector in flow_data["flow_vectors"]:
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

    # Enhanced status display
    status_lines = [
        f"CMD: {nav_commands['command']} | SPD: {nav_commands['speed']:.1f}",
        f"ERR: {nav_commands['heading_error']:.1f}° | CONF: {confidence:.2f}",
        f"PIPES: {len(pipes)} | TRACKED: {len([p for p in pipes if p.track_id])}",
        f"PASSED: {len(self.passed_pipes)} | TEMPLATES: {len(self.pipe_templates)}",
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
            vis_frame, line, (10, 25 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )

    # Enhanced status bars
    # Confidence bar
    conf_bar_width = int(150 * confidence)
    cv2.rectangle(
        vis_frame, (10, h - 50), (10 + conf_bar_width, h - 40), (0, 255, 0), -1
    )
    cv2.rectangle(vis_frame, (10, h - 50), (160, h - 40), (255, 255, 255), 1)
    cv2.putText(
        vis_frame,
        "CONF",
        (170, h - 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
    )

    # Flow quality bar
    flow_quality = min(1.0, nav_commands["flow_tracks"] / 50.0)
    flow_bar_width = int(150 * flow_quality)
    cv2.rectangle(
        vis_frame, (10, h - 35), (10 + flow_bar_width, h - 25), (255, 0, 255), -1
    )
    cv2.rectangle(vis_frame, (10, h - 35), (160, h - 25), (255, 255, 255), 1)
    cv2.putText(
        vis_frame,
        "FLOW",
        (170, h - 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
    )

    # Template quality bar
    template_quality = min(1.0, len(self.pipe_templates) / 5.0)
    template_bar_width = int(150 * template_quality)
    cv2.rectangle(
        vis_frame, (10, h - 20), (10 + template_bar_width, h - 10), (0, 255, 255), -1
    )
    cv2.rectangle(vis_frame, (10, h - 20), (160, h - 10), (255, 255, 255), 1)
    cv2.putText(
        vis_frame,
        "TMPL",
        (170, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
    )

    return vis_frame


import torch
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional
import time
from scipy.optimize import linear_sum_assignment

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Navigation parameters
SAFE_MARGIN = 100  # Pixels margin from pipe edges
MIN_GAP_WIDTH = 20  # Minimum navigable gap width
SLALOM_PATTERN_WIDTH = 20  # Width for slalom pattern detection

# Detection parameters
MIN_PIPE_AREA = 50
CONFIDENCE_THRESHOLD = 0.7

# Template matching parameters
TEMPLATE_MATCH_THRESHOLD = 0.2
TEMPLATE_SIZE = (64, 64)

# ByteTrack parameters
TRACK_HIGH_THRESH = 0.3
TRACK_LOW_THRESH = 0.1
TRACK_BUFFER = 100
MATCH_THRESH = 0.6

# Optical flow parameters
FLOW_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


@dataclass
class RedPipe:
    """Enhanced red pipe representation with tracking"""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    width: float
    height: float
    confidence: float
    distance_estimate: float
    track_id: Optional[int] = None
    template_score: Optional[float] = None
    passed: bool = False  # Whether this pipe has been passed


class SimpleTracker:
    """Simplified ByteTrack implementation"""

    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.frame_count = 0

    def update(self, detections):
        """Update tracks with new detections"""
        self.frame_count += 1

        # Predict existing tracks (simple constant velocity)
        predicted_boxes = []
        active_track_ids = []

        for track_id, track in list(self.tracks.items()):
            # Simple prediction: use last known position
            predicted_box = track["bbox"]
            predicted_boxes.append(predicted_box)
            active_track_ids.append(track_id)

            # Age the track
            track["age"] += 1

            # Remove old tracks
            if track["age"] > TRACK_BUFFER:
                del self.tracks[track_id]

        # Update active track list after cleanup
        active_track_ids = [tid for tid in active_track_ids if tid in self.tracks]
        predicted_boxes = predicted_boxes[: len(active_track_ids)]

        if not detections:
            return []

        # Create cost matrix for Hungarian assignment
        if predicted_boxes and detections:
            cost_matrix = self._compute_cost_matrix(
                predicted_boxes, [d.bbox for d in detections]
            )

            # Hungarian assignment
            if cost_matrix.size > 0:
                track_indices, det_indices = linear_sum_assignment(cost_matrix)

                # Update matched tracks
                matched_tracks = set()
                matched_detections = set()

                for t_idx, d_idx in zip(track_indices, det_indices):
                    if (
                        t_idx < len(active_track_ids)
                        and d_idx < len(detections)
                        and cost_matrix[t_idx, d_idx] < MATCH_THRESH
                    ):
                        track_id = active_track_ids[t_idx]
                        detection = detections[d_idx]

                        # Update track
                        self.tracks[track_id]["bbox"] = detection.bbox
                        self.tracks[track_id]["age"] = 0
                        self.tracks[track_id]["hits"] += 1

                        # Assign ID to detection
                        detection.track_id = track_id

                        matched_tracks.add(track_id)
                        matched_detections.add(d_idx)

                # Create new tracks for unmatched detections
                for d_idx, detection in enumerate(detections):
                    if d_idx not in matched_detections:
                        new_track = {
                            "bbox": detection.bbox,
                            "age": 0,
                            "hits": 1,
                            "passed": False,
                        }
                        track_id = self.next_id
                        self.next_id += 1
                        self.tracks[track_id] = new_track
                        detection.track_id = track_id
            else:
                # No existing tracks, create new ones for all detections
                for detection in detections:
                    new_track = {
                        "bbox": detection.bbox,
                        "age": 0,
                        "hits": 1,
                        "passed": False,
                    }
                    track_id = self.next_id
                    self.next_id += 1
                    self.tracks[track_id] = new_track
                    detection.track_id = track_id
        else:
            # No predicted boxes, create new tracks
            for detection in detections:
                new_track = {
                    "bbox": detection.bbox,
                    "age": 0,
                    "hits": 1,
                    "passed": False,
                }
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = new_track
                detection.track_id = track_id

        return detections

    def _compute_cost_matrix(self, boxes1, boxes2):
        """Compute IoU-based cost matrix"""
        if not boxes1 or not boxes2:
            return np.array([])

        matrix = np.zeros((len(boxes1), len(boxes2)))
        for i, box1 in enumerate(boxes1):
            for j, box2 in enumerate(boxes2):
                iou = self._compute_iou(box1, box2)
                matrix[i, j] = 1 - iou  # Convert IoU to cost
        return matrix

    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        x1, y1, x2, y2 = box1
        x1_p, y1_p, x2_p, y2_p = box2

        xi1 = max(x1, x1_p)
        yi1 = max(y1, y1_p)
        xi2 = min(x2, x2_p)
        yi2 = min(y2, y2_p)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0

        intersect = (xi2 - xi1) * (yi2 - yi1)
        union = (x2 - x1) * (y2 - y1) + (x2_p - x1_p) * (y2_p - y1_p) - intersect
        return intersect / union if union > 0 else 0

    def mark_passed(self, track_id):
        """Mark a track as passed"""
        if track_id in self.tracks:
            self.tracks[track_id]["passed"] = True

    def get_active_tracks(self):
        """Get all active track IDs"""
        return list(self.tracks.keys())

    def is_passed(self, track_id):
        """Check if a track has been passed"""
        return self.tracks.get(track_id, {}).get("passed", False)


class SlalomNavigator:
    """Enhanced navigation: YOLO + Optical Flow + Template Matching + Simple ByteTrack"""

    def __init__(self, model_path):
        # Load YOLO model
        self.yolo = YOLO(model_path)

        # Initialize ByteTracker
        self.tracker = SimpleTracker()

        # Template matching setup
        self.pipe_templates = []
        self.template_initialized = False

        # Optical flow state
        self.prev_gray = None
        self.flow_points = None
        self.ego_motion = {"x": 0, "y": 0}  # Estimated ego motion

        # Navigation state
        self.slalom_state = "LEFT"  # Start by going left of first pipe
        self.nav_history = deque(maxlen=3)  # For smoothing
        self.passed_pipes = set()  # Track passed pipe IDs

        # Camera parameters for distance estimation
        self.focal_length = 500
        self.real_pipe_diameter = 0.2  # meters

    def create_pipe_template(self, crop):
        """Create template from a good pipe detection"""
        if crop.size == 0:
            return None

        # Resize to standard template size
        template = cv2.resize(crop, TEMPLATE_SIZE)

        # Convert to grayscale for matching
        if len(template.shape) == 3:
            template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

        # Normalize template
        template = cv2.normalize(template, None, 0, 255, cv2.NORM_MINMAX)

        return template

    def match_template(self, crop, templates):
        """Match crop against stored templates"""
        if not templates or crop.size == 0:
            return 0.0

        # Prepare crop
        test_crop = cv2.resize(crop, TEMPLATE_SIZE)
        if len(test_crop.shape) == 3:
            test_crop = cv2.cvtColor(test_crop, cv2.COLOR_BGR2GRAY)
        test_crop = cv2.normalize(test_crop, None, 0, 255, cv2.NORM_MINMAX)

        # Match against all templates
        max_score = 0.0
        for template in templates:
            result = cv2.matchTemplate(test_crop, template, cv2.TM_CCOEFF_NORMED)
            score = np.max(result)
            max_score = max(max_score, score)

        return max_score

    def detect_red_pipes(self, frame):
        """Enhanced red pipe detection with template matching verification"""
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

            # Extract crop for template matching
            crop = frame[int(y1) : int(y2), int(x1) : int(x2)]

            # Template matching verification
            template_score = 0.0
            if self.pipe_templates:
                template_score = self.match_template(crop, self.pipe_templates)

                # Reject detections with poor template match
                if (
                    template_score < TEMPLATE_MATCH_THRESHOLD
                    and len(self.pipe_templates) > 2
                ):
                    continue

            # If this is a high-confidence detection, add to templates
            if conf > 0.8 and template_score > 0.7 and len(self.pipe_templates) < 5:
                new_template = self.create_pipe_template(crop)
                if new_template is not None:
                    self.pipe_templates.append(new_template)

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
                template_score=template_score,
            )
            red_pipes.append(red_pipe)

        # Update tracking
        tracked_pipes = self.tracker.update(red_pipes)

        return tracked_pipes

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
        """Enhanced slalom analysis using tracking information"""
        if not pipes:
            return frame_width / 2, "STRAIGHT", 0.5

        # Separate tracked and untracked pipes
        tracked_pipes = [p for p in pipes if p.track_id is not None]

        # Sort pipes by distance (closest first)
        pipes_by_distance = sorted(pipes, key=lambda p: p.distance_estimate)
        closest_pipe = pipes_by_distance[0]

        # Enhanced slalom logic using tracking
        target_x = frame_width / 2
        command = "STRAIGHT"
        confidence = 0.8

        # Check if we have tracking information for the closest pipe
        if closest_pipe.track_id is not None:
            # Check if this pipe has already been passed
            if self.tracker.is_passed(closest_pipe.track_id):
                # Look for the next unpassed pipe
                unpassed_pipes = [
                    p
                    for p in pipes_by_distance
                    if p.track_id and not self.tracker.is_passed(p.track_id)
                ]
                if unpassed_pipes:
                    closest_pipe = unpassed_pipes[0]
                else:
                    # All visible pipes have been passed, navigate forward
                    return frame_width / 2, "STRAIGHT", 0.9

        # Slalom navigation logic
        pipe_center_x = closest_pipe.center[0]
        pipe_left_edge = closest_pipe.bbox[0]
        pipe_right_edge = closest_pipe.bbox[2]

        # Determine target based on slalom state and pipe proximity
        if closest_pipe.distance_estimate < 3.0:  # Close to pipe
            if self.slalom_state == "LEFT":
                # Pass on the left side
                target_x = pipe_left_edge - SAFE_MARGIN
                if target_x < SAFE_MARGIN:
                    target_x = SAFE_MARGIN
                command = "LEFT"

                # Check if we've passed this pipe (tracking-based)
                if (
                    pipe_center_x > frame_width * 0.75
                    and closest_pipe.track_id is not None
                ):
                    self.tracker.mark_passed(closest_pipe.track_id)
                    self.passed_pipes.add(closest_pipe.track_id)
                    self.slalom_state = "RIGHT"  # Switch for next pipe

            else:  # slalom_state == 'RIGHT'
                # Pass on the right side
                target_x = pipe_right_edge + SAFE_MARGIN
                if target_x > frame_width - SAFE_MARGIN:
                    target_x = frame_width - SAFE_MARGIN
                command = "RIGHT"

                # Check if we've passed this pipe (tracking-based)
                if (
                    pipe_center_x < frame_width * 0.25
                    and closest_pipe.track_id is not None
                ):
                    self.tracker.mark_passed(closest_pipe.track_id)
                    self.passed_pipes.add(closest_pipe.track_id)
                    self.slalom_state = "LEFT"  # Switch for next pipe

        else:
            # Pipe is far, navigate towards appropriate slalom position
            if self.slalom_state == "LEFT":
                target_x = pipe_center_x - SLALOM_PATTERN_WIDTH
                command = "LEFT"
            else:
                target_x = pipe_center_x + SLALOM_PATTERN_WIDTH
                command = "RIGHT"

        # Ensure target is within frame bounds
        target_x = max(SAFE_MARGIN, min(frame_width - SAFE_MARGIN, target_x))

        # Increase confidence if we have good tracking
        if len(tracked_pipes) > 0:
            confidence = min(0.95, confidence + 0.15)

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
        """Enhanced processing pipeline with template matching and tracking"""
        # 1. Detect red pipes with template verification
        red_pipes = self.detect_red_pipes(frame)

        # 2. Update optical flow
        flow_data = self.update_optical_flow(frame)

        # 3. Compute navigation (now uses tracking info)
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
    """Enhanced slalom navigation with tracking and template matching"""
    navigator = SlalomNavigator(model_path)
    cap = cv2.VideoCapture(video_path)

    print("🚁 Enhanced Slalom Navigation System")
    print("🎯 YOLO + Template Matching + Simple ByteTrack + Optical Flow")
    print(
        "🎮 Controls: 'q' quit | 's' save | 'r' reset | 'p' pause | 't' show templates"
    )

    frame_count = 0
    paused = False
    show_templates = False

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

            # Add FPS and system status
            fps = 1.0 / process_time if process_time > 0 else 0
            cv2.putText(
                vis_frame,
                f"FPS: {fps:.1f}",
                (vis_frame.shape[1] - 100, vis_frame.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

            # Show template matching status
            template_status = f"Templates: {len(navigator.pipe_templates)}/5"
            cv2.putText(
                vis_frame,
                template_status,
                (vis_frame.shape[1] - 200, vis_frame.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

            # Show tracking status
            active_tracks = len(navigator.tracker.get_active_tracks())
            track_status = f"Active Tracks: {active_tracks}"
            cv2.putText(
                vis_frame,
                track_status,
                (vis_frame.shape[1] - 200, vis_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

        # Display main window
        cv2.imshow("Enhanced Slalom Navigation", vis_frame if not paused else frame)

        # Show templates window if requested
        if show_templates and navigator.pipe_templates:
            template_display = create_template_display(navigator.pipe_templates)
            cv2.imshow("Pipe Templates", template_display)
        elif not show_templates:
            cv2.destroyWindow("Pipe Templates")

        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            timestamp = int(time.time())
            cv2.imwrite(f"enhanced_nav_{timestamp}.jpg", vis_frame)
            print(f"Frame saved: enhanced_nav_{timestamp}.jpg")
        elif key == ord("r"):
            navigator = SlalomNavigator(model_path)
            print("🔄 Navigation system reset")
        elif key == ord("p"):
            paused = not paused
            print("⏸️ Paused" if paused else "▶️ Resumed")
        elif key == ord("t"):
            show_templates = not show_templates
            print("👁️ Templates shown" if show_templates else "👁️ Templates hidden")

        if not paused:
            # Enhanced logging every 30 frames
            if frame_count % 30 == 0:
                cmd = nav_commands["command"]
                state = nav_commands["slalom_state"]
                conf = nav_commands["confidence"]
                dist = nav_commands["min_distance"]
                flow = nav_commands["flow_tracks"]
                tracked = len([p for p in pipes if p.track_id])
                templates = len(navigator.pipe_templates)
                passed = len(navigator.passed_pipes)

                print(
                    f"F{frame_count:04d}: {cmd} | {state} | "
                    f"Conf:{conf:.2f} | Dist:{dist:.1f}m | "
                    f"Flow:{flow} | Track:{tracked} | "
                    f"Tmpl:{templates} | Passed:{passed}"
                )

            # Alert for system status changes
            if frame_count % 10 == 0:
                active_tracks = len(navigator.tracker.get_active_tracks())
                if active_tracks == 0 and len(pipes) > 0:
                    print("⚠️ Warning: Pipes detected but no active tracks")

                if len(navigator.pipe_templates) == 0 and frame_count > 50:
                    print("⚠️ Warning: No templates learned yet")

            frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

    # Final statistics
    print(f"\n📊 Enhanced Navigation Session Complete:")
    print(f"   Frames processed: {frame_count}")
    print(f"   Templates learned: {len(navigator.pipe_templates)}")
    print(f"   Total tracks created: {navigator.tracker.next_id - 1}")
    print(f"   Pipes passed: {len(navigator.passed_pipes)}")
    print(f"   Active tracks: {len(navigator.tracker.get_active_tracks())}")


def create_template_display(templates):
    """Create a display showing all learned templates"""
    if not templates:
        return np.zeros((100, 100), dtype=np.uint8)

    # Arrange templates in a grid
    cols = min(5, len(templates))
    rows = (len(templates) + cols - 1) // cols

    template_size = TEMPLATE_SIZE[0]
    display_width = cols * template_size + (cols - 1) * 10
    display_height = rows * template_size + (rows - 1) * 10

    display = np.zeros((display_height, display_width), dtype=np.uint8)

    for i, template in enumerate(templates):
        row = i // cols
        col = i % cols

        y_start = row * (template_size + 10)
        y_end = y_start + template_size
        x_start = col * (template_size + 10)
        x_end = x_start + template_size

        display[y_start:y_end, x_start:x_end] = template

    return display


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
    parser = argparse.ArgumentParser(description="Enhanced Slalom AUV Navigation")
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

    print("🚀 Enhanced Slalom Navigation System")
    print("🎯 YOLO + Template Matching + Simple ByteTrack + Optical Flow")
    print(f"📹 Video: {args.video}")
    print(f"🤖 Model: {args.model}")
    print(f"💻 Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print("\n🔧 New Features:")
    print("   ✅ Template Matching - Verifies pipe detections")
    print("   ✅ Simple ByteTrack - Maintains pipe identity")
    print("   ✅ Pass Detection - Knows which pipes are completed")
    print("   ✅ Enhanced Visualization - Shows tracking status")
    print("   ✅ Template Display - Press 't' to view learned templates")

    run_slalom_navigation(args.video, args.model)
