import os
import uuid
import math
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover
    YOLO = None  # type: ignore


# ------------------------------
# Utility: Category Mapping
# ------------------------------
class CategoryMapper:
    """Maps model class names to project-specific vehicle categories.

    Target categories (column order):
    - Car, Bus, Truck, Motorbike, Bicycle, Auto Rickshaw, Other, Pedestrian
    """

    TARGET_ORDER = [
        "Car",
        "Bus",
        "Truck",
        "Motorbike",
        "Bicycle",
        "Auto Rickshaw",
        "Other",
        "Pedestrian",  # must remain last per employer requirement
    ]

    def __init__(self, model_names: Optional[Dict[int, str]] = None):
        self.model_names = model_names or {}
        # Normalize model names for quick lookup
        self.normalized_index_to_name = {
            int(idx): (name or "").strip().lower() for idx, name in (model_names or {}).items()
        }

        # Detect if model contains an autorickshaw-ish class
        self.has_auto_rickshaw = any(
            any(k in (n or "") for k in ["auto rickshaw", "autorickshaw", "auto_rickshaw", "three-wheeler", "three wheeler", "rickshaw"])  # noqa: E501
            for n in self.normalized_index_to_name.values()
        )

    def map_index(self, class_index: int) -> str:
        name = self.normalized_index_to_name.get(int(class_index), "")
        return self.map_name(name)

    def map_name(self, class_name: str) -> str:
        n = (class_name or "").strip().lower()
        if n in {"car", "sedan", "suv"}:
            return "Car"
        if n in {"bus"}:
            return "Bus"
        if n in {"truck", "pickup", "lorry"}:
            return "Truck"
        if n in {"motorcycle", "motorbike", "bike"}:
            return "Motorbike"
        if n in {"bicycle", "cycle"}:
            return "Bicycle"
        if self.has_auto_rickshaw and ("rickshaw" in n or "auto" in n):
            return "Auto Rickshaw"
        if n in {"person", "pedestrian"}:
            return "Pedestrian"
        return "Other"

    @classmethod
    def empty_counts(cls) -> Dict[str, int]:
        return {k: 0 for k in cls.TARGET_ORDER}


# ------------------------------
# Utility: Line Counter
# ------------------------------
class LineCounter:
    """Counts unique track crossings over a virtual line.

    - The line is defined by two points (x1, y1) and (x2, y2) in pixel coordinates.
    - Each crossing event is recorded once per track when sign changes across the line.
    - Direction is labeled relative to the line vector from P1 to P2 (A->B or B->A).
    """

    def __init__(self, p1: Tuple[int, int], p2: Tuple[int, int], min_frames_between_counts: int = 5):
        self.p1 = np.array(p1, dtype=np.float32)
        self.p2 = np.array(p2, dtype=np.float32)
        self.line_vec = self.p2 - self.p1
        self.line_len = float(np.linalg.norm(self.line_vec)) or 1.0
        self.min_frames_between_counts = int(min_frames_between_counts)

        self.track_last_side: Dict[int, int] = {}
        self.track_last_frame_counted: Dict[int, int] = {}

    @staticmethod
    def _point_side(p1: np.ndarray, p2: np.ndarray, q: np.ndarray) -> int:
        # Sign of cross product determines which side of directed line the point lies on
        cross_z = np.cross(p2 - p1, q - p1)
        if cross_z > 0:
            return 1
        if cross_z < 0:
            return -1
        return 0

    def check_crossing(self, track_id: int, centroid: Tuple[float, float], frame_index: int) -> Optional[str]:
        q = np.array(centroid, dtype=np.float32)
        side_now = self._point_side(self.p1, self.p2, q)
        side_prev = self.track_last_side.get(track_id, side_now)
        self.track_last_side[track_id] = side_now

        if side_prev == 0:  # exactly on the line previously; wait for definitive side
            return None

        if side_now == 0:
            return None

        if np.sign(side_now) == np.sign(side_prev):
            return None

        # Side changed: possible crossing
        last_frame_counted = self.track_last_frame_counted.get(track_id, -10**9)
        if frame_index - last_frame_counted < self.min_frames_between_counts:
            return None

        self.track_last_frame_counted[track_id] = frame_index
        return "A_to_B" if side_prev < side_now else "B_to_A"


# ------------------------------
# Core: ATCC Processing
# ------------------------------
class ATCCProcessor:
    def __init__(
        self,
        model_weights: str = "yolov8n.pt",
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        device: str = "auto",  # "cpu" | "cuda" | "auto"
    ) -> None:
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics is not installed. Please install 'ultralytics' and 'torch'."
            )
        self.model = YOLO(model_weights)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.category_mapper = CategoryMapper(self.model.names if hasattr(self.model, "names") else {})

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        line_p1: Optional[Tuple[int, int]] = None,
        line_p2: Optional[Tuple[int, int]] = None,
        save_visualization: bool = False,
    ) -> Dict[str, str]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        os.makedirs(output_dir, exist_ok=True)

        # Probe video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        cap.release()

        # Default counting line: horizontal midline
        if line_p1 is None or line_p2 is None:
            line_p1 = (0, frame_height // 2)
            line_p2 = (frame_width - 1, frame_height // 2)

        line_counter = LineCounter(line_p1, line_p2)

        # Output files
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        events_csv = os.path.join(output_dir, f"traffic_events_{base_name}_{run_ts}.csv")
        counts_csv = os.path.join(output_dir, f"vehicle_counts_summary_{base_name}_{run_ts}.csv")
        vis_video_path = os.path.join(output_dir, f"annotated_{base_name}_{run_ts}.mp4")

        # Prepare writers
        events_records: List[Dict[str, object]] = []
        counts_by_class: Dict[str, int] = CategoryMapper.empty_counts()

        # Optional visualization writer
        video_writer = None
        if save_visualization:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(vis_video_path, fourcc, fps, (frame_width, frame_height))

        # Iterate tracking results per frame
        frame_index = -1
        for result in self.model.track(
            source=video_path,
            stream=True,
            tracker="bytetrack.yaml",
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            imgsz=max(640, int(max(frame_width, frame_height) / 32) * 32),
            persist=True,
            verbose=False,
        ):
            frame_index += 1

            # Original frame
            frame = result.orig_img if hasattr(result, "orig_img") else None
            if frame is None:
                # Fallback: create empty frame for visualization alignment if needed
                frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

            # Draw counting line if visualizing
            if save_visualization:
                cv2.line(frame, line_p1, line_p2, (0, 255, 255), 2)

            if not hasattr(result, "boxes") or result.boxes is None:
                if save_visualization and video_writer is not None:
                    video_writer.write(frame)
                continue

            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes, "xyxy") else np.zeros((0, 4))
            confs = boxes.conf.cpu().numpy().tolist() if hasattr(boxes, "conf") else []
            clss = boxes.cls.cpu().numpy().tolist() if hasattr(boxes, "cls") else []
            ids = boxes.id.cpu().numpy().tolist() if hasattr(boxes, "id") and boxes.id is not None else []

            # Iterate detections in frame
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                conf = float(confs[i]) if i < len(confs) else None
                cls_idx = int(clss[i]) if i < len(clss) else -1
                track_id = int(ids[i]) if i < len(ids) else -1

                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)

                label = self.category_mapper.map_index(cls_idx)

                # Check crossing
                direction = line_counter.check_crossing(track_id, (cx, cy), frame_index)
                if direction is not None:
                    timestamp_seconds = frame_index / fps
                    events_records.append(
                        {
                            "event_id": str(uuid.uuid4())[:8],
                            "video_file": os.path.abspath(video_path),
                            "frame_index": frame_index,
                            "timestamp_s": round(timestamp_seconds, 3),
                            "track_id": track_id,
                            "class": label,
                            "confidence": round(conf if conf is not None else 0.0, 4),
                            "direction": direction,
                        }
                    )
                    # Increment aggregated counts
                    if label not in counts_by_class:
                        counts_by_class[label] = 0
                    counts_by_class[label] += 1

                # Draw visualization per detection
                if save_visualization:
                    color = (0, 255, 0) if direction else (255, 0, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.circle(frame, (int(cx), int(cy)), 3, (0, 255, 255), -1)
                    txt = f"{label} {conf:.2f}" if conf is not None else label
                    if track_id >= 0:
                        txt = f"ID{track_id} {txt}"
                    cv2.putText(
                        frame,
                        txt,
                        (int(x1), int(max(0, y1 - 6))),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            if save_visualization and video_writer is not None:
                video_writer.write(frame)

        if video_writer is not None:
            video_writer.release()

        # Write events CSV
        if events_records:
            events_df = pd.DataFrame.from_records(events_records)
        else:
            events_df = pd.DataFrame(
                columns=[
                    "event_id",
                    "video_file",
                    "frame_index",
                    "timestamp_s",
                    "track_id",
                    "class",
                    "confidence",
                    "direction",
                ]
            )
        events_df.to_csv(events_csv, index=False)

        # Prepare summary counts with required column order and Pedestrian last
        ordered = CategoryMapper.TARGET_ORDER
        for k in ordered:
            counts_by_class.setdefault(k, 0)

        # If there are extra classes not in the ordered list, accumulate into 'Other'
        extra_keys = [k for k in counts_by_class.keys() if k not in ordered]
        for k in extra_keys:
            counts_by_class["Other"] += int(counts_by_class.get(k, 0))
            del counts_by_class[k]

        counts_row = {k: int(counts_by_class.get(k, 0)) for k in ordered}
        counts_df = pd.DataFrame([counts_row])
        counts_df.to_csv(counts_csv, index=False)

        return {
            "events_csv": events_csv,
            "counts_csv": counts_csv,
            "annotated_video": vis_video_path if save_visualization else "",
        }


def process_video(
    video_path: str,
    output_dir: str,
    model_weights: str = "yolov8n.pt",
    confidence_threshold: float = 0.3,
    iou_threshold: float = 0.5,
    device: str = "auto",
    line_p1: Optional[Tuple[int, int]] = None,
    line_p2: Optional[Tuple[int, int]] = None,
    save_visualization: bool = False,
) -> Dict[str, str]:
    processor = ATCCProcessor(
        model_weights=model_weights,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device,
    )
    return processor.process_video(
        video_path=video_path,
        output_dir=output_dir,
        line_p1=line_p1,
        line_p2=line_p2,
        save_visualization=save_visualization,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ATCC: Video Processing with YOLO + ByteTrack")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--output", required=True, help="Output directory for CSVs and artifacts")
    parser.add_argument("--weights", default="yolov8n.pt", help="Model weights path or name")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Inference device")
    parser.add_argument("--line", nargs=4, type=int, metavar=("x1", "y1", "x2", "y2"), help="Counting line coordinates")
    parser.add_argument("--viz", action="store_true", help="Save annotated video output")

    args = parser.parse_args()

    if args.line:
        lp1 = (args.line[0], args.line[1])
        lp2 = (args.line[2], args.line[3])
    else:
        lp1 = None
        lp2 = None

    outputs = process_video(
        video_path=args.video,
        output_dir=args.output,
        model_weights=args.weights,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        line_p1=lp1,
        line_p2=lp2,
        save_visualization=args.viz,
    )
    print("Events CSV:", outputs.get("events_csv", ""))
    print("Counts CSV:", outputs.get("counts_csv", ""))
    if args.viz:
        print("Annotated Video:", outputs.get("annotated_video", ""))
