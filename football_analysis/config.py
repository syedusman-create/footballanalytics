from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    root_dir: Path = Path(__file__).resolve().parent.parent
    input_video_path: Path = root_dir / "input_videos" / "08fd33_4.mp4"
    output_video_path: Path = root_dir / "output_videos" / "output_video.avi"
    model_path: Path = root_dir / "models" / "best.pt"
    track_stub_path: Path = root_dir / "stubs" / "track_stubs.pkl"
    camera_movement_stub_path: Path = root_dir / "stubs" / "camera_movement_stub.pkl"
    read_track_stub: bool = False
    read_camera_movement_stub: bool = False
    detection_confidence: float = 0.1
    frame_batch_size: int = 20
    video_frame_rate: int = 24
    # If set, frames with the longest side greater than this will be resized
    # to keep memory usage lower (e.g. 1280 will downscale 1920x1080 -> 1280x720)
    max_frame_side: int | None = 1280
