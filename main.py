import argparse
from pathlib import Path

from football_analysis.config import ProjectConfig
from football_analysis.pipeline import FootballAnalysisPipeline


def parse_args():
    defaults = ProjectConfig()
    parser = argparse.ArgumentParser(description="Analyze a football video.")
    parser.add_argument("--input", type=Path, default=defaults.input_video_path, help="Input video path")
    parser.add_argument("--output", type=Path, default=defaults.output_video_path, help="Output video path")
    parser.add_argument("--model", type=Path, default=defaults.model_path, help="YOLO model path")
    parser.add_argument("--confidence", type=float, default=defaults.detection_confidence)
    parser.add_argument("--batch-size", type=int, default=defaults.frame_batch_size)
    parser.add_argument("--max-frame-side", type=int, default=defaults.max_frame_side)
    parser.add_argument("--read-stubs", action="store_true", help="Reuse cached tracking and camera data")
    return parser.parse_args()


def main():
    args = parse_args()
    config = ProjectConfig(
        input_video_path=args.input,
        output_video_path=args.output,
        model_path=args.model,
        read_track_stub=args.read_stubs,
        read_camera_movement_stub=args.read_stubs,
        detection_confidence=args.confidence,
        frame_batch_size=args.batch_size,
        max_frame_side=args.max_frame_side,
    )
    pipeline = FootballAnalysisPipeline(config)
    output_path = pipeline.run()
    print(f"Saved output video to {output_path}")


if __name__ == "__main__":
    main()
