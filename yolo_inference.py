from ultralytics import YOLO

from football_analysis.config import ProjectConfig


def main():
    config = ProjectConfig()
    model = YOLO(str(config.model_path))
    results = model.predict(str(config.input_video_path), save=True)
    print(results[0])
    print("=====================================")
    for box in results[0].boxes:
        print(box)


if __name__ == "__main__":
    main()