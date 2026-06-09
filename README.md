# Football Analysis

Version 0.2.0 is a Python 3.11+ command-line pipeline for analyzing a football
match video. It detects and tracks players, referees, and the ball; assigns
players to teams by shirt color; estimates camera movement; maps positions onto
the pitch; calculates player speed and distance; and writes an annotated video.

## Structure

- `football_analysis/tracking`: YOLO detection, ByteTrack tracking, overlays
- `football_analysis/assignment`: team classification and ball possession
- `football_analysis/motion`: camera compensation, perspective, speed/distance
- `football_analysis/utils`: bounding-box and video helpers
- `football_analysis/pipeline.py`: end-to-end orchestration
- `main.py`: configurable command-line entry point
- `yolo_inference.py`: raw model inference/debug entry point
- `training/`: YOLO training notebook
- `development_and_analysis/`: color-assignment experiment notebook

The perspective calibration is specific to the included sample camera angle.
Using another camera angle requires updating the pitch vertices in
`football_analysis/motion/view.py`.

## Setup

Create a Python 3.11 virtual environment and install the runtime dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the trained model and sample video if they are not already present:

- [Trained YOLO model](https://drive.google.com/file/d/1DC2kCygbBWUKheQ_9cFziCsYVSRw6axK/view?usp=sharing)
- [Sample input video](https://drive.google.com/file/d/1t6agoqggZKx6thamUuPAIdN_1zR9v9S_/view?usp=sharing)

Place them at `models/best.pt` and `input_videos/08fd33_4.mp4`.

## Run

Run with the default sample paths:

```powershell
python main.py
```

Or provide your own paths:

```powershell
python main.py --input input_videos/match.mp4 --output output_videos/match.avi --model models/best.pt
```

Use `python main.py --help` for confidence, batch-size, resize, and cache
options. Input videos, outputs, models, cache stubs, and virtual environments
are intentionally excluded from Git.
