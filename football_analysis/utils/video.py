import cv2


def read_video(video_path, max_side=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_side is not None:
            h, w = frame.shape[:2]
            longest = max(h, w)
            if longest > max_side:
                scale = max_side / longest
                new_w = int(w * scale)
                new_h = int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    return frames


def save_video(output_video_frames, output_video_path, frame_rate=24):
    if not output_video_frames:
        raise ValueError("output_video_frames cannot be empty")

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(
        output_video_path,
        fourcc,
        frame_rate,
        (output_video_frames[0].shape[1], output_video_frames[0].shape[0]),
    )
    if not out.isOpened():
        raise ValueError(f"Could not create output video: {output_video_path}")

    for frame in output_video_frames:
        out.write(frame)
    out.release()
