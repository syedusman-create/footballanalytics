import gc

import numpy as np

from .assignment import PlayerBallAssigner, TeamAssigner
from .config import ProjectConfig
from .motion import CameraMovementEstimator, SpeedAndDistanceEstimator, ViewTransformer
from .tracking import Tracker
from .utils import read_video, save_video


class FootballAnalysisPipeline:
    def __init__(self, config=None):
        self.config = config or ProjectConfig()

    def run(self):
        if not self.config.input_video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {self.config.input_video_path}")
        if not self.config.model_path.is_file():
            raise FileNotFoundError(f"Model not found: {self.config.model_path}")

        self.config.output_video_path.parent.mkdir(parents=True, exist_ok=True)

        video_frames = read_video(str(self.config.input_video_path), max_side=self.config.max_frame_side)
        if not video_frames:
            raise ValueError(f"No frames could be read from: {self.config.input_video_path}")

        tracker = Tracker(str(self.config.model_path))
        tracks = tracker.get_object_tracks(
            video_frames,
            read_from_stub=self.config.read_track_stub,
            stub_path=str(self.config.track_stub_path),
            conf=self.config.detection_confidence,
            batch_size=self.config.frame_batch_size,
        )
        tracker.add_position_to_tracks(tracks)

        gc.collect()

        camera_movement_estimator = CameraMovementEstimator(video_frames[0])
        camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
            video_frames,
            read_from_stub=self.config.read_camera_movement_stub,
            stub_path=str(self.config.camera_movement_stub_path),
        )
        camera_movement_estimator.add_adjust_positions_to_tracks(tracks, camera_movement_per_frame)

        gc.collect()

        view_transformer = ViewTransformer(frame_size=video_frames[0].shape[1::-1])
        view_transformer.add_transformed_position_to_tracks(tracks)

        tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

        speed_and_distance_estimator = SpeedAndDistanceEstimator(frame_rate=self.config.video_frame_rate)
        speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

        team_assigner = TeamAssigner()
        team_assigner.assign_team_color(video_frames[0], tracks["players"][0])

        for frame_num, player_track in enumerate(tracks["players"]):
            for player_id, track in player_track.items():
                team = team_assigner.get_player_team(video_frames[frame_num], track["bbox"], player_id)
                tracks["players"][frame_num][player_id]["team"] = team
                tracks["players"][frame_num][player_id]["team_color"] = team_assigner.team_colors[team]

        player_ball_assigner = PlayerBallAssigner()
        team_ball_control = []
        for frame_num, player_track in enumerate(tracks["players"]):
            ball_bbox = tracks["ball"][frame_num].get(1, {}).get("bbox")
            if ball_bbox is None:
                team_ball_control.append(team_ball_control[-1] if team_ball_control else 1)
                continue

            assigned_player = player_ball_assigner.assign_ball_to_player(player_track, ball_bbox)
            if assigned_player != -1:
                tracks["players"][frame_num][assigned_player]["has_ball"] = True
                team_ball_control.append(tracks["players"][frame_num][assigned_player]["team"])
            else:
                team_ball_control.append(team_ball_control[-1] if team_ball_control else 1)

        team_ball_control = np.array(team_ball_control)

        output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
        output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frame)
        output_video_frames = speed_and_distance_estimator.draw_speed_and_distance(output_video_frames, tracks)

        save_video(output_video_frames, str(self.config.output_video_path), frame_rate=self.config.video_frame_rate)

        del video_frames
        gc.collect()

        return self.config.output_video_path
