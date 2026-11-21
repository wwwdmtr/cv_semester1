"""Проверки видеоконтракта без установки MediaPipe и OpenCV."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rehab26_video import (
    VideoPoseResult,
    interpolate_short_gaps,
    resolve_manual_bounds,
    world_landmarks_to_array,
)
import predict_rehab26_video as video_cli
from rehab26_repetition_detector import (
    DetectedRepetition,
    RepetitionDetectionResult,
    RepetitionDetectorConfig,
)


class FakeLandmark:
    def __init__(self, x, y, z, visibility):
        self.x, self.y, self.z, self.visibility = x, y, z, visibility


def valid_pose_sequence(n_frames=8):
    values = np.arange(n_frames * 33 * 4, dtype=float).reshape(n_frames, 33, 4)
    values[:, :, 3] = .9
    return values


def automatic_clip_fixture(root, poses):
    video = root / "clip.mp4"
    pose_model = root / "pose.task"
    classifier = root / "squat_geometry.joblib"
    output = root / "output"
    video.write_bytes(b"test-video")
    pose_model.write_bytes(b"test-pose-model")
    classifier.write_bytes(b"trusted-test-model")
    extracted = VideoPoseResult(
        poses=poses,
        detected=np.isfinite(poses).all(axis=(1, 2)),
        fps=20.0,
        width=640,
        height=480,
        frame_count=len(poses),
        mediapipe_version="test",
        opencv_version="test",
    )
    argv = [
        "predict_rehab26_video.py", str(video),
        "--pose-model", str(pose_model),
        "--model", str(classifier),
        "--output-dir", str(output),
        "--automatic-repetitions",
    ]
    return extracted, output, argv


def detection_fixture(repetition, rejected_candidates=()):
    return RepetitionDetectionResult(
        repetitions=(repetition,),
        rejected_candidates=rejected_candidates,
        baseline_knee_angle_deg=175.0,
        baseline_hip_to_ankle_distance=1.5,
        calibration_start_frame=1,
        calibration_frames=3,
        smoothing_frames=2,
        transition_frames=2,
        config=RepetitionDetectorConfig(),
    )


class Rehab26VideoTests(unittest.TestCase):
    def test_world_landmarks_keep_xyz_and_visibility(self):
        landmarks = [FakeLandmark(i, i + .1, i + .2, .8) for i in range(33)]
        array = world_landmarks_to_array(landmarks)
        self.assertEqual(array.shape, (33, 4))
        np.testing.assert_allclose(array[7], [7, 7.1, 7.2, .8])

    def test_wrong_landmark_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid_landmark_count"):
            world_landmarks_to_array([FakeLandmark(0, 0, 0, 1)] * 32)

    def test_frame_and_time_bounds_are_inclusive_and_validated(self):
        self.assertEqual(resolve_manual_bounds(100, 25, start_frame=10, end_frame=40), (10, 40))
        self.assertEqual(resolve_manual_bounds(100, 25, start_sec=.4, end_sec=1.64), (10, 40))
        self.assertIsNone(resolve_manual_bounds(100, 25))
        with self.assertRaisesRegex(ValueError, "mixed_bounds"):
            resolve_manual_bounds(100, 25, start_frame=1, end_frame=2, start_sec=0, end_sec=1)
        with self.assertRaisesRegex(ValueError, "invalid_bounds"):
            resolve_manual_bounds(100, 25, start_frame=20, end_frame=100)

    def test_short_internal_gap_is_interpolated_and_reported(self):
        poses = valid_pose_sequence()
        expected = poses[3].copy()
        poses[3] = np.nan
        repaired, report = interpolate_short_gaps(poses, max_gap_frames=1, min_detection_coverage=.8)
        np.testing.assert_allclose(repaired[3], expected)
        self.assertEqual(report["interpolated_frames"], 1)
        self.assertEqual(report["interpolated_gaps"][0]["length"], 1)

    def test_boundary_missing_long_gap_and_low_coverage_are_rejected(self):
        boundary = valid_pose_sequence()
        boundary[0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing_boundary_pose"):
            interpolate_short_gaps(boundary, min_detection_coverage=.8)

        long_gap = valid_pose_sequence(10)
        long_gap[3:6] = np.nan
        with self.assertRaisesRegex(ValueError, "pose_gap_too_long"):
            interpolate_short_gaps(long_gap, max_gap_frames=2, min_detection_coverage=.6)

        low_coverage = valid_pose_sequence(10)
        low_coverage[2:8] = np.nan
        with self.assertRaisesRegex(ValueError, "insufficient_pose_coverage"):
            interpolate_short_gaps(low_coverage, max_gap_frames=8, min_detection_coverage=.8)

    def test_missing_classifier_is_recorded_without_retraining(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "clip.mp4"
            pose_model = root / "pose.task"
            output = root / "output"
            video.write_bytes(b"test-video")
            pose_model.write_bytes(b"test-pose-model")
            extracted = VideoPoseResult(
                poses=valid_pose_sequence(6),
                detected=np.ones(6, dtype=bool),
                fps=30.0,
                width=640,
                height=480,
                frame_count=6,
                mediapipe_version="test",
                opencv_version="test",
            )
            argv = [
                "predict_rehab26_video.py", str(video),
                "--pose-model", str(pose_model),
                "--model", str(root / "missing.joblib"),
                "--output-dir", str(output),
                "--start-frame", "0", "--end-frame", "5",
            ]
            with patch.object(video_cli, "extract_world_poses", return_value=extracted), \
                    patch.object(sys, "argv", argv), \
                    self.assertRaisesRegex(FileNotFoundError, "Классификатор не найден"):
                video_cli.main()
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "classifier_missing")
            self.assertTrue((output / "repetition_world_poses.npy").is_file())
            self.assertIn("не переобучает", metadata["technical_rejection_reason"])

    def test_automatic_mode_saves_each_repetition_and_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            extracted, output, argv = automatic_clip_fixture(Path(folder), valid_pose_sequence(20))
            repetition = DetectedRepetition(
                start_frame=4,
                end_frame=14,
                bottom_frame=9,
                active_start_frame=5,
                return_frame=13,
                duration_seconds=.45,
                peak_knee_flexion_deg=55.0,
                peak_compression=.2,
            )
            detection = detection_fixture(repetition)
            predicted = {"predicted_class": 0, "category": "correct", "score": .8}
            with patch.object(video_cli, "extract_world_poses", return_value=extracted), \
                    patch.object(video_cli, "detect_repetitions", return_value=detection), \
                    patch.object(video_cli, "predict", return_value=predicted), \
                    patch.object(sys, "argv", argv):
                video_cli.main()
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(metadata["result"]["complete_repetitions"], 1)
            self.assertEqual(metadata["automatic_segmentation"]["baseline"], detection.to_dict()["baseline"])
            self.assertEqual(metadata["repetitions"][0]["result"]["category"], "correct")
            self.assertTrue((output / "repetition_001_world_poses.npy").is_file())
            self.assertTrue((output / "repetition_001_result.json").is_file())

    def test_automatic_mode_splits_pose_gaps_and_preserves_original_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            original = valid_pose_sequence(96)
            poses = original.copy()
            poses[:3] = poses[12] = poses[41:46] = poses[92:] = np.nan
            extracted, output, argv = automatic_clip_fixture(Path(folder), poses)
            argv += ["--max-gap-frames", "1", "--min-detection-coverage", "0.8"]
            repetition = DetectedRepetition(
                start_frame=4,
                end_frame=22,
                bottom_frame=12,
                active_start_frame=7,
                return_frame=18,
                duration_seconds=.6,
                peak_knee_flexion_deg=55.0,
                peak_compression=.2,
                onset_frame=5,
                standing_return_frame=19,
            )
            detections = [
                detection_fixture(repetition, ({
                    "reason": "incomplete_at_video_end",
                    "active_start_frame": 29,
                    "observed_until_frame": 37,
                },)),
                detection_fixture(repetition),
            ]
            predictions = [{"category": "correct"}, {"category": "knees_inward"}]
            with patch.object(video_cli, "extract_world_poses", return_value=extracted), \
                    patch.object(video_cli, "detect_repetitions", side_effect=detections) as detector, \
                    patch.object(video_cli, "predict", side_effect=predictions), \
                    patch.object(sys, "argv", argv):
                video_cli.main()

            first_block, second_block = [call.args[0] for call in detector.call_args_list]
            np.testing.assert_array_equal(first_block, original[3:41])
            np.testing.assert_array_equal(second_block, original[46:92])
            np.testing.assert_array_equal(np.load(output / "world_poses_raw.npy"), poses)
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "completed")
            segmentation = metadata["automatic_segmentation"]
            self.assertIsNone(segmentation["baseline"])
            self.assertEqual(metadata["result"], {"complete_repetitions": 2, "rejected_candidates": 1})
            self.assertEqual(segmentation["rejected_candidates"], [{
                "reason": "incomplete_at_pose_gap", "active_start_frame": 32, "observed_until_frame": 40,
            }])
            for number, start, end in [(1, 3, 40), (2, 46, 91)]:
                block, saved = segmentation["pose_blocks"][number - 1], metadata["repetitions"][number - 1]
                self.assertEqual((block["start_frame"], block["end_frame"]), (start, end))
                self.assertEqual(block["baseline"]["start_frame"], start + 1)
                self.assertEqual(block["status"], "processed")
                self.assertEqual(saved["number"], number)
                self.assertEqual(saved["bounds"], segmentation["repetitions"][number - 1])
                self.assertEqual(saved["bounds"], {
                    "start_frame": start + 4,
                    "end_frame": start + 22,
                    "bottom_frame": start + 12,
                    "active_start_frame": start + 7,
                    "return_frame": start + 18,
                    "onset_frame": start + 5,
                    "standing_return_frame": start + 19,
                    "duration_seconds": .6,
                    "peak_knee_flexion_deg": 55.0,
                    "peak_compression": .2,
                })
                np.testing.assert_array_equal(
                    np.load(output / f"repetition_{number:03d}_world_poses.npy"), original[start + 4:start + 23],
                )
                result = json.loads((output / f"repetition_{number:03d}_result.json").read_text(encoding="utf-8"))
                self.assertEqual(result, predictions[number - 1])
            quality = metadata["whole_video_pose_quality"]
            self.assertEqual(quality["detection_coverage"], 83 / 96)
            self.assertEqual(quality["interpolated_gaps"], [
                {"start_relative_frame": 12, "end_relative_frame": 12, "length": 1},
            ])
            self.assertEqual(quality["excluded_gaps"], [
                {"start_frame": 0, "end_frame": 2, "length": 3, "reason": "missing_boundary_pose"},
                {"start_frame": 41, "end_frame": 45, "length": 5, "reason": "pose_gap_too_long"},
                {"start_frame": 92, "end_frame": 95, "length": 4, "reason": "missing_boundary_pose"},
            ])

    def test_automatic_mode_records_skips_when_no_block_has_stance(self):
        with tempfile.TemporaryDirectory() as folder:
            poses = valid_pose_sequence(40)
            poses[:3] = poses[4:8] = np.nan
            extracted, output, argv = automatic_clip_fixture(Path(folder), poses)
            argv += ["--min-detection-coverage", "0.8"]
            with patch.object(video_cli, "extract_world_poses", return_value=extracted), \
                    patch.object(video_cli, "detect_repetitions", side_effect=ValueError(
                        "stable_stance_not_found: не найдена стойка"
                    )) as detector, \
                    patch.object(video_cli, "predict") as predict, \
                    patch.object(sys, "argv", argv), \
                    self.assertRaisesRegex(ValueError, "no_eligible_pose_blocks"):
                video_cli.main()
            detector.assert_called_once()
            predict.assert_not_called()
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "technical_rejection")
            self.assertEqual(metadata["whole_video_pose_quality"]["detected_frames"], 33)
            self.assertEqual([
                (block["start_frame"], block["end_frame"], block["status"], block["reason"])
                for block in metadata["automatic_segmentation"]["pose_blocks"]
            ], [(3, 3, "skipped", "video_too_short"), (8, 39, "skipped", "stable_stance_not_found")])

    def test_automatic_mode_keeps_whole_video_coverage_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            poses = valid_pose_sequence(40)
            poses[:10] = np.nan
            extracted, output, argv = automatic_clip_fixture(Path(folder), poses)
            with patch.object(video_cli, "extract_world_poses", return_value=extracted), \
                    patch.object(video_cli, "detect_repetitions") as detector, \
                    patch.object(sys, "argv", argv), \
                    self.assertRaisesRegex(ValueError, "insufficient_pose_coverage"):
                video_cli.main()
            detector.assert_not_called()
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "technical_rejection")
            self.assertEqual(metadata["whole_video_pose_quality"]["detection_coverage"], .75)
            self.assertEqual(metadata["whole_video_pose_quality"]["excluded_gaps"][0]["end_frame"], 9)


if __name__ == "__main__":
    unittest.main()
