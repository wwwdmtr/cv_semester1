"""Проверки завершения, счёта и восстановления после потери позы."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rehab26_features import extract_signals
from rehab26_live import LiveSquatSession
from test_rehab26_repetition_detector import knee_angles_for_repetition, poses_from_knee_angles


class LiveSquatSessionTests(unittest.TestCase):
    def setUp(self):
        self.clips = []
        self.session = LiveSquatSession(self._classify)
        self.time_ms = 0.0
        self.sample_number = 0

    def _classify(self, clip):
        self.clips.append(clip)
        knee_deg = np.rad2deg(extract_signals(clip)[:, 0]).min()
        return {"category": "correct" if knee_deg < 125 else "shallow_squat"}

    def _push(self, pose):
        # Нерегулярный интервал между наблюдениями камеры.
        self.time_ms += (43, 61, 47, 53)[self.sample_number % 4]
        self.sample_number += 1
        return self.session.push(self.time_ms, pose)

    def _feed(self, angles, *, missing=()):
        poses = poses_from_knee_angles(np.deg2rad(angles))
        events = []
        for index, pose in enumerate(poses):
            events.extend(self._push(None if index in missing else pose))
        return events

    def test_waits_for_return_and_evaluates_full_and_shallow_once(self):
        self.assertEqual(self._feed(np.full(30, 95.0)), [])
        self.assertEqual(self.session.status, "calibrating")
        self.assertEqual(self._feed(np.full(24, 175.0)), [])
        self.assertEqual(self.session.status, "ready")

        # Камера видит спуск и паузу внизу, но полного повтора ещё нет.
        descent = np.linspace(175, 105, 16)
        self.assertEqual(self._feed(np.r_[descent, np.full(10, 105)]), [])
        self.assertEqual(self.session.status, "in_progress")
        self.assertEqual(self.clips, [])

        events = self._feed(np.r_[descent[-2::-1], np.full(20, 175)])
        events += self._feed(np.r_[knee_angles_for_repetition(140), np.full(25, 175)])
        self.assertEqual([event["number"] for event in events], [1, 2])
        self.assertEqual([event["status"] for event in events], ["evaluated"] * 2)
        self.assertEqual([event["category"] for event in events], ["correct", "shallow_squat"])
        for event, clip in zip(events, self.clips):
            self.assertLess(event["onset_timestamp_ms"], event["bottom_timestamp_ms"])
            self.assertLess(event["bottom_timestamp_ms"], event["return_timestamp_ms"])
            self.assertGreaterEqual(event["confirmed_timestamp_ms"] - event["return_timestamp_ms"], 150)
            self.assertEqual(clip.shape[1:], (33, 4))
            knee = np.rad2deg(extract_signals(clip)[:, 0])
            self.assertGreater(knee[0], 165)
            self.assertGreater(knee[-1], 165)
        self.assertEqual(len(self.clips), 2)
        self.assertEqual(self.session.finish(), [])

    def test_short_internal_gap_keeps_full_repeat(self):
        motion = knee_angles_for_repetition(110)
        events = self._feed(np.r_[np.full(24, 175), motion, np.full(24, 175)], missing=(36, 37))
        self.assertEqual([event["status"] for event in events], ["evaluated"])
        self.assertEqual(len(self.clips), 1)
        self.assertTrue(np.isfinite(self.clips[0]).all())

    def test_long_loss_marks_attempt_once_then_recalibrates(self):
        self._feed(np.r_[np.full(24, 175), np.linspace(175, 100, 18)])
        self.assertEqual(self.session.status, "in_progress")
        events = [event for _ in range(10) for event in self._push(None)]
        self.assertEqual([event["reason"] for event in events], ["pose_gap_too_long"])
        self.assertEqual(self.session.status, "tracking_lost")
        self.assertEqual(self.clips, [])
        events += self._feed(np.r_[np.full(24, 175), knee_angles_for_repetition(110), np.full(18, 175)])
        self.assertEqual([event["number"] for event in events], [1, 2])
        self.assertEqual([event["status"] for event in events], ["unavailable", "evaluated"])
        self.assertEqual(len(self.clips), 1)

    def test_end_without_return_emits_no_category(self):
        self._feed(np.r_[np.full(24, 175), np.linspace(175, 105, 18)])
        events = self.session.finish()
        self.assertEqual([event["reason"] for event in events], ["incomplete_repetition"])
        self.assertEqual(self.session.finish(), [])
        self.assertEqual(self.clips, [])

    def test_rejects_bad_inputs_without_advancing_timestamp(self):
        stand = poses_from_knee_angles(np.deg2rad([175]))[0]
        self.session.push(100, stand)
        with self.assertRaisesRegex(ValueError, "non_increasing_timestamp"):
            self.session.push(100, stand)
        with self.assertRaisesRegex(ValueError, "invalid_world_pose"):
            self.session.push(200, stand[:, :3])
        self.assertEqual(self.session.push(150, stand), [])


if __name__ == "__main__":
    unittest.main()
