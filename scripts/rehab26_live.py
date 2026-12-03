"""Выделение и оценка целых приседаний из потока MediaPipe world-поз."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import takewhile
from typing import Any

import numpy as np

from rehab26_features import extract_signals
from rehab26_repetition_detector import RepetitionDetectorConfig


MAX_POSE_GAP_MS = 250
MAX_MISSING_FRAMES = 3
MIN_POSE_COVERAGE = 0.9
MAX_BUFFER_FRAMES = 2048


@dataclass(frozen=True)
class _Sample:
    timestamp_ms: float
    pose: np.ndarray
    knee_deg: float
    hip_ankle_distance: float
    torso_length: float
    observed: bool = True


@dataclass(frozen=True)
class _Stance:
    knee_deg: float
    hip_ankle_distance: float
    torso_length: float
    knee_return_range: float
    distance_return_range: float


@dataclass
class _Attempt:
    onset_ms: float
    active_start_ms: float
    bottom_ms: float
    peak_flexion: float = 0.0
    peak_compression: float = 0.0
    bottom_signal: float = float("-inf")
    return_ms: float | None = None


def _sample(timestamp_ms: float, pose: np.ndarray, *, observed: bool = True) -> _Sample:
    # У извлечения признаков контракт на последовательность, здесь берём
    # сигнал одного кадра. Масштаб корпуса для сегментации фиксируется в стойке.
    signals = extract_signals(np.stack((pose, pose)))[0]
    torso_length = float(np.linalg.norm((pose[11, :3] + pose[12, :3] - pose[23, :3] - pose[24, :3]) / 2))
    return _Sample(
        timestamp_ms,
        pose,
        float(np.rad2deg(np.mean(signals[:2]))),
        float(signals[6] * torso_length),
        torso_length,
        observed,
    )


class LiveSquatSession:
    """Независимая сессия камеры. Вход — world xyz и visibility, время в мс."""

    def __init__(
        self,
        classify: Callable[[np.ndarray], dict[str, Any]],
        config: RepetitionDetectorConfig | None = None,
    ) -> None:
        self.classify = classify
        self.config = config or RepetitionDetectorConfig()
        self.config.validate()
        self.status = "calibrating"
        self._number = 0
        self._timestamp: float | None = None
        self._last_observed: _Sample | None = None
        self._missing: list[float] = []
        self._samples: deque[_Sample] = deque(maxlen=MAX_BUFFER_FRAMES)
        self._stance: _Stance | None = None
        self._descent_ms: float | None = None
        self._attempt: _Attempt | None = None
        self._keep_ms = 1000 * (
            self.config.max_repetition_seconds + self.config.calibration_seconds
            + self.config.pre_roll_seconds + self.config.post_roll_seconds
            + self.config.smoothing_seconds + self.config.transition_seconds
        )

    def push(self, timestamp_ms: float, pose: np.ndarray | None) -> list[dict[str, Any]]:
        """Принять один кадр. Пропуски позы передаются как None."""
        timestamp_ms = float(timestamp_ms)
        if not np.isfinite(timestamp_ms) or timestamp_ms < 0:
            raise ValueError("invalid_timestamp")
        if self._timestamp is not None and timestamp_ms <= self._timestamp:
            raise ValueError("non_increasing_timestamp")

        sample = None
        if pose is not None:
            array = np.array(pose, dtype=np.float64, copy=True)
            if array.shape != (33, 4) or not np.isfinite(array).all():
                raise ValueError("invalid_world_pose")
            try:
                sample = _sample(timestamp_ms, array)
            except ValueError:
                # MediaPipe может вернуть вырожденный скелет в переходном кадре.
                pass

        self._timestamp = timestamp_ms
        events = []
        previous = self._last_observed
        if previous is not None and (
            timestamp_ms - previous.timestamp_ms > MAX_POSE_GAP_MS
            or (sample is None and len(self._missing) == MAX_MISSING_FRAMES)
        ):
            events.extend(self._interrupt("pose_gap_too_long"))
            previous = None

        if sample is None:
            if previous is None:
                self.status = "tracking_lost"
            else:
                self._missing.append(timestamp_ms)
            return events

        if previous is not None:
            for missing_ms in self._missing:
                ratio = (missing_ms - previous.timestamp_ms) / (timestamp_ms - previous.timestamp_ms)
                interpolated = (1 - ratio) * previous.pose + ratio * sample.pose
                try:
                    gap_sample = _sample(missing_ms, interpolated, observed=False)
                except ValueError:
                    events.extend(self._interrupt("invalid_repetition_geometry"))
                    break
                event = self._advance(gap_sample)
                if event is not None:
                    events.append(event)
        self._missing.clear()
        self._last_observed = sample
        event = self._advance(sample)
        if event is not None:
            events.append(event)
        return events

    def finish(self) -> list[dict[str, Any]]:
        """Завершить сессию и зафиксировать незаконченный повтор, если он начался."""
        return self._interrupt("incomplete_repetition")

    def _interrupt(self, reason: str) -> list[dict[str, Any]]:
        events = [self._event(reason=reason)] if self._attempt is not None else []
        self._reset_stance()
        self._last_observed = None
        self._missing.clear()
        return events

    def _reset_stance(self) -> None:
        self._stance = None
        self._descent_ms = None
        self._samples.clear()
        self.status = "calibrating"

    def _learn_stance(self, now_ms: float) -> None:
        calibration_ms = 1000 * self.config.calibration_seconds
        window = list(takewhile(
            lambda sample: sample.timestamp_ms > now_ms - calibration_ms,
            reversed(self._samples),
        ))
        if len(window) < 6 or self._samples[0].timestamp_ms > now_ms - calibration_ms:
            return
        if sum(sample.observed for sample in window) / len(window) < MIN_POSE_COVERAGE:
            return
        knees = [sample.knee_deg for sample in window]
        knee_deg = float(np.median(knees))
        torso_length = float(np.median([sample.torso_length for sample in window]))
        distances = [sample.hip_ankle_distance / torso_length for sample in window]
        knee_range = float(np.ptp(knees))
        distance_range = float(np.ptp(distances))
        if (
            knee_deg >= self.config.min_standing_knee_angle_deg
            and knee_range <= self.config.max_calibration_knee_range_deg
            and distance_range <= self.config.max_calibration_distance_range
        ):
            knee_threshold = self.config.end_knee_flexion_deg
            distance_threshold = self.config.end_compression
            self._stance = _Stance(
                knee_deg, float(np.median(distances)), torso_length,
                min(knee_threshold, max(knee_threshold / 4, knee_range)),
                min(distance_threshold, max(distance_threshold / 4, distance_range)),
            )
            self.status = "ready"

    def _advance(self, sample: _Sample) -> dict[str, Any] | None:
        config = self.config
        now = sample.timestamp_ms
        self._samples.append(sample)
        while self._samples[0].timestamp_ms < now - self._keep_ms:
            self._samples.popleft()
        stance = self._stance
        if stance is None:
            self.status = "calibrating"
            self._learn_stance(now)
            return None

        window = list(takewhile(
            lambda frame: frame.timestamp_ms >= now - 1000 * config.smoothing_seconds,
            reversed(self._samples),
        ))
        flexion = stance.knee_deg - float(np.mean([frame.knee_deg for frame in window]))
        compression = stance.hip_ankle_distance - float(np.mean([
            frame.hip_ankle_distance for frame in window
        ])) / stance.torso_length
        if self._attempt is None:
            if flexion >= config.start_knee_flexion_deg and compression >= config.start_compression:
                if self._descent_ms is None:
                    self._descent_ms = now
                elif now - self._descent_ms >= 1000 * config.transition_seconds:
                    onset = self._find_onset(stance, self._descent_ms)
                    self._attempt = _Attempt(onset, self._descent_ms, now)
                    self.status = "in_progress"
            else:
                self._descent_ms = None
                self._learn_stance(now)
            if self._attempt is None:
                return None

        attempt = self._attempt
        peak_signal = flexion / config.min_peak_knee_flexion_deg + compression / config.min_peak_compression
        if sample.observed and peak_signal > attempt.bottom_signal:
            attempt.bottom_signal = peak_signal
            # Сглаживание удерживает детектор стабильным, время низа берём
            # из сильнейшего реального кадра в окне сглаживания.
            bottom = max((frame for frame in window if frame.observed), key=lambda frame: (
                (stance.knee_deg - frame.knee_deg) / config.min_peak_knee_flexion_deg
                + (stance.hip_ankle_distance - frame.hip_ankle_distance / stance.torso_length)
                / config.min_peak_compression
            ))
            attempt.bottom_ms = bottom.timestamp_ms
        attempt.peak_flexion = max(attempt.peak_flexion, flexion)
        attempt.peak_compression = max(attempt.peak_compression, compression)

        if abs(flexion) > stance.knee_return_range or abs(compression) > stance.distance_return_range:
            attempt.return_ms = None
        elif not sample.observed:
            return None
        elif attempt.return_ms is None:
            attempt.return_ms = now
        elif now - attempt.return_ms >= 1000 * max(config.transition_seconds, config.post_roll_seconds):
            return self._complete(now)

        if now - attempt.active_start_ms > 1000 * (
            config.max_repetition_seconds + max(config.transition_seconds, config.post_roll_seconds)
        ):
            event = self._event(reason="too_long")
            self._reset_stance()
            return event
        return None

    def _find_onset(self, stance: _Stance, threshold_ms: float) -> float:
        # Возвращаемся по уже полученным кадрам до первых признаков спуска.
        earliest = threshold_ms - 1000 * self.config.calibration_seconds
        onset = threshold_ms
        for sample in reversed(self._samples):
            if sample.timestamp_ms > threshold_ms:
                continue
            if sample.timestamp_ms < earliest:
                break
            if (
                stance.hip_ankle_distance - sample.hip_ankle_distance / stance.torso_length
                < self.config.end_compression
                and stance.knee_deg - sample.knee_deg < self.config.end_knee_flexion_deg
            ):
                break
            onset = sample.timestamp_ms
        return onset

    def _complete(self, confirmed_ms: float) -> dict[str, Any]:
        config, attempt = self.config, self._attempt
        assert attempt is not None and attempt.return_ms is not None
        duration_ms = attempt.return_ms - attempt.active_start_ms
        if duration_ms < 1000 * config.min_repetition_seconds:
            return self._event(reason="too_short")
        if duration_ms > 1000 * config.max_repetition_seconds:
            return self._event(reason="too_long")
        if (
            attempt.peak_flexion < config.min_peak_knee_flexion_deg
            or attempt.peak_compression < config.min_peak_compression
        ):
            return self._event(reason="small_motion")
        start = attempt.onset_ms - 1000 * config.pre_roll_seconds
        end = attempt.return_ms + 1000 * config.post_roll_seconds
        clip = [sample for sample in self._samples if start <= sample.timestamp_ms <= end]
        if (
            len(clip) < 2 or clip[0].timestamp_ms > attempt.onset_ms
            or sum(sample.observed for sample in clip) / len(clip) < MIN_POSE_COVERAGE
        ):
            return self._event(reason="insufficient_pose_coverage")
        try:
            result = self.classify(np.stack([sample.pose for sample in clip]))
        except ValueError:
            return self._event(reason="invalid_repetition_geometry")
        return self._event(category=result["category"], confirmed_ms=confirmed_ms)

    def _event(
        self, *, reason: str | None = None, category: str | None = None,
        confirmed_ms: float | None = None,
    ) -> dict[str, Any]:
        attempt = self._attempt
        assert attempt is not None
        self._number += 1
        event: dict[str, Any] = {
            "number": self._number,
            "status": "evaluated" if reason is None else "unavailable",
            "onset_timestamp_ms": attempt.onset_ms,
            "bottom_timestamp_ms": attempt.bottom_ms,
        }
        if reason is None:
            event.update(
                category=category, return_timestamp_ms=attempt.return_ms,
                confirmed_timestamp_ms=confirmed_ms,
            )
        else:
            event["reason"] = reason
        self._attempt = None
        self._descent_ms = None
        self.status = "ready"
        return event
