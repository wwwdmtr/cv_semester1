"""RGB-видео → MediaPipe world-позы → полные повторы → REHAB26-модель."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from predict_rehab26 import predict
from rehab26_repetition_detector import (
    RepetitionDetectionResult,
    RepetitionDetectorConfig,
    detect_repetitions,
)
from rehab26_video import (
    VIDEO_INPUT_CONTRACT,
    extract_world_poses,
    file_sha256,
    interpolate_short_gaps,
    prepare_automatic_pose_blocks,
    resolve_manual_bounds,
)


DEFAULT_CLASSIFIER = Path("models/rehab26_baseline/squat_geometry.joblib")
DEFAULT_POSE_MODEL = Path("models/mediapipe/pose_landmarker_full.task")
UNUSABLE_POSE_BLOCK_REASONS = {
    "video_too_short",
    "stable_stance_not_found",
    "unstable_calibration_knee",
    "unstable_calibration_distance",
    "degenerate_torso",
    "degenerate_relevant_limb",
}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _require_classifier(model_path: Path, metadata: dict, **details) -> None:
    if model_path.is_file():
        return
    error = FileNotFoundError(
        f"Классификатор не найден: {model_path}. Передайте доверенный squat_geometry.joblib; "
        "код не переобучает и не восстанавливает веса автоматически."
    )
    metadata.update({
        "status": "classifier_missing",
        "technical_rejection_reason": str(error),
        **details,
    })
    raise error


def _offset_frame_indices(record: dict, frame_offset: int) -> dict:
    return {
        key: int(value) + frame_offset
        if key.endswith("_frame") and isinstance(value, (int, np.integer))
        else value
        for key, value in record.items()
    }


def _predict_automatic_repetitions(
    poses: np.ndarray,
    fps: float,
    model_path: Path,
    output_dir: Path,
    *,
    frame_offset: int = 0,
    first_number: int = 1,
    detection: RepetitionDetectionResult | None = None,
) -> tuple[dict, list[dict]]:
    if detection is None:
        detection = detect_repetitions(
            poses, fps, RepetitionDetectorConfig(), search_stable_stance=True
        )
    summary = detection.to_dict()
    summary["baseline"] = _offset_frame_indices(summary["baseline"], frame_offset)
    for key in ("repetitions", "rejected_candidates"):
        summary[key] = [_offset_frame_indices(item, frame_offset) for item in summary[key]]
    predictions = []
    for number, (repetition, bounds) in enumerate(
        zip(detection.repetitions, summary["repetitions"]), start=first_number
    ):
        selected = poses[repetition.start_frame:repetition.end_frame + 1]
        pose_path = output_dir / f"repetition_{number:03d}_world_poses.npy"
        result_path = output_dir / f"repetition_{number:03d}_result.json"
        np.save(pose_path, selected, allow_pickle=False)
        result = predict(model_path, selected)
        _write_json(result_path, result)
        predictions.append({
            "number": number,
            "bounds": bounds,
            "poses": str(pose_path),
            "result_file": str(result_path),
            "result": result,
        })
    return summary, predictions


def _predict_automatic_pose_blocks(
    blocks: list[tuple[int, np.ndarray]],
    frame_count: int,
    fps: float,
    model_path: Path,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    segmentation = {
        "repetitions": [],
        "rejected_candidates": [],
        "baseline": None,
        "pose_blocks": [],
    }
    predictions = []
    processed = 0
    config = RepetitionDetectorConfig()
    for start, poses in blocks:
        end = start + len(poses) - 1
        block = {"start_frame": start, "end_frame": end}
        segmentation["pose_blocks"].append(block)
        try:
            if len(poses) < 2:
                raise ValueError("video_too_short: недостаточно кадров для поиска стойки")
            detection = detect_repetitions(poses, fps, config, search_stable_stance=True)
        except ValueError as error:
            reason = str(error).split(":", 1)[0]
            if reason not in UNUSABLE_POSE_BLOCK_REASONS:
                raise
            block.update(status="skipped", reason=reason, detail=str(error))
            continue
        summary, block_predictions = _predict_automatic_repetitions(
            poses, fps, model_path, output_dir,
            frame_offset=start, first_number=len(predictions) + 1, detection=detection,
        )
        rejected = summary["rejected_candidates"]
        if end < frame_count - 1:
            for candidate in rejected:
                if candidate["reason"] == "incomplete_at_video_end":
                    candidate["reason"] = "incomplete_at_pose_gap"
        block.update(
            status="processed",
            baseline=summary["baseline"],
            complete_repetitions=len(block_predictions),
            rejected_candidates=len(rejected),
        )
        processed += 1
        if processed == 1:
            for key in ("baseline", "smoothing_frames", "transition_frames", "config"):
                segmentation[key] = summary[key]
        else:
            segmentation["baseline"] = None
        segmentation["repetitions"].extend(summary["repetitions"])
        segmentation["rejected_candidates"].extend(rejected)
        predictions.extend(block_predictions)
    return segmentation, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="RGB-видео с одним человеком и полным телом в кадре")
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL,
                        help="официальный MediaPipe pose_landmarker_full.task")
    parser.add_argument("--model", type=Path, default=DEFAULT_CLASSIFIER,
                        help="доверенный bundle основной REHAB26-модели")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="по умолчанию data/processed/own_squats/<имя видео>")
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int, help="включительная граница")
    parser.add_argument("--start-sec", type=float)
    parser.add_argument("--end-sec", type=float, help="граница времени справа")
    parser.add_argument("--automatic-repetitions", action="store_true",
                        help="автоматически найти и оценить все завершённые приседания")
    parser.add_argument("--max-gap-frames", type=int, default=3)
    parser.add_argument("--min-detection-coverage", type=float, default=0.9)
    args = parser.parse_args()

    output_dir = args.output_dir or Path("data/processed/own_squats") / args.video.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    extracted = extract_world_poses(args.video, args.pose_model)
    raw_path = output_dir / "world_poses_raw.npy"
    np.save(raw_path, extracted.poses, allow_pickle=False)
    bounds = resolve_manual_bounds(
        extracted.frame_count,
        extracted.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
    )
    if args.automatic_repetitions and bounds is not None:
        raise ValueError(
            "mixed_segmentation_modes: автоматический режим нельзя смешивать с ручными границами"
        )
    metadata = {
        "status": (
            "processing_automatic_repetitions" if args.automatic_repetitions
            else "poses_extracted" if bounds is None
            else "processing_manual_repetition"
        ),
        "input_contract": VIDEO_INPUT_CONTRACT,
        "video": {
            "path": str(args.video),
            "sha256": file_sha256(args.video),
            "fps": extracted.fps,
            "frame_count": extracted.frame_count,
            "width": extracted.width,
            "height": extracted.height,
        },
        "pose_landmarker": {
            "path": str(args.pose_model),
            "sha256": file_sha256(args.pose_model),
            "mediapipe_version": extracted.mediapipe_version,
            "opencv_version": extracted.opencv_version,
            "num_poses": 1,
            "running_mode": "VIDEO",
        },
        "whole_video_pose_coverage": float(extracted.detected.mean()),
        "raw_poses": str(raw_path),
        "manual_bounds": None,
        "automatic_segmentation": None,
        "repetitions": [],
        "result": None,
        "limitations": [
            "Это development-проверка, а не оценка качества на независимом test.",
            "Автоматические границы являются development-версией и требуют сравнения с ручной разметкой.",
            "Классификатор проверяет только две категории ошибок из REHAB26.",
            "Score классификатора не является откалиброванной вероятностью правильности.",
        ],
    }

    if args.automatic_repetitions:
        try:
            blocks, quality = prepare_automatic_pose_blocks(
                extracted.poses,
                max_gap_frames=args.max_gap_frames,
                min_detection_coverage=args.min_detection_coverage,
            )
            metadata["whole_video_pose_quality"] = quality
            coverage = quality["detection_coverage"]
            if coverage < args.min_detection_coverage:
                raise ValueError(
                    f"insufficient_pose_coverage: {coverage:.3f} < {args.min_detection_coverage:.3f}"
                )
            _require_classifier(args.model, metadata)
            segmentation, repetitions = _predict_automatic_pose_blocks(
                blocks,
                extracted.frame_count,
                extracted.fps,
                args.model,
                output_dir,
            )
            metadata["automatic_segmentation"] = segmentation
            if all(block["status"] == "skipped" for block in segmentation["pose_blocks"]):
                reasons = ", ".join(sorted({block["reason"] for block in segmentation["pose_blocks"]}))
                raise ValueError(f"no_eligible_pose_blocks: нет пригодного участка ({reasons})")
        except (ValueError, FileNotFoundError) as error:
            if metadata["status"] != "classifier_missing":
                metadata.update({
                    "status": "technical_rejection",
                    "technical_rejection_reason": str(error),
                })
            _write_json(output_dir / "metadata.json", metadata)
            raise
        metadata.update({
            "status": "completed" if repetitions else "no_complete_repetitions",
            "classifier": {"path": str(args.model), "sha256": file_sha256(args.model)},
            "repetitions": repetitions,
            "result": {
                "complete_repetitions": len(repetitions),
                "rejected_candidates": len(segmentation["rejected_candidates"]),
            },
        })
        _write_json(output_dir / "metadata.json", metadata)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return

    if bounds is None:
        metadata["next_step"] = (
            "Повторите команду с --start-frame/--end-frame или --start-sec/--end-sec, "
            "чтобы оценить один полный повтор."
        )
        _write_json(output_dir / "metadata.json", metadata)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return

    start, end = bounds
    selected = extracted.poses[start:end + 1]
    metadata["manual_bounds"] = {
        "start_frame_inclusive": start,
        "end_frame_inclusive": end,
        "start_sec": start / extracted.fps,
        "end_sec_exclusive": (end + 1) / extracted.fps,
    }
    try:
        repaired, quality = interpolate_short_gaps(
            selected,
            max_gap_frames=args.max_gap_frames,
            min_detection_coverage=args.min_detection_coverage,
        )
    except ValueError as error:
        metadata.update({"status": "technical_rejection", "technical_rejection_reason": str(error)})
        _write_json(output_dir / "metadata.json", metadata)
        raise
    repetition_path = output_dir / "repetition_world_poses.npy"
    np.save(repetition_path, repaired, allow_pickle=False)
    try:
        _require_classifier(
            args.model,
            metadata,
            selected_pose_quality=quality,
            repetition_poses=str(repetition_path),
        )
    except FileNotFoundError:
        _write_json(output_dir / "metadata.json", metadata)
        raise
    prediction = predict(args.model, repaired)
    result_path = output_dir / "result.json"
    _write_json(result_path, prediction)
    metadata.update({
        "status": "completed",
        "selected_pose_quality": quality,
        "repetition_poses": str(repetition_path),
        "classifier": {"path": str(args.model), "sha256": file_sha256(args.model)},
        "result": prediction,
        "result_file": str(result_path),
    })
    _write_json(output_dir / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
