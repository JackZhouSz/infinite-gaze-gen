"""Evaluate DHF1K predictions in the shared post-history window.

The first saved prediction is compared with GT frame 90 for every model.
UNet and simulated-raw files use their prefix; DiffEye is evenly downsampled
across its entire saved trajectory. All models use the same GT window.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:  # Supports both `python eval/run_baseline_metrics.py` and package imports.
    from .trajectory_metrics import (
        _score_pair,
        align_trajectory_prefixes,
        accumulate_pairwise_comparisons,
        load_prediction_csv,
        select_trajectory_metrics,
    )
except ImportError:
    from trajectory_metrics import (
        _score_pair,
        align_trajectory_prefixes,
        accumulate_pairwise_comparisons,
        load_prediction_csv,
        select_trajectory_metrics,
    )


GT_HISTORY_POINTS = 90
FRAME_RATE = 30
MODEL_KINDS = {"unet", "simulated_raw", "diffeye"}


def parse_model(value: str) -> tuple[str, str, Path]:
    try:
        name, kind, raw_path = value.split("|", 2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--model must be NAME|KIND|PATH") from exc
    if not name:
        raise argparse.ArgumentTypeError("Model name cannot be empty")
    if kind not in MODEL_KINDS:
        raise argparse.ArgumentTypeError(f"Unknown model kind {kind!r}; choose from {sorted(MODEL_KINDS)}")
    return name, kind, Path(raw_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        type=parse_model,
        required=True,
        metavar="NAME|KIND|PATH",
        help="Repeat once per model to evaluate.",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=Path,
        required=True,
        help="DHF1K gaze directory containing Pxx/Pxx_Trail###.txt.",
    )
    parser.add_argument("--dataset", choices=["dhf1k"], default="dhf1k")
    parser.add_argument(
        "--dhf1k-video-root",
        type=Path,
        default=None,
        help="Directory containing numbered DHF1K videos.",
    )
    parser.add_argument(
        "--dhf1k-metadata-root",
        type=Path,
        default=None,
        help="Directory with <video>/metadata.json containing video_size and video_frames_total; can replace --dhf1k-video-root.",
    )
    parser.add_argument(
        "--dhf1k-video-id",
        type=int,
        help="Evaluate a single numbered DHF1K video.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--evaluation-seconds",
        type=float,
        default=None,
        help=(
            "Optional prefix duration after the 90-frame history. For example, "
            "--evaluation-seconds 3 evaluates the first 90 frames. Omit to "
            "use the dataset's standard full window."
        ),
    )
    parser.add_argument(
        "--dhf1k-common-window-root", type=Path, required=True,
        help=("Align all models to the per-video frame-90 prediction windows in this "
              "ours baseline directory. Prediction row 0 is compared with GT frame 90; "
              "DiffEye is evenly downsampled across its full saved trajectory."),
    )
    parser.add_argument(
        "--clip-predictions-to-frame",
        action="store_true",
        help="Clamp prediction x/y coordinates to the current video's pixel bounds before scoring.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        metavar="METRIC",
        help="Subset of: dtw, discrete_frechet, levenshtein, temporal_correlation.",
    )
    return parser.parse_args()


def prediction_paths(root: Path, kind: str) -> list[Path]:
    if kind == "unet":
        return sorted(root.rglob("scanpath.csv"))
    if kind == "simulated_raw":
        return sorted(root.rglob("*_simraw.csv"))
    paths = sorted(
        path
        for path in root.rglob("prediction_*.csv")
        if "simulated_raw" not in path.parts and "GT" not in path.parts and not path.name.endswith("_simraw.csv")
    )
    # Some autoregressive exports use pred_*/scanpath.csv.
    if not paths:
        paths = sorted(root.rglob("scanpath.csv"))
    return paths


def prediction_identifier(path: Path) -> str:
    """Identify a prediction without recording its filesystem path."""
    if path.stem in ("scanpath", "scanpath_simraw"):
        parent = path.parent.parent if path.parent.name == "simulated_raw" else path.parent
        return parent.name
    return path.stem


def resolve_dhf1k_video_id(prediction_path: Path, root: Path, video_ids: set[int]) -> int:
    """Return the numbered DHF1K stimulus directory encoded in a prediction path."""
    for part in reversed(prediction_path.relative_to(root).parts):
        match = re.fullmatch(r"0*(\d+)", part)
        if match and int(match.group(1)) in video_ids:
            return int(match.group(1))
    raise ValueError("could not map output path to a numbered DHF1K video")


def _dhf1k_video_index(video_root: Path) -> dict[int, Path]:
    video_paths = [path for path in video_root.iterdir() if path.is_file()]
    index: dict[int, Path] = {}
    for path in video_paths:
        match = re.fullmatch(r"0*(\d+)", path.stem)
        if match:
            index[int(match.group(1))] = path
    if not index:
        raise FileNotFoundError(f"No numbered video files found under {video_root}")
    return index


def _dhf1k_metadata_index(metadata_root: Path) -> dict[int, tuple[int, int, int]]:
    index = {}
    for path in sorted(metadata_root.glob("*/metadata.json")):
        if not path.parent.name.isdigit():
            continue
        video_id = int(path.parent.name)
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            width, height = (int(x) for x in data["video_size"])
            frames = int(data["video_frames_total"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid DHF1K video metadata in {path}") from exc
        if min(width, height, frames) <= 0:
            raise ValueError(f"Invalid DHF1K video metadata in {path}")
        if video_id in index:
            raise ValueError(f"Duplicate metadata for video {video_id:03d} under {metadata_root}")
        index[video_id] = (width, height, frames)
    if not index:
        raise FileNotFoundError(f"No numbered DHF1K video metadata found under {metadata_root}")
    return index


def _dhf1k_gaze_paths(gaze_root: Path, video_id: int) -> list[Path]:
    pattern = re.compile(rf"^P\d+_Trail0*{video_id}\.txt$", re.IGNORECASE)
    return sorted(path for path in gaze_root.glob("P*/*.txt") if pattern.match(path.name))


def _video_metadata(path: Path) -> tuple[int, int, int]:
    """Read video geometry, using OpenCV if ffprobe is unavailable."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
        width, height, frames = (int(value) for value in output.splitlines()[0].split(","))
    except (FileNotFoundError, IndexError, OSError, ValueError, subprocess.CalledProcessError):
        import cv2

        capture = cv2.VideoCapture(str(path))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
    if width <= 0 or height <= 0 or frames <= 0:
        raise ValueError(f"invalid video metadata for {path}: {width}x{height}, {frames} frames")
    return width, height, frames


def load_dhf1k_ground_truth(
    path: Path,
    movie_width: int,
    movie_height: int,
    max_samples: int,
    history_points: int,
    video_frames: int,
    screen_width: int = 1440,
    screen_height: int = 900,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a DHF1K participant file as frame-aligned gaze in movie pixels.

    DHF1K records high-rate screen gaze.  This applies the dataset's standard
    letterbox transform, keeps fixation samples, and averages samples within
    each raw 30 FPS frame.  It then follows DIEM's evaluator contract: skip the
    90-frame history and return valid evaluation points plus their raw-frame mask.
    """
    frame = pd.read_csv(path, sep="\t", usecols=[0, 5, 6, 7])
    if frame.empty:
        raise ValueError(f"{path} contains no gaze rows")
    values = frame.to_numpy()
    time_us = pd.to_numeric(values[:, 0], errors="coerce").astype(float)
    x_screen = pd.to_numeric(values[:, 1], errors="coerce").astype(float)
    y_screen = pd.to_numeric(values[:, 2], errors="coerce").astype(float)
    events = np.asarray([str(value).strip().upper()[:1] for value in values[:, 3]])
    finite = np.isfinite(time_us) & np.isfinite(x_screen) & np.isfinite(y_screen)
    if not finite.any():
        raise ValueError(f"{path} contains no finite gaze samples")
    time_us = time_us[finite] - time_us[finite][0]
    x_screen = x_screen[finite]
    y_screen = y_screen[finite]
    events = events[finite]
    frame_position = 30.0 * time_us / 1_000_000.0
    frame_index = np.floor(frame_position).astype(int)
    scale = float(movie_width) / float(screen_width)
    y_offset = (float(screen_height) - float(movie_height) / scale) / 2.0
    points = np.column_stack((scale * x_screen, scale * (y_screen - y_offset)))
    valid = (
        (frame_position > 0)
        & ((frame_position - np.floor(frame_position)) > 0)
        & (events == "F")
        & (frame_index >= 0)
        & (frame_index < video_frames)
        & (points[:, 0] >= 0)
        & (points[:, 0] < movie_width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < movie_height)
    )
    frame_index, points = frame_index[valid], points[valid]
    window_start = int(history_points)
    window_end = min(int(video_frames), window_start + int(max_samples))
    if window_end - window_start < 2:
        raise ValueError(f"{path} has fewer than two evaluation frames")
    raw_points = np.full((window_end - window_start, 2), np.nan, dtype=np.float64)
    for index in np.unique(frame_index):
        if window_start <= index < window_end:
            raw_points[index - window_start] = np.mean(points[frame_index == index], axis=0)
    raw_valid = np.isfinite(raw_points).all(axis=1)
    result = raw_points[raw_valid]
    if len(result) < 2:
        raise ValueError(f"{path} has fewer than two valid gaze frames after the history segment")
    return result, raw_valid


def aligned_dhf1k_prediction(points: np.ndarray, kind: str, start: int, end: int, video_frames: int) -> np.ndarray:
    """Map prediction position zero to GT frame 90 for the shared window."""
    if not (0 <= start < end <= video_frames):
        raise ValueError(f"Invalid video-frame window [{start}, {end}) for {video_frames} frames")
    if kind in ("unet", "simulated_raw"):
        selected = points[:end - start]
    elif kind == "diffeye":
        if len(points) < end - start:
            raise ValueError(f"DiffEye prediction has only {len(points)} points for [{start}, {end})")
        indices = np.linspace(0, len(points) - 1, end - start).round().astype(int)
        selected = points[indices]
    else:
        raise ValueError(f"Unsupported model kind {kind!r}")
    if len(selected) != end - start:
        raise ValueError(f"Prediction has only {len(selected)} points for [{start}, {end})")
    return selected


def dhf1k_common_windows(root: Path) -> dict[int, tuple[int, int]]:
    """Infer each shared frame-90 window from the generated trajectory steps."""
    result = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir() and path.name.isdigit()):
        video_id = int(folder.name)
        if video_id in result:
            raise ValueError(f"Duplicate video ID in {root}: {video_id:03d}")
        paths = sorted(folder.glob("pred_*/scanpath.csv"))
        if len(paths) != 10:
            raise ValueError(f"Expected 10 trajectories for {folder}, found {len(paths)}")
        expected_steps = None
        for path in paths:
            steps = pd.read_csv(path, usecols=["step"])["step"].to_numpy()
            if len(steps) < 2 or not np.array_equal(steps, np.arange(GT_HISTORY_POINTS, GT_HISTORY_POINTS + len(steps))):
                raise ValueError(f"Trajectory does not contain consecutive steps from frame 90: {path}")
            if expected_steps is None:
                expected_steps = steps
            elif not np.array_equal(steps, expected_steps):
                raise ValueError(f"Trajectories have different frame windows for {folder}")
        result[video_id] = (GT_HISTORY_POINTS, GT_HISTORY_POINTS + len(expected_steps))
    if not result:
        raise ValueError(f"No numbered GT-history trajectories found under {root}")
    return result


def clip_prediction_to_frame(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clamp generated coordinates to the valid zero-indexed video frame."""
    clipped = np.asarray(points, dtype=np.float64).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(width - 1))
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(height - 1))
    return clipped


def save_equal_video_summary(per_gt: pd.DataFrame, output_dir: Path, metrics: dict) -> pd.DataFrame:
    """Average participant summaries within each video, then average videos."""
    video_rows: list[dict[str, object]] = []
    for (model, video), group in per_gt.groupby(["model", "video"], sort=True):
        item: dict[str, object] = {
            "model": model,
            "video": video,
            "num_gt_paths": len(group),
        }
        for metric in metrics:
            item[f"{metric}_mean"] = float(group[f"{metric}_mean"].mean())
            item[f"{metric}_best"] = float(group[f"{metric}_best"].mean())
        video_rows.append(item)
    per_video = pd.DataFrame(video_rows)
    per_video.to_csv(output_dir / "per_video_best_mean.csv", index=False)

    final_rows: list[dict[str, object]] = []
    for model, group in per_video.groupby("model", sort=True):
        for metric, (_, direction) in metrics.items():
            final_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "direction": direction,
                    "aggregation": "per_video",
                    "mean_score": float(group[f"{metric}_mean"].mean()),
                    "best_score": float(group[f"{metric}_best"].mean()),
                    "num_videos": int(len(group)),
                }
            )
    final = pd.DataFrame(final_rows)
    final.to_csv(output_dir / "final_metrics.csv", index=False)
    (output_dir / "final_metrics.json").write_text(
        json.dumps(final.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    return final


def main() -> None:
    args = parse_args()
    gt_root = args.ground_truth_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = select_trajectory_metrics(args.metrics)
    if args.evaluation_seconds is not None and args.evaluation_seconds <= 0:
        raise ValueError("--evaluation-seconds must be positive")
    requested_points = (
        round(float(args.evaluation_seconds) * FRAME_RATE)
        if args.evaluation_seconds is not None
        else None
    )
    if requested_points is not None and requested_points < 2:
        raise ValueError("--evaluation-seconds must produce at least two frames")
    if (args.dhf1k_video_root is None) == (args.dhf1k_metadata_root is None):
        raise ValueError("Provide exactly one of --dhf1k-video-root or --dhf1k-metadata-root")
    dhf_video_paths = _dhf1k_video_index(args.dhf1k_video_root.expanduser().resolve()) if args.dhf1k_video_root else {}
    dhf_metadata = _dhf1k_metadata_index(args.dhf1k_metadata_root.expanduser().resolve()) if args.dhf1k_metadata_root else {}
    if args.dhf1k_video_id is not None and args.dhf1k_video_id not in (dhf_metadata or dhf_video_paths):
        raise ValueError(f"No video metadata found for DHF1K video {args.dhf1k_video_id:03d}")

    common_windows = dhf1k_common_windows(args.dhf1k_common_window_root.expanduser().resolve())
    common_metadata = {}
    if args.dhf1k_video_id is not None:
        if args.dhf1k_video_id not in common_windows:
            raise ValueError(f"No common window for video {args.dhf1k_video_id:03d}")
        common_windows = {args.dhf1k_video_id: common_windows[args.dhf1k_video_id]}
    for video_id, (start, end) in common_windows.items():
        if video_id not in (dhf_metadata or dhf_video_paths):
            raise ValueError(f"No video metadata for {video_id:03d}")
        common_metadata[video_id] = dhf_metadata[video_id] if dhf_metadata else _video_metadata(dhf_video_paths[video_id])
        if end > common_metadata[video_id][2]:
            raise ValueError(f"Common window exceeds video {video_id:03d}")
    # Fail before scoring if a model is missing predictions or cannot cover
    # the shared windows; silent truncation would invalidate comparisons.
    for model_name, kind, raw_root in args.model:
        root = raw_root.expanduser().resolve()
        counts = Counter()
        for prediction_path in prediction_paths(root, kind):
            try:
                video_id = resolve_dhf1k_video_id(prediction_path, root, set(dhf_metadata or dhf_video_paths))
            except ValueError:
                continue
            if video_id not in common_windows:
                continue
            start, end = common_windows[video_id]
            if requested_points is not None:
                end = min(end, start + requested_points)
            points = load_prediction_csv(prediction_path)
            aligned_dhf1k_prediction(points, kind, start, end, common_metadata[video_id][2])
            if kind == "unet":
                steps = pd.read_csv(prediction_path, usecols=["step"])["step"].to_numpy()
                if len(steps) < end - start or not np.array_equal(steps[:end-start], np.arange(start, end)):
                    raise ValueError(f"UNet frame indices do not match [{start}, {end}): {prediction_path}")
            counts[video_id] += 1
        for video_id in common_windows:
            if counts[video_id] != 10:
                raise ValueError(f"{model_name} video {video_id:03d} has {counts[video_id]} predictions; expected 10")

    rows: list[dict[str, object]] = []
    skipped: list[str] = []
    invalid_gt_traces = 0
    gt_cache = {}
    for model_name, kind, raw_root in args.model:
        root = raw_root.expanduser().resolve()
        gt_history_points = GT_HISTORY_POINTS
        paths = prediction_paths(root, kind)
        if not paths:
            raise FileNotFoundError(f"No {kind} prediction files found under {root}")
        for prediction_path in tqdm(paths, desc=f"{model_name}: {kind}", unit="prediction"):
            try:
                video_id = resolve_dhf1k_video_id(prediction_path, root, set(dhf_metadata or dhf_video_paths))
                if video_id not in common_windows:
                    continue
                video = f"{video_id:03d}"
                width, height, video_frames = common_metadata[video_id]
                start, end = common_windows[video_id]
                if requested_points is not None:
                    end = min(end, start + requested_points)
                target_points = end - start
                gt_paths = _dhf1k_gaze_paths(gt_root, video_id)
                if not gt_paths:
                    raise FileNotFoundError(f"No DHF1K gaze files for video {video}")
                prediction = aligned_dhf1k_prediction(load_prediction_csv(prediction_path), kind, start, end, video_frames)
                if args.clip_predictions_to_frame:
                    prediction = clip_prediction_to_frame(prediction, width, height)
                for gt_path in gt_paths:
                    cache_key = (gt_path, width, height, target_points, video_frames)
                    cached = gt_cache.get(cache_key)
                    if cached is False:
                        invalid_gt_traces += 1
                        continue
                    try:
                        if cached is not None:
                            gt, valid_mask = cached
                        else:
                            gt, valid_mask = load_dhf1k_ground_truth(
                                gt_path,
                                width,
                                height,
                                max_samples=target_points,
                                history_points=gt_history_points,
                                video_frames=video_frames,
                            )
                        if cached is None:
                            gt_cache[cache_key] = (gt, valid_mask)
                    except ValueError:
                        # Participant files can end before the requested
                        # segment or contain no usable fixation frames.  They
                        # are invalid traces, not evaluator failures, so leave
                        # them out of every model's aggregation quietly.
                        gt_cache[cache_key] = False
                        invalid_gt_traces += 1
                        continue
                    # Remove the corresponding prediction positions for GT
                    # frames with no valid gaze under this comparison convention.
                    usable_mask = valid_mask[: len(prediction)]
                    prediction_for_gt = prediction[: len(usable_mask)][usable_mask]
                    gt = gt[: int(usable_mask.sum())]
                    gt_eval, prediction_eval = align_trajectory_prefixes(gt, prediction_for_gt)
                    score = _score_pair(gt_eval, prediction_eval, width, height, metrics)
                    row = {
                            "model": model_name,
                            "kind": kind,
                            "dataset": args.dataset,
                            "video": video,
                            "gt_id": gt_path.stem,
                            "prediction_id": prediction_identifier(prediction_path),
                            "gt_points": len(gt),
                            "prediction_points": len(prediction_for_gt),
                            "evaluation_points": len(gt_eval),
                            "gt_history_points": gt_history_points,
                            **score,
                        }
                    row.update(evaluation_start_frame=start, evaluation_end_frame_exclusive=end)
                    rows.append(row)
            except (FileNotFoundError, ValueError) as exc:
                skipped.append(f"{model_name}: {prediction_path}: {exc}")

        pd.DataFrame(rows).to_csv(output_dir / "pairwise_comparisons.csv", index=False)

    if skipped:
        raise RuntimeError("Evaluation skipped outputs:\n" + "\n".join(skipped[:20]))
    if not rows:
        detail = "\n".join(skipped[:20]) or "No valid ground-truth traces found."
        raise RuntimeError(f"No valid prediction/GT comparisons were produced.\n{detail}")
    comparisons_csv = output_dir / "pairwise_comparisons.csv"
    # Always reduce as: predictions -> GT path -> video -> equal-weight videos.
    # This avoids participant-count differences changing a video's final weight.
    per_gt, _ = accumulate_pairwise_comparisons(
        comparisons_csv, output_dir, args.metrics, aggregation="per_gt"
    )
    final = save_equal_video_summary(per_gt, output_dir, metrics)
    print(f"Saved {len(rows):,} comparisons to {comparisons_csv}")
    print(f"Saved {len(per_gt):,} per-GT summaries to {output_dir}")
    print(f"Saved equal-weight per-video summaries to {output_dir / 'per_video_best_mean.csv'}")
    print(final.to_string(index=False))
    if invalid_gt_traces:
        print(f"Ignored {invalid_gt_traces:,} invalid GT trajectory comparisons.")


if __name__ == "__main__":
    main()
