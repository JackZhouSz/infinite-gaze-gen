"""Generate full-video DHF1K scanpaths from the verified UNISAL features."""
import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from common import instantiate_from_config, load_checkpoint, load_yaml_config, seed_everything

VIDEOS = ('061', '073', '125', '167', '201', '266', '269', '346',
          '447', '461', '467', '481', '489', '517', '572', '689')


def sample_window(model, scheduler, conditioning, history, pred_len, num_samples,
                  cfg_scale, eta, bases, device):
    conditioning = conditioning.to(device).unsqueeze(0).expand(num_samples, -1, -1, -1).contiguous()
    noise = []
    for seed in bases:
        generator = torch.Generator(device=device).manual_seed(seed)
        noise.append(torch.randn((1, 2, pred_len), generator=generator, device=device))
    generated = torch.cat(noise)
    with torch.inference_mode():
        for timestep in scheduler.timesteps:
            model_input = torch.cat((history, generated), dim=2)
            t = torch.full((num_samples,), int(timestep), device=device, dtype=torch.long)
            with_conditioning, _ = model(model_input, t, conditioning)
            without_conditioning, _ = model(model_input, t, torch.zeros_like(conditioning))
            noise_pred = ((1 - cfg_scale) * without_conditioning + cfg_scale * with_conditioning)[:, :, -pred_len:]
            generated = scheduler.step(noise_pred, timestep, generated, eta=eta).prev_sample
    return generated.detach().cpu().permute(0, 2, 1).contiguous()


def read_track(path, width, height, nframes):
    """Return valid fixation samples as (video frame indices, pixel coordinates)."""
    rows = []
    with path.open(encoding='utf-8', errors='ignore') as handle:
        next(handle, None)
        for line in handle:
            cols = re.split(r'\s+', line.strip())
            if len(cols) < 8:
                continue
            try:
                rows.append((float(cols[0]), float(cols[5]), float(cols[6]), cols[7][:1].upper()))
            except ValueError:
                continue
    if not rows:
        return np.empty(0, dtype=np.int64), np.empty((0, 2), dtype=np.float32)
    time = np.array([r[0] for r in rows]); x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    events = np.array([r[3] for r in rows])
    finite = np.isfinite(time) & np.isfinite(x) & np.isfinite(y)
    time, x, y, events = time[finite], x[finite], y[finite], events[finite]
    if not len(time):
        return np.empty(0, dtype=np.int64), np.empty((0, 2), dtype=np.float32)
    pos = 30 * (time - time[0]) / 1e6
    scale = width / 1440.; top = (900 - height / scale) / 2
    x = scale * x; y = scale * (y - top)
    frame = np.floor(pos).astype(np.int32)
    valid = ((pos > 0) & ((pos - np.floor(pos)) > 0) &
             (events == 'F') & (frame >= 0) & (frame < nframes) &
             (x >= 0) & (x < width) & (y >= 0) & (y < height))
    return frame[valid], np.stack((x[valid], y[valid]), axis=1)


def initial_history(track, width, height, history_len=90):
    """Average fixation samples per initial frame; right-align valid frames."""
    frames, coords = track
    mask = (frames >= 0) & (frames < history_len)
    frames, coords = frames[mask], coords[mask]
    if not len(frames):
        return None, 0
    frame_ids = np.unique(frames)
    points = np.stack([coords[frames == frame].mean(axis=0) for frame in frame_ids])
    points = points[-history_len:]
    normalized = points.astype(np.float32)
    normalized[:, 0] = normalized[:, 0] * (2.0 / width) - 1.0
    normalized[:, 1] = normalized[:, 1] * (2.0 / height) - 1.0
    result = np.zeros((history_len, 2), dtype=np.float32)
    result[-len(normalized):] = normalized
    return torch.from_numpy(result.T.copy()), len(normalized)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True, help='DHF1K directory containing video/ and gaze/')
    p.add_argument('--latents', type=Path, required=True, help='Directory containing per-video 256x416 UNISAL latents')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--config', default='final_model_90_45/inference_config.yaml')
    p.add_argument('--checkpoint', default='final_model_90_45/checkpoint_70.pth')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cuda')
    p.add_argument('--videos', nargs='+', choices=VIDEOS, default=VIDEOS, help='Optional subset for testing; scheduler RNG differs from a full run')
    a = p.parse_args()
    out = a.output_dir / f'checkpoint_{Path(a.checkpoint).stem}_autoregressive_full_video'
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}. Choose a new --output-dir.')
    root = a.dataset_root / 'data' if (a.dataset_root / 'data').is_dir() else a.dataset_root
    videos_dir, gaze_dir = root / 'video', root / 'gaze'
    all_videos = sorted(v for v in videos_dir.iterdir() if v.suffix.lower() in {'.avi', '.mp4', '.mov', '.mkv', '.mpeg', '.mpg'} and v.stem.isdigit())
    by_id = {}
    for video in all_videos:
        video_id = f'{int(video.stem):03d}'
        if video_id in by_id:
            raise ValueError(f'Duplicate video ID {video_id}: {by_id[video_id]} and {video}')
        by_id[video_id] = video
    if any(v not in by_id for v in a.videos):
        raise ValueError('Missing selected videos: ' + ', '.join(v for v in a.videos if v not in by_id))
    seed_everything(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = load_yaml_config(a.config); device = torch.device(a.device)
    model = instantiate_from_config(cfg['model']).to(device)
    load_checkpoint(a.checkpoint, model); model.eval()
    scheduler = instantiate_from_config(cfg['diffusion']['eval_scheduler'])
    scheduler.set_timesteps(cfg['diffusion']['eval_scheduler']['num_inference_steps'])
    for video_index, video_id in enumerate(VIDEOS):
        if video_id not in a.videos:
            continue
        trial, video = int(video_id), by_id[video_id]
        cap = cv2.VideoCapture(str(video))
        width, height, frames = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if min(width, height, frames) <= 0:
            raise RuntimeError(f'Cannot read video: {video}')
        histories = {}
        for participant_dir in sorted(gaze_dir.iterdir()):
            if not participant_dir.is_dir() or not re.fullmatch(r'P\d+', participant_dir.name, re.I):
                continue
            participant = f'P{int(participant_dir.name[1:]):02d}'
            candidates = [f for f in participant_dir.glob('*.txt') if re.fullmatch(rf'{participant}_Trail0*{trial}\.txt', f.name, re.I)]
            if candidates:
                track = read_track(sorted(candidates)[0], width, height, frames)
                initial, _ = initial_history(track, width, height)
                if initial is not None:
                    histories[participant] = initial
        subjects = sorted(histories)
        if not subjects: raise RuntimeError(f'No participant has valid gaze in the first 90 frames of {video_id}')
        selected = np.random.RandomState(a.seed + video_index * 100003).choice(subjects, 10, replace=True).tolist()
        history = torch.stack([histories[subject] for subject in selected]).to(device)
        predictions = []
        starts = list(range(90, frames - 90 + 1, 90))
        for chunk, chunk_start in enumerate(starts):
            features = []
            for frame in range(chunk_start, chunk_start + 90, 5):
                path = a.latents / video_id / f'{frame + 1:06d}.pt'
                feat = torch.load(path, map_location='cpu', weights_only=True)
                if tuple(feat.shape) != (64, 4, 6): raise ValueError(f'Unexpected latent shape at {path}: {feat.shape}')
                features.append(feat.float().reshape(64, 24))
            conditioning = torch.stack(features)
            for step in range(2):
                seeds = [a.seed + video_index * 1000000 + i * 10000 + chunk + step for i in range(10)]
                generated = sample_window(model, scheduler, conditioning, history, 45, 10, float(cfg['train']['cfg_scale']), float(cfg['diffusion']['eval_scheduler']['eta']), seeds, device)
                predictions.append(generated)
                history = torch.cat((history, generated.permute(0, 2, 1).to(device)), dim=2)[:, :, -90:]
        if not predictions: raise RuntimeError(f'No complete 90-frame chunks after the history for {video_id}')
        predictions = torch.cat(predictions, dim=1).numpy()
        folder = out / video_id
        for i, points in enumerate(predictions):
            points = points.astype(np.float64)
            points[:, 0] = np.clip((points[:, 0] + 1) * width / 2, 0, width - 1)
            points[:, 1] = np.clip((points[:, 1] + 1) * height / 2, 0, height - 1)
            target = folder / f'pred_{i:03d}'; target.mkdir(parents=True, exist_ok=True)
            rows = [dict(step=j+90, x=float(x), y=float(y)) for j, (x, y) in enumerate(points)]
            with (target / 'scanpath.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['step', 'x', 'y']); writer.writeheader(); writer.writerows(rows)
            (target / 'scanpath.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        print(f'{video_id}: {len(starts)} chunks after 90-frame GT history, 10 predictions', flush=True)


if __name__ == '__main__': main()
