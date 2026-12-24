# Running baseline metrics

Run the commands below from the repository root. The evaluator compares each
baseline predictions against up to 810 DIEM ground-truth frames after the
first 90 raw frames, then averages each video equally in the final summary.
Invalid ground-truth frames and their matching prediction points are omitted.
Replace `path/to/DIEM/data` with your DIEM ground-truth directory.

## Evaluate the current baseline set

```powershell
python eval/run_baseline_metrics.py `
  --ground-truth-root "path/to/DIEM/data" `
  --output-dir "eval/results/all_baselines_final" `
  --metrics dtw levenshtein temporal_correlation discrete_frechet `
  --model "deepgaze|simulated_raw|baselines/diem/deepgaze3_scanpaths_repro" `
  --model "diffeye_video_modes|diffeye|baselines/diem/diffeye_video_modes" `
  --model "gazeformer_isp|simulated_raw|baselines/diem/gazeformer_isp_scanpaths/full_30s_rollout" `
  --model "hat|simulated_raw|baselines/diem/hat/hat_scanpaths_autoreg30s" `
  --model "lstm_isp|simulated_raw|baselines/diem/lstm_isp_scanpaths/full_30s_rollout" `
  --model "tppgaze_auto|simulated_raw|baselines/diem/tppgaze_scanpaths_auto" `
  --model "unet_clip_history|unet|baselines/diem/diem_final_model_90_45_batched_reproduced"
```

```powershell
python eval/run_baseline_metrics.py `
  --ground-truth-root "path/to/DIEM/data" `
  --output-dir "eval/results/all_baselines_final_unet" `
  --metrics dtw levenshtein temporal_correlation `
  --model "unet_clip_history|unet|baselines/diem/diem_final_model_90_45_batched_reproduced"
```

## Model kinds

`unet` reads each `scanpath.csv` and uses its first 810 points. Use it for the
DIEM UNet generator, whose first saved point corresponds to raw video frame 90.

`simulated_raw` reads `*_simraw.csv` and uses its first 810 points. Those files
must already begin at the evaluation start (raw frame 90); this evaluator does
not remove their first 90 points.

`diffeye` reads `prediction_*.csv` and evenly downsamples each full trajectory
to 810 points. It falls back to `scanpath.csv` when no `prediction_*.csv` files
exist.

## Output files

The output directory receives:

- `pairwise_comparisons.csv`: every prediction × GT-participant comparison.
- `per_gt_best_mean.csv`: mean and best prediction scores for each GT path.
- `per_video_best_mean.csv`: equal-weight video summaries.
- `final_metrics.csv` and `final_metrics.json`: the overall scores.
