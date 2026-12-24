# Running DHF1K baseline metrics

Run these commands from the repository root. The paths below are local examples;
update them if your data is elsewhere.

```powershell
$baseline = "baselines\baselines_dhf1k"
$gt = "baselines\dhf1k_GT"
$videos = "C:\Users\jk8659\NYU\research\Scanpath\saliency_models\DHF1K\DHF1K\video"
```

## Evaluate all seven baselines

This evaluates DTW, Levenshtein and temporal correlation, without discrete
Fréchet. Results are saved under `artifacts\dhf1k_common_evaluation`.

```powershell
python eval/run_baseline_metrics.py `
  --dataset dhf1k `
  --ground-truth-root $gt `
  --dhf1k-video-root $videos `
  --dhf1k-common-window-root "$baseline\ours" `
  --output-dir "artifacts\dhf1k_common_evaluation" `
  --metrics dtw levenshtein temporal_correlation `
  --model "deepgaze3|simulated_raw|$baseline\deepgaze3_scanpaths_dhf1k_full_video" `
  --model "diffeye|diffeye|$baseline\diffeye_dhf1k_ar_full" `
  --model "gazeformer|simulated_raw|$baseline\gazeformer" `
  --model "hat|simulated_raw|$baseline\hat_scanpaths_dhf1k" `
  --model "lstm|simulated_raw|$baseline\lstm" `
  --model "tppgaze|simulated_raw|$baseline\tppgaze_scanpaths_dhf1k" `
  --model "ours|unet|$baseline\ours"
```


## Generate and evaluate participant-history predictions


```powershell
$dataset = "C:\Users\jk8659\NYU\research\Scanpath\saliency_models\DHF1K\DHF1K"
$latents = "artifacts\dhf1k_unisal\dhf1k_unisal_256x416"
$generated = "artifacts\dhf1k_new_generation" # Choose a new output directory for each run.
python generate_dhf1k.py `
  --dataset-root $dataset `
  --latents $latents `
  --output-dir $generated `
  --seed 1

python eval/run_baseline_metrics.py `
  --dataset dhf1k `
  --ground-truth-root "$dataset\gaze" `
  --dhf1k-video-root "$dataset\video" `
  --dhf1k-common-window-root "$generated\checkpoint_checkpoint_70_autoregressive_full_video" `
  --output-dir "artifacts\dhf1k_gt_history_metrics" `
  --metrics dtw levenshtein temporal_correlation `
  --model "ours|unet|$generated\checkpoint_checkpoint_70_autoregressive_full_video"
```
