# fly_traektory

Baseline pipeline for learning fruitfly trajectories from wind-tunnel SQL dumps.

## Setup

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
```

## 1) Extract processed trajectory dataset

```bash
python src/data/parse_wind_tunnel.py \
  --dataset-dir dataset \
  --output dataset/processed/fruitfly_trajectories.npz \
  --max-trajectories 1500 \
  --min-length 30 \
  --raw-only
```

## 2) Train baseline model

```bash
python src/train.py --config configs/baseline_lstm.yaml
```

Artifacts are saved to `outputs/baseline_lstm/artifacts/`:
- `best_model.pt`
- `splits.npz`
- `norm_stats.json`

Metrics/logs:
- `outputs/baseline_lstm/train_log.json`
- `outputs/baseline_lstm/metrics_summary.json`

## 3) Generate synthetic trajectories

```bash
python src/generate.py \
  --checkpoint outputs/baseline_lstm/artifacts/best_model.pt \
  --processed-dataset dataset/processed/fruitfly_trajectories.npz \
  --splits outputs/baseline_lstm/artifacts/splits.npz \
  --num-samples 12 \
  --generate-steps 200 \
  --noise-scale 0.65 \
  --noise-correlation 0.7 \
  --output-dir outputs/generated
```

Generation outputs:
- `outputs/generated/generated_trajectories.csv`
- `outputs/generated/generated_trajectories_3d.html`

## Interactive Web UI

Run:

```bash
streamlit run src/webapp.py
```

In the UI you can:
- set duration (e.g. 300 sec for 5 minutes),
- adjust noise/detail and anti-stall controls,
- choose a desired start point (`x0/y0/z0`) and shift the whole trajectory so it starts there,
- inspect step/time/xyz in hover,
- download CSV/HTML or use saved files in `outputs/webapp_runs`.

## Diffusion model (box-conditioned)

### 1) Create diffusion segments

```bash
python src/data/make_diffusion_npz.py \
  --processed-dataset dataset/processed/fruitfly_trajectories.npz \
  --output dataset/processed/diffusion_segments_T512.npz \
  --T 256 \
  --stride 64 \
  --max-segments 30000
```

### 2) Train diffusion model

```bash
python src/train_diffusion.py --config configs/diffusion.yaml --epochs 10
```

Checkpoint:
- `outputs/diffusion/artifacts/best_ema.pt`

### 3) Generate with custom box bounds

```bash
python src/generate_diffusion.py \
  --checkpoint outputs/diffusion/artifacts/best_ema.pt \
  --output-dir outputs/generated_diffusion \
  --box-min -0.8 -0.25 -0.3 \
  --box-max 1.0 0.18 0.26 \
  --ddim-steps 30 \
  --eta 0.0 \
  --show-walls
```
