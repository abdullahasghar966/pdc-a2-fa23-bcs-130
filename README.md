# pdc-a2-fa23-bcs-130

Food-101 classifier (ResNet-50, PyTorch, Kaggle GPU T4 x2) served from Docker and retrained by Jenkins.
Student: FA23-BCS-130 (Abdullah Asghar)

| Path | Purpose |
|---|---|
| `config/FA23-BCS-130.json` | personal config (seed, split fractions) |
| `split.py` | official split script (unchanged) |
| `data/` | new data batches (`batch_XX.csv`: `image_id,label`) |
| `kaggle/` | `train.py` + `kernel-metadata.json` (runs on Kaggle) |
| `bench/` | 1-GPU vs 2-GPU timing kernel |
| `app/app.py` | Flask API: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | CPU inference image (reads `metrics.json` + `model.pt`) |
| `jenkins/build.sh` | Jenkins Execute-shell script |

Flow: push `data/batch_XX.csv` -> GitHub webhook -> Jenkins -> Kaggle dataset version -> Kaggle retrain (T4 x2)
-> compare accuracy with the running app -> deploy (`model deployed`) or `model rejected`.
