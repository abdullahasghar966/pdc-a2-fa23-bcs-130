#!/bin/bash
# Jenkins "Execute shell" build step -- FA23-BCS-130
# Needs (bound from Jenkins Credentials): KAGGLE_USERNAME, KAGGLE_KEY, DOCKER_USER, DOCKER_PASS
set -euo pipefail
export KAGGLE_USERNAME="${KAGGLE_USERNAME:-abdullahasghar12}"

APP_URL="http://localhost:8000"
APP_NAME="food101"
BATCH_DS="$KAGGLE_USERNAME/food101-batches"
CKPT_DS="$KAGGLE_USERNAME/food101-ckpt"
KERNEL="$KAGGLE_USERNAME/pdc-a2-fa23-bcs-130-train"
IMAGE="$DOCKER_USER/fa23-bcs-130-food101"
ACCEL="NvidiaTeslaT4"          # = GPU T4 x2 on Kaggle
RUN_ID="build-${BUILD_NUMBER}-$(date +%s)"

# ---- 1. find the batch file added/changed by the latest commit ------------------------------
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | head -n1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "Batch file: $BATCH_FILE ($(wc -l < "$BATCH_FILE") lines)  run_id=$RUN_ID"

rm -rf stage out ckpt && mkdir -p stage out ckpt
cp "$BATCH_FILE" stage/batch.csv
echo "$BATCH_NAME" > stage/batch_name.txt
echo "$RUN_ID" > stage/run_id.txt
cat > stage/dataset-metadata.json <<EOF
{"title":"food101-batches","id":"$BATCH_DS","licenses":[{"name":"CC0-1.0"}]}
EOF
kaggle datasets version -p stage -m "build $BUILD_NUMBER $BATCH_NAME"

# wait until the new dataset version is ready
sleep 30
READY=""
for i in $(seq 1 60); do
  S=$(kaggle datasets status "$BATCH_DS" 2>&1 || true)
  echo "dataset status: $S"
  if echo "$S" | grep -qi "ready"; then READY=yes; break; fi
  sleep 10
done
[ -n "$READY" ] || { echo "Dataset never became ready"; exit 1; }

# ---- 2. start retraining on Kaggle (T4 x2) ---------------------------------------------------
kaggle kernels push -p kaggle/ --accelerator "$ACCEL"
sleep 90      # let Kaggle register the new run so we do not read the previous run's status

# ---- 3. poll until finished (40 min timeout) -------------------------------------------------
START=$(date +%s)
while true; do
  OUT=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "$(date +%T) $OUT"
  if echo "$OUT" | grep -qiE "error|cancel|fail"; then echo "Kaggle run failed"; exit 1; fi
  if echo "$OUT" | grep -qi "complete"; then
    rm -rf out && mkdir -p out
    kaggle kernels output "$KERNEL" -p out -o || true
    if [ -f out/metrics.json ] && [ "$(python3 -c "import json;print(json.load(open('out/metrics.json')).get('run_id'))")" = "$RUN_ID" ]; then
      break                       # this is the output of OUR run
    fi
    echo "Output is from an older run - waiting..."
  fi
  if [ $(( $(date +%s) - START )) -gt 2400 ]; then echo "Timeout after 40 minutes"; exit 1; fi
  sleep 30
done

# ---- 4. outputs ------------------------------------------------------------------------------
test -f out/model.pt && test -f out/metrics.json
NEW=$(python3 -c "import json;print(json.load(open('out/metrics.json'))['accuracy'])")
OLD=$(curl -s --max-time 10 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
[ -n "$OLD" ] || OLD=0
echo "new accuracy = $NEW | running app accuracy = $OLD"

# ---- gate ------------------------------------------------------------------------------------
if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  python3 - "$BUILD_NUMBER" <<'PY'
import json, sys
m = json.load(open("out/metrics.json"))
m["model_version"] = "build-" + sys.argv[1]
json.dump(m, open("metrics.json", "w"), indent=2)
PY
  cp out/model.pt model.pt

  # new checkpoint for the next retrain
  cp model.pt metrics.json ckpt/
  cat > ckpt/dataset-metadata.json <<EOF
{"title":"food101-ckpt","id":"$CKPT_DS","licenses":[{"name":"CC0-1.0"}]}
EOF
  kaggle datasets version -p ckpt -m "build $BUILD_NUMBER"

  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-$BUILD_NUMBER"

  docker rm -f "$APP_NAME" || true
  docker run -d --restart always --name "$APP_NAME" -p 8000:8000 "$IMAGE:latest"
  docker image prune -f || true
  echo "model deployed"
else
  echo "model rejected"
fi
