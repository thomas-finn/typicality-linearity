#!/usr/bin/env bash
# Run the choice steering null region (50 random directions) on Colab.
#
# Before:
# - Clone the branch with this code to /content/typicality-linearity (or
#   set REPO_DIR):
#
#     git clone -b choice-steering-null https://github.com/thomas-finn/typicality-linearity.git /content/typicality-linearity
#
# - Put the directions file on Google Drive (see DIRECTIONS below). It is
#   made locally from the activation cache with
#   scripts/make_choice_steering_directions.py.
# - Mount Google Drive in the notebook. Then:
#
#     bash /content/typicality-linearity/scripts/colab_run_choice_steering_null.sh
#
# The run does not need the activation cache. The run directory and the log
# are copied to Google Drive at the end.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/typicality-linearity}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/typicality-linearity}"

# 0. All paths below are relative to the repository root.
if [ ! -f "$REPO_DIR/pyproject.toml" ]; then
    echo "No pyproject.toml in $REPO_DIR. Clone the repository there or set REPO_DIR." >&2
    exit 1
fi
cd "$REPO_DIR"
CONFIG=experiments/full_sweep_1_5/choice-steering/config_null.yaml
DIRECTIONS=outputs/choice-steering/directions/qwen2-5-1-5B_L16_pooled_include
OUTPUT_DIR=outputs/choice-steering-null/qwen2-5-1-5B

# 1. A GPU with 15 GB or more (model about 6 GB, KV cache of one context
# about 4 GB, in float32).
gpu_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$gpu_mb" -lt 15000 ]; then
    echo "GPU has ${gpu_mb} MB. Use an A100, L4 or H100 runtime." >&2
    exit 1
fi

# 2. The directions from Drive.
if [ ! -f "$DRIVE_ROOT/$DIRECTIONS.npz" ]; then
    echo "No $DRIVE_ROOT/$DIRECTIONS.npz. Copy the directions file to Drive or set DRIVE_ROOT." >&2
    exit 1
fi
mkdir -p "$(dirname "$DIRECTIONS")"
cp "$DRIVE_ROOT/$DIRECTIONS.npz" "$DIRECTIONS.npz"
cp "$DRIVE_ROOT/$DIRECTIONS.json" "$DIRECTIONS.json" 2>/dev/null || true

# 3. Environment.
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync

# 4. Run. Colab sets MPLBACKEND to its notebook backend, which is not in the
# project environment: the figures use Agg (files only).
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python scripts/run_choice_steering.py "$CONFIG" 2>&1 | tee choice_steering_null.log

# 5. Copy the run directory and the log to Drive.
mkdir -p "$DRIVE_ROOT/$OUTPUT_DIR"
cp -r "$OUTPUT_DIR"/. "$DRIVE_ROOT/$OUTPUT_DIR/"
cp choice_steering_null.log "$DRIVE_ROOT/choice_steering_null.log"
echo "Copied the results to $DRIVE_ROOT/$OUTPUT_DIR"
