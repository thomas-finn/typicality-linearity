#!/usr/bin/env bash
# Run the Qwen2.5-7B Castro experiment on Colab (A100, 40 GB or more).
#
# Before: mount Google Drive in the notebook, clone the repository to
# /content/typicality-linearity (or set REPO_DIR), then:
#
#     bash /content/typicality-linearity/scripts/colab_run_castro_7b.sh
#
# The activation cache is read from and written to Google Drive (a symlink),
# so the 3 new Castro entries are kept after the runtime stops. The run
# directory is copied to Google Drive at the end.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/typicality-linearity}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/typicality-linearity/new_activations}"

# 0. All paths below are relative to the repository root.
if [ ! -f "$REPO_DIR/pyproject.toml" ]; then
    echo "No pyproject.toml in $REPO_DIR. Clone the repository there or set REPO_DIR." >&2
    exit 1
fi
cd "$REPO_DIR"
CONFIG=experiments/probes/over-categories-prompts/qwen2-5-7B-castro/config.yaml
OUTPUT_DIR=outputs/probes/global-direction/over-categories-prompts/qwen2-5-7B-castro

# 1. The GPU must have 40 GB or more (a 22 GB L4 gave out of memory).
gpu_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$gpu_mb" -lt 39000 ]; then
    echo "GPU has ${gpu_mb} MB. Use an A100 or H100 runtime." >&2
    exit 1
fi

# 2. The Drive cache must have the 7B entries.
if [ ! -d "$DRIVE_ROOT/activation_cache/Qwen2.5-7B" ]; then
    echo "No cache at $DRIVE_ROOT/activation_cache/Qwen2.5-7B. Mount Drive or set DRIVE_ROOT." >&2
    exit 1
fi

# 3. Environment.
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync

# 4. Use the Drive cache. Stop if a local cache directory is in the way.
mkdir -p outputs
if [ -e outputs/activation_cache ] && [ ! -L outputs/activation_cache ]; then
    echo "outputs/activation_cache is a directory, not a symlink. Move it first." >&2
    exit 1
fi
ln -sfn "$DRIVE_ROOT/activation_cache" outputs/activation_cache

# 5. Run. The 15 Rosch entries come from the cache; the 3 Castro entries are
# extracted with the model and written to the cache.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python scripts/run_castro_probes.py "$CONFIG" 2>&1 | tee castro_7b.log

# 6. Copy the run directory and the log to Drive.
mkdir -p "$DRIVE_ROOT/$OUTPUT_DIR"
cp -r "$OUTPUT_DIR"/. "$DRIVE_ROOT/$OUTPUT_DIR/"
cp castro_7b.log "$DRIVE_ROOT/castro_7b.log"
echo "Copied the results to $DRIVE_ROOT/$OUTPUT_DIR"
