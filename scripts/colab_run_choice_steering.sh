#!/usr/bin/env bash
# Run a choice steering config on Colab (a GPU with 15 GB or more).
#
# Before:
# - Clone the branch with this code to /content/typicality-linearity (or
#   set REPO_DIR), for example:
#
#     git clone -b choice-steering-null https://github.com/thomas-finn/typicality-linearity.git /content/typicality-linearity
#
# - Put the directions file of the config (directions.path, an npz under
#   outputs/, which is not in git) on Google Drive under DRIVE_ROOT with the
#   same relative path. It is made locally from the activation cache with
#   scripts/make_choice_steering_directions.py.
# - Mount Google Drive in the notebook. Then, with the config path relative
#   to the repository root:
#
#     bash /content/typicality-linearity/scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-item/config.yaml
#
# Several configs run one after the other:
#
#     bash /content/typicality-linearity/scripts/colab_run_choice_steering.sh a/config_1.yaml a/config_2.yaml
#
# The run does not need the activation cache. The run directory and the log
# are copied to Google Drive at the end (under DRIVE_ROOT, with the
# output_dir of the config).
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <config path, relative to the repository root> ..." >&2
    exit 1
fi
REPO_DIR="${REPO_DIR:-/content/typicality-linearity}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/typicality-linearity}"

# 0. All paths below are relative to the repository root.
if [ ! -f "$REPO_DIR/pyproject.toml" ]; then
    echo "No pyproject.toml in $REPO_DIR. Clone the repository there or set REPO_DIR." >&2
    exit 1
fi
cd "$REPO_DIR"
for CONFIG in "$@"; do
    if [ ! -f "$CONFIG" ]; then
        echo "No config $CONFIG in $REPO_DIR." >&2
        exit 1
    fi
done

# 1. A GPU with 15 GB or more (model about 6 GB, KV cache of one context
# about 4 GB, in float32).
gpu_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$gpu_mb" -lt 15000 ]; then
    echo "GPU has ${gpu_mb} MB. Use an A100, L4 or H100 runtime." >&2
    exit 1
fi

# 2. Environment. Colab sets MPLBACKEND to its notebook backend, which is
# not in the project environment: the figures use Agg (files only).
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync
export MPLBACKEND=Agg

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for CONFIG in "$@"; do
    # 3. The directions file and the output directory of the config.
    read -r DIRECTIONS OUTPUT_DIR < <(uv run python -c "
import sys, yaml
config = yaml.safe_load(open(sys.argv[1]))
print(config['directions']['path'], config['output_dir'])
" "$CONFIG")
    if [ ! -f "$DRIVE_ROOT/$DIRECTIONS" ]; then
        echo "No $DRIVE_ROOT/$DIRECTIONS. Copy the directions file to Drive or set DRIVE_ROOT." >&2
        exit 1
    fi
    mkdir -p "$(dirname "$DIRECTIONS")"
    cp "$DRIVE_ROOT/$DIRECTIONS" "$DIRECTIONS"
    cp "$DRIVE_ROOT/${DIRECTIONS%.npz}.json" "${DIRECTIONS%.npz}.json" 2>/dev/null || true

    # 4. Run. The log is <experiment folder>.log, or
    # <experiment folder>_<config name>.log if the config is not config.yaml.
    LOG="$(basename "$(dirname "$CONFIG")")"
    STEM="$(basename "$CONFIG" .yaml)"
    if [ "$STEM" != "config" ]; then
        LOG="${LOG}_${STEM}"
    fi
    LOG="${LOG}.log"
    uv run python scripts/run_choice_steering.py "$CONFIG" 2>&1 | tee "$LOG"

    # 5. Copy the run directory and the log to Drive.
    mkdir -p "$DRIVE_ROOT/$OUTPUT_DIR"
    cp -r "$OUTPUT_DIR"/. "$DRIVE_ROOT/$OUTPUT_DIR/"
    cp "$LOG" "$DRIVE_ROOT/$LOG"
    echo "Copied the results to $DRIVE_ROOT/$OUTPUT_DIR"
done
