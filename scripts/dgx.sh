#!/usr/bin/env bash
# Run bench code on the DGX Spark inside the NGC container, then copy results back to this Mac.
#
#   scripts/dgx.sh push                      # copy code to the DGX (no data, no results)
#   scripts/dgx.sh run <name> <command...>   # run in a detached tmux window, log to results/<name>.log
#   scripts/dgx.sh status                    # list tmux windows and GPU use
#   scripts/dgx.sh pull                      # copy DGX results/ back into ./results
#
# Data stays on the DGX: the UltraNeRF-Studio checkout is mounted read-only at /data.
set -euo pipefail

HOST=${DGX_HOST:-dgx-spark}
REMOTE_DIR=${REMOTE_DIR:-sonovision}
DATA_DIR=${DATA_DIR:-/home/tanish/sonovision-progress-20261105/UltraNeRF-Studio}
LEGACY_DIR=${LEGACY_DIR:-/home/tanish/sonovision-progress-20261105}
IMAGE=${IMAGE:-nvcr.io/nvidia/vllm:26.10.pre1-py3}
# Team package (src/sonovision, from EdwinChacko75/sonovision), mounted read-only at /team.
TEAM_SRC_LOCAL=${TEAM_SRC_LOCAL:-"$(cd "$(dirname "$0")/.." && pwd)/src"}
TEAM_SRC_REMOTE=${TEAM_SRC_REMOTE:-sonovision-team-src}
SESSION=${SESSION:-bench}
HERE="$(cd "$(dirname "$0")/.." && pwd)"

case "${1:-}" in
  push)
    # Record which code version is being sent, so every result can be traced back to it.
    {
      echo "commit: $(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo 'no commits yet')"
      echo "uncommitted_files: $(git -C "$HERE" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
      echo "pushed_at: $(date '+%Y-%m-%d %H:%M:%S')"
    } > "$HERE/GIT_VERSION.txt"
    rsync -az --delete --exclude results/ --exclude .git/ --exclude __pycache__/ \
      "$HERE/" "$HOST:$REMOTE_DIR/"
    ssh "$HOST" "mkdir -p $REMOTE_DIR/results"
    if [ -d "$TEAM_SRC_LOCAL" ]; then
      rsync -az --delete --exclude __pycache__/ "$TEAM_SRC_LOCAL/" "$HOST:$TEAM_SRC_REMOTE/"
    fi
    ;;
  run)
    name=$2; shift 2
    cmd="$*"
    docker_cmd="docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
      --user \$(id -u):\$(id -g) -e HOME=/tmp \
      -v \$HOME/$REMOTE_DIR:/work -v $DATA_DIR:/data:ro -v $LEGACY_DIR:/legacy:ro \
      -v \$HOME/$TEAM_SRC_REMOTE:/team:ro -v \$HOME/datasets:/datasets:ro -w /work \
      -e PYTHONPATH=/work:/team $IMAGE bash -lc '$cmd'"
    run_script="$docker_cmd 2>&1 | tee \"\$HOME/$REMOTE_DIR/results/$name.log\"; code=\$?; echo EXIT=\$code >> \"\$HOME/$REMOTE_DIR/results/$name.log\"; exit \$code"
    printf -v run_command 'bash -o pipefail -c %q' "$run_script"
    printf -v remote_launch 'tmux new-window -t %q -n %q %q' "$SESSION" "$name" "$run_command"
    ssh "$HOST" "tmux has-session -t $SESSION 2>/dev/null || tmux new-session -d -s $SESSION; $remote_launch"
    echo "started '$name' on $HOST (tmux session $SESSION). Log: ~/$REMOTE_DIR/results/$name.log"
    ;;
  status)
    ssh "$HOST" "tmux list-windows -t $SESSION 2>/dev/null || echo 'no tmux session'; nvidia-smi --query-gpu=name,utilization.gpu --format=csv"
    ;;
  pull)
    mkdir -p "$HERE/results"
    rsync -az "$HOST:$REMOTE_DIR/results/" "$HERE/results/"
    ;;
  *)
    sed -n '2,10p' "$0"; exit 1;;
esac
