#!/usr/bin/env bash
# Job queue for the DGX. Runs every experiment ONE AFTER ANOTHER, so nothing needs babysitting.
#
# Start it (from my Mac, in the repo folder):
#   scripts/dgx.sh push
#   ssh dgx-spark 'tmux new-window -t bench -n queue "bash ~/sonovision/scripts/queue.sh"'
#
# Check on it:
#   ssh dgx-spark 'cat ~/sonovision/results/QUEUE_STATUS.md'
#
# How it works:
#   - each job runs inside the same Docker container as before, and its output goes to results/<job>.log
#   - when a job finishes, a line is added to results/QUEUE_STATUS.md (OK or FAILED, plus the time)
#   - if a job fails, the queue still moves on to the next job
#   - if the queue is started again, jobs already marked OK are skipped (FAILED ones run again)
#
# Adding jobs while the queue is running: push the new script, then start a second pass that
# waits for the first one to print "Queue finished":
#   ssh dgx-spark 'tmux new-window -t bench -n queue2 "until grep -q \"Queue finished\" ~/sonovision/results/QUEUE_STATUS.md; do sleep 60; done; bash ~/sonovision/scripts/queue.sh"'

cd ~/sonovision
mkdir -p results
STATUS=results/QUEUE_STATUS.md

IMAGE=nvcr.io/nvidia/vllm:26.10.pre1-py3
DATA=/home/tanish/sonovision-progress-20261105/UltraNeRF-Studio

run_job() {
    name=$1
    command=$2
    always=${3:-}   # pass "always" to run even if the job is already marked OK

    if [ "$always" != "always" ] && grep -q "^| $name | OK" "$STATUS" 2>/dev/null; then
        echo "skipping $name (already done)"
        return
    fi

    echo "| $name | running | started $(date '+%b %d %H:%M') |" >> "$STATUS"
    echo "=== $name started at $(date) ===" > "results/$name.log"

    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$HOME/sonovision:/work" -v "$DATA:/data:ro" \
        -v "$HOME/sonovision-team-src:/team:ro" -v "$HOME/datasets:/datasets:ro" \
        -w /work -e PYTHONPATH=/work:/team "$IMAGE" \
        bash -c "$command" >> "results/$name.log" 2>&1
    code=$?

    minutes=$(( ($(date +%s) - $(date -d "$(sed -n 's/=== .* started at \(.*\) ===/\1/p' "results/$name.log" | head -1)" +%s)) / 60 ))

    if [ $code -eq 0 ]; then
        result="OK ($minutes min)"
    else
        result="FAILED (exit $code after $minutes min, see results/FAILURES.md)"
        # Keep the error next to everything else: job, command and the end of its log.
        {
            echo "## $name failed $(date '+%b %d %H:%M') (exit $code)"
            echo ""
            echo "Command: \`$command\`"
            echo ""
            echo '```'
            tail -25 "results/$name.log"
            echo '```'
            echo ""
        } >> results/FAILURES.md
    fi
    echo "| $name | $result | finished $(date '+%b %d %H:%M') |" >> "$STATUS"
}

if [ ! -f "$STATUS" ]; then
    echo "# DGX job queue" > "$STATUS"
    echo "" >> "$STATUS"
    echo "| Job | Result | Time |" >> "$STATUS"
    echo "|---|---|---|" >> "$STATUS"
fi

# ---- the jobs, shortest first -------------------------------------------------------------

# E7a: how sparse can a sweep be? (32 expert-labelled scans, a few minutes)
run_job e7_vol_expert \
    "python -m bench.volumetry --source expert --out results/e7_volumetry_expert"

# E7b: same question on all network-labelled scans (~30-60 min)
run_job e7_vol_network \
    "python -m bench.volumetry --source network --out results/e7_volumetry_network"

# E6: does the label-collapse finding hold on every volunteer? fast methods only (~2-3 h)
run_job e6_scale_network \
    "python -m bench.run segthy --data-root /data --cases all --label-source network \
       --test-fracs 0.35,0.65 --buffers 0,2,5,10 --test-len 6 --n-train 30 --seeds 0 \
       --methods nearest,idw --out results/e6_scale_network \
     && python -m analysis.summarize results/e6_scale_network > results/E6_SCALE_SUMMARY.md"

# E1-all: every method on all 32 expert-labelled scans (~8-10 h, uses the GPU)
run_job e1_segthy_all \
    "python -m bench.run segthy --data-root /data --cases all --label-source expert \
       --test-fracs 0.35,0.65 --buffers 0,2,5,10 --test-len 6 --n-train 30 --seeds 0,1,2 \
       --methods all --out results/e1_segthy_all \
     && python -m analysis.summarize results/e1_segthy_all > results/SEGTHY_ALL_SUMMARY.md"

# E8: predict thyroid masks from the images with a 2D U-Net, then rebuild in 3D (~45 min, GPU)
run_job e8_segmentation \
    "python -m bench.segment2d --out results/e8_segmentation"

# Figures: PNG montages and CSV tables for the report (~1 min). They depend on every job above,
# so they are rebuilt on every queue run.
run_job figures \
    "python -m analysis.figures" always

echo "" >> "$STATUS"
echo "Queue finished $(date '+%b %d %H:%M')." >> "$STATUS"
