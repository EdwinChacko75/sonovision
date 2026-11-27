#!/usr/bin/env bash
# Heartbeat for the DGX queue. Every minute it records:
#   results/monitor.csv   time, GPU use %, GPU temperature, memory used, running job, progress
#   results/PROGRESS.md   one readable line: which job is running, how far along, and its ETA
#
# Start it once (it keeps running in its own tmux window):
#   ssh dgx-spark 'tmux new-window -t bench -n monitor "bash ~/sonovision/scripts/monitor.sh"'
# Read it:
#   ssh dgx-spark 'cat ~/sonovision/results/PROGRESS.md'

cd ~/sonovision/results

# How many result rows (or epochs) each job writes when it is finished, so we can show a percentage.
# e1_segthy_all: 32 scans x 2 test blocks x 4 gaps x (4 fixed methods + 3 learned methods x 3 seeds) = 3328
# e6_scale_network: 504 scans x 2 blocks x 4 gaps x 2 methods = 8064 (a few small scans skip big gaps)
# e8_segmentation: 20 training epochs, counted from the log
expected_total() {
    case $1 in
        e1_segthy_all) echo 3328 ;;
        e6_scale_network) echo 8064 ;;
        e8_segmentation) echo 20 ;;
        *) echo 0 ;;
    esac
}

progress_count() {
    case $1 in
        e1_segthy_all) wc -l < e1_segthy_all/results.jsonl 2>/dev/null || echo 0 ;;
        e6_scale_network) wc -l < e6_scale_network/results.jsonl 2>/dev/null || echo 0 ;;
        e8_segmentation) grep -c "^epoch " e8_segmentation.log 2>/dev/null || echo 0 ;;
        *) echo 0 ;;
    esac
}

if [ ! -f monitor.csv ]; then
    echo "time,gpu_util_pct,gpu_temp_c,gpu_mem_used_mib,job,done,total" > monitor.csv
fi

while true; do
    now=$(date '+%Y-%m-%d %H:%M')
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')

    # The running job is the last "running" line in the queue status that has no "finished" line after it.
    job=$(awk -F'|' '/ running /{gsub(/ /,"",$2); j=$2} / finished /{gsub(/ /,"",$2); if ($2==j) j=""} END{print j}' QUEUE_STATUS.md 2>/dev/null)
    done_n=0; total=0
    if [ -n "$job" ]; then
        done_n=$(progress_count "$job")
        total=$(expected_total "$job")
    fi
    echo "$now,$gpu,$job,$done_n,$total" >> monitor.csv

    # ETA: rate since the job started (first line of its log is "=== <job> started at <date> ===")
    line="No job running."
    if [ -n "$job" ]; then
        started=$(head -1 "$job.log" 2>/dev/null | sed 's/=== .* started at \(.*\) ===/\1/')
        start_s=$(date -d "$started" +%s 2>/dev/null || echo 0)
        elapsed=$(( $(date +%s) - start_s ))
        line="**$job**: $done_n done"
        if [ "$total" -gt 0 ] && [ "$done_n" -gt 0 ] && [ "$start_s" -gt 0 ]; then
            pct=$(( 100 * done_n / total ))
            left=$(( elapsed * (total - done_n) / done_n ))
            eta=$(date -d "@$(( $(date +%s) + left ))" '+%H:%M')
            line="**$job**: $done_n / $total ($pct%), running $(( elapsed / 60 )) min, about $(( left / 60 )) min left, ETA **$eta**"
        fi
    fi
    {
        echo "# Progress (updated $now)"
        echo ""
        echo "$line"
        echo ""
        echo "GPU: utilisation, temperature (C), memory (MiB) = $gpu"
        echo ""
        echo "Queue status: results/QUEUE_STATUS.md. Full history: results/monitor.csv."
    } > PROGRESS.md

    sleep 60
done
