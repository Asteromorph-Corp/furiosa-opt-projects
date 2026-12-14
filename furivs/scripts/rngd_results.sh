#!/usr/bin/env bash
# Runs the RNGD IVF result set on the eval server (binary already copied to /root/furivs-run).
# Output: /root/results/rngd_<dataset>.txt; indexes in /root/index.
set -u
cd /root/furivs-run
mkdir -p /root/results /root/index
run() { # dataset profile metric sweep batch op-nprobe
    local d=$1 profile=$2 metric=$3 sweep=$4 batch=$5 op=$6
    local name=${d}_${profile}
    local out=/root/results/rngd_$name.txt idx=/root/index/$name.ivf
    : > "$out"
    echo "== plain query set" >> "$out"
    SAVE=$idx PROFILE=$profile METRIC=$metric ./ivf_bench "/root/data/$d" "$d" "$sweep" "$batch" >> "$out" 2>&1
    echo "== steady state (queries x10)" >> "$out"
    REPEAT=10 LOAD=$idx PROFILE=$profile METRIC=$metric ./ivf_bench "/root/data/$d" "$d" "$sweep" "$batch" >> "$out" 2>&1
    echo "== batch sizes" >> "$out"
    SCENARIOS=1 LOAD=$idx PROFILE=$profile METRIC=$metric ./ivf_bench "/root/data/$d" "$d" "$op" "$batch" >> "$out" 2>&1
    echo "== concurrent clients" >> "$out"
    CONCURRENCY=1,4,16,64,128 LOAD=$idx PROFILE=$profile METRIC=$metric ./ivf_bench "/root/data/$d" "$d" "$op" "$batch" >> "$out" 2>&1
}
run sift d128_q4096 l2 16,24,32,48 4096 32
run gist d960_q1024 l2 64,96,128,192 1000 96
run gist d960_q4096 l2 64,72,80 4096 72
run deep10m d124_q4096_large l2 8,16,24,32 4096 16
run dbpedia d1536_q1024 ip 32,48,64,96 1000 48
run dbpedia d1536_q4096 ip 32,48,64 4096 48
echo done >> /root/results/rngd_done.txt
