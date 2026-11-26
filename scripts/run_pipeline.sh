#!/bin/bash
# Full pipeline (experiments/pipeline.py) on the 25 TFB datasets, then the analysis. Resumable.
#   nohup setsid scripts/run_pipeline.sh > results/raw/pipeline/logs/pipeline.log 2>&1 &      (baselines run on the CPU in parallel)
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.." && source .venv/bin/activate && mkdir -p results/raw/pipeline/logs && cd experiments
CUDA_VISIBLE_DEVICES="" python pipeline.py baselines --device cpu > ../results/raw/pipeline/logs/baselines.log 2>&1 &
for stage in grid select test ablation attn noise; do
  echo "===== $stage $(date)"
  python pipeline.py $stage
done
wait
python pipeline_analysis.py
python dataset_table.py
echo PIPELINE_DONE $(date)
