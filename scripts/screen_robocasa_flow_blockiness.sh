#!/usr/bin/env bash
# 扫描 RoboCasa stride_8 下 RAFT 光流 .npy，按「近似分块常数」程度排序，便于定位异常/块状图。
set -euo pipefail
ROOT="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robocasa/stride_8"
python "$(dirname "$0")/../tools/screen_flow_blockiness.py" \
  --flow_dir "${ROOT}/flows" \
  --index_jsonl "${ROOT}/index_with_flow.jsonl" \
  --out_csv "${ROOT}/flow_blockiness_scan.csv" \
  --top 40 \
  --ks 8 16 \
  --workers 32
