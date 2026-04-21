# setsid nohup bash scripts/export_sthv2_pairs.sh > export_sthv2_pairs.log 2>&1 &

RAWFRAMES_DIR=/data/shared_workspace/zhangjunhao/OpenDataLab___sthv2/raw/sthv2/sthv2/rawframes
STRIDE=8
OUT_ROOT=/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/sthv2/stride_${STRIDE}
MAX_PAIRS_PER_VIDEO=0

mkdir -p "$OUT_ROOT"
python /data/workspace/zhangshiqi/laq_flow/data/export_sthv2_pairs.py \
  --rawframes_dir "$RAWFRAMES_DIR" \
  --output "${OUT_ROOT}/index.jsonl" \
  --frame_stride "$STRIDE" \
  --max_pairs_per_video "$MAX_PAIRS_PER_VIDEO" \
  --seed 42
