"""
setsid nohup bash scripts/train_flow_vqvae.sh > /data/shared_workspace/zhangshiqi/uwm_motion_data/laq/laq/output/robocasa/stride8_size64_df3.log 2>&1 &
"""

export CUDA_VISIBLE_DEVICES=0
STRIDE=stride_8
BOOK_SIZE=64
DF=3
EXP_NAME="${STRIDE}_size${BOOK_SIZE}_df${DF}"
OUT_DIR="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/laq/output/robocasa/${EXP_NAME}"
VAL_RATIO=0.02
METRICS_LOG="${OUT_DIR}/val_metrics.jsonl"

# LIBERO_INDEX="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/libero/${STRIDE}/index_with_flow.jsonl"
ROBOCASA_INDEX="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robocasa/${STRIDE}/index_with_flow.jsonl"
# ROBOTWIN_INDEX="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robotwin/${STRIDE}/index_with_flow.jsonl"
# STHV2_INDEX="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/sthv2/${STRIDE}/index_with_flow.jsonl"

# MIXED_INDEX="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/mixed/flow_index_libero_robocasa_robotwin_sthv2_stride8.jsonl"
MIXED_INDEX="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/mixed/flow_index_robocasa_stride8.jsonl"

# RESUME_CKPT="${OUT_DIR}/flow_vqvae_epoch_300.pt"

export TMPDIR=/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/.tmp
mkdir -p "$TMPDIR"
mkdir -p "$(dirname "$MIXED_INDEX")"

# Merge LIBERO + RoboCasa flow indices
# cat "$LIBERO_INDEX" "$ROBOCASA_INDEX" "$STHV2_INDEX" "$ROBOTWIN_INDEX" > "$MIXED_INDEX"
cat "$ROBOCASA_INDEX" > "$MIXED_INDEX"

echo "Merged index written to: $MIXED_INDEX"
# echo "LIBERO lines:   $(wc -l < "$LIBERO_INDEX")"
echo "RoboCasa lines: $(wc -l < "$ROBOCASA_INDEX")"
# echo "STHV2 lines:   $(wc -l < "$STHV2_INDEX")"
# echo "RobotWin lines: $(wc -l < "$ROBOTWIN_INDEX")"
echo "Mixed lines:    $(wc -l < "$MIXED_INDEX")"

accelerate launch --num_processes=1 laq/train_flow_vqvae.py \
  --index_jsonl "$MIXED_INDEX" \
  --out_dir $OUT_DIR \
  --val_ratio $VAL_RATIO \
  --metrics_log "$METRICS_LOG" \
  --batch_size 64 \
  --num_workers 4  \
  --epochs 500 \
  --save_every 20 \
  --vis_every 10 \
  --num_vis_samples 20 \
  --codebook_size $BOOK_SIZE \
  --downsample_factor $DF