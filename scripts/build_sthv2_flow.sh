# 专门提取 sthv2 数据集的光流，目录风格与 libero/robocasa 对齐
STRIDE=8
OUT_ROOT=/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/sthv2/stride_8

export CUDA_VISIBLE_DEVICES=6
python /data/workspace/zhangshiqi/laq_flow/data/libero/build_raft_flow_index.py \
  --input_index "${OUT_ROOT}/index.jsonl" \
  --output_index "${OUT_ROOT}/index_with_flow.jsonl" \
  --flow_dir "${OUT_ROOT}/flows" \
  --resize 128 128 \
  --resume


