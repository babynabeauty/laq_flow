# setsid nohup bash generate_flow.sh > generate_flow.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python /data/workspace/zhangshiqi/laq_flow/data/libero/build_raft_flow_index.py \
  --input_index /data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robotwin/stride_8/index.jsonl \
  --output_index /data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robotwin/stride_8/index_with_flow.jsonl \
  --flow_dir /data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robotwin/stride_8/flows \
  --resize 128 128 \
  # --resume