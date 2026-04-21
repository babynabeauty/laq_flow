python /data/workspace/zhangshiqi/laq_flow/data/libero/export_from_zarr.py \
  --out_root /data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robotwin/stride_8 \
  --num_episodes 999999 \
  --max_steps 0 \
  --frame_stride 8 \
  --seed 42 \
  --task_config /data/workspace/zhangshiqi/uwm_motion/configs/task_lists/robotwin_files.json \
  --enabled_only