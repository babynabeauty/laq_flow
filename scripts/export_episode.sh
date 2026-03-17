
python /data1/workspace/zhangshiqi/LAPA/data/libero/export_from_zarr.py \
  --dataset_dirs \
  /data1/shared_workspace/zhangshiqi/dataset/libero/datasets/libero_90 \
  /data1/shared_workspace/zhangshiqi/dataset/libero/datasets/libero_10 \
  --out_root /data1/workspace/zhangshiqi/LAPA/data/mini_libero \
  --num_episodes 480 \
  --max_steps 64 \
  --frame_stride 1 \
  --camera_key obs.agentview_rgb \
  --seed 42