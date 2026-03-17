# 生成sth数据集的图像对 可以设置前后帧或者跨N帧
python data/sthv2/export_sthv2_pairs.py \
  --rawframes_dir /data1/shared_workspace/zhangjunhao/OpenDataLab___sthv2/raw/sthv2/sthv2/rawframes \
  --output_index data/sthv2_data/sthv2_pairs.jsonl \
  --frame_stride 1 \
  --num_videos 5000 \
  --seed 42
