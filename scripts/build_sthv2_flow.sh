#专门提取sthv2数据集的光流
python data/libero/build_raft_flow_index.py \
  --input_index data/sthv2_data/sthv2_pairs.jsonl \
  --output_index data/sthv2_data/sthv2_with_flow.jsonl \
  --flow_dir data/sthv2_data/flows \
  --resize 128 128
