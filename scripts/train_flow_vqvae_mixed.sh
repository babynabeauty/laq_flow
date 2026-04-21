# setsid nohup bash scripts/train_flow_vqvae_mixed.sh > train_flow_vqvae_mixed.log 2>&1 &

LIBERO_INDEX=/data/workspace/zhangshiqi/laq_flow/data/libero/stride_8/index_with_flow.jsonl
STHV2_INDEX=data/sthv2_data/sthv2_with_flow.jsonl
MIXED_INDEX=data/mixed_flow_index.jsonl

# 合并两个数据集的索引
cat "$LIBERO_INDEX" "$STHV2_INDEX" > "$MIXED_INDEX"
echo "Merged index: $(wc -l < "$MIXED_INDEX") lines -> $MIXED_INDEX"

accelerate launch --num_processes=1 laq/train_flow_vqvae.py \
  --index_jsonl "$MIXED_INDEX" \
  --out_dir results/flow_vq_mixed \
  --batch_size 32 \
  --epochs 2000 \
  --save_every 100 \
  --vis_every 20 \
  --num_vis_samples 12
