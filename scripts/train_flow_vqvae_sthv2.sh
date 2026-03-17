# setsid nohup bash scripts/train_flow_vqvae_sthv2.sh > train_flow_vqvae_sthv2.log 2>&1 &
export CUDA_VISIBLE_DEVICES=3
python laq/train_flow_vqvae.py \
  --index_jsonl data/sthv2_data/sthv2_with_flow.jsonl \
  --out_dir results/flow_vq_sthv2 \
  --batch_size 64 \
  --epochs 100 \
  --lr 3e-4 \
  --warmup_epochs 5 \
  --max_grad_norm 1.0 \
  --hidden_dim 128 \
  --embedding_dim 64 \
  --codebook_size 256 \
  --downsample_factor 5 \
  --vq_weight 1.0 \
  --val_ratio 0.02 \
  --save_every 10 \
  --vis_every 5 \
  --num_vis_samples 12
