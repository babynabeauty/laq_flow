accelerate launch --num_processes=1 laq/train_flow_vqvae.py \
  --index_jsonl data/mini_libero/index_with_flow.jsonl \
  --out_dir laq/flow_vq_results \
  --batch_size 32 \
  --epochs 2000 \
  --save_every 100 \
  --vis_every 20 \
  --num_vis_samples 12