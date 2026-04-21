cd "$(dirname "$0")/.." || exit 1
python tools/find_bg.py \
  --ckpt /data/shared_workspace/zhangshiqi/uwm_motion_rst_saving/laq/laq/output/flow_vq_results_stride8_size256/flow_vqvae_best.pt
