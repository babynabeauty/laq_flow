from laq_model import LAQTrainer, LatentActionQuantization
from laq_model.flow_data import FlowPairDataset

#使用lapa的laq网络训练光流版本的vqvae
# accelerate launch --num_processes=1 laq/train_flow_laq_sthv2.py
# CUDA_VISIBLE_DEVICES=3 setsid nohup accelerate launch --num_processes=1 laq/train_flow_laq_sthv2.py > train_sthv2.log 2>&1 &

flow_ds = FlowPairDataset(
    index_jsonl='data/sthv2_data/sthv2_with_flow.jsonl',
    flow_key='flow',
    clip_value=5.0,
    offset=1,
)

laq = LatentActionQuantization(
    dim=1024,
    quant_dim=32,
    codebook_size=8,
    channels=2,
    image_size=128,
    patch_size=16,
    spatial_depth=8,
    temporal_depth=8,
    dim_head=64,
    heads=16,
    code_seq_len=4,
).cuda()

trainer = LAQTrainer(
    laq,
    dataset=flow_ds,
    flow_mode=True,
    batch_size=32,
    grad_accum_every=1,
    train_on_images=False,
    use_ema=False,
    num_train_steps=1000005,
    results_folder='results/flow_laq_sthv2',
    lr=1e-4,
    save_model_every=10000,
    save_results_every=10000,
)

trainer.train()
