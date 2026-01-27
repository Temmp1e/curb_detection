# large freeze 0 epoch
v
# large freeze 50 epoch
CUDA_VISIBLE_DEVICES=4 nohup python train_singletask.py \
    --task LL \
    --resume ../tmp/large.pth \
    --config large \
    --batch_size 8 \
    --max_epochs 100 \
    --num_workers 12 \
    --savedir ./checkpoints/checkpoints_curb_large_freeze_50 \
    --hyp ./hyperparameters/twinlitev2_hyper.yaml \
    --ema \
    --freeze_epochs 50 \
    --verbose > ./nohup_logs/train_large_freeze_50.log 2>&1 &

# large freeze 100 epoch
CUDA_VISIBLE_DEVICES=4 nohup python train_singletask.py \
    --task LL \
    --resume ../tmp/large.pth \
    --config large \
    --batch_size 8 \
    --max_epochs 100 \
    --num_workers 12 \
    --savedir ./checkpoints/checkpoints_curb_large_freeze_100 \
    --hyp ./hyperparameters/twinlitev2_hyper.yaml \
    --ema \
    --freeze_epochs 100 \
    --verbose > ./nohup_logs/train_large_freeze_100.log 2>&1 &