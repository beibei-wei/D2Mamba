import logging
import os
import random
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from utils.loss import MultiScaleHighFreqLoss, Grad_loss, Int_loss


def calc_loss(
    image_y, image_ir, fuse_y, y, ir, int_loss, grad_loss, high_freq_loss,
    loss_int_weight, loss_grad_weight, loss_high_freq_weight,
    recon_y_weight, recon_ir_weight,
    fusion_scale=1.0,
):
    loss_intensity = int_loss(image_y, image_ir, fuse_y)
    loss_grad = grad_loss(image_y, image_ir, fuse_y)
    loss_y = (
        int_loss(image_y, image_y, y)
        + grad_loss(image_y, image_y, y)
    )
    loss_ir = (
        int_loss(image_ir, image_ir, ir)
        + grad_loss(image_ir, image_ir, ir)
    )
    if loss_high_freq_weight != 0:
        loss_high_freq = high_freq_loss(image_y, image_ir, fuse_y)
    else:
        loss_high_freq = fuse_y.new_zeros(())
    loss_total = (
        fusion_scale * (
            loss_int_weight * loss_intensity
            + loss_grad_weight * loss_grad
            + loss_high_freq_weight * loss_high_freq
        )
        + recon_y_weight * loss_y
        + recon_ir_weight * loss_ir
    )
    return loss_total, loss_intensity, loss_grad, loss_high_freq


def trainer_msrs(args, model, save_path):   #save_path="./checkpoints/MSRS"
    
    from datasets.dataset_msrs import Generator, MSRS_dataset
    
    #日志文件的基本设置
    logging.basicConfig(
        filename=os.path.join(save_path, "log.txt"),   # 创建./checkpoints/MSRS/log.txt
        level=logging.INFO,                            # 日志记录的级别
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)   # 统计可训练参数量
    print("trainable_params:", trainable_params)

    # 创建训练集
    db_train = MSRS_dataset(
        base_dir=args.root_path,
        split="train",
        transform=transforms.Compose([
            Generator(output_size=[args.img_size, args.img_size], random_crop=True)
        ]),
    )
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    batch_size = args.batch_size * args.n_gpu
    trainloader = DataLoader(
        db_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    if args.n_gpu > 1:
        model = nn.DataParallel(model)

    model.train()
    device = next(model.parameters()).device
    int_loss = Int_loss().to(device)
    grad_loss = Grad_loss().to(device)
    high_freq_loss = MultiScaleHighFreqLoss(scales=(1, 2, 4)).to(device)

    base_lr = args.lr
    begin_lr = base_lr / args.warmup_period if args.warmup else base_lr
    optimizer = optim.AdamW(model.parameters(), lr=begin_lr, weight_decay=args.weight_decay)

    writer = SummaryWriter(os.path.join(save_path, "log"))
    iter_num = 0
    max_epoch = args.epochs
    max_iterations = max_epoch * len(trainloader)
    last_checkpoint_path = None
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))

    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        if epoch_num == args.stage1_epochs:
            base_lr = args.stage2_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = base_lr
            logging.info(
                "Switch to stage 2 fusion training at epoch %d, lr=%f; fusion loss ramp=%d epochs",
                epoch_num,
                base_lr,
                args.fusion_ramp_epochs,
            )

        stage1 = epoch_num < args.stage1_epochs
        if stage1:
            fusion_scale = args.stage1_fusion_weight
        else:
            ramp_progress = min(
                1.0,
                (epoch_num - args.stage1_epochs) / max(1, args.fusion_ramp_epochs),
            )
            fusion_scale = args.stage1_fusion_weight + (
                1.0 - args.stage1_fusion_weight
            ) * ramp_progress
        epoch_loss = 0.0
        epoch_loss_in = 0.0
        epoch_loss_grad = 0.0
        epoch_loss_high_freq = 0.0

        for sampled_batch in trainloader:
            image_vis_y_batch = sampled_batch["image_vis_y"].cuda()
            image_ir_batch = sampled_batch["image_ir"].cuda()

            assert image_vis_y_batch.max() <= 1, f"image_vis_y max: {image_vis_y_batch.max()}"
            assert image_ir_batch.max() <= 1, f"image_ir max: {image_ir_batch.max()}"

            fuse, y, ir = model(image_vis_y_batch, image_ir_batch)
            loss, loss_in, loss_grad_value, loss_high_freq = calc_loss(
                image_vis_y_batch,
                image_ir_batch,
                fuse,
                y,
                ir,
                int_loss,
                grad_loss,
                high_freq_loss,
                args.loss_int_weight,
                args.loss_grad_weight,
                args.loss_high_freq_weight,
                args.recon_y_weight,
                args.recon_ir_weight,
                fusion_scale,
            )

            epoch_loss += loss.item()
            epoch_loss_in += loss_in.item()
            epoch_loss_grad += loss_grad_value.item()
            epoch_loss_high_freq += loss_high_freq.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if args.warmup and iter_num < args.warmup_period:
                lr_ = base_lr * ((iter_num + 1) / args.warmup_period)
            else:
                shift_iter = iter_num - args.warmup_period if args.warmup else iter_num
                shift_iter = max(shift_iter, 0)
                lr_ = base_lr * (1.0 - shift_iter / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            iter_num += 1
            writer.add_scalar("iteration/lr", lr_, iter_num)
            writer.add_scalar("iteration/loss_grad", loss_grad_value, iter_num)
            writer.add_scalar("iteration/loss_intensity", loss_in, iter_num)
            writer.add_scalar("iteration/loss_total", loss, iter_num)
            writer.add_scalar("iteration/loss_high_freq", loss_high_freq, iter_num)
            logging.info(
                "iteration %d [stage%d] : loss_total : %f, loss_intensity: %f, "
                "loss_grad: %f, loss_high_freq: %f, fusion_scale: %f"
                % (iter_num, 1 if stage1 else 2, loss.item(), loss_in.item(),
                   loss_grad_value.item(), loss_high_freq.item(), fusion_scale)
            )

        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("epoch/lr", current_lr, epoch_num)
        writer.add_scalar("epoch/loss_grad", epoch_loss_grad, epoch_num)
        writer.add_scalar("epoch/loss_intensity", epoch_loss_in, epoch_num)
        writer.add_scalar("epoch/loss_total", epoch_loss, epoch_num)
        writer.add_scalar("epoch/loss_high_freq", epoch_loss_high_freq, epoch_num)
        logging.info(
            f"Epoch {epoch_num}: Total Loss: {epoch_loss}, "
            f"Intensity Loss: {epoch_loss_in}, Gradient Loss: {epoch_loss_grad}, "
            f"High-frequency Loss: {epoch_loss_high_freq}, "
            f"Stage: {1 if stage1 else 2}, Fusion Scale: {fusion_scale}"
        )

        if (epoch_num + 1) % args.interval == 0:
            save_mode_path = os.path.join(save_path, "epoch_" + str(epoch_num) + ".pth")
            state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state_dict, save_mode_path)
            last_checkpoint_path = save_mode_path
            logging.info("save model to {}".format(save_mode_path))

    writer.close()
    if last_checkpoint_path is None:
        logging.warning("No checkpoint was saved. Set --interval <= --epochs if test_after_train is enabled.")
    return last_checkpoint_path
