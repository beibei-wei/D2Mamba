import argparse
import argparse
import copy
import os
import random
import subprocess
from datetime import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:  # optional dependency for non-training commands
    def tqdm(iterable, **_kwargs):
        return iterable

from datasets.seg_dataset import MSRSSegDataset
from models.model import ImageFusionNet
from models.segnet import BiSeNet
from trainer_resize import trainer_msrs
from utils.common import RGB2YCbCr
from utils.loss import Grad_loss, Int_loss, MultiScaleHighFreqLoss
from utils.seg_loss import OhemCELoss


def select_gpu(gpu):
    """Select a physical GPU before the first CUDA query.

    ``gpu=auto`` chooses the GPU with the largest free-memory value reported
    by nvidia-smi.  After CUDA_VISIBLE_DEVICES is set, that physical GPU is
    intentionally addressed as cuda:0 by the rest of this script.
    """
    if gpu != "auto":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"Using manually selected GPU: {gpu}")
        return

    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        )
        candidates = []
        for line in output.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 2:
                continue
            try:
                candidates.append((int(fields[0]), int(fields[1])))
            except ValueError:
                continue
        if not candidates:
            raise RuntimeError("nvidia-smi returned no GPU memory information")
        selected, free_memory = max(candidates, key=lambda item: item[1])
        os.environ["CUDA_VISIBLE_DEVICES"] = str(selected)
        print(f"Auto-selected GPU: {selected} ({free_memory} MiB free)")
    except (FileNotFoundError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"GPU auto-selection unavailable ({exc}); keeping current CUDA visibility.")


def build_parser():
    p = argparse.ArgumentParser(description="Independent mamba18 fusion pipeline; --mode full_pipeline runs both stages")
    p.add_argument("--mode", choices=["full_pipeline", "test_fusion"], default="test_fusion")
    p.add_argument("--root_path", default="./MFNet")   #MSRS/MFNet/LLVIP
    p.add_argument("--fusion_pretrain", default="./checkpoints/fusion_best.pth", help="融合测试时加载的融合模型权重")
    p.add_argument("--test_save_dir", default="./results/MFNet", help="测试图片和指标的保存目录；为空时自动创建当前实验目录")

# ===================================================
    p.add_argument("--seg_pretrain", default="./model/model_final.pth", help="冻结的Seg预训练权重") 
    p.add_argument("--fusion_epochs", type=int, default=100, help="完整流程中融合阶段的训练轮数")
    p.add_argument("--output", default="./checkpoints", help="checkpoint保存根目录")
    p.add_argument("--interval", type=int, default=50, help="每隔多少个epoch保存一次checkpoint")
    p.add_argument("--img_size", type=int, default=128, help="训练时的随机裁剪尺寸")
    p.add_argument("--batch_size", type=int, default=20, help="训练批大小")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader工作进程数")
    p.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    p.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW权重衰减系数")
    p.add_argument("--warmup", type=int, default=1, help="是否启用学习率预热:1启用,0关闭")
    p.add_argument("--loss_int_weight", type=float, default=1.0, help="融合强度损失权重")
    p.add_argument("--loss_grad_weight", type=float, default=9.0, help="融合梯度损失权重")  
    p.add_argument("--seg_aux_weight", type=float, default=0.1, help="Seg辅助输出损失权重")
    p.add_argument("--fusion_ramp_epochs", type=int, default=10, help="融合损失从第一阶段权重增加到1所用的epoch数")
    p.add_argument("--loss_high_freq_weight", type=float, default=0.03, help="多尺度高频损失权重")
    p.add_argument("--stage2_lr", type=float, default=5e-4, help="第二阶段融合训练的学习率")
    p.add_argument("--warmup_period", type=int, default=800, help="学习率预热的迭代次数")
    p.add_argument("--finetune_epochs", type=int, default=20, help="完整流程中Seg微调阶段的训练轮数")
    p.add_argument("--lambda_seg", type=float, default=0.03, help="分割损失在总损失中的权重")
    p.add_argument("--stage1_fusion_weight", type=float, default=0.05, help="第一阶段融合损失的初始缩放系数")
    p.add_argument("--recon_y_weight", type=float, default=0.75, help="可见光Y通道重建损失权重")
    p.add_argument("--recon_ir_weight", type=float, default=0.75, help="红外图像重建损失权重")
    p.add_argument("--stage1_epochs", type=int, default=40, help="第一阶段重建训练的epoch数") 
    p.add_argument("--channels", type=int, default=32, help="融合网络主干特征通道数")
    p.add_argument("--hidden", type=int, default=16, help="跨模态交互模块的隐藏通道数")
    p.add_argument("--depth", type=int, default=4, help="MFI+DDFE交互阶段重复次数")
    p.add_argument("--levels", type=int, default=1, help="特征层级数量")   
    p.add_argument("--n_gpu", type=int, default=1, help="使用的GPU数量")
    p.add_argument("--gpu",  default="auto", help="GPU选择：auto自动选择剩余显存最多的物理GPU，也可指定物理编号，例如0")
    p.add_argument("--seed", type=int, default=3408, help="随机种子")  
    p.add_argument("--num_classes", type=int, default=9, help="语义分割类别数")
    p.add_argument("--ohem_thresh", type=float, default=0.7, help="OHEM困难样本置信度阈值")
    p.add_argument("--ohem_n_min", type=int, default=16383, help="OHEM至少选择的像素损失数量")
    p.add_argument("--label_dir", default="", help="Seg测试标签目录；full_pipeline为空时自动使用MSRS测试标签目录")
    return p



def build_fusion(args):
    return ImageFusionNet(
        in_chans=1, out_chans=1, channels=args.channels, hidden=args.hidden,
        levels=args.levels, depth=args.depth, d_state=16, expand=2.0,
        dropout=0.0, bias=False,
    )


def load_weights(model, path):
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(path or "checkpoint path is empty")
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)


def load_frozen_seg(args, device):
    seg = BiSeNet(args.num_classes).to(device)
    state = torch.load(args.seg_pretrain, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    seg.load_state_dict(state, strict=False)
    seg.eval()
    for param in seg.parameters():
        param.requires_grad_(False)
    return seg


def rgb_to_y_batch(rgb):
    y, cb, cr = [], [], []
    for sample in rgb:
        yy, cc, rr = RGB2YCbCr(sample)
        y.append(yy); cb.append(cc); cr.append(rr)
    return torch.stack(y), torch.stack(cb), torch.stack(cr)


def finetune_seg(args, model, save_path):
    device = next(model.parameters()).device
    seg = load_frozen_seg(args, device)
    dataset = MSRSSegDataset(args.root_path, "train", crop_size=args.img_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ohem = OhemCELoss(args.ohem_thresh, args.ohem_n_min).to(device)
    int_loss, grad_loss = Int_loss().to(device), Grad_loss().to(device)
    high_loss = MultiScaleHighFreqLoss((1, 2, 4)).to(device)
    best = float("inf")
    best_path = os.path.join(save_path, "best.pth")
    for epoch in range(args.epochs):
        model.train(); total = 0.0
        for vis, ir, labels, _ in tqdm(loader, desc=f"epoch {epoch}", ncols=80):
            vis, ir, labels = vis.to(device), ir.to(device), labels.to(device)
            y, cb, cr = rgb_to_y_batch(vis)
            fuse, recon_y, recon_ir = model(y, ir)
            fused_rgb = torch.cat([fuse.clamp(0, 1), cb, cr], dim=1)
            main, aux = seg(fused_rgb)
            seg_loss = ohem(main, labels) + args.seg_aux_weight * ohem(aux, labels)
            fusion_loss = (
                args.loss_int_weight * int_loss(y, ir, fuse)
                + args.loss_grad_weight * grad_loss(y, ir, fuse)
                + args.loss_high_freq_weight * high_loss(y, ir, fuse)
                + args.recon_y_weight * (int_loss(y, y, recon_y) + grad_loss(y, y, recon_y))
                + args.recon_ir_weight * (int_loss(ir, ir, recon_ir) + grad_loss(ir, ir, recon_ir))
            )
            loss = fusion_loss + args.lambda_seg * seg_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += loss.item()
        avg = total / max(1, len(loader))
        print(f"Epoch {epoch}: total={avg:.6f}")
        if (epoch + 1) % args.interval == 0 or avg < best:
            torch.save(model.state_dict(), os.path.join(save_path, f"epoch_{epoch}.pth"))
        if avg < best:
            best = avg; torch.save(model.state_dict(), best_path)
    return best_path


def main():
    args = build_parser().parse_args()
    select_gpu(args.gpu)
    from test import generate_fusion_images, test_fusion, test_seg
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    cudnn.deterministic = True; cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("mamba18 requires CUDA")
    run = datetime.now().strftime("%m%d_%H%M")

    if args.mode == "test_fusion":
        if not args.test_save_dir:
            args.test_save_dir = os.path.join("./results", "MSRS", run)
        args.save_dir = args.test_save_dir
        if not args.fusion_pretrain:
            raise ValueError("--fusion_pretrain is required for test_fusion")
        metrics = test_fusion(args)
        print(f"Fusion metrics saved under: {args.save_dir}")
        return

    root_save_path = os.path.join(args.output, "MSRS", run)     # ./checkpoints/MSRS/timestamp
    os.makedirs(root_save_path, exist_ok=True)

    if args.mode == "full_pipeline":
        fusion_path = os.path.join(root_save_path, "fusion")    #  ./checkpoints/MSRS/timestamp/fusion
        finetune_path = os.path.join(root_save_path, "finetune_seg")   #  ./checkpoints/MSRS/timestamp/finetune_seg
        os.makedirs(fusion_path, exist_ok=True)
        os.makedirs(finetune_path, exist_ok=True)

        # 阶段一：从随机初始化开始训练本次mamba18融合模型。
        fusion_model = build_fusion(args).cuda()          # 引入融合模型 ImageFusionNet
        args.epochs = args.fusion_epochs
        fusion_checkpoint = trainer_msrs(args, fusion_model, fusion_path)
        if fusion_checkpoint is None:
            raise RuntimeError("融合阶段没有生成checkpoint，无法进入Seg微调阶段")

        # 阶段二：加载本次运行的融合权重，冻结Seg并微调融合模型。
        finetune_model = build_fusion(args).cuda()
        load_weights(finetune_model, fusion_checkpoint)
        args.epochs = args.finetune_epochs
        finetune_checkpoint = finetune_seg(args, finetune_model, finetune_path)

        result_root = args.test_save_dir or os.path.join("./results", "MSRS", run)
        fusion_eval_dir = os.path.join(result_root, "fusion", "images")
        final_eval_dir = os.path.join(result_root, "finetune_seg", "images")

        test_args = copy.copy(args)
        test_args.fusion_pretrain = fusion_checkpoint
        test_args.save_dir = fusion_eval_dir
        test_args.metrics_dir = os.path.join(result_root, "fusion")
        fusion_metrics = test_fusion(test_args)

        test_args.fusion_pretrain = finetune_checkpoint
        test_args.save_dir = final_eval_dir
        generate_fusion_images(test_args)
        test_args.seg_image_dir = final_eval_dir
        test_args.label_dir = args.label_dir or os.path.join(args.root_path, "test", "Segmentation_labels")
        test_args.save_dir = os.path.join(result_root, "finetune_seg")
        segmentation_metrics = test_seg(test_args)

        print(f"Fusion checkpoint: {fusion_checkpoint}")
        print(f"Fine-tuned checkpoint: {finetune_checkpoint}")
        print(f"Fusion metrics: {fusion_metrics}")
        print(f"Segmentation metrics: {segmentation_metrics}")
        print(f"Fusion results: {os.path.join(result_root, 'fusion')}")
        print(f"Segmentation results: {os.path.join(result_root, 'finetune_seg')}")
        return


if __name__ == "__main__":
    main()
