import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

from datasets.dataset_msrs import Generator, MSRS_dataset
from models.model import ImageFusionNet
from models.segnet import BiSeNet
from utils.common import YCbCr2RGB, save_img_single, tensor2img
from utils.evaluator import Evaluator


METRICS = ["EN", "MI", "SCD", "VIFF", "Qabf"]


def load_state(model, path, device):
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(path or "checkpoint path is empty")
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})


def build_fusion(args, device):
    model = ImageFusionNet(
        in_chans=1, out_chans=1, channels=args.channels, hidden=args.hidden,
        levels=args.levels, depth=args.depth, d_state=16, expand=2.0,
    ).to(device)
    load_state(model, args.fusion_pretrain, device)
    model.eval()
    return model


def evaluate_fusion(root, image_dir, metrics_dir=None):
    values = {key: [] for key in METRICS}
    vi_dir = os.path.join(root, "test", "vi")
    ir_dir = os.path.join(root, "test", "ir")
    names = sorted(n for n in os.listdir(image_dir)
                   if n.lower().endswith((".bmp", ".tif", ".jpg", ".jpeg", ".png")))
    for name in tqdm(names, desc="fusion metrics", ncols=80):
        fused = cv2.imread(os.path.join(image_dir, name), cv2.IMREAD_GRAYSCALE)
        visible = cv2.imread(os.path.join(vi_dir, name), cv2.IMREAD_GRAYSCALE)
        infrared = cv2.imread(os.path.join(ir_dir, name), cv2.IMREAD_GRAYSCALE)
        if fused is None or visible is None or infrared is None:
            continue

        # Evaluator performs subtraction and multiplication. Convert from
        # uint8 first to avoid wraparound/overflow in SCD, Qabf, PSNR, etc.
        fused = fused.astype(np.float32)
        visible = visible.astype(np.float32)
        infrared = infrared.astype(np.float32)
        if visible.shape != fused.shape:
            visible = cv2.resize(visible, (fused.shape[1], fused.shape[0]))
        if infrared.shape != fused.shape:
            infrared = cv2.resize(infrared, (fused.shape[1], fused.shape[0]))
        values["EN"].append(Evaluator.EN(fused))
        values["MI"].append(Evaluator.MI(fused, visible, infrared))
        values["SCD"].append(Evaluator.SCD(fused, visible, infrared))
        values["VIFF"].append(Evaluator.VIFF(fused, visible, infrared))
        values["Qabf"].append(Evaluator.Qabf(fused, visible, infrared))

    summary = {key: float(np.mean(value)) if value else float("nan")
               for key, value in values.items()}
    metrics_dir = metrics_dir or image_dir
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path = os.path.join(metrics_dir, "fusion_metrics.txt")
    with open(metrics_path, "w") as handle:
        handle.write("\t".join(METRICS) + "\n")
        handle.write("\t".join(f"{summary[key]:.6f}" for key in METRICS) + "\n")
    print("Fusion metrics:", " ".join(f"{key}={summary[key]:.6f}" for key in METRICS))
    return summary


def generate_fusion_images(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_fusion(args, device)
    os.makedirs(args.save_dir, exist_ok=True)
    dataset = MSRS_dataset(
        args.root_path, "test",
        transform=transforms.Compose([Generator(output_size=None)]),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    is_tno = "tno" in os.path.normpath(args.root_path).lower()
    with torch.no_grad():
        for batch in tqdm(loader, desc="fusing", ncols=80):
            y = batch["image_vis_y"].to(device)
            infrared = batch["image_ir"].to(device)
            cb = batch["image_vis_cb"].to(device)
            cr = batch["image_vis_cr"].to(device)
            fused, _, _ = model(y, infrared)
            fused = fused.clamp(0, 1)
            output = fused[0] if is_tno else YCbCr2RGB(fused, cb, cr)[0]
            save_img_single(tensor2img(output), os.path.join(args.save_dir, batch["name"][0]))


def test_fusion(args):
    generate_fusion_images(args)
    return evaluate_fusion(args.root_path, args.save_dir, getattr(args, "metrics_dir", None))


def test_seg(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg = BiSeNet(args.num_classes).to(device)
    load_state(seg, args.seg_pretrain, device)
    seg.eval()
    image_names = sorted(
        name for name in os.listdir(args.seg_image_dir)
        if name.lower().endswith((".bmp", ".tif", ".jpg", ".jpeg", ".png"))
    )
    confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    with torch.no_grad():
        for name in tqdm(image_names, desc="segmenting", ncols=80):
            image = cv2.imread(os.path.join(args.seg_image_dir, name), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(image.transpose(2, 0, 1)).float().div(255).unsqueeze(0).to(device)
            logits, _ = seg(tensor)
            prediction = logits.argmax(1).squeeze(0).cpu().numpy()
            if not args.label_dir:
                continue
            label = cv2.imread(os.path.join(args.label_dir, name), cv2.IMREAD_GRAYSCALE)
            if label is None:
                continue
            if label.shape != prediction.shape:
                label = cv2.resize(label, (prediction.shape[1], prediction.shape[0]), interpolation=cv2.INTER_NEAREST)
            valid = (label >= 0) & (label < args.num_classes)
            confusion += np.bincount(
                args.num_classes * label[valid].astype(np.int64) + prediction[valid],
                minlength=args.num_classes ** 2,
            ).reshape(args.num_classes, args.num_classes)

    if not args.label_dir:
        print("Segmentation completed; labels were not supplied, so metrics were not calculated.")
        return None
    true_positive = np.diag(confusion).astype(np.float64)
    iou = true_positive / np.maximum(confusion.sum(1) + confusion.sum(0) - true_positive, 1)
    f1 = 2 * true_positive / np.maximum(confusion.sum(1) + confusion.sum(0), 1)
    pixel_accuracy = true_positive / np.maximum(confusion.sum(1), 1)
    result = {
        "mIoU": float(iou.mean()),
        "mF1": float(f1.mean()),
        "mPA": float(pixel_accuracy.mean()),
    }
    os.makedirs(args.save_dir, exist_ok=True)
    metrics_path = os.path.join(args.save_dir, "segmentation_metrics.txt")
    with open(metrics_path, "w") as handle:
        handle.write("mIoU\tmF1\tmPA\n")
        handle.write("\t".join(f"{result[key]:.6f}" for key in ("mIoU", "mF1", "mPA")) + "\n")
    print("Segmentation metrics:", result)
    return result


if __name__ == "__main__":
    from train import build_parser

    args = build_parser().parse_args()
    if args.mode == "test_fusion":
        if not args.fusion_pretrain:
            raise ValueError("--fusion_pretrain is required for test_fusion")
        args.save_dir = args.test_save_dir
        test_fusion(args)
    elif args.mode == "test_seg":
        if not args.seg_image_dir:
            raise ValueError("--seg_image_dir is required for test_seg")
        args.save_dir = args.test_save_dir
        if not args.label_dir:
            args.label_dir = os.path.join(args.root_path, "test", "Segmentation_labels")
        test_seg(args)
    else:
        raise ValueError("test.py only supports --mode test_fusion or --mode test_seg")
