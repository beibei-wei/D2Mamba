import argparse
import os

import cv2
import numpy as np
from contextlib import nullcontext
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable



IMAGE_EXTENSIONS = (".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png")


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate segmentation from model inference or saved class-ID masks")
    parser.add_argument("--mode",default="seg")
    parser.add_argument("--image_dir",default="./results/seg/MSRS")
    parser.add_argument("--output_dir", default="./results/seg/seg_results")
    parser.add_argument("--label_dir", default="./MSRS/test/Segmentation_labels"  )
    parser.add_argument("--seg_pretrain",default="./checkpoints/model_final.pth")
    parser.add_argument("--num_classes",type=int,default=9 )
    parser.add_argument("--num_workers",type=int,default=1 )
    return parser


def _image_names(image_dir):
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    return sorted(
        name for name in os.listdir(image_dir)
        if name.lower().endswith(IMAGE_EXTENSIONS)
        and os.path.isfile(os.path.join(image_dir, name))
    )


def _label_paths_by_stem(label_dir):
    paths = {}
    for name in _image_names(label_dir):
        stem = os.path.splitext(name)[0]
        if stem in paths:
            raise ValueError(
                f"Multiple labels have the same filename stem {stem!r}: "
                f"{paths[stem]} and {os.path.join(label_dir, name)}"
            )
        paths[stem] = os.path.join(label_dir, name)
    return paths


def evaluate_seg(args):
    if not args.label_dir:
        raise ValueError("--label_dir is required for segmentation evaluation")
    if not os.path.isdir(args.label_dir):
        raise FileNotFoundError(f"Label directory not found: {args.label_dir}")
    if args.num_classes <= 0:
        raise ValueError("--num_classes must be positive")
    label_paths = _label_paths_by_stem(args.label_dir)
    mode = getattr(args, "mode", "seg")
    output_dir = args.output_dir or args.image_dir
    os.makedirs(output_dir, exist_ok=True)
    prediction_dir = None
    color_prediction_dir = os.path.join(output_dir, "color_predictions")
    os.makedirs(color_prediction_dir, exist_ok=True)
    # Fixed BGR colors (OpenCV order), corresponding to RGB:
    # 0 black, 1 blue, 2 green, 3 red, 4 cyan, 5 yellow,
    # 6 magenta, 7 white, 8 orange.
    fixed_palette = np.array(
        [
            (0, 0, 0),       # unlabelled: black
            (255, 0, 0),     # car: blue
            (0, 255, 0),     # person: green
            (0, 0, 255),     # bike: red
            (255, 255, 0),   # curve: cyan
            (0, 255, 255),   # car_stop: yellow
            (255, 0, 255),   # guardrail: magenta
            (255, 255, 255), # color_cone: white
            (0, 128, 255),   # bump: orange
        ],
        dtype=np.uint8,
    )
    if args.num_classes > len(fixed_palette):
        raise ValueError("The fixed color palette supports at most 9 classes")
    class_colors = fixed_palette[:args.num_classes]
    inference_context = nullcontext()
    if mode == "seg":
        import torch
        from models.segnet import BiSeNet

        if not os.path.isfile(args.seg_pretrain):
            raise FileNotFoundError(f"Segmentation checkpoint not found: {args.seg_pretrain}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BiSeNet(args.num_classes).to(device)
        state = torch.load(args.seg_pretrain, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=False)
        model.eval()
        prediction_dir = os.path.join(output_dir, "predictions")
        os.makedirs(prediction_dir, exist_ok=True)
        inference_context = torch.no_grad()

    confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    skipped = 0
    matched = 0
    with inference_context:
        for name in tqdm(_image_names(args.image_dir), desc="segmentation metrics"):
            label_path = label_paths.get(os.path.splitext(name)[0])
            if label_path is None:
                skipped += 1
                continue
            image = cv2.imread(os.path.join(args.image_dir, name),
                               cv2.IMREAD_COLOR if mode == "seg" else cv2.IMREAD_UNCHANGED)
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            if image is None or label is None:
                skipped += 1
                continue
            if mode == "seg":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                tensor = torch.from_numpy(image.transpose(2, 0, 1)).float().div(255).unsqueeze(0).to(device)
                logits, _ = model(tensor)
                prediction = logits.argmax(1).squeeze(0).cpu().numpy()
                prediction_name = os.path.splitext(name)[0] + ".png"
                saved = cv2.imwrite(
                    os.path.join(prediction_dir, prediction_name),
                    prediction.astype(np.uint8),
                )
                if not saved:
                    raise OSError(f"Failed to save prediction: {prediction_name}")
            else:
                if image.ndim != 2 or not np.issubdtype(image.dtype, np.integer):
                    raise ValueError(
                        f"Prediction {name} must be a single-channel integer class-ID mask; "
                        "RGB color visualizations are not supported"
                    )
                prediction = image.astype(np.int64)
                if np.any((prediction < 0) | (prediction >= args.num_classes)):
                    raise ValueError(
                        f"Prediction {name} contains class IDs outside "
                        f"0..{args.num_classes - 1}"
                    )
            color_prediction = class_colors[prediction.astype(np.int64)]
            color_name = os.path.splitext(name)[0] + ".png"
            if not cv2.imwrite(
                os.path.join(color_prediction_dir, color_name), color_prediction
            ):
                raise OSError(f"Failed to save color prediction: {color_name}")
            matched += 1
            if label.shape != prediction.shape:
                label = cv2.resize(label, (prediction.shape[1], prediction.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
            valid = (label >= 0) & (label < args.num_classes)
            confusion += np.bincount(
                args.num_classes * label[valid].astype(np.int64) + prediction[valid],
                minlength=args.num_classes ** 2,
            ).reshape(args.num_classes, args.num_classes)

    if matched == 0 or confusion.sum() == 0:
        raise RuntimeError("No matched images with valid label pixels were found")

    true_positive = np.diag(confusion).astype(np.float64)
    iou = true_positive / np.maximum(confusion.sum(1) + confusion.sum(0) - true_positive, 1)
    f1 = 2 * true_positive / np.maximum(confusion.sum(1) + confusion.sum(0), 1)
    pa = true_positive / np.maximum(confusion.sum(1), 1)
    result = {"mIoU": float(iou.mean()), "mF1": float(f1.mean()), "mPA": float(pa.mean())}

    output_dir = args.output_dir or args.image_dir
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "segmentation_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        handle.write(chr(9).join(["class", "IoU", "F1", "PA"]) + chr(10))
        for class_id in range(args.num_classes):
            handle.write(
                chr(9).join(
                    [
                        f"class_{class_id}",
                        f"{iou[class_id]:.6f}",
                        f"{f1[class_id]:.6f}",
                        f"{pa[class_id]:.6f}",
                    ]
                )
                + chr(10)
            )
        handle.write(
            chr(9).join(
                [
                    "AVERAGE",
                    f"{result['mIoU']:.6f}",
                    f"{result['mF1']:.6f}",
                    f"{result['mPA']:.6f}",
                ]
            )
            + chr(10)
        )
    print("Segmentation metrics:", result)
    print(f"Matched images: {matched}; skipped: {skipped}")
    if prediction_dir is not None:
        print(f"Predictions saved to: {prediction_dir}")
    print(f"Color segmentation images saved to: {color_prediction_dir}")
    print(f"Saved to: {metrics_path}")
    return result


def main():
    args = build_parser().parse_args()
    evaluate_seg(args)


if __name__ == "__main__":
    main()
