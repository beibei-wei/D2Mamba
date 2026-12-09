# D2Mamba

**D2Mamba: Dual-Domain Infrared-Visible Image Fusion with Semantic Guidance**  
Authors: Beibei Wei et al.

D2Mamba is an infrared-visible image fusion method that combines spatial-frequency dual-domain modeling with semantic guidance. This guide is based on the experimental reproduction report and covers environment setup, data preparation, pretrained weights, training, and testing. Run all commands from the root directory of the model code.

## 1. Environment Setup

| Dependency / Framework | Version |
| --- | --- |
| Python | 3.11 |
| PyTorch | 2.7.1 + cu118 |
| CUDA | 11.8 |
| causal-conv1d | 1.5.4 |
| mamba-ssm | 2.3.0 |

When running the official source code, use versions of `causal-conv1d` and `mamba-ssm` compatible with the environment above. Install any additional dependencies required by the code.

## 2. Pretrained Weights

- Archive: `D2Mamba.zip`
- Download: [Baidu Netdisk](https://pan.baidu.com/s/1zDAQN4aZyZhz81aC9MOJdA?pwd=bsac)
- Access code: `bsac`

After downloading and extracting the archive, replace the checkpoint paths in the commands with the actual file paths. Below, `./checkpoints/model_final.pth` is an example path for the pretrained segmentation checkpoint, and `./checkpoints/fusion_best.pth` is an example path for the fusion checkpoint. These paths do not specify the actual directory structure inside the archive.

## 3. Data Preparation

Organize the datasets as follows:

```text
git_D2Mamba/
├── MSRS/
│   ├── train/
│   │   ├── ir/
│   │   ├── vi/
│   │   └── Segmentation_labels/
│   └── test/
│       ├── ir/
│       ├── vi/
│       └── Segmentation_labels/
├── MFNet/
│   ├── train/
│   │   ├── ir/
│   │   └── vi/
│   └── test/
│       ├── ir/
│       ├── vi/
│       └── label/
└── LLVIP/
    ├── train/
    │   ├── ir/
    │   └── vi/
    └── test/
        ├── ir/
        └── vi/
```

The `ir` and `vi` directories contain infrared and visible images, respectively. Image pairs must correspond one-to-one and have matching filenames. Set `--root_path` to the dataset root, such as `./MSRS`, `./MFNet`, or `./LLVIP`. Semantic-guided training and segmentation evaluation require corresponding semantic segmentation labels.

## 4. Training

Run fusion training followed by semantic-guided fine-tuning on MSRS:

```bash
python train.py --mode full_pipeline --root_path ./MSRS --seg_pretrain ./checkpoints/model_final.pth --fusion_epochs 100 --finetune_epochs 20 --batch_size 20 --img_size 128 --lr 0.001 --test_save_dir ./results/MSRS --gpu 0
```

This command performs 100 epochs of fusion training followed by 20 epochs of semantic-guided fine-tuning. Set `--seg_pretrain` to the actual pretrained segmentation checkpoint path.

Main arguments (defaults are taken from the reproduction report):

| Argument | Description | Default |
| --- | --- | --- |
| `--root_path` | Dataset root directory | `./MFNet` |
| `--fusion_epochs` | Total fusion training epochs | `100` |
| `--finetune_epochs` | Semantic-guided fine-tuning epochs | `20` |
| `--batch_size` | Training batch size per GPU | `20` |
| `--img_size` | Random crop size | `128` |
| `--lr` | Initial learning rate | `0.001` |
| `--stage1_epochs` | Epochs in the first stage of fusion training | `40` |
| `--stage2_lr` | Learning rate for the second stage of fusion training | `0.0005` |
| `--Interval` | Checkpoint saving interval | `50` |
| `--seed` | Random seed | `3408` |
| `--gpu` | GPU index, or `auto` for automatic selection | `auto` |
| `--output` | Root directory for saved checkpoints | `./checkpoints` |

Checkpoints and training logs are saved as follows:

```text
checkpoints/MSRS/<timestamp>/
├── fusion/                  # Fusion training checkpoints and logs
└── finetune_seg/
    ├── best.pth             # Fusion checkpoint with the lowest mean fine-tuning training loss
    └── epoch_*.pth          # Other checkpoints saved during fine-tuning
```

The full pipeline saves fused images before and after fine-tuning to `./results/MSRS/fusion/images/` and `./results/MSRS/finetune_seg/images/`, respectively.

## 5. Image Fusion Testing

Load a fusion checkpoint to generate fused images for the test set:

```bash
python train.py --mode test_fusion --root_path ./MSRS --fusion_pretrain ./checkpoints/fusion_best.pth --test_save_dir ./results/MSRS --gpu 0
```

Set `--fusion_pretrain` to the actual fusion checkpoint path. To test on MFNet or LLVIP, update `--root_path` and `--test_save_dir` accordingly.

The program saves fused images and computes EN, MI, SCD, VIFF, and Qabf. Outputs are organized as follows:

```text
results/MSRS/
├── <image_filename>
├── ...
└── fusion_metrics.txt       # Average fusion metrics over the test set
```

## 6. Semantic Segmentation Testing

Evaluate semantic segmentation on the generated fused images:

```bash
python eval.py --mode seg --image_dir ./results/MSRS --label_dir ./MSRS/test/Segmentation_labels --seg_pretrain ./checkpoints/model_final.pth --num_classes 9 --output_dir ./results/seg/MSRS
```

- `--image_dir`: Directory containing fused images to evaluate. For images produced after fine-tuning in the full pipeline, use `./results/MSRS/finetune_seg/images`.
- `--label_dir`: Directory containing the corresponding semantic segmentation labels.
- `--seg_pretrain`: Path to the pretrained segmentation checkpoint.
- `--num_classes`: Number of segmentation classes; `9` in this MSRS example.
- `--output_dir`: Directory for segmentation outputs.

Output directory structure:

```text
results/seg/MSRS/
├── predictions/              # Single-channel class-index prediction maps
├── color_predictions/        # Colorized segmentation maps
└── segmentation_metrics.txt  # Per-class and average segmentation metrics
```
