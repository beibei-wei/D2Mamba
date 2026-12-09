import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MSRSSegDataset(Dataset):
    """MSRS visible/infrared pairs with 9-class segmentation labels."""

    def __init__(self, root_path, split="train", crop_size=None):
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        split_dir = "train" if split == "train" else "test"
        self.vis_dir = os.path.join(root_path, split_dir, "vi")
        self.ir_dir = os.path.join(root_path, split_dir, "ir")
        self.label_dir = os.path.join(root_path, split_dir, "Segmentation_labels")
        self.crop_size = crop_size if split == "train" else None
        if not os.path.isdir(self.label_dir):
            raise FileNotFoundError(
                f"Segmentation labels not found: {self.label_dir}"
            )

        self.names = []
        for name in sorted(os.listdir(self.vis_dir)):
            vis_path = os.path.join(self.vis_dir, name)
            ir_path = os.path.join(self.ir_dir, name)
            label_path = os.path.join(self.label_dir, name)
            if os.path.isfile(vis_path) and os.path.isfile(ir_path) and os.path.isfile(label_path):
                self.names.append(name)
        if not self.names:
            raise RuntimeError(f"No aligned MSRS samples found in {self.vis_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        vis = np.asarray(Image.open(os.path.join(self.vis_dir, name)).convert("RGB"), dtype=np.float32)
        ir = cv2.imread(os.path.join(self.ir_dir, name), cv2.IMREAD_GRAYSCALE)
        label = cv2.imread(os.path.join(self.label_dir, name), cv2.IMREAD_GRAYSCALE)
        if ir is None or label is None:
            raise FileNotFoundError(f"Missing pair or label for {name}")
        if vis.shape[:2] != ir.shape[:2] or vis.shape[:2] != label.shape[:2]:
            raise ValueError(f"Size mismatch for {name}: vis={vis.shape}, ir={ir.shape}, label={label.shape}")

        if self.crop_size is not None:
            crop_h = crop_w = int(self.crop_size)
            height, width = label.shape
            if height < crop_h or width < crop_w:
                raise ValueError(
                    f"Image {name} is smaller than crop size {self.crop_size}: "
                    f"got {height}x{width}"
                )
            top = np.random.randint(0, height - crop_h + 1)
            left = np.random.randint(0, width - crop_w + 1)
            vis = vis[top:top + crop_h, left:left + crop_w]
            ir = ir[top:top + crop_h, left:left + crop_w]
            label = label[top:top + crop_h, left:left + crop_w]

        vis = torch.from_numpy(vis.transpose(2, 0, 1) / 255.0).float()
        ir = torch.from_numpy((ir.astype(np.float32) / 255.0)[None]).float()
        label = torch.from_numpy(label.astype(np.int64))
        return vis, ir, label, name
