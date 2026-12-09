import glob
import os
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset

from utils.common import RGB2YCbCr


def prepare_data_path(dataset_path):
    filenames = os.listdir(dataset_path)
    data_dir = dataset_path
    filepath = glob.glob(os.path.join(data_dir, "*.bmp"))
    filepath.extend(glob.glob(os.path.join(data_dir, "*.tif")))
    filepath.extend(glob.glob(os.path.join(data_dir, "*.jpg")))
    filepath.extend(glob.glob(os.path.join(data_dir, "*.png")))
    filepath.sort()
    filenames.sort()
    return filepath, filenames


class Generator(object):
    def __init__(self, output_size=None, random_crop=False):
        """
        Args:
            output_size: 输出尺寸 [H, W]。训练时通常作为随机裁剪尺寸。
            random_crop: True 表示同步随机裁剪；False 表示固定 resize。
        """
        self.output_size = output_size
        self.random_crop = random_crop

    @staticmethod   # 静态方法
    def _pad_to_size(image, target_h, target_w):
        """如果原图小于裁剪尺寸，用边界复制 padding 到足够大。"""
        h, w = image.shape[:2]
        pad_h = max(target_h - h, 0)
        pad_w = max(target_w - w, 0)
        if pad_h == 0 and pad_w == 0:
            return image
        return cv2.copyMakeBorder(
            image,
            0,
            pad_h,
            0,
            pad_w,
            borderType=cv2.BORDER_REPLICATE,
        )

    def _sync_random_crop(self, image_vis, image_ir):
        """可见光和红外使用同一个随机裁剪框，保证空间对齐。"""
        crop_h, crop_w = self.output_size
        image_vis = self._pad_to_size(image_vis, crop_h, crop_w)
        image_ir = self._pad_to_size(image_ir, crop_h, crop_w)

        h, w = image_ir.shape[:2]
        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)

        image_vis = image_vis[top:top + crop_h, left:left + crop_w]
        image_ir = image_ir[top:top + crop_h, left:left + crop_w]
        return image_vis, image_ir

    def __call__(self, sample):  #真正执行预处理
        image_vis, image_ir = sample["image_vis"], sample["image_ir"]

        if self.output_size:
            if self.random_crop:
                image_vis, image_ir = self._sync_random_crop(image_vis, image_ir)
            else:
                image_vis = cv2.resize(image_vis, (self.output_size[1], self.output_size[0]))
                image_ir = cv2.resize(image_ir, (self.output_size[1], self.output_size[0]))

        image_vis = (
            np.asarray(Image.fromarray(image_vis), dtype=np.float32).transpose((2, 0, 1))
            / 255.0
        )
        image_ir = np.asarray(Image.fromarray(image_ir), dtype=np.float32) / 255.0
        image_ir = np.expand_dims(image_ir, axis=0)

        image_vis = torch.from_numpy(image_vis)
        image_ir = torch.from_numpy(image_ir)
        image_vis_y, image_vis_cb, image_vis_cr = RGB2YCbCr(image_vis)

        sample = {
            "image_vis_y": image_vis_y,
            "image_ir": image_ir,
            "image_vis_cb": image_vis_cb,
            "image_vis_cr": image_vis_cr,
        }
        return sample


class MSRS_dataset(Dataset):
    def __init__(self, base_dir, split, transform=None):
        self.data_dir = base_dir
        assert split in ["train", "test"], 'split must be "train"|"test"'
        self.transform = transform

        if split == "train":
            self.data_dir_vis = os.path.join(self.data_dir, "train", "vi")
            self.data_dir_ir = os.path.join(self.data_dir, "train", "ir")
        else:
            self.data_dir_vis = os.path.join(self.data_dir, "test", "vi")
            self.data_dir_ir = os.path.join(self.data_dir, "test", "ir")

        self.filepath_vis, self.filenames_vis = prepare_data_path(self.data_dir_vis)
        self.filepath_ir, self.filenames_ir = prepare_data_path(self.data_dir_ir)

        self.split = split
        self.length = min(len(self.filenames_vis), len(self.filenames_ir))

    def __getitem__(self, index):
        vis_path = self.filepath_vis[index]
        ir_path = self.filepath_ir[index]

        #image_vis = np.array(Image.open(vis_path))
        image_vis = np.array(Image.open(vis_path).convert("RGB"))
        image_ir = Image.open(ir_path).convert("L")
        image_ir = np.array(image_ir)

        sample = {"image_vis": image_vis, "image_ir": image_ir}
        if self.transform:
            sample = self.transform(sample)
        sample["name"] = self.filenames_vis[index]
        return sample

    def __len__(self):
        return self.length
