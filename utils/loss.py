import torch
import torch.nn as nn
import torch.nn.functional as F


class Int_loss(nn.Module):
    def __init__(self):
        super(Int_loss, self).__init__()

    def forward(self, image_y, image_ir, fuse_y):
        intensity_max = torch.max(image_y, image_ir)
        loss_intensity = F.l1_loss(fuse_y, intensity_max)

        return loss_intensity


class Grad_loss(nn.Module):
    def __init__(self):
        super(Grad_loss, self).__init__()
        self.sobel = Sobel_xy()

    def forward(self, image_y, image_ir, fuse_y):
        image_y_grad = self.sobel(image_y)
        image_ir_grad = self.sobel(image_ir)
        grad_max = torch.max(image_y_grad, image_ir_grad)
        fuse_y_grad = self.sobel(fuse_y)
        loss_grad = F.l1_loss(grad_max, fuse_y_grad)

        return loss_grad


class MultiScaleHighFreqLoss(nn.Module):
    """Preserve spatially aligned source details at multiple resolutions."""

    def __init__(self, scales=(1, 2, 4)):
        super().__init__()
        self.scales = scales
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0],
             [1.0, -4.0, 1.0],
             [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("kernel", kernel)

    def _laplacian(self, image):
        return F.conv2d(image, self.kernel, padding=1)

    def forward(self, image_y, image_ir, fuse_y):
        total_loss = fuse_y.new_zeros(())
        valid_scales = 0

        for scale in self.scales:
            if min(image_y.shape[-2:]) < scale:
                continue
            valid_scales += 1
            if scale == 1:
                vis, ir, fused = image_y, image_ir, fuse_y
            else:
                vis = F.avg_pool2d(image_y, kernel_size=scale, stride=scale)
                ir = F.avg_pool2d(image_ir, kernel_size=scale, stride=scale)
                fused = F.avg_pool2d(fuse_y, kernel_size=scale, stride=scale)

            vis_high = self._laplacian(vis)
            ir_high = self._laplacian(ir)
            fused_high = self._laplacian(fused)
            target_high = torch.where(
                vis_high.abs() >= ir_high.abs(), vis_high, ir_high
            )
            total_loss = total_loss + F.l1_loss(fused_high, target_high)

        if valid_scales == 0:
            return fuse_y.sum() * 0.0
        return total_loss / valid_scales


class SSIMLoss(nn.Module):
    """Differentiable single-channel SSIM loss for [0, 1] images."""

    def __init__(self, window_size=11, c1=0.01 ** 2, c2=0.03 ** 2):
        super().__init__()
        self.window_size = window_size
        self.padding = window_size // 2
        self.c1 = c1
        self.c2 = c2

    def forward(self, image, reference):
        image = image.clamp(0.0, 1.0)
        reference = reference.clamp(0.0, 1.0)
        mu_image = F.avg_pool2d(
            image, self.window_size, stride=1, padding=self.padding
        )
        mu_reference = F.avg_pool2d(
            reference, self.window_size, stride=1, padding=self.padding
        )
        mu_image_sq = mu_image.square()
        mu_reference_sq = mu_reference.square()
        mu_product = mu_image * mu_reference

        sigma_image_sq = F.avg_pool2d(
            image * image, self.window_size, stride=1, padding=self.padding
        ) - mu_image_sq
        sigma_reference_sq = F.avg_pool2d(
            reference * reference, self.window_size, stride=1, padding=self.padding
        ) - mu_reference_sq
        sigma_product = F.avg_pool2d(
            image * reference, self.window_size, stride=1, padding=self.padding
        ) - mu_product

        numerator = (2 * mu_product + self.c1) * (2 * sigma_product + self.c2)
        denominator = (
            (mu_image_sq + mu_reference_sq + self.c1)
            * (sigma_image_sq + sigma_reference_sq + self.c2)
            + 1e-8
        )
        ssim = numerator / denominator
        return (1.0 - ssim.clamp(-1.0, 1.0)).mean()


class Sobel_xy(nn.Module):
    def __init__(self):
        super(Sobel_xy, self).__init__()
        kernel_x = [[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]]
        kernel_y = [[1, 2, 1],
                    [0, 0, 0],
                    [-1, -2, -1]]
        kernel_x = torch.FloatTensor(kernel_x).unsqueeze(0).unsqueeze(0)
        kernel_y = torch.FloatTensor(kernel_y).unsqueeze(0).unsqueeze(0)
        self.register_buffer("weight_x", kernel_x)
        self.register_buffer("weight_y", kernel_y)

    def forward(self, x):
        sobel_x = F.conv2d(x, self.weight_x, padding=1)
        sobel_y = F.conv2d(x, self.weight_y, padding=1)
        return torch.abs(sobel_x) + torch.abs(sobel_y)
