# 鏉ヨ嚜浜嶤DDFuse鐨勬祴鎸囨爣鐨勪唬鐮?
# 鍙洿鏀逛簡娴婼SIM鎸囨爣鐨勪唬鐮侊紝璁╂暟鎹寖鍥村埌255
import os

import numpy as np
import sklearn.metrics as skm
from scipy.signal import convolve2d
import math
import argparse
import cv2
from skimage.metrics import structural_similarity as ssim


class Evaluator():
    @classmethod
    def input_check(cls, imgF, imgA=None, imgB=None):
        if imgA is None:
            assert type(imgF) == np.ndarray, 'type error'
            assert len(imgF.shape) == 2, 'dimension error'
        else:
            assert type(imgF) == type(imgA) == type(imgB) == np.ndarray, 'type error'
            assert imgF.shape == imgA.shape == imgB.shape, 'shape error'
            assert len(imgF.shape) == 2, 'dimension error'

    @classmethod
    def EN(cls, img):  # entropy
        cls.input_check(img)
        a = np.uint8(np.round(img)).flatten()
        h = np.bincount(a) / a.shape[0]
        return -sum(h * np.log2(h + (h == 0)))

    @classmethod
    def SD(cls, img):
        cls.input_check(img)
        return np.std(img)

    @classmethod
    def SF(cls, img):
        cls.input_check(img)
        return np.sqrt(np.mean((img[:, 1:] - img[:, :-1]) ** 2) + np.mean((img[1:, :] - img[:-1, :]) ** 2))

    @classmethod
    def AG(cls, img):  # Average gradient
        cls.input_check(img)
        Gx, Gy = np.zeros_like(img), np.zeros_like(img)

        Gx[:, 0] = img[:, 1] - img[:, 0]
        Gx[:, -1] = img[:, -1] - img[:, -2]
        Gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2

        Gy[0, :] = img[1, :] - img[0, :]
        Gy[-1, :] = img[-1, :] - img[-2, :]
        Gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
        return np.mean(np.sqrt((Gx ** 2 + Gy ** 2) / 2))

    @classmethod
    def MI(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return skm.mutual_info_score(image_F.flatten(), image_A.flatten()) + skm.mutual_info_score(image_F.flatten(),
                                                                                                   image_B.flatten())

    @classmethod
    def MSE(cls, image_F, image_A, image_B):  # MSE
        cls.input_check(image_F, image_A, image_B)
        return (np.mean((image_A - image_F) ** 2) + np.mean((image_B - image_F) ** 2)) / 2

    @classmethod
    def CC(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        rAF = np.sum((image_A - np.mean(image_A)) * (image_F - np.mean(image_F))) / np.sqrt(
            (np.sum((image_A - np.mean(image_A)) ** 2)) * (np.sum((image_F - np.mean(image_F)) ** 2)))
        rBF = np.sum((image_B - np.mean(image_B)) * (image_F - np.mean(image_F))) / np.sqrt(
            (np.sum((image_B - np.mean(image_B)) ** 2)) * (np.sum((image_F - np.mean(image_F)) ** 2)))
        return (rAF + rBF) / 2

    @classmethod
    def PSNR(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return 10 * np.log10(np.max(image_F) ** 2 / cls.MSE(image_F, image_A, image_B))

    @classmethod
    def SCD(cls, image_F, image_A, image_B):  # The sum of the correlations of differences
        cls.input_check(image_F, image_A, image_B)
        imgF_A = image_F - image_A
        imgF_B = image_F - image_B
        corr1 = np.sum((image_A - np.mean(image_A)) * (imgF_B - np.mean(imgF_B))) / np.sqrt(
            (np.sum((image_A - np.mean(image_A)) ** 2)) * (np.sum((imgF_B - np.mean(imgF_B)) ** 2)))
        corr2 = np.sum((image_B - np.mean(image_B)) * (imgF_A - np.mean(imgF_A))) / np.sqrt(
            (np.sum((image_B - np.mean(image_B)) ** 2)) * (np.sum((imgF_A - np.mean(imgF_A)) ** 2)))
        return corr1 + corr2

    @classmethod
    def VIFF(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return cls.compare_viff(image_A, image_F) + cls.compare_viff(image_B, image_F)

    @classmethod
    def compare_viff(cls, ref, dist):  # viff of a pair of pictures
        sigma_nsq = 2
        eps = 1e-10

        num = 0.0
        den = 0.0
        for scale in range(1, 5):

            N = 2 ** (4 - scale + 1) + 1
            sd = N / 5.0

            # Create a Gaussian kernel as MATLAB's
            m, n = [(ss - 1.) / 2. for ss in (N, N)]
            y, x = np.ogrid[-m:m + 1, -n:n + 1]
            h = np.exp(-(x * x + y * y) / (2. * sd * sd))
            h[h < np.finfo(h.dtype).eps * h.max()] = 0
            sumh = h.sum()
            if sumh != 0:
                win = h / sumh

            if scale > 1:
                ref = convolve2d(ref, np.rot90(win, 2), mode='valid')
                dist = convolve2d(dist, np.rot90(win, 2), mode='valid')
                ref = ref[::2, ::2]
                dist = dist[::2, ::2]

            mu1 = convolve2d(ref, np.rot90(win, 2), mode='valid')
            mu2 = convolve2d(dist, np.rot90(win, 2), mode='valid')
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            sigma1_sq = convolve2d(ref * ref, np.rot90(win, 2), mode='valid') - mu1_sq
            sigma2_sq = convolve2d(dist * dist, np.rot90(win, 2), mode='valid') - mu2_sq
            sigma12 = convolve2d(ref * dist, np.rot90(win, 2), mode='valid') - mu1_mu2

            sigma1_sq[sigma1_sq < 0] = 0
            sigma2_sq[sigma2_sq < 0] = 0

            g = sigma12 / (sigma1_sq + eps)
            sv_sq = sigma2_sq - g * sigma12

            g[sigma1_sq < eps] = 0
            sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
            sigma1_sq[sigma1_sq < eps] = 0

            g[sigma2_sq < eps] = 0
            sv_sq[sigma2_sq < eps] = 0

            sv_sq[g < 0] = sigma2_sq[g < 0]
            g[g < 0] = 0
            sv_sq[sv_sq <= eps] = eps

            num += np.sum(np.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)))
            den += np.sum(np.log10(1 + sigma1_sq / sigma_nsq))

        vifp = num / den

        if np.isnan(vifp):
            return 1.0
        else:
            return vifp

    @classmethod
    def Qabf(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        gA, aA = cls.Qabf_getArray(image_A)
        gB, aB = cls.Qabf_getArray(image_B)
        gF, aF = cls.Qabf_getArray(image_F)
        QAF = cls.Qabf_getQabf(aA, gA, aF, gF)
        QBF = cls.Qabf_getQabf(aB, gB, aF, gF)

        # 璁＄畻QABF
        deno = np.sum(gA + gB)
        nume = np.sum(np.multiply(QAF, gA) + np.multiply(QBF, gB))
        return nume / deno

    @classmethod
    def Qabf_getArray(cls, img):
        # Sobel Operator Sobel
        h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).astype(np.float32)
        h2 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]).astype(np.float32)
        h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).astype(np.float32)

        SAx = convolve2d(img, h3, mode='same')
        SAy = convolve2d(img, h1, mode='same')
        gA = np.sqrt(np.multiply(SAx, SAx) + np.multiply(SAy, SAy))
        aA = np.zeros_like(img)
        aA[SAx == 0] = math.pi / 2
        aA[SAx != 0] = np.arctan(SAy[SAx != 0] / SAx[SAx != 0])
        return gA, aA

    @classmethod
    def Qabf_getQabf(cls, aA, gA, aF, gF):
        L = 1
        Tg = 0.9994
        kg = -15
        Dg = 0.5
        Ta = 0.9879
        ka = -22
        Da = 0.8
        GAF, AAF, QgAF, QaAF, QAF = np.zeros_like(aA), np.zeros_like(aA), np.zeros_like(aA), np.zeros_like(
            aA), np.zeros_like(aA)
        GAF[gA > gF] = gF[gA > gF] / gA[gA > gF]
        GAF[gA == gF] = gF[gA == gF]
        GAF[gA < gF] = gA[gA < gF] / gF[gA < gF]
        AAF = 1 - np.abs(aA - aF) / (math.pi / 2)
        QgAF = Tg / (1 + np.exp(kg * (GAF - Dg)))
        QaAF = Ta / (1 + np.exp(ka * (AAF - Da)))
        QAF = QgAF * QaAF
        return QAF

    @classmethod
    def SSIM(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return ssim(image_F, image_A, data_range=255.0) + ssim(image_F, image_B, data_range=255.0)


METRIC_NAMES = ["EN", "MI", "SCD", "VIFF", "Qabf"]


def collect_images(directory):
    image_map = {}
    extensions = (".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png")
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            if filename.lower().endswith(extensions):
                image_map.setdefault(os.path.splitext(filename)[0], os.path.join(root, filename))
    return image_map


def initialize_worker():
    # Avoid nested OpenCV thread pools when multiple processes are active.
    cv2.setNumThreads(1)


def evaluate_one_image(task):
    stem, fused_path, visible_path, infrared_path = task
    if visible_path is None or infrared_path is None:
        return stem, None, "missing source image"
    images = [cv2.imread(path, cv2.IMREAD_GRAYSCALE)
              for path in (fused_path, visible_path, infrared_path)]
    if any(image is None for image in images):
        return stem, None, "image read failed"
    image_f, image_a, image_b = [image.astype(np.float32) for image in images]
    if image_a.shape != image_f.shape:
        image_a = cv2.resize(image_a, (image_f.shape[1], image_f.shape[0]))
    if image_b.shape != image_f.shape:
        image_b = cv2.resize(image_b, (image_f.shape[1], image_f.shape[0]))
    metrics = {
        "EN": Evaluator.EN(image_f),
        "MI": Evaluator.MI(image_f, image_a, image_b),
        "SCD": Evaluator.SCD(image_f, image_a, image_b),
        "VIFF": Evaluator.VIFF(image_f, image_a, image_b),
        "Qabf": Evaluator.Qabf(image_f, image_a, image_b),
    }
    return stem, metrics, None


def run_evaluation(args):
    import multiprocessing as mp
    import sys

    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    for directory in (args.fused, args.visible, args.infrared):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
    fused = collect_images(args.fused)
    visible = collect_images(args.visible)
    infrared = collect_images(args.infrared)
    tasks = [(stem, fused[stem], visible.get(stem), infrared.get(stem))
             for stem in sorted(fused)]
    if not any(task[2] is not None and task[3] is not None for task in tasks):
        raise FileNotFoundError("No matched image pairs found")

    log_path = os.path.join(args.fused, "evaluation_metrics.txt")
    results_by_name = {}
    pool = None
    try:
        if args.workers == 1:
            initialize_worker()
            results = map(evaluate_one_image, tasks)
        else:
            pool = mp.get_context("spawn").Pool(
                processes=min(args.workers, len(tasks)), initializer=initialize_worker
            )
            results = pool.imap_unordered(evaluate_one_image, tasks, chunksize=1)
        with open(log_path, "w", encoding="utf-8") as log_file:
            header = "\t".join(["image"] + METRIC_NAMES)
            print(header, flush=True)
            log_file.write(header + "\n")
            log_file.flush()
            total = len(tasks)
            skipped = 0
            print(f"Progress: 0/{total} (0.0%) | completed=0 | skipped=0",
                  file=sys.stderr, flush=True)
            for processed, (stem, metrics, error) in enumerate(results, start=1):
                skipped += int(error is not None)
                print(
                    f"Progress: {processed}/{total} ({processed / total:.1%})"
                    f" | completed={processed - skipped} | skipped={skipped}",
                    file=sys.stderr, flush=True,
                )
                if error:
                    print(f"{stem}: skipped ({error})", file=sys.stderr, flush=True)
                    continue
                results_by_name[stem] = metrics
                line = "\t".join([stem] + [f"{metrics[name]:.6f}" for name in METRIC_NAMES])
                print(line, flush=True)
                log_file.write(line + "\n")
                log_file.flush()
            if not results_by_name:
                raise ValueError("No readable matched image pairs found")
            # Fixed order keeps averages independent of process completion order.
            summary = {name: float(np.mean([results_by_name[stem][name]
                       for stem in sorted(results_by_name)])) for name in METRIC_NAMES}
            log_file.write("\t".join(["AVERAGE"] +
                           [f"{summary[name]:.6f}" for name in METRIC_NAMES]) + "\n")
            log_file.flush()
        if pool is not None:
            pool.close()
    except BaseException:
        if pool is not None:
            pool.terminate()
        raise
    finally:
        if pool is not None:
            pool.join()
    print("\t".join(["method", "matched"] + METRIC_NAMES), flush=True)
    print("\t".join(["ours_D2Mamba", str(len(results_by_name))] +
                    [f"{summary[name]:.6f}" for name in METRIC_NAMES]), flush=True)
    print(f"Per-image metrics saved to: {log_path}", flush=True)
    print("-" * 10, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate image-fusion metrics")
    parser.add_argument("--fused", default='/root/NewFolder/mamba22/results/LLVIP(MSRS)')
    parser.add_argument("--visible", default='../../../LLVIP/test/vi')
    parser.add_argument("--infrared", default='../../../LLVIP/test/ir')
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Number of image evaluation processes; 1 runs serially")
    args = parser.parse_args()
    print("dataset LLVIP", flush=True)
    run_evaluation(args)
