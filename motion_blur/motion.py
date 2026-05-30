import argparse
import json
import os
import sys
import tqdm
from omegaconf import OmegaConf
import wandb
import numpy as np
from huggingface_hub import hf_hub_download
import imageio
import lpips as lpips_lib
from restor_demo import process_images,get_weights_and_parameters
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import cv2
from gaussian_renderer import render_predicted
from scene.gaussian_predictor import GaussianSplatPredictor
from datasets.dataset_factory import get_dataset
from utils.loss_utils import ssim as ssim_fn
import time
from runpy import run_path

def apply_motion_blur_batch(batch, degree=12, angle=45):
    """
    给一个形状为 [4, 1, 3, 128, 128] 的 batch 中每张图片加运动模糊。
    """
    batch_blurred = []

    for i in range(batch.shape[0]):  # 遍历每个图像
        img = batch[i]  # 获取单张图片 [1, 3, 128, 128]
        img = img.squeeze(0)  # 去掉第一个维度，变为 [3, 128, 128]
        blurred_img = motion_blur(img, degree, angle)  # 给每张图像加运动模糊
        batch_blurred.append(blurred_img.unsqueeze(0).unsqueeze(0))  # 恢复维度，变回 [1，1, 3, 128, 128]

    # 将所有模糊的图像堆叠成一个新的 batch
    return torch.cat(batch_blurred, dim=0)  # [4, 1, 3, 128, 128]
def motion_blur(image, degree=12, angle=45):
    # 检查输入是否是 Tensor，且确保是 3 通道 (C, H, W)
    if isinstance(image, torch.Tensor):
        # 如果是 Tensor，将其转换为 NumPy 数组进行 OpenCV 操作
        image = image.permute(1, 2, 0).cpu().numpy()  # 从 [C, H, W] 转换为 [H, W, C]

    # 生成运动模糊 kernel
    M = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)
    motion_blur_kernel = np.diag(np.ones(degree))
    motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, M, (degree, degree))
    motion_blur_kernel = motion_blur_kernel / degree

    # 应用运动模糊
    blurred = cv2.filter2D(image, -1, motion_blur_kernel)

    # 归一化至 0-255 范围
    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    blurred = np.array(blurred, dtype=np.uint8)

    # 如果需要将其转换回 Tensor
    blurred_tensor = torch.tensor(blurred).permute(2, 0, 1).float() / 255.0  # [C, H, W] 格式并归一化

    return blurred_tensor