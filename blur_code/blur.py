# save as motion_blur_demo.py

import torch
import cv2
import numpy as np
from PIL import Image
import argparse
import os

def motion_blur(image, degree=3, angle=45):
    """
    对输入图像应用运动模糊
    image: torch.Tensor 或 np.ndarray，格式 [C,H,W] 或 [H,W,C]
    degree: 模糊强度
    angle: 模糊方向
    """
    # 如果是 Tensor，转换为 NumPy
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()  # [H,W,C]

    # 生成运动模糊 kernel
    M = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)
    motion_blur_kernel = np.diag(np.ones(degree))
    motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, M, (degree, degree))
    motion_blur_kernel = motion_blur_kernel / degree

    # 应用运动模糊
    blurred = cv2.filter2D(image, -1, motion_blur_kernel)

    # 归一化至 0-255
    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    blurred = np.array(blurred, dtype=np.uint8)

    # 转回 Tensor
    blurred_tensor = torch.tensor(blurred).permute(2, 0, 1).float() / 255.0  # [C,H,W]
    return blurred_tensor

def main(input_path, output_path, degree=3, angle=45):
    # 读取 PNG
    image = Image.open(input_path).convert('RGB')
    image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0  # [C,H,W]

    # 模糊
    blurred_tensor = motion_blur(image, degree, angle)

    # 转回 PIL 保存
    blurred_image = (blurred_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(blurred_image).save(output_path)
    print(f"Saved blurred image to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='输入 PNG 文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出 PNG 文件路径')
    parser.add_argument('--degree', type=int, default=3, help='运动模糊强度')
    parser.add_argument('--angle', type=float, default=45, help='运动模糊角度')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    main(args.input, args.output, args.degree, args.angle)
