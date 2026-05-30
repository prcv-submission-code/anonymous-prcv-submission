import re
import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
import os
import imageio as imageio
from scipy import signal
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motion_blur.generate_PSF import PSF
from motion_blur.generate_trajectory import Trajectory
import matplotlib
matplotlib.use('Agg')
from PIL import Image
import torchvision.transforms as T
import torchvision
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


def markov_blur(batch):  
    blur_list=[]  # [B, 1, 3, 128, 128]
    for i in range(batch.shape[0]):
        img = batch[i, 0].permute(1, 2, 0).cpu().numpy()  ##转为[128, 128, 3]
        # print(img.shape)
        trajectory = Trajectory(canvas=128, max_len=30, expl=0.003).fit()
        psf = PSF(canvas=128, trajectory=trajectory).fit()
        blur = BlurImage(img, PSFs=psf,
                  path__to_save=None, part=np.random.choice([1, 2, 3])).\
            blur_image(save=False, show=False)
        # print(type(blur))
        blur = np.stack(blur, axis=0)
        # print(torch.from_numpy(blur).shape)
        blur_tensor = torch.from_numpy(blur).permute(0, 3, 1,2) # [3, 128, 128]
        # print(blur_tensor.shape)
        blur_list.append(blur_tensor)
    batch = torch.stack(blur_list, dim=0)
    # 放到 CUDA
    batch = batch.to(torch.device('cuda'))
#     print(batch[0, 0, :, :, :].shape)

#         # 查看该切片的值
#     print(batch[0, 0, :, :, :].cpu().numpy())  # 如果你在 GPU 上，可以用 .cpu() 将张量移到 CPU
       # 确保图像的像素值范围是 [0, 1]
    # print(batch.dtype)
    # print(batch[2, :, :, :].shape)
    # blured = batch[2, :, :, :] * 1e9  # 将数据放大，调整到合适的范围
    # blured = torch.clamp(blured, 0, 1)  # 限制在 [0, 1] 范围内
    torchvision.utils.save_image(batch[0, :, :, :], 'blur0.png')
    torchvision.utils.save_image(batch[1, :, :, :], 'blur1.png')
    # torchvision.utils.save_image(batch[2, :, :, :], 'blur2.png')
    # torchvision.utils.save_image(batch[3, :, :, :], 'blur3.png')
    # print(batch.shape)
    return batch


def load_images_as_tensor(folder):
    """
    加载文件夹下所有图片为[B, 1, 3, 128, 128]的tensor
    """
    image_list = []
    transform = T.Compose([
        T.ToTensor(),  # [C, H, W], 0~1
    ])
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            img = Image.open(os.path.join(folder, fname)).convert('RGBA')
            img_tensor = transform(img)  # [3, 128, 128]
            image_list.append(img_tensor.unsqueeze(0))  # [1, 3, 128, 128]
    if len(image_list) == 0:
        raise RuntimeError('No images found in folder!')
    batch = torch.stack(image_list, dim=0)  # [B, 1, 3, 128, 128]
    return batch.unsqueeze(1) if batch.dim() == 4 else batch  # 保证[B, 1, 3, 128, 128]


class BlurImage(object):

    def __init__(self, image_path, PSFs=None, part=None, path__to_save=None):
        """

        :param image_path: path to square, RGB image.
        :param PSFs: array of Kernels.
        :param part: int number of kernel to use.
        :param path__to_save: folder to save results.
        """
        if True:
            self.image_path = image_path
            ##如果是tensor，则直接使用
            if isinstance(image_path, str):
                self.original = imageio.imread(self.image_path)
            else:
                self.original = image_path
            # # 保证只保留RGB三通道
            # if self.original.ndim == 3 and self.original.shape[2] > 3:
            #     self.original = self.original[..., :3]
            self.shape = self.original.shape
            if len(self.shape) < 3:
                raise Exception('We support only RGB images yet.')
            elif self.shape[0] != self.shape[1]:
                raise Exception('We support only square images yet.')
        else:
            raise Exception('Not correct path to image.')
        self.path_to_save = path__to_save
        if PSFs is None:
            if self.path_to_save is None:
                self.PSFs = PSF(canvas=self.shape[0]).fit()
            else:
                self.PSFs = PSF(canvas=self.shape[0], path_to_save=os.path.join(self.path_to_save,
                                                                                'PSFs.png')).fit(save=True)
        else:
            self.PSFs = PSFs

        self.part = part
        self.result = []

    def blur_image(self, save=False, show=False):
        if self.part is None:
            psf = self.PSFs
        else:
            psf = [self.PSFs[self.part]]
        yN, xN, channel = self.shape
        key, kex = self.PSFs[0].shape
        delta = yN - key
        assert delta >= 0, 'resolution of image should be higher than kernel'
        result=[]
        if len(psf) > 1:
            for p in psf:
                tmp = np.pad(p, delta // 2, 'constant')
                cv2.normalize(tmp, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
                blured = cv2.normalize(self.original, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX,
                                       dtype=cv2.CV_32F)
                blured[:, :, 0] = np.array(signal.fftconvolve(blured[:, :, 0], tmp, 'same'))
                blured[:, :, 1] = np.array(signal.fftconvolve(blured[:, :, 1], tmp, 'same'))
                blured[:, :, 2] = np.array(signal.fftconvolve(blured[:, :, 2], tmp, 'same'))
                blured = cv2.normalize(blured, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
                blured = cv2.cvtColor(blured, cv2.COLOR_RGB2BGR)
                result.append(np.abs(blured))
                result = np.stack(result, axis=0)
                # print("==",result.shape)
                
        else:
            psf = psf[0]
            tmp = np.pad(psf, delta // 2, 'constant')
            cv2.normalize(tmp, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
            blured = cv2.normalize(self.original, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX,
                                   dtype=cv2.CV_32F)
            # print(type(blured))
            # print(blured.shape)
            # A = blured[:, :, 3]
            blured[:, :, 0] = np.array(signal.fftconvolve(blured[:, :, 0], tmp, 'same'))
            blured[:, :, 1] = np.array(signal.fftconvolve(blured[:, :, 1], tmp, 'same'))
            blured[:, :, 2] = np.array(signal.fftconvolve(blured[:, :, 2], tmp, 'same'))
            blured = cv2.normalize(blured, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
            blured = cv2.cvtColor(blured, cv2.COLOR_RGB2BGR)
            # blured_rgba = np.concatenate([blured, A[..., None]], axis=2)  # [128, 128, 4]
            result.append(np.abs(blured))

            # result = np.stack(result, axis=0)
            # print("==",result.shape)    
        self.result = result
        return self.result
        # if show or save:
        #     self.__plot_canvas(show, save)

    def __plot_canvas(self, show, save):
        if len(self.result) == 0:
            raise Exception('Please run blur_image() method first.')
        else:
            plt.close()
            plt.axis('off')
            fig, axes = plt.subplots(1, len(self.result), figsize=(10, 10))
            if len(self.result) > 1:
                for i in range(len(self.result)):
                        axes[i].imshow(self.result[i])
            else:
                plt.axis('off')

                plt.imshow(self.result[0])
            if show and save:
                if self.path_to_save is None:
                    raise Exception('Please create Trajectory instance with path_to_save')
                img_to_save = (self.result[0] * 255).clip(0, 255).astype(np.uint8)
                cv2.imwrite(os.path.join(self.path_to_save, self.image_path.split('/')[-1]), img_to_save)
                plt.show()
            elif save:
                if self.path_to_save is None:
                    raise Exception('Please create Trajectory instance with path_to_save')
                img_to_save = (self.result[0] * 255).clip(0, 255).astype(np.uint8)
                cv2.imwrite(os.path.join(self.path_to_save, self.image_path.split('/')[-1]), img_to_save)
            elif show:
                plt.show()


if __name__ == '__main__':
    import torchvision
    folder = '/root/autodl-tmp/sharp'
    folder_to_save = '/root/autodl-tmp/blur'
    batch = load_images_as_tensor(folder)
    print(batch.shape)
    blur=motion_blur(batch[0,0,:,:,:])
    torchvision.utils.save_image(blur, 'blur.png')


    # blur_list=[]  # [B, 1, 3, 128, 128]
    # for i in range(batch.shape[0]):
    #     img = batch[i, 0].permute(1, 2, 0).cpu().numpy()  ##转为[128, 128, 3]
    #     print(img.shape)
    #     trajectory = Trajectory(canvas=128, max_len=30, expl=0.003).fit()
    #     psf = PSF(canvas=128, trajectory=trajectory).fit()
    #     blur = BlurImage(img, PSFs=psf,
    #               path__to_save=folder_to_save, part=np.random.choice([1, 2, 3])).\
    #         blur_image(save=False, show=False)
    #     print(type(blur))
    #     blur = np.stack(blur, axis=0)
    #     print(torch.from_numpy(blur).shape)
    #     blur_tensor = torch.from_numpy(blur).permute(0, 3, 1,2) # [3, 128, 128]
    #     print(blur_tensor.shape)
    #     blur_list.append(blur_tensor)
    # batch = torch.stack(blur_list, dim=0)
    # # 放到 CUDA
    # batch = batch.to(torch.device('cuda'))
    # torchvision.utils.save_image(batch[1,0, :, :, :].cpu(), 'blur.png')
    # print(batch.shape)

        




    # for path in os.listdir(folder):
    #     print(path)
    #     trajectory = Trajectory(canvas=128, max_len=30, expl=np.random.choice(params)).fit()
    #     psf = PSF(canvas=128, trajectory=trajectory).fit()
        
    #     BlurImage(os.path.join(folder, path), PSFs=psf,
    #               path__to_save=folder_to_save, part=np.random.choice([1, 2, 3])).\
    #         blur_image(save=True)