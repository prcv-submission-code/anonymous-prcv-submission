import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import os
from runpy import run_path
from skimage import img_as_ubyte
from natsort import natsorted
from glob import glob
import cv2
from tqdm import tqdm
import argparse
from pdb import set_trace as stx
import numpy as np


def get_weights_and_parameters(task, parameters):
    weights_dict = {
        'Motion_Deblurring': 'Motion_Deblurring/pretrained_models/motion_deblurring.pth',
        'Single_Image_Defocus_Deblurring': 'Defocus_Deblurring/pretrained_models/single_image_defocus_deblurring.pth',
        'Deraining': 'Deraining/pretrained_models/deraining.pth',
        'Real_Denoising': 'Denoising/pretrained_models/real_denoising.pth',
        'Gaussian_Color_Denoising': 'Denoising/pretrained_models/gaussian_color_denoising_blind.pth',
        'Gaussian_Gray_Denoising': 'Denoising/pretrained_models/gaussian_gray_denoising_blind.pth',
    }
    weights = weights_dict.get(task)
    if not weights:
        raise ValueError(f"Invalid task: {task}")

    if task in ['Real_Denoising', 'Gaussian_Color_Denoising']:
        parameters['LayerNorm_type'] = 'BiasFree'
    if task == 'Gaussian_Gray_Denoising':
        parameters.update({'inp_channels': 1, 'out_channels': 1, 'LayerNorm_type': 'BiasFree'})
    return weights, parameters

def process_images(task, blur, result_dir, rstormodel,tile=None, tile_overlap=32):
    def load_img(filepath):
        return cv2.cvtColor(cv2.imread(filepath), cv2.COLOR_BGR2RGB)

    def save_img(filepath, img):
        cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))



    out_dir = os.path.join(result_dir, task)
    os.makedirs(out_dir, exist_ok=True)

    extensions = ['jpg', 'JPG', 'png', 'PNG', 'jpeg', 'JPEG', 'bmp', 'BMP']
    files = ['./demo/degraded'] if any('./demo/degraded'.endswith(ext) for ext in extensions) else \
        natsorted(sum([glob(os.path.join('./demo/degraded', '*.' + ext)) for ext in extensions], []))

    if not files:
        raise Exception(f'No files found at ')

    # parameters = {'inp_channels': 3, 'out_channels': 3, 'dim': 48, 'num_blocks': [4, 6, 6, 8],
    #               'num_refinement_blocks': 4, 'heads': [1, 2, 4, 8], 'ffn_expansion_factor': 2.66,
    #               'bias': False, 'LayerNorm_type': 'WithBias', 'dual_pixel_task': False}
    #
    # weights, parameters = get_weights_and_parameters(task, parameters)
    # load_arch = run_path(os.path.join('basicsr', 'models', 'archs', 'restormer_arch.py'))
    # model = load_arch['Restormer'](**parameters)
    #
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model.to(device)
    #
    # checkpoint = torch.load(weights)
    # model.load_state_dict(checkpoint['params'])
    # model.eval()
    model =rstormodel


    with torch.no_grad():

        if torch.cuda.is_available():
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()

        #(128, 128, 3)                                                                                                                                                                                                                                              | 0/4 [00:00<?, ?it/s]
        # <class 'numpy.ndarray'>
        # torch.Size([1, 3, 128, 128])
        # <class 'torch.Tensor'>

        # img = load_img(file_)
        # print(img.shape) #
        # print(type(img))
        #
        # input_ = torch.from_numpy(img).float().div(255.).permute(2, 0, 1).unsqueeze(0).to(device)
        # print(input_.shape)
        # print(type(input_))
        input_ = blur.unsqueeze(0).to(device)
        height, width = input_.shape[2], input_.shape[3]
        img_multiple_of = 8

        # Padding to ensure dimensions are multiple of 8
        H, W = ((height + img_multiple_of) // img_multiple_of) * img_multiple_of, \
               ((width + img_multiple_of) // img_multiple_of) * img_multiple_of
        padh, padw = H - height, W - width
        input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

        restored = model(input_)

        restored = torch.clamp(restored, 0, 1)
        restored = restored[:, :, :height, :width]
        # print(restored.shape)
        # print(type(restored))
        #torch.Size([1, 3, 128, 128])
        #<class 'torch.Tensor'>


        # restored = restored.permute(0, 2, 3, 1).cpu().detach().numpy()
        # restored = img_as_ubyte(restored[0])

        #save_img(os.path.join(out_dir, os.path.basename(file_)), restored)

    return restored.unsqueeze(0)