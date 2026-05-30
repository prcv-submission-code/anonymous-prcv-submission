import argparse
import json
import os
import sys
import tqdm
from omegaconf import OmegaConf
import wandb
import os
os.environ["WANDB_MODE"] = "offline"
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

def load_restorm_model(task):
    parameters = {'inp_channels': 3, 'out_channels': 3, 'dim': 48, 'num_blocks': [4, 6, 6, 8],
                  'num_refinement_blocks': 4, 'heads': [1, 2, 4, 8], 'ffn_expansion_factor': 2.66,
                  'bias': False, 'LayerNorm_type': 'WithBias', 'dual_pixel_task': False}

    weights, parameters = get_weights_and_parameters(task, parameters)
    load_arch = run_path(os.path.join('basicsr', 'models', 'archs', 'restormer_arch.py'))
    model = load_arch['Restormer'](**parameters)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    checkpoint = torch.load(weights)
    model.load_state_dict(checkpoint['params'])
    model.eval()

    return model


class Metricator():
    def __init__(self, device):
        self.lpips_net = lpips_lib.LPIPS(net='vgg').to(device)
    def compute_metrics(self, image, target):
        lpips = self.lpips_net( image.unsqueeze(0) * 2 - 1, target.unsqueeze(0) * 2 - 1).item()
        psnr = -10 * torch.log10(torch.mean((image - target) ** 2, dim=[0, 1, 2])).item()
        ssim = ssim_fn(image, target).item()
        return psnr, ssim, lpips
def save_video_from_frames(frames, output_path, fps=20, width=None, height=None):
    # 获取图像的尺寸，如果没有指定则从第一帧获取
    if width is None or height is None:
        height, width, _ = frames[0].shape

    # 设置视频输出的编码、分辨率、帧率等
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 用于编码的四字节码（'mp4v' 是常用的 MP4 编码格式）
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 将每一帧图像写入视频文件
    for frame in frames:
        out.write(frame)

    # 释放资源
    out.release()
@torch.no_grad()
def evaluate_dataset(model, rstormodel,dataloader, device, model_cfg, save_vis=0, out_folder=None
                     ):
    """
    Runs evaluation on the dataset passed in the dataloader. 
    Computes, prints and saves PSNR, SSIM, LPIPS.
    Args:
        save_vis: how many examples will have visualisations saved
    """
    dict_cfg = OmegaConf.to_container(
        model_cfg, resolve=True, throw_on_missing=True
    )
    wandb_run = wandb.init(project=model_cfg.wandb.project, reinit=True, config=dict_cfg)
    if save_vis > 0:

        os.makedirs(out_folder, exist_ok=True)

    with open("scores.txt", "w+") as f:
        f.write("")

    bg_color = [1, 1, 1] if model_cfg.data.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # instantiate metricator
    metricator = Metricator(device)

    psnr_all_examples_novel = []
    ssim_all_examples_novel = []
    lpips_all_examples_novel = []

    psnr_all_examples_cond = []
    ssim_all_examples_cond = []
    lpips_all_examples_cond = []

    for d_idx, data in enumerate(tqdm.tqdm(dataloader)):
        psnr_all_renders_novel = []
        ssim_all_renders_novel = []
        lpips_all_renders_novel = []
        psnr_all_renders_cond = []
        ssim_all_renders_cond = []
        lpips_all_renders_cond = []

        data = {k: v.to(device) for k, v in data.items()}

        rot_transform_quats = data["source_cv2wT_quat"][:, :model_cfg.data.input_images]

        if model_cfg.data.category == "hydrants" or model_cfg.data.category == "teddybears":
            focals_pixels_pred = data["focals_pixels"][:, :model_cfg.data.input_images, ...]
        else:
            focals_pixels_pred = None

        if model_cfg.data.origin_distances:
            input_images = torch.cat([data["gt_images"][:, :model_cfg.data.input_images, ...],
                                      data["origin_distances"][:, :model_cfg.data.input_images, ...]],
                                      dim=2)
        else:
            input_images = data["gt_images"][:, :model_cfg.data.input_images, ...]

        example_id = dataloader.dataset.get_example_id(d_idx)
        if d_idx < save_vis:

            out_example_gt = os.path.join(out_folder, "{}_".format(d_idx) + example_id + "_gt")
            out_example = os.path.join(out_folder, "{}_".format(d_idx) + example_id)

            os.makedirs(out_example_gt, exist_ok=True)
            os.makedirs(out_example, exist_ok=True)
         ## 单图输入高斯模型生成预测参数reconstruction
        # batch has length 1, the first image is conditioning
        # print(input_images.shape)##torch.Size([1, 1, 3, 128, 128])\

        ##########################使输入数据变模糊##########################
        torchvision.utils.save_image(input_images[0,0,:,:,:],'gt.png')
        blur=motion_blur(input_images[0,0,:,:,:])
        torchvision.utils.save_image(blur, 'blur.png')
        blur=blur.cuda()
        # print(blur.shape)##torch.Size([3, 128, 128])
        input_images=blur.unsqueeze(0).unsqueeze(0)
        ############################使输入数据变模糊##########################
        start_time = time.time()
        input_images = process_images('Motion_Deblurring', blur, './demo/restored/',rstormodel)
        end_time = time.time()
        elapsed_time = end_time - start_time  # 计算运行时间
        # print(f"去模糊运行时间: {elapsed_time:.6f} 秒")
        
        reconstruction = model(input_images,
                               data["view_to_world_transforms"][:, :model_cfg.data.input_images, ...],
                               rot_transform_quats,
                               focals_pixels_pred)
        ##使用val数据集进行测试，cars数据集每一个车有250张图像，使用第0张图像通过高斯溅射预测其他249张图像，然后将这250张图像转为一个视频
        test_loop = []
        test_loop_gt = []

        for r_idx in range( data["gt_images"].shape[1]):
            if "focals_pixels" in data.keys():
                focals_pixels_render = data["focals_pixels"][0, r_idx]
            else:
                focals_pixels_render = None
            #print(r_idx) r_idx我输出过了就是0-250
            ## test 不需要mlp 保持原生高斯
            ##print({k: v[0].contiguous() for k, v in reconstruction.items()}) 这个就是高斯模型参数 我输出了就是rotation features_dc这些参数
            ## 这model是我加的 为了引入gtnet
            ## # 根据高斯参数和250不同视角信息进行渲染
            # start_time = time.time()
            image = render_predicted({k: v[0].contiguous() for k, v in reconstruction.items()},
                                     model,
                                     data["world_view_transforms"][0, r_idx],
                                     data["full_proj_transforms"][0, r_idx], 
                                     data["camera_centers"][0, r_idx],
                                     background,
                                     model_cfg,
                                     focals_pixels=focals_pixels_render,
                                     debulr=False
                                     )["render"]
            # end_time = time.time()
            # elapsed_time = end_time - start_time  # 计算运行时间
            # print(f"去模糊运行时间: {elapsed_time:.6f} 秒")
            test_loop_gt.append((np.clip(data["gt_images"][0, r_idx].detach().cpu().numpy(), 0, 1) * 255).astype(np.uint8))
            test_loop.append((np.clip(image.detach().cpu().numpy(), 0, 1) * 255).astype(np.uint8))


            if d_idx < save_vis:
                # vis_image_preds(reconstruction, out_example)
                torchvision.utils.save_image(image, os.path.join(out_example, '{0:05d}'.format(r_idx) + ".png"))
                torchvision.utils.save_image(data["gt_images"][0, r_idx, ...], os.path.join(out_example_gt, '{0:05d}'.format(r_idx) + ".png"))
            # exclude non-foreground images from metric computation
            if not torch.all(data["gt_images"][0, r_idx, ...] == 0):
                psnr, ssim, lpips = metricator.compute_metrics(image, data["gt_images"][0, r_idx, ...])
                if r_idx < model_cfg.data.input_images:
                    psnr_all_renders_cond.append(psnr)
                    ssim_all_renders_cond.append(ssim)
                    lpips_all_renders_cond.append(lpips)
                else:
                    psnr_all_renders_novel.append(psnr)
                    ssim_all_renders_novel.append(ssim)
                    lpips_all_renders_novel.append(lpips)

        wandb.log({"rot": wandb.Video(np.asarray(test_loop), fps=20, format="mp4")})
        wandb.log({"rot_gt": wandb.Video(np.asarray(test_loop_gt), fps=20, format="mp4")})

        psnr_all_examples_cond.append(sum(psnr_all_renders_cond) / len(psnr_all_renders_cond))
        ssim_all_examples_cond.append(sum(ssim_all_renders_cond) / len(ssim_all_renders_cond))
        lpips_all_examples_cond.append(sum(lpips_all_renders_cond) / len(lpips_all_renders_cond))

        psnr_all_examples_novel.append(sum(psnr_all_renders_novel) / len(psnr_all_renders_novel))
        ssim_all_examples_novel.append(sum(ssim_all_renders_novel) / len(ssim_all_renders_novel))
        lpips_all_examples_novel.append(sum(lpips_all_renders_novel) / len(lpips_all_renders_novel))

        with open("scores.txt", "a+") as f:
            f.write("{}_".format(d_idx) + example_id + \
                    " " + str(psnr_all_examples_novel[-1]) + \
                    " " + str(ssim_all_examples_novel[-1]) + \
                    " " + str(lpips_all_examples_novel[-1]) + "\n")

    scores = {"PSNR_cond": sum(psnr_all_examples_cond) / len(psnr_all_examples_cond),
              "SSIM_cond": sum(ssim_all_examples_cond) / len(ssim_all_examples_cond),
              "LPIPS_cond": sum(lpips_all_examples_cond) / len(lpips_all_examples_cond),
              "PSNR_novel": sum(psnr_all_examples_novel) / len(psnr_all_examples_novel),
              "SSIM_novel": sum(ssim_all_examples_novel) / len(ssim_all_examples_novel),
              "LPIPS_novel": sum(lpips_all_examples_novel) / len(lpips_all_examples_novel)}
    wandb_run.finish()
    return scores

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
def motion_blur(image, degree=6, angle=45): #原本是12，12是典型模糊强度  8first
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

@torch.no_grad()
def eval_robustness(model, dataloader, device, model_cfg, out_folder=None):
    """
    Evaluates robustness to shift and zoom
    """
    os.makedirs(out_folder, exist_ok=True)

    bg_color = [1, 1, 1] if model_cfg.data.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    obj_idx = 98

    data = {k: v.unsqueeze(0) for k, v in dataloader.dataset[obj_idx].items()}
    data = {k: v.to(device) for k, v in data.items()}
    
    rot_transform_quats = data["source_cv2wT_quat"][:, :model_cfg.data.input_images]
    focals_pixels_pred = None

    input_images = data["gt_images"][:, :model_cfg.data.input_images, ...]
    example_id = dataloader.dataset.get_example_id(obj_idx)

    resize_to_128_transform = transforms.Resize(128, 
        interpolation=transforms.InterpolationMode.BILINEAR)

    for test_zoom_idx, crop_size in enumerate([-40, -30, -20, -10, 0, 10, 20, 30, 40]):

        # ================ zoom transforms ===============
        if crop_size >= 0:
            # crop the source images
            input_images = data["gt_images"][
                        0, :model_cfg.data.input_images,  
                        :, crop_size:model_cfg.data.training_resolution-crop_size, crop_size:model_cfg.data.training_resolution-crop_size]
        elif crop_size < 0:
            # pad only the source images
            padding_transform = transforms.Pad(padding=-crop_size,
                                                fill=1.0)
            input_images = padding_transform(data["gt_images"][0, :model_cfg.data.input_images])

        if crop_size != 0:
            input_images = resize_to_128_transform(input_images)
        

        # ================ shift transforms ===============
        x_shift = 0
        y_shift = crop_size
        padding_transform = transforms.Pad(padding=(abs(x_shift), abs(y_shift)),
                                                fill=1.0)

        padded_source  = padding_transform(data["gt_images"][0, :model_cfg.data.input_images])
        y_start = abs(y_shift) + y_shift
        x_start = abs(x_shift) + x_shift
        input_images = padded_source[ :, :, 
                                        y_start : model_cfg.data.training_resolution + y_start,
                                        x_start : model_cfg.data.training_resolution + x_start]

        input_images = input_images.unsqueeze(0)

        out_example_gt = os.path.join(out_folder, "{}_".format(test_zoom_idx) + example_id + "_gt")
        out_example = os.path.join(out_folder, "{}_".format(test_zoom_idx) + example_id)

        os.makedirs(out_example_gt, exist_ok=True)
        os.makedirs(out_example, exist_ok=True)
        # 单图输入高斯模型参数预测模型
        # batch has length 1, the first image is conditioning
        reconstruction = model(input_images,
                                data["view_to_world_transforms"][:, :model_cfg.data.input_images, ...],
                                rot_transform_quats,
                                focals_pixels_pred)

        for r_idx in range( data["gt_images"].shape[1]):
            if "focals_pixels" in data.keys():
                focals_pixels_render = data["focals_pixels"][0, r_idx]
            else:
                focals_pixels_render = None
            # 根据高斯参数和250不同视角信息进行渲染
            image = render_predicted({k: v[0].contiguous() for k, v in reconstruction.items()},
                                        data["world_view_transforms"][0, r_idx],
                                        data["full_proj_transforms"][0, r_idx], 
                                        data["camera_centers"][0, r_idx],
                                        background,
                                        model_cfg,
                                        focals_pixels=focals_pixels_render,
                                        debulr=False)["render"]

            torchvision.utils.save_image(image, os.path.join(out_example, '{0:05d}'.format(r_idx) + ".png"))
            torchvision.utils.save_image(data["gt_images"][0, r_idx, ...], os.path.join(out_example_gt, '{0:05d}'.format(r_idx) + ".png"))

@torch.no_grad()
def main(dataset_name, experiment_path, device_idx, split='test', save_vis=0, out_folder=None):
    
    # set device and random seed
    device = torch.device("cuda:{}".format(device_idx))
    torch.cuda.set_device(device)

    if args.experiment_path is None:
        raise ValueError(
            "Anonymous review version requires --experiment_path pointing to the provided checkpoint directory."
        )
    else:
        cfg_path = os.path.join(experiment_path, "hydra", "config_objaverse.yaml")##去了.  本来是.hydra
        model_path = os.path.join(experiment_path, "model_google.pth")
    
    # load cfg
    training_cfg = OmegaConf.load(cfg_path)

    # check that training and testing datasets match if not using official models 
    if args.experiment_path is not None:
        if dataset_name == "gso":
            # GSO model must have been trained on objaverse
            assert training_cfg.data.category == "objaverse", "Model-dataset mismatch"
        else:
            assert training_cfg.data.category == dataset_name, "Model-dataset mismatch"

    # load model
    model = GaussianSplatPredictor(training_cfg)
    ckpt_loaded = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt_loaded["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()
    print('Loaded gs model!')
    
    rstormodel=load_restorm_model('Motion_Deblurring')
    print('Loaded restorm_model!')



    # override dataset in cfg if testing objaverse model
    if training_cfg.data.category == "objaverse" and split in ["test", "vis"]:
        training_cfg.data.category = "gso"
    # instantiate dataset loader
    
    
    # print("=======================")
    # print(split)
    # split="val" #car chair 要启用这三行
    
    
    dataset = get_dataset(training_cfg, split)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False,
                            persistent_workers=True, pin_memory=True, num_workers=1)
    print(f"Loaded {len(dataloader.dataset)} samples")
    # rstormodel = model #验证gso临时加的 防止报错
    scores = evaluate_dataset(model,rstormodel, dataloader, device, training_cfg, save_vis=save_vis, out_folder=out_folder)
    if split != 'vis':
        print(scores)
    return scores


def parse_arguments():
    parser = argparse.ArgumentParser(description='Evaluate model')
    parser.add_argument('dataset_name', type=str, help='Dataset to evaluate on', 
                        choices=['objaverse', 'gso', 'cars', 'chairs', 'hydrants', 'teddybears', 'nmr'])
    parser.add_argument('--experiment_path', type=str, default=None, help='Path to the parent folder of the model. \
                        If set to None, a pretrained model will be downloaded')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'val', 'vis', 'train'],
                        help='Split to evaluate on (default: test). \
                        Using vis renders loops and does not return scores - to be used for visualisation. \
                        You can also use this to evaluate on the training or validation splits.')
    parser.add_argument('--out_folder', type=str, default='out', help='Output folder to save renders (default: out)')
    parser.add_argument('--save_vis', type=int, default=0, help='Number of examples for which to save renders (default: 0)')
    return parser.parse_args()

if __name__ == "__main__":

    args = parse_arguments()

    dataset_name = args.dataset_name
    print("Evaluating on dataset {}".format(dataset_name))
    experiment_path = args.experiment_path
    if args.experiment_path is None:
        print("Will load a model released with the paper.")
    else:
        print("Loading a local model according to the experiment path")
    split = args.split
    if split == 'vis':
        print("Will not print or save scores. Use a different --split to return scores.")
    out_folder = args.out_folder
    save_vis = args.save_vis
    if save_vis == 0:
        print("Not saving any renders (only computing scores). To save renders use flag --save_vis")

    scores = main(dataset_name, experiment_path, 0, split=split, save_vis=save_vis, out_folder=out_folder)
    # save scores to json in the experiment folder if appropriate split was used
    if split != "vis":
        if experiment_path is not None:
            score_out_path = os.path.join(experiment_path, 
                                   "{}_scores.json".format(split))
        else:
            score_out_path = "{}_{}_scores.json".format(dataset_name, split)
        with open(score_out_path, "w+") as f:
            json.dump(scores, f, indent=4)
            
