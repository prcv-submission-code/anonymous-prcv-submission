import glob
import hydra
import os
import wandb
import torchvision
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchmetrics
from lightning.fabric import Fabric
from motion_blur import markov_blur
from ema_pytorch import EMA
from omegaconf import DictConfig, OmegaConf
import os
os.environ["WANDB_MODE"] = "offline"
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, l2_loss,ssim
import lpips as lpips_lib

from eval import evaluate_dataset
from gaussian_renderer import render_predicted
from scene.gaussian_predictor import GaussianSplatPredictor
from datasets.dataset_factory import get_dataset
from eval import apply_motion_blur_batch


@hydra.main(version_base=None, config_path='configs', config_name="default_config")
def main(cfg: DictConfig):
    #设置torch的矩阵乘法精度
    torch.set_float32_matmul_precision('high')

    #fabric是支持分布式训练的
    if cfg.general.mixed_precision:
        fabric = Fabric(accelerator="cuda", devices=cfg.general.num_devices, strategy="ddp",
                        precision="16-mixed")
    else:
        fabric = Fabric(accelerator="cuda", devices=cfg.general.num_devices, strategy="ddp")
    #加载fabric
    fabric.launch()

    if fabric.is_global_zero:
        vis_dir = os.getcwd()

        dict_cfg = OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True
        )

        if os.path.isdir(os.path.join(vis_dir, "wandb")):
            ###这个是继续 恢复运行的代码 但是怎么设置从断点继续运行？？？？
            run_name_path = glob.glob(os.path.join(vis_dir, "wandb", "latest-run", "run-*"))[0]
            print("Got run name path {}".format(run_name_path))
            run_id = os.path.basename(run_name_path).split("run-")[1].split(".wandb")[0]
            print("Resuming run with id {}".format(run_id))
            wandb_run = wandb.init(project=cfg.wandb.project, resume=True,
                            id = run_id, config=dict_cfg)
        else:
           #进了这里 重新创建一个wandb
            wandb_run = wandb.init(project=cfg.wandb.project, reinit=True,
                            config=dict_cfg)

    first_iter = 0
    device = safe_state(cfg) ###输出后面加上时间戳 初始随机种子 选择设备

    #初始化高斯预测器  这就是高斯溅射的模型
    gaussian_predictor = GaussianSplatPredictor(cfg)


    #待偏移量 网络提供额外的偏移量信息 为复杂的场景几何提供细节
    print("cfg.opt.deblur:",cfg.opt.deblur)
    l = []
    if cfg.model.network_with_offset:
        l.append({'params': gaussian_predictor.network_with_offset.parameters(), 'lr': cfg.opt.base_lr})
    if cfg.model.network_without_offset:
        l.append({'params': gaussian_predictor.network_wo_offset.parameters(), 'lr': cfg.opt.base_lr})
    if cfg.opt.deblur:
        gaussian_predictor.create_GTnet(hidden=5, width=64, pos_delta=True, num_moments=6)#(hidden=3, width=64, pos_delta=0, num_moments=4)
        l += [{'params': gaussian_predictor.GTnet.parameters(), 'lr': 1e-3,'weight_decay': 1e-6, "name": "GTnet"}] ##本来是1e-3 #'weight_decay': 1e-6
    optimizer = torch.optim.AdamW(l,
                                 lr=0.0,
                                 eps=1e-15,
                                betas=cfg.opt.betas)# 调整动量参数betas本身就有  全局正则weight_decay  eps=1e-15变为8,Adam变为AdamW 改的部位
    gaussian_predictor = gaussian_predictor.to(memory_format=torch.channels_last)

    # Resuming training  ###恢复训练
    print('fabric.is_global_zero:',fabric.is_global_zero)
    if fabric.is_global_zero:
        #检查vis_dir目录下是不是有model_latest 
        if cfg.opt.deblur:
            print('====================准备去模糊====================')
            checkpoint = torch.load('/root/autodl-tmp/splatter-image/experiment/model_cars.pth',
                                    map_location=device)
            try:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"])
            except RuntimeError:
                print("尝试忽略某些参数。。。。")
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"],
                                                   strict=False)
                print("Warning, model mismatch - was this expected?")
            first_iter = checkpoint["iteration"]
            best_PSNR = checkpoint["best_PSNR"]
            print("加载预训练模型first_iter：",first_iter)
            print("加载预训练模型best_PSNR：",best_PSNR)
            print('Loaded model')
        elif os.path.isfile(os.path.join(vis_dir, "model_latest.pth")):
            print('Loading an existing model from ', os.path.join(vis_dir, "model_latest.pth"))
            checkpoint = torch.load(os.path.join(vis_dir, "model_latest.pth"),
                                    map_location=device) 
            try:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"])
            except RuntimeError:
                print("尝试忽略某些参数。。。。")
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"],
                                                strict=False)
                print("Warning, model mismatch - was this expected?")
            first_iter = checkpoint["iteration"]
            best_PSNR = checkpoint["best_PSNR"] 
            print('Loaded model')
        # Resuming from checkpoint  如果没有本地检查点 但是指定了cfg.opt.pretrained_ckpt的预训练模型
        elif cfg.opt.pretrained_ckpt is not None:
            pretrained_ckpt_dir = os.path.join(cfg.opt.pretrained_ckpt, "model_latest.pth")
            checkpoint = torch.load(pretrained_ckpt_dir,
                                    map_location=device) 
            try:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"])
            except RuntimeError:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"],
                                                strict=False)
            best_PSNR = checkpoint["best_PSNR"] 
            print('Loaded model from a pretrained checkpoint')
        else:
            best_PSNR = 0.0
    #初始化模型指数移动平均
    if cfg.opt.ema.use and fabric.is_global_zero:
        ema = EMA(gaussian_predictor, 
                  beta=cfg.opt.ema.beta,
                  update_every=cfg.opt.ema.update_every,
                  update_after_step=cfg.opt.ema.update_after_step)
        ema = fabric.to_device(ema)
    #确定loss
    if cfg.opt.loss == "l2":
        loss_fn = l2_loss
    elif cfg.opt.loss == "l1":
        loss_fn = l1_loss
    # 是否在loss中加入 LPIPS 损失
    if cfg.opt.lambda_lpips != 0:
        lpips_fn = fabric.to_device(lpips_lib.LPIPS(net='vgg'))
    lambda_lpips = cfg.opt.lambda_lpips
    lambda_l12 = 1.0 - lambda_lpips - cfg.opt.lambda_ssmi
    #确定背景颜色？
    bg_color = [1, 1, 1] if cfg.data.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32)
    background = fabric.to_device(background)
    #"nmr", "objaverse"这两个大数据集需要多线程处理 其他小数据集简化处理
    if cfg.data.category in ["nmr", "objaverse"]:
        num_workers = 12
        persistent_workers = True
    else:
        num_workers = 0
        persistent_workers = False




    #训练、验证和测试 数据集的加载逻辑
    dataset = get_dataset(cfg, "train")
    dataloader = DataLoader(dataset, 
                            batch_size=cfg.opt.batch_size,
                            shuffle=True,
                            num_workers=num_workers,
                            persistent_workers=persistent_workers)
    
    val_dataset = get_dataset(cfg, "val")
    val_dataloader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                num_workers=1,
                                persistent_workers=True,
                                pin_memory=True)

    test_dataset = get_dataset(cfg, "vis")
    test_dataloader = DataLoader(test_dataset, 
                                 batch_size=1,
                                 shuffle=True)


    # distribute model and training dataset  把数据集和gaussian和数据集 加载到分布式训练环境中
    gaussian_predictor, optimizer = fabric.setup(
        gaussian_predictor, optimizer
    )
    dataloader = fabric.setup_dataloaders(dataloader)
    print('模型精度：',gaussian_predictor.parameters().__next__().dtype)

    gaussian_predictor.train()

    print("Beginning training")
    first_iter += 1
    iteration = first_iter
    print(cfg.opt.iterations)
    print(first_iter)
    loss_standard = 1
    # print("长度")
    # print((cfg.opt.iterations + 1 - first_iter) // len(dataloader) + 1)
    # 单个epoch含有多个迭代次数 一个迭代就更新一次权重，他是加载一个batch就更新一次权重，一个epoch是加载完一次所有数据集的训练后的 包含多个batch的训练 可能是数据集/BATCH就是多少epoch把？
    for num_epoch in range((cfg.opt.iterations + 1 - first_iter)// len(dataloader) + 1):
        #每个 epoch 中数据顺序随机化
        dataloader.sampler.set_epoch(num_epoch)


        #开始遍历数据
        for data in dataloader:
            iteration += 1
            #print("starting iteration {} on process {}".format(iteration, fabric.global_rank))

            # =============== Prepare input ================
            # print("===============================data============================")
            #data(batch_size,输入图片张数（原本是5张），四元数)  =》 rot_transform_quats(batch_size,输入图片张数（设置为1张），四元数)
            rot_transform_quats = data["source_cv2wT_quat"][:, :cfg.data.input_images] ## ()


            if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                focals_pixels_pred = data["focals_pixels"][:, :cfg.data.input_images, ...]
                input_images = torch.cat([data["gt_images"][:, :cfg.data.input_images, ...],
                                data["origin_distances"][:, :cfg.data.input_images, ...]],
                                dim=2)
            else:
                focals_pixels_pred = None
                input_images = data["gt_images"][:, :cfg.data.input_images, ...] ##只保留1张图像的数据  输入图像
            #输入高斯模型
            #1输入input_images  2data中的view_to_world_transform同样只取一个 3四元数旋转变换 4
            ####对输入图像进行处理
            #print(input_images.shape)#torch.Size([4, 1, 3, 128, 128])
            # torchvision.utils.save_image(input_images[0, 0, :, :, :], 'gt.png')
            # input_images=apply_motion_blur_batch(input_images)
            # torchvision.utils.save_image(input_images[0, :, :, :], 'blur.png')
            
            
            ####markov motion blur 
            # 查看shape
         
            # torchvision.utils.save_image(input_images[0, 0, :, :, :], 'gt.png')
            # print(input_images.shape)
            input_images=markov_blur(input_images)
            # image_to_save=input_images[0,0, :, :, :]
            # if image_to_save.max() > 1:  # 判断最大值是否大于1，表示可能在 [0, 255] 范围
            #     image_to_save = image_to_save.float() / 255.0  # 归一化到 [0, 1]
            # torchvision.utils.save_image(image_to_save, 'blur.png')
            # print(input_images.shape)
            # print(type(input_images))
            


            gaussian_splats = gaussian_predictor(input_images,
                                                data["view_to_world_transforms"][:, :cfg.data.input_images, ...],
                                                rot_transform_quats,
                                                focals_pixels_pred)

            # print("===========================gaussian_splats===========================")
            # print(gaussian_splats)
            ###先用car shapenet
            if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                # regularize very big gaussians
                if len(torch.where(gaussian_splats["scaling"] > 20)[0]) > 0:
                    big_gaussian_reg_loss = torch.mean(
                        gaussian_splats["scaling"][torch.where(gaussian_splats["scaling"] > 20)] * 0.1)
                    print('Regularising {} big Gaussians on iteration {}'.format(
                        len(torch.where(gaussian_splats["scaling"] > 20)[0]), iteration))
                else:
                    big_gaussian_reg_loss = 0.0
                # regularize very small Gaussians
                if len(torch.where(gaussian_splats["scaling"] < 1e-5)[0]) > 0:
                    small_gaussian_reg_loss = torch.mean(
                        -torch.log(gaussian_splats["scaling"][torch.where(gaussian_splats["scaling"] < 1e-5)]) * 0.1)
                    print('Regularising {} small Gaussians on iteration {}'.format(
                        len(torch.where(gaussian_splats["scaling"] < 1e-5)[0]), iteration))
                else:
                    small_gaussian_reg_loss = 0.0


            # 高斯光栅化 Render
            l12_loss_sum = 0.0
            lpips_loss_sum = 0.0
            rendered_images = []
            gt_images = []
            # print("===========================data[""gt_images""].shape[0]===========================")
            # print(data["gt_images"].shape[0]) 是batch size = 8
            for b_idx in range(data["gt_images"].shape[0]):
                # image at index 0 is training, remaining images are targets
                # Rendering is done sequentially because gaussian rasterization code
                # does not support batching
                # 索引 0 的图像: 被认为是用于训练的输入图像。索引 1 及后续的图像: 作为目标图像（targets），可能用于计算损失或评估模型性能。
                # 高斯光栅化（gaussian rasterization）的代码无法批量处理（batch processing），因此必须逐个样本地进行渲染。
                # b_idx 是0123456

                #提取一个批次中每个样本的高斯光栅化结果 他是高斯可以批次处理 但是光栅化不可以批处理 只能一个一个取出来

                gaussian_splat_batch = {k: v[b_idx].contiguous() for k, v in gaussian_splats.items()}

                # print("===========================data[""gt_images""].shape[1]===========================")
                # print(data["gt_images"].shape[1])  每个样本包含的图像总数 是5
                #从训练输入图像数量cfg.data.input_images的索引开始。 遍历到data["gt_images"].shape[1]所有图像索引的结束
                for r_idx in range(cfg.data.input_images, data["gt_images"].shape[1]):
                    if "focals_pixels" in data.keys():
                        focals_pixels_render = data["focals_pixels"][b_idx, r_idx].cpu()
                    else:
                        focals_pixels_render = None
                    ##3D 高斯参数字典渲染场景，并返回渲染的图像和相关信息
                    ### 25.1.30 添加deblur参数控制，使用mlp微调高斯基元
                    image = render_predicted(gaussian_splat_batch, gaussian_predictor,
                                        data["world_view_transforms"][b_idx, r_idx],
                                        data["full_proj_transforms"][b_idx, r_idx],
                                        data["camera_centers"][b_idx, r_idx],
                                        background,
                                        cfg,
                                        focals_pixels=focals_pixels_render,
                                        debulr=cfg.opt.deblur)["render"]
                    # Put in a list for a later loss computation
                    # 渲染得到的图像和对应的真实图像（Ground Truth，GT）分别保存到列表中，以便后续用于损失函数计算
                    rendered_images.append(image)
                    gt_image = data["gt_images"][b_idx, r_idx]
                    gt_images.append(gt_image)
            ####高斯光栅化

            ####损失计算和反向传播
            rendered_images = torch.stack(rendered_images, dim=0)#[16, 3, 128, 128])
            gt_images = torch.stack(gt_images, dim=0)

            # 创建 PSNR 计算对象，设定 data_range=1.0（如果数据归一化到 0-1）
            psnr = torchmetrics.image.PeakSignalNoiseRatio(data_range=1.0).to('cuda')
            # 计算 batch PSNR，torchmetrics 直接支持 batch 处理
            psnr_value = psnr(rendered_images, gt_images)


            # Loss computation
            l12_loss_sum = loss_fn(rendered_images, gt_images) 
            if cfg.opt.lambda_lpips != 0:
                lpips_loss_sum = torch.mean(
                    lpips_fn(rendered_images * 2 - 1, gt_images * 2 - 1),
                    )
            ssim_num=0
            if cfg.opt.lambda_ssmi != 0:
                ssim_num=ssim(rendered_images, gt_images)
            # print(cfg.opt.loss)
            # print(lambda_l12)
            # print(cfg.opt.lambda_ssmi)
            # print(lambda_lpips)
            total_loss = l12_loss_sum * lambda_l12 + lpips_loss_sum * lambda_lpips + cfg.opt.lambda_ssmi * (1 - ssim_num)
            if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                total_loss = total_loss + big_gaussian_reg_loss + small_gaussian_reg_loss

            assert not total_loss.isnan(), "Found NaN loss!"
            print("finished forward {} on process {},loss={},psnr={} ".format(iteration, fabric.global_rank,total_loss,psnr_value))
            fabric.backward(total_loss)


            # ============ Optimization ===============
            #训练迭代中的优化和参数管理操，
            #设置模型状态为评估模式，确保后续验证或推理任务的正确性。
            optimizer.step()
            optimizer.zero_grad()
            #print("finished opt {} on process {}".format(iteration, fabric.global_rank))

            if cfg.opt.ema.use and fabric.is_global_zero:
                ema.update()

            #print("finished iteration {} on process {}".format(iteration, fabric.global_rank))

            gaussian_predictor.eval()
            #genju loss 保存模型
            psnr_value_standard = 24
            if psnr_value > psnr_value_standard:
                print(f'psnr大于{psnr_value_standard}')
                ckpt_save_dict = {
                    "iteration": iteration,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": total_loss.item(),
                    "best_PSNR": best_PSNR
                }
                if cfg.opt.ema.use:
                    ckpt_save_dict["model_state_dict"] = ema.ema_model.state_dict()
                else:
                    ckpt_save_dict["model_state_dict"] = gaussian_predictor.state_dict()
                torch.save(ckpt_save_dict, os.path.join(vis_dir, f'model_{iteration}_{total_loss}_{psnr_value}.pth'))

            # ========= Logging =============
            with torch.no_grad(): #评估不用梯度计算
                if iteration % cfg.logging.loss_log == 0 and fabric.is_global_zero:
                    ###每隔cfg.logging.loss_log次 记录一次loss
                    wandb.log({"training_loss": np.log10(total_loss.item() + 1e-8)}, step=iteration)
                    if cfg.opt.lambda_lpips != 0:
                        wandb.log({"training_l12_loss": np.log10(l12_loss_sum.item() + 1e-8)}, step=iteration)
                        wandb.log({"training_lpips_loss": np.log10(lpips_loss_sum.item() + 1e-8)}, step=iteration)
                    ##同样是特殊的
                    if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                        if type(big_gaussian_reg_loss) == float:
                            brl_for_log = big_gaussian_reg_loss
                        else:
                            brl_for_log = big_gaussian_reg_loss.item()
                        if type(small_gaussian_reg_loss) == float:
                            srl_for_log = small_gaussian_reg_loss
                        else:
                            srl_for_log = small_gaussian_reg_loss.item()
                        wandb.log({"reg_loss_big": np.log10(brl_for_log + 1e-8)}, step=iteration)
                        wandb.log({"reg_loss_small": np.log10(srl_for_log + 1e-8)}, step=iteration)
                #每隔一定迭代数或在第一次迭代时记录渲染图像。
                if (iteration % cfg.logging.render_log == 0 or iteration == 1) and fabric.is_global_zero:
                    wandb.log({"render": wandb.Image(image.clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy())}, step=iteration)
                    wandb.log({"gt": wandb.Image(gt_image.permute(1, 2, 0).detach().cpu().numpy())}, step=iteration)
                #验证数据？ 重新来了一遍
                if (iteration % cfg.logging.loop_log == 0 or iteration == 1) and fabric.is_global_zero:
                    # torch.cuda.empty_cache()
                    try:
                        vis_data = next(test_iterator)
                    except UnboundLocalError:
                        test_iterator = iter(test_dataloader)
                        vis_data = next(test_iterator)
                    except StopIteration or UnboundLocalError:
                        test_iterator = iter(test_dataloader)
                        vis_data = next(test_iterator)
                    vis_data = {k: fabric.to_device(v) for k, v in vis_data.items()}
                    rot_transform_quats = vis_data["source_cv2wT_quat"][:, :cfg.data.input_images]

                    if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                        focals_pixels_pred = vis_data["focals_pixels"][:, :cfg.data.input_images, ...]
                        input_images = torch.cat([vis_data["gt_images"][:, :cfg.data.input_images, ...],
                                                vis_data["origin_distances"][:, :cfg.data.input_images, ...]],
                                                dim=2)
                    else:
                        focals_pixels_pred = None
                        input_images = vis_data["gt_images"][:, :cfg.data.input_images, ...]

                    gaussian_splats_vis = gaussian_predictor(input_images,
                                                        vis_data["view_to_world_transforms"][:, :cfg.data.input_images, ...],
                                                        rot_transform_quats,
                                                        focals_pixels_pred)

                    test_loop = []
                    test_loop_gt = []
                    for r_idx in range(vis_data["gt_images"].shape[1]):
                        # We don't change the input or output of the network, just the rendering cameras
                        if "focals_pixels" in vis_data.keys():
                            focals_pixels_render = vis_data["focals_pixels"][0, r_idx]
                        else:
                            focals_pixels_render = None

                        test_image = render_predicted({k: v[0].contiguous() for k, v in gaussian_splats_vis.items()},
                                            GaussianSplatPredictor,
                                            vis_data["world_view_transforms"][0, r_idx], 
                                            vis_data["full_proj_transforms"][0, r_idx], 
                                            vis_data["camera_centers"][0, r_idx],
                                            background,
                                            cfg,
                                            focals_pixels=focals_pixels_render,
                                            debulr=False)["render"]
                        test_loop_gt.append((np.clip(vis_data["gt_images"][0, r_idx].detach().cpu().numpy(), 0, 1)*255).astype(np.uint8))
                        test_loop.append((np.clip(test_image.detach().cpu().numpy(), 0, 1)*255).astype(np.uint8))
        
                    wandb.log({"rot": wandb.Video(np.asarray(test_loop), fps=20, format="mp4")},
                        step=iteration)
                    wandb.log({"rot_gt": wandb.Video(np.asarray(test_loop_gt), fps=20, format="mp4")},
                        step=iteration)

            fnames_to_save = []
            # Find out which models to save
            if (iteration + 1) % cfg.logging.ckpt_iterations == 0 and fabric.is_global_zero:
                fnames_to_save.append(f"model_latest_{iteration}.pth")
            if (iteration + 1) % cfg.logging.val_log == 0 and fabric.is_global_zero:
                torch.cuda.empty_cache()
                print("\n[ITER {}] Validating".format(iteration + 1))
                if cfg.opt.ema.use:
                    scores = evaluate_dataset(
                        ema, 
                        val_dataloader, 
                        device=device,
                        model_cfg=cfg)
                else:
                    scores = evaluate_dataset(
                        gaussian_predictor, 
                        val_dataloader, 
                        device=device,
                        model_cfg=cfg)
                wandb.init()

                wandb.log(scores, step=iteration+1)
                # save models - if the newest psnr is better than the best one,
                # overwrite best_model. Always overwrite the latest model. 
                if scores["PSNR_novel"] > best_PSNR:
                    fnames_to_save.append("model_best.pth")
                    best_PSNR = scores["PSNR_novel"]
                    print("\n[ITER {}] Saving new best checkpoint PSNR:{:.2f}".format(
                        iteration + 1, best_PSNR))
                torch.cuda.empty_cache()

            # ============ Model saving =================
            for fname_to_save in fnames_to_save:
                ckpt_save_dict = {
                                "iteration": iteration,
                                "optimizer_state_dict": optimizer.state_dict(),
                                "loss": total_loss.item(),
                                "best_PSNR": best_PSNR
                                }
                if cfg.opt.ema.use:
                    ckpt_save_dict["model_state_dict"] = ema.ema_model.state_dict()                  
                else:
                    ckpt_save_dict["model_state_dict"] = gaussian_predictor.state_dict() 
                torch.save(ckpt_save_dict, os.path.join(vis_dir, fname_to_save))

            gaussian_predictor.train()

    wandb_run.finish()

if __name__ == "__main__":
    main()