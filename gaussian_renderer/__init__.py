# Adapted from https://github.com/graphdeco-inria/gaussian-splatting/tree/main
# to take in a predicted dictionary with 3D Gaussian parameters.

import math
import torch
import numpy as np
from scene.blur_kernel import GTnet
from scene.gaussian_predictor import GaussianSplatPredictor
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.graphics_utils import focal2fov

def render_predicted(pc : dict, GT : GaussianSplatPredictor,
                     world_view_transform,
                     full_proj_transform,
                     camera_center,
                     bg_color : torch.Tensor, 
                     cfg, 
                     scaling_modifier = 1.0, 
                     override_color = None,
                     focals_pixels = None,
                     debulr=True):
    """
    Render the scene as specified by pc dictionary. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc["xyz"], dtype=pc["xyz"].dtype, requires_grad=True, device=pc["xyz"].device) + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    if focals_pixels == None:
        tanfovx = math.tan(cfg.data.fov * np.pi / 360)
        tanfovy = math.tan(cfg.data.fov * np.pi / 360)
    else:
        tanfovx = math.tan(0.5 * focal2fov(focals_pixels[0].item(), cfg.data.training_resolution))
        tanfovy = math.tan(0.5 * focal2fov(focals_pixels[1].item(), cfg.data.training_resolution))

    # Set up rasterization configuration
    raster_settings = GaussianRasterizationSettings(
        image_height=int(cfg.data.training_resolution),
        image_width=int(cfg.data.training_resolution),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=world_view_transform,
        projmatrix=full_proj_transform,
        sh_degree=cfg.model.max_sh_degree,
        campos=camera_center,
        prefiltered=False,
        debug=False,
        antialiasing=True
    )
###新增 antialiasing=True 因为报少这个参数
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc["xyz"]
    means2D = screenspace_points
    opacity = pc["opacity"]

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    #####添加是否去模糊
    ####

    if not debulr:
        #print("================不使用mlp=================")
        scales = pc["scaling"]
        rotations = pc["rotation"]

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        shs = None
        colors_precomp = None
        if override_color is None:
            if "features_rest" in pc.keys():
                shs = torch.cat([pc["features_dc"], pc["features_rest"]], dim=1).contiguous()
            else:
                shs = pc["features_dc"]
        else:
            colors_precomp = override_color

        # Rasterize visible Gaussians to image, obtain their radii (on screen).
        # 新增了返回值invdepths 可能是版本更新 这个值不加 报错返回值的数量不对！！
        rendered_image, radii, invdepths = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp)

        # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
        # They will be excluded from value updates used in the splitting criteria.
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter": radii > 0,
                "radii": radii}
    else:
        #print("================使用mlp=================")
        lambda_s = 0.01
        lambda_p = 0.01
        max_clamp = 1.1
        # 训练从这进来
        scales = pc["scaling"]
        rotations = pc["rotation"]

        shs = None
        colors_precomp = None
        if override_color is None:
            if "features_rest" in pc.keys():
                shs = torch.cat([pc["features_dc"], pc["features_rest"]], dim=1).contiguous()
            else:
                shs = pc["features_dc"]
        else:
            colors_precomp = override_color


        #print("shs:",shs.shape)# torch.Size([9944, 16, 3])
        colors_precomp = None
        M = GT.GTnet.num_moments
        _pos = means3D.detach()
        _scales = scales.detach()  # #torch.Size([9944, 3])
        _rotations = rotations.detach()
        _shs = shs.detach()
        _viewdirs =camera_center.repeat(means3D.shape[0], 1)  # _viewdirs 代表了相机视角的方向，其中每个点都指向相同的相机中心。


        scales_delta, rotations_delta, pos_delta, sh_delta = GT.GTnet(_pos, _scales, _rotations, _viewdirs, _shs)###使用mlp调整，xyz，缩放，旋转，球谐函数

        #scales_delta, rotations_delta, pos_delta = GT.GTnet(_pos, _scales, _rotations, _viewdirs) ##原始的gt无球谐函数
        #print("gang chu lai sh_delta:",sh_delta.shape)
        # scales_delta  torch.Size([9944, 15])

        scales_delta = torch.clamp(lambda_s * scales_delta + (1 - lambda_s), min=1.0, max=max_clamp)
        #  scales_delta torch.Size([9944, 15])

        rotations_delta = torch.clamp(lambda_s * rotations_delta + (1 - lambda_s), min=1.0, max=max_clamp)

        sh_delta = torch.clamp(lambda_s * sh_delta + (1 - lambda_s), min=1.0, max=max_clamp) ###使用原始取消球谐的标志
        use_pos=True
        if not use_pos:  # defocus
            transformed_scales = scales * scales_delta
            transformed_rotations = rotations * rotations_delta

            rendered_image, radii, invdepths = rasterizer(
                means3D=means3D,
                means2D=means2D,
                shs=shs,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=transformed_scales,
                rotations=transformed_rotations,
                cov3D_precomp=cov3D_precomp)

            return {"render": rendered_image,
                    "viewspace_points": screenspace_points,
                    "visibility_filter": radii > 0,
                    "radii": radii}

        elif use_pos:  # motion 训练的时候就是这个 use_pos=1
            #print("================使用mlp=================")
            #print(lambda_p)
            #print("pos_delta:",pos_delta)
            pos_delta = lambda_p * pos_delta
            pos_delta = pos_delta.view(-1, 3, M)
            scales_delta = scales_delta.view(-1, 3, M + 1)  ##scales_delta: torch.Size([9944, 3, 5])
            rotations_delta = rotations_delta.view(-1, 4, M + 1)
            # print("sh_delta:",sh_delta.shape)
            sh_delta = sh_delta.view(-1, 12, M + 1)  # 这里是为什么有些+1 有些不加？h 是不是为了后面循环用？   ###使用原始取消球谐的标志

            pos = means3D
            transformed_scales = scales * scales_delta[..., -1]  # torch.Size([9944, 3])
            transformed_rotations = rotations * rotations_delta[..., -1]
            #print("sh_delta",sh_delta.shape)
            #print("shs.view(shs.shape[0], -1)",shs.view(shs.shape[0], -1).shape)
            #print()

            transformed_sh = shs.view(shs.shape[0], -1) * sh_delta[..., -1] ####使用原始取消球谐的标志
            transformed_sh = transformed_sh.reshape(shs.shape[0], 4, 3) ####使用原始取消球谐的标志
            # print("transformed_sh:",transformed_sh.shape)

            rendered_image, _radii, invdepths = rasterizer(
                means3D=pos,
                means2D=means2D,
                shs=transformed_sh,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=transformed_scales,  # 缩放矩阵
                rotations=transformed_rotations,  # 旋转矩阵
                cov3D_precomp=cov3D_precomp)

            # renders = [torch.clamp(rendered_image, min=0.0, max=1.0)]
            renders = [rendered_image]
            viewspace_points = [screenspace_points]
            visibility_filter = [_radii > 0]
            radii = [_radii]

            for i in range(M):
                screenspace_points = torch.zeros_like(pc["xyz"], dtype=pc["xyz"].dtype, requires_grad=True,
                                                      device="cuda") + 0
                try:
                    screenspace_points.retain_grad()
                except:
                    pass
                means2D = screenspace_points
                transformed_pos = means3D + pos_delta[..., i]
                transformed_scales = scales * scales_delta[..., i]
                transformed_rotations = rotations * rotations_delta[..., i]
                transformed_sh = shs.view(shs.shape[0], -1) * sh_delta[..., i] ###使用原始取消球谐的标志
                transformed_sh = transformed_sh.reshape(shs.shape[0], 4, 3) ###使用原始取消球谐的标志
                rendered_image, _radii, invdepths = rasterizer(
                    means3D=transformed_pos,
                    means2D=means2D,
                    shs=transformed_sh,
                    colors_precomp=colors_precomp,
                    opacities=opacity,
                    scales=transformed_scales,
                    rotations=transformed_rotations,
                    cov3D_precomp=cov3D_precomp)

                # renders.append(torch.clamp(rendered_image, min=0.0, max=1.0))
                renders.append(rendered_image)
                viewspace_points.append(screenspace_points)
                visibility_filter.append(_radii > 0)
                radii.append(_radii)

            render = sum(renders) / len(renders)  # len是5

            return {"render": render,
                    "viewspace_points": viewspace_points,
                    "visibility_filter": visibility_filter,
                    "radii": radii}





