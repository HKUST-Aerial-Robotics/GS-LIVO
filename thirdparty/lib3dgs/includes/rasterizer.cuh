// Copyright (c) 2023 Janusch Patas.
// All rights reserved. Derived from 3D Gaussian Splatting for Real-Time Radiance Field Rendering software by Inria and MPII.
#pragma once

#include "debug_utils.cuh"
#include "rasterize_points.cuh"
#include "serialization.h"

struct GaussianRasterizationSettings {
    int image_height;
    int image_width;
    float tanfovx;
    float tanfovy;
    torch::Tensor bg;
    float scale_modifier;
    torch::Tensor viewmatrix;
    torch::Tensor projmatrix;
    int sh_degree;
    torch::Tensor camera_center;
    bool prefiltered;
};

// Returns {color, radii}.
// tau: 6 zeros that receive the gradient of the camera pose, (rho, theta) of the LEFT perturbation Tcw <- Exp(tau) Tcw; may be empty.
torch::autograd::tensor_list rasterize_gaussians(torch::Tensor means3D,
                                                 torch::Tensor means2D,
                                                 torch::Tensor sh,
                                                 torch::Tensor colors_precomp,
                                                 torch::Tensor opacities,
                                                 torch::Tensor scales,
                                                 torch::Tensor rotations,
                                                 torch::Tensor cov3Ds_precomp,
                                                 torch::Tensor tau,
                                                 GaussianRasterizationSettings raster_settings);

// Autograd function around the CUDA rasterizer.
class _RasterizeGaussians : public torch::autograd::Function<_RasterizeGaussians> {
public:
    static torch::autograd::tensor_list forward(torch::autograd::AutogradContext* ctx,
                                                torch::Tensor means3D,
                                                torch::Tensor means2D,
                                                torch::Tensor sh,
                                                torch::Tensor colors_precomp,
                                                torch::Tensor opacities,
                                                torch::Tensor scales,
                                                torch::Tensor rotations,
                                                torch::Tensor cov3Ds_precomp,
                                                torch::Tensor tau,
                                                GaussianRasterizationSettings st) {
        const auto camera_center = st.camera_center.contiguous();
        auto [num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer] = RasterizeGaussiansCUDA(
            st.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            st.scale_modifier,
            cov3Ds_precomp,
            st.viewmatrix,
            st.projmatrix,
            st.tanfovx,
            st.tanfovy,
            st.image_height,
            st.image_width,
            sh,
            st.sh_degree,
            camera_center,
            st.prefiltered,
            false);
        ctx->save_for_backward({colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer});
        ctx->saved_data["num_rendered"] = num_rendered;
        ctx->saved_data["background"] = st.bg;
        ctx->saved_data["scale_modifier"] = st.scale_modifier;
        ctx->saved_data["viewmatrix"] = st.viewmatrix;
        ctx->saved_data["projmatrix"] = st.projmatrix;
        ctx->saved_data["tanfovx"] = st.tanfovx;
        ctx->saved_data["tanfovy"] = st.tanfovy;
        ctx->saved_data["image_height"] = st.image_height;
        ctx->saved_data["image_width"] = st.image_width;
        ctx->saved_data["sh_degree"] = st.sh_degree;
        ctx->saved_data["camera_center"] = camera_center;
        ctx->saved_data["need_pose_grad"] = tau.numel() == 6 && tau.requires_grad();
        ctx->set_materialize_grads(false);
        return {color, radii};
    }

    static torch::autograd::tensor_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::tensor_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const auto means3D = saved[1];
        auto grad_out_color = grad_outputs[0];
        if (!grad_out_color.defined())
            grad_out_color = torch::zeros({3, ctx->saved_data["image_height"].toInt(), ctx->saved_data["image_width"].toInt()}, means3D.options());

        auto [grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_tau] = RasterizeGaussiansBackwardCUDA(
            ctx->saved_data["background"].toTensor(),
            means3D,
            saved[5],
            saved[0],
            saved[2],
            saved[3],
            ctx->saved_data["scale_modifier"].toDouble(),
            saved[4],
            ctx->saved_data["viewmatrix"].toTensor(),
            ctx->saved_data["projmatrix"].toTensor(),
            ctx->saved_data["tanfovx"].toDouble(),
            ctx->saved_data["tanfovy"].toDouble(),
            grad_out_color,
            saved[6],
            ctx->saved_data["sh_degree"].toInt(),
            ctx->saved_data["camera_center"].toTensor(),
            saved[7],
            ctx->saved_data["num_rendered"].toInt(),
            saved[8],
            saved[9],
            ctx->saved_data["need_pose_grad"].toBool(),
            false);

        // One gradient per argument of forward; the settings have none.
        return {grad_means3D,
                grad_means2D,
                grad_sh,
                grad_colors_precomp,
                grad_opacities,
                grad_scales,
                grad_rotations,
                grad_cov3Ds_precomp,
                grad_tau,
                torch::Tensor()};
    }
};

class GaussianRasterizer : torch::nn::Module {
public:
    GaussianRasterizer(GaussianRasterizationSettings raster_settings) : raster_settings_(raster_settings) {}

    torch::Tensor mark_visible(torch::Tensor positions) {
        torch::NoGradGuard no_grad;
        auto visible = markVisible(
            positions,
            raster_settings_.viewmatrix,
            raster_settings_.projmatrix);

        return visible;
    }

    std::tuple<torch::Tensor, torch::Tensor> forward(torch::Tensor means3D,
                                                     torch::Tensor means2D,
                                                     torch::Tensor opacities,
                                                     torch::Tensor shs = torch::Tensor(),
                                                     torch::Tensor colors_precomp = torch::Tensor(),
                                                     torch::Tensor scales = torch::Tensor(),
                                                     torch::Tensor rotations = torch::Tensor(),
                                                     torch::Tensor cov3D_precomp = torch::Tensor(),
                                                     torch::Tensor tau = torch::Tensor()) {

        if ((shs.defined() && colors_precomp.defined()) || (!shs.defined() && !colors_precomp.defined())) {
            throw std::invalid_argument("Please provide exactly one of either SHs or precomputed colors!");
        }
        if (((scales.defined() || rotations.defined()) && cov3D_precomp.defined()) ||
            (!scales.defined() && !rotations.defined() && !cov3D_precomp.defined())) {
            throw std::invalid_argument("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!");
        }

        // Check if tensors are undefined, and if so, initialize them
        torch::Device device = torch::kCUDA;
        if (!shs.defined()) {
            shs = torch::empty({0}, device);
        }
        if (!colors_precomp.defined()) {
            colors_precomp = torch::empty({0}, device);
        }
        if (!scales.defined()) {
            scales = torch::empty({0}, device);
        }
        if (!rotations.defined()) {
            rotations = torch::empty({0}, device);
        }
        if (!cov3D_precomp.defined()) {
            cov3D_precomp = torch::empty({0}, device);
        }
        if (!tau.defined()) {
            tau = torch::empty({0}, device);
        }
        auto result = rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            tau,
            raster_settings_);

        return {result[0], result[1]};
    }

private:
    GaussianRasterizationSettings raster_settings_;
};
