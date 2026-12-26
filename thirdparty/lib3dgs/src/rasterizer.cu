// Copyright (c) 2023 Janusch Patas.
// All rights reserved. Derived from 3D Gaussian Splatting for Real-Time Radiance Field Rendering software by Inria and MPII.
#include "rasterizer.cuh"

torch::autograd::tensor_list rasterize_gaussians(torch::Tensor means3D,
                                                 torch::Tensor means2D,
                                                 torch::Tensor sh,
                                                 torch::Tensor colors_precomp,
                                                 torch::Tensor opacities,
                                                 torch::Tensor scales,
                                                 torch::Tensor rotations,
                                                 torch::Tensor cov3Ds_precomp,
                                                 torch::Tensor tau,
                                                 GaussianRasterizationSettings raster_settings) {

    const torch::Device device = torch::kCUDA;
    for (torch::Tensor* t : {&raster_settings.bg, &raster_settings.viewmatrix, &raster_settings.projmatrix, &raster_settings.camera_center})
        if (!t->is_cuda()) *t = t->to(device);

    return _RasterizeGaussians::apply(
        means3D.to(device),
        means2D.to(device),
        sh.to(device),
        colors_precomp.to(device),
        opacities.to(device),
        scales.to(device),
        rotations.to(device),
        cov3Ds_precomp.to(device),
        tau.to(device),
        raster_settings);
}
