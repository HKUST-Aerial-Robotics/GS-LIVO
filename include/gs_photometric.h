/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#ifndef GS_PHOTOMETRIC_H_
#define GS_PHOTOMETRIC_H_

#include <torch/torch.h>
#include <Eigen/Dense>
#include "camera_utils.cuh"
#include "rasterizer.cuh"

// Photometric information of a camera pose against a frozen Gaussian map.
// Tcw maps world to camera. The pose is perturbed on the LEFT: Tcw <- Exp(tau) Tcw, tau = (rho, theta), camera frame.
// Residual r = gain * rendered + bias - image; gain and bias are estimated along and marginalised out.
namespace gs_photometric
{
struct Gaussians
{
  torch::Tensor xyz, features, opacity, scales, rotations; // activated
};

struct Info
{
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero(); // J^T W J / sigma^2
  Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero(); // J^T W r / sigma^2
  double sigma = 0, gain = 1, bias = 0;
  long n_pixels = 0;
  double depth = 0; // median depth of the pixels, level 0 only
};

inline torch::Tensor toTensor(const Eigen::Matrix4d &m)
{
  Eigen::Matrix<float, 4, 4, Eigen::RowMajor> r = m.cast<float>();
  return torch::from_blob(r.data(), {4, 4}).clone().to(torch::kCUDA);
}

// Returns {gray, depth, alpha}, each H x W. Colors are stored in BGR order.
inline std::vector<torch::Tensor> renderGrayDepth(const Gaussians &g, const Eigen::Matrix4d &Tcw, const Eigen::Matrix3f &K, int W, int H,
                                                  const torch::Tensor &proj)
{
  const auto T = toTensor(Tcw);
  const auto view = T.t().contiguous(), full = view.matmul(proj).contiguous();
  const auto center = toTensor(Tcw.inverse()).slice(0, 0, 3).select(1, 3).contiguous();
  const auto zeros = torch::zeros({3}).to(torch::kCUDA);
  GaussianRasterizationSettings st = {.image_height = H, .image_width = W, .tanfovx = W * 0.5f / K(0, 0), .tanfovy = H * 0.5f / K(1, 1),
                                      .bg = zeros, .scale_modifier = 1.f, .viewmatrix = view, .projmatrix = full, .sh_degree = 0,
                                      .camera_center = center, .prefiltered = false};
  const auto z = (g.xyz.matmul(T.slice(0, 0, 3).slice(1, 0, 3).t()) + T.slice(0, 0, 3).select(1, 3)).narrow(1, 2, 1);
  const auto rgb = g.features.squeeze(1) * 0.28209479177387814f + 0.5f;
  const auto weight = torch::tensor({0.114f, 0.587f, 0.299f}).to(torch::kCUDA).view({1, 3});
  const auto gray = (rgb * weight).sum(1, true);
  // One pass renders gray, depth and coverage together.
  const auto colors = torch::cat({gray, z, torch::ones_like(z)}, 1).contiguous();
  GaussianRasterizer rasterizer(st);
  auto means2D = torch::zeros_like(g.xyz);
  auto [image, radii] = rasterizer.forward(g.xyz, means2D, g.opacity, torch::Tensor(), colors, g.scales, g.rotations, torch::Tensor());
  const auto alpha = image[2].clamp_min(1e-6);
  return {image[0] / alpha, image[1] / alpha, image[2]};
}

inline Info photometricInfo(const Gaussians &g, const Eigen::Matrix4d &Tcw, const torch::Tensor &gray_image, const Eigen::Matrix3f &K, int W, int H,
                            const torch::Tensor &proj, int level, const torch::Tensor &valid = torch::Tensor())
{
  namespace F = torch::nn::functional;
  torch::NoGradGuard no_grad;
  Info info;
  auto maps = renderGrayDepth(g, Tcw, K, W, H, proj);
  torch::Tensor I_r = maps[0], D = maps[1], A = maps[2], I = gray_image;
  if (valid.defined()) A = A * valid[0];
  auto pool = [](const torch::Tensor &x) { return F::avg_pool2d(x.unsqueeze(0).unsqueeze(0), F::AvgPool2dFuncOptions(2)).squeeze(0).squeeze(0); };
  double s = 1.0;
  for (int l = 0; l < level; l++) { I_r = pool(I_r); D = pool(D); A = pool(A); I = pool(I); s *= 0.5; }
  const double fx = K(0, 0) * s, fy = K(1, 1) * s, cx = (K(0, 2) + 0.5) * s - 0.5, cy = (K(1, 2) + 0.5) * s - 0.5;
  const int h = I.size(0), w = I.size(1);
  auto crop = [&](const torch::Tensor &x) { return x.slice(0, 1, h - 1).slice(1, 1, w - 1); };
  auto dx = [&](const torch::Tensor &x) { return 0.5 * (x.slice(0, 1, h - 1).slice(1, 2, w) - x.slice(0, 1, h - 1).slice(1, 0, w - 2)); };
  auto dy = [&](const torch::Tensor &x) { return 0.5 * (x.slice(0, 2, h).slice(1, 1, w - 1) - x.slice(0, 0, h - 2).slice(1, 1, w - 1)); };
  const auto gx = dx(I_r), gy = dy(I_r), d = crop(D), a = crop(A);
  // Covered pixels away from depth edges.
  auto mask = (a > 0.95) & (d > 0.3) & (torch::abs(dx(D)) < 0.03 * d) & (torch::abs(dy(D)) < 0.03 * d) & (crop(I) < 0.98) & (crop(I) > 0.02);
  const auto idx = mask.nonzero();
  info.n_pixels = idx.size(0);
  if (info.n_pixels < 500) return info;
  auto pick = [&](const torch::Tensor &x) { return x.index({idx.select(1, 0), idx.select(1, 1)}); };
  const auto v = idx.select(1, 0).to(torch::kFloat32) + 1, u = idx.select(1, 1).to(torch::kFloat32) + 1;
  const auto z = pick(d), x = (u - cx) / fx * z, y = (v - cy) / fy * z, ir = pick(crop(I_r)), im = pick(crop(I));
  if (level == 0) info.depth = z.median().item<double>();
  const auto Gx = pick(gx) * fx / z, Gy = pick(gy) * fy / z;
  // d(rendered)/d(point) through the projection; moving points shifts the image content, hence the minus sign.
  const auto jx = -Gx, jy = -Gy, jz = (Gx * x + Gy * y) / z;
  // Gain and bias from the current pixels, robust to outliers through one re-weighting.
  auto wgt = torch::ones_like(ir);
  double gain = 1, bias = 0;
  for (int k = 0; k < 2; k++)
  {
    const double n = wgt.sum().item<double>(), mr = (wgt * ir).sum().item<double>() / n, mi = (wgt * im).sum().item<double>() / n;
    const double var = (wgt * (ir - mr).pow(2)).sum().item<double>(), cov = (wgt * (ir - mr) * (im - mi)).sum().item<double>();
    gain = std::min(1.6, std::max(0.6, cov / std::max(var, 1e-9)));
    bias = mi - gain * mr;
    const auto r = gain * ir + bias - im;
    const double mad = 1.4826 * r.abs().median().item<double>();
    wgt = (1.345 * mad / r.abs().clamp_min(1e-6)).clamp_max(1.0);
    info.sigma = std::max(mad, 1e-3);
  }
  const auto r = gain * ir + bias - im;
  // Columns: rho (3), theta (3) = p x (dI/dp), gain, bias.
  const auto J = torch::stack({gain * jx, gain * jy, gain * jz, gain * (y * jz - z * jy), gain * (z * jx - x * jz), gain * (x * jy - y * jx), ir, torch::ones_like(ir)}, 1);
  const auto JW = J * wgt.unsqueeze(1);
  const auto Ht = JW.t().matmul(J).to(torch::kCPU).to(torch::kFloat64), bt = JW.t().matmul(r).to(torch::kCPU).to(torch::kFloat64);
  Eigen::Matrix<double, 8, 8> H8;
  Eigen::Matrix<double, 8, 1> b8;
  for (int i = 0; i < 8; i++) { b8(i) = bt[i].item<double>(); for (int j = 0; j < 8; j++) H8(i, j) = Ht[i][j].item<double>(); }
  const Eigen::Matrix2d Hee = H8.bottomRightCorner<2, 2>() + 1e-9 * Eigen::Matrix2d::Identity();
  const Eigen::Matrix<double, 6, 2> HteInv = H8.topRightCorner<6, 2>() * Hee.inverse();
  const double s2 = info.sigma * info.sigma;
  info.H = (H8.topLeftCorner<6, 6>() - HteInv * H8.bottomLeftCorner<2, 6>()) / s2;
  info.b = (b8.head<6>() - HteInv * b8.tail<2>()) / s2;
  info.gain = gain;
  info.bias = bias;
  return info;
}
} // namespace gs_photometric
#endif
