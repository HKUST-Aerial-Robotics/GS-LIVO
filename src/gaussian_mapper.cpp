/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#include "gaussian_mapper.h"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <vikit/pinhole_camera.h>

void GaussianMapper::readParameters(ros::NodeHandle &nh)
{
  root_voxel_size = nh.param<double>("root_voxel_size", 0.5);
  octree_max_level = nh.param<int>("octree_max_level", 3);
  gs_max_leaves = nh.param<int>("gs/max_leaves_per_root", 0);
  // Initial size follows the spacing of the Gaussians: the leaf size, or root_voxel_size / octree_max_level when capped to one per root.
  const double spacing = gs_max_leaves == 1 ? root_voxel_size / std::max(octree_max_level, 1) : root_voxel_size / (1 << octree_max_level);
  init_scale = spacing * nh.param<double>("scale_factor", 3.4);
  normal_rejecter = nh.param<double>("normal_rejecter", 0.03);
  save_GS_iter = nh.param<int>("save_GS_iter", 150);
  border_gs = nh.param<int>("gs/border_gs", 4);
  gs_window_size = nh.param<int>("gs/sliding_window_size", 100000);
  gs_fov_margin = nh.param<int>("gs/fov_margin", 0);
  gs_visual_update = nh.param<bool>("gs/visual_update", true);
  gs_visual_iterations = std::max(1, nh.param<int>("gs/visual_iterations", 1));
  gs_visual_sigma_trans = nh.param<double>("gs/visual_sigma_trans", 0.02);
  gs_visual_sigma_rot_deg = nh.param<double>("gs/visual_sigma_rot_deg", 0.3);
  gs_visual_sigma_px = nh.param<double>("gs/visual_sigma_px", 0.0);
  pose_refine_iterations = nh.param<int>("gs/pose_refine_iterations", 0);
  gs_save_ply = nh.param<bool>("gs/save_ply", false);
  viewer_port = nh.param<int>("gs/viewer_port", 0);
  viewer_address = nh.param<std::string>("gs/viewer_address", "127.0.0.1");
  viewer_max_fps = nh.param<double>("gs/viewer_max_fps", 10.0);

  gs_params.iterations = nh.param<int>("gs/gs_iterations", 4);
  gs_params.position_lr_init = nh.param<double>("gs/gs_position_lr", 0.00016);
  gs_params.feature_lr = nh.param<double>("gs/gs_feature_lr", 0.005);
  gs_params.opacity_lr = nh.param<double>("gs/gs_opacity_lr", 0.05);
  gs_params.scaling_lr = nh.param<double>("gs/gs_scaling_lr", 0.001);
  gs_params.rotation_lr = nh.param<double>("gs/gs_rotation_lr", 0.001);
}

// LiDAR to IMU as configured, p_I = rot p_L + transl; kept as IMU to LiDAR, p_L = Rli p_I + Pli.
void GaussianMapper::setLidarImuExtrinsic(const V3D &transl, const M3D &rot)
{
  Pli = -rot.transpose() * transl;
  Rli = rot.transpose();
}

// LiDAR to camera: p_C = Rcl p_L + Pcl.
void GaussianMapper::setLidarCameraExtrinsic(vector<double> &R, vector<double> &P)
{
  Rcl << MAT_FROM_ARRAY(R);
  Pcl << VEC_FROM_ARRAY(P);
}

void GaussianMapper::init(ros::NodeHandle &nh)
{
  points_stats_pub = nh.advertise<std_msgs::Float64MultiArray>("/gs_livo/points_stats", 1000);
  performance_pub = nh.advertise<std_msgs::Float64MultiArray>("/gs_livo/performance", 1000);
  points_stats_msg.data.resize(5);
  performance_msg.data.resize(5);
  fout_nerf.open(DEBUG_FILE_DIR("nerf.txt"), ios::out);
  performance_file.open(DEBUG_FILE_DIR("performance.csv"), std::ios::out | std::ios::trunc);
  // Rendered frames are saved when this folder exists.
  save_rendered = std::filesystem::is_directory(DEBUG_FILE_DIR("rendered_image"));

  fx = cam->fx();
  fy = cam->fy();
  cx = cam->cx();
  cy = cam->cy();
  width = cam->width();
  height = cam->height();
  image_scale = cam->scale();
  // IMU to camera: p_C = Rci p_I + Pci.
  Rci = Rcl * Rli;
  Pci = Rcl * Pli + Pcl;
  printf("[ GS ] image %d x %d (scale %.3f), fx %.3f fy %.3f cx %.3f cy %.3f, root voxel %.3f m, %d levels\n", width, height, image_scale, fx, fy, cx, cy, root_voxel_size,
         octree_max_level);

  background = torch::tensor({1.f, 1.f, 1.f});
  gs::param::ModelParameters model_params;
  model_params.type = 3;
  model_params.width = width;
  model_params.height = height;
  model_params.scale = image_scale;
  model_params.channels = 3;
  model_params.fx = fx;
  model_params.fy = fy;
  // The rasterizer has pixel centers at half integers, the camera model at integers.
  model_params.cx = cx + 0.5;
  model_params.cy = cy + 0.5;
  scene = std::make_unique<Scene>(gaussians, model_params);
  gaussians.Training_setup(gs_params);
  img_rendered = cv::Mat::zeros(height, width, CV_8UC3);
  initValidMask();

  gsmap_manager.reset(new GSMapManager(gs_octree, root_voxel_size, octree_max_level));
  gsmap_manager->max_leaves_ = gs_max_leaves > 0 ? (size_t)gs_max_leaves : SIZE_MAX;
  startViewer();
}

void GaussianMapper::initValidMask()
{
  vk::PinholeCamera *pinhole_cam = dynamic_cast<vk::PinholeCamera *>(cam);
  if (!pinhole_cam) return;
  cv::Mat valid;
  pinhole_cam->undistortImage(cv::Mat(height, width, CV_8UC1, cv::Scalar(255)), valid);
  valid = valid == 255;
  const int n_valid = cv::countNonZero(valid);
  if (n_valid == width * height) return;
  cv::erode(valid, img_valid, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)), cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
  img_valid_fraction = (double)cv::countNonZero(img_valid) / (width * height);
  img_valid_tensor = (torch::from_blob(img_valid.data, {1, height, width}, torch::kUInt8).to(torch::kCUDA) > 0).to(torch::kFloat32);
  fprintf(stderr, "[ GS ] %.2f %% of the undistorted image lie outside the raw image and are not used\n", 100 * (1 - img_valid_fraction));
}

// One image with the LiDAR points of its frame: visual update of the filter state, then a mapping step with the updated pose.
void GaussianMapper::processFrame(cv::Mat &img, vector<pointWithVar> &pg)
{
  if (width != img.cols || height != img.rows)
  {
    if (img.empty()) printf("[ GS ]: Empty Image!\n");
    cv::resize(img, img, cv::Size(img.cols * image_scale, img.rows * image_scale), 0, 0, cv::INTER_LINEAR);
  }
  img_raw = img.clone();
  dynamic_cast<vk::PinholeCamera *>(cam)->undistortImage(img_raw, img_undistort);

  updateCameraPose(*state);
  if (gs_visual_update)
  {
    visualUpdate();
    updateCameraPose(*state);
  }

  GsJob job;
  job.img_undistort = img_undistort.clone();
  job.pg.resize(pg.size());
#pragma omp parallel for schedule(static)
  for (int i = 0; i < (int)pg.size(); i++) job.pg[i] = {pg[i].point_w, pg[i].normal};
  job.T_cw = T_cw;
  job.Rcw = Rcw;
  job.Pcw = Pcw;
  job.frame_count = frame_count;
  mappingStep(std::move(job));

  logCameraPose();
  frame_count++;
}

// Tcw from the state of the filter (T_wi): R_cw = R_ci R_wi^T, t_cw = -R_ci R_wi^T p_wi + P_ci.
void GaussianMapper::updateCameraPose(const StatesGroup &s)
{
  Rcw = Rci * s.rot_end.transpose();
  Pcw = -Rci * s.rot_end.transpose() * s.pos_end + Pci;
  T_cw = SE3(Rcw, Pcw);
}

// Photometric update of the filter state: the image against the Gaussian map of the previous frame (window on the GPU).
// Error state of the filter: R_wi <- R_wi Exp(dphi), p_wi <- p_wi + dp. Tcw: R_cw = R_ci R_wi^T, t_cw = -R_ci R_wi^T p_wi + P_ci.
// Left camera perturbation tau = A (dphi, dp): rho = -[P_ci]x R_ci dphi - R_cw dp, theta = -R_ci dphi.
void GaussianMapper::visualUpdate()
{
  if (windowSize() < 5000 || !gaussians._xyz.defined()) return;
  torch::NoGradGuard no_grad;
  typedef Eigen::Matrix<double, 6, 6> M6D;
  typedef Eigen::Matrix<double, 6, 1> V6D;

  const gs_photometric::Gaussians g{gaussians._xyz.detach(), gaussians._features_dc.detach(), torch::sigmoid(gaussians._opacity.detach()),
                                    torch::exp(gaussians._scaling.detach()), torch::nn::functional::normalize(gaussians._rotation.detach())};
  Eigen::Matrix3f K, K_raster;
  K << (float)fx, 0, (float)cx, 0, (float)fy, (float)cy, 0, 0, 1;
  K_raster = K;
  K_raster(0, 2) += 0.5f;
  K_raster(1, 2) += 0.5f;
  const auto proj = compute_perspective_matrix_from_intrinsics(K_raster, width, height, 0.001, 10).to(torch::kCUDA);
  cv::Mat gray;
  cv::cvtColor(img_undistort, gray, cv::COLOR_BGR2GRAY);
  const auto gray_image = torch::from_blob(gray.data, {gray.rows, gray.cols}, torch::kUInt8).to(torch::kCUDA).to(torch::kFloat32) / 255.f;

  StatesGroup prior = *state;
  const double deg = M_PI / 180.0;
  auto Tcw_of = [&](const StatesGroup &st) {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    const M3D R_cw = Rci * st.rot_end.transpose();
    T.topLeftCorner<3, 3>() = R_cw;
    T.topRightCorner<3, 1>() = -R_cw * st.pos_end + Pci;
    return T;
  };
  auto exp6 = [](const V6D &tau) {
    const V3D w = tau.tail<3>();
    const double s = w.squaredNorm(), th = sqrt(s);
    M3D K;
    K << SKEW_SYM_MATRX(w);
    const double A = th < 1e-8 ? 1 - s / 6 : sin(th) / th, B = th < 1e-8 ? 0.5 - s / 24 : (1 - cos(th)) / s, C = th < 1e-8 ? 1.0 / 6 - s / 120 : (th - sin(th)) / (s * th);
    Eigen::Matrix4d E = Eigen::Matrix4d::Identity();
    E.topLeftCorner<3, 3>() = M3D::Identity() + A * K + B * K * K;
    E.topRightCorner<3, 1>() = (M3D::Identity() + B * K + C * K * K) * tau.head<3>();
    return E;
  };

  // Pure visual alignment, started at the prior.
  const Eigen::Matrix4d T_prior = Tcw_of(prior);
  Eigen::Matrix4d T_v = T_prior;
  bool ok = true;
  gs_photometric::Info info;
  for (int level = 2; level >= 0 && ok; level--)
  {
    for (int it = 0; it < gs_visual_iterations; it++)
    {
      info = gs_photometric::photometricInfo(g, T_v, gray_image, K, width, height, proj, level, img_valid_tensor);
      if (info.n_pixels < 500 || !info.H.allFinite() || !info.b.allFinite()) { ok = false; break; }
      M6D L = info.H;
      L.diagonal().array() += 1e-6 * info.H.trace();
      const V6D step = -L.ldlt().solve(info.b);
      if (!step.allFinite()) { ok = false; break; }
      T_v = exp6(step) * T_v;
      if (step.head<3>().norm() < 1e-4 && step.tail<3>().norm() < 1e-5) break;
    }
  }

  bool accepted = false;
  double nis = -1, rot_deg = 0, trans = 0, sigma_t = 0;
  if (ok)
  {
    const Eigen::Matrix4d D = T_v * T_prior.inverse();
    const V3D wd(0.5 * (D(2, 1) - D(1, 2)), 0.5 * (D(0, 2) - D(2, 0)), 0.5 * (D(1, 0) - D(0, 1)));
    V6D tau;
    tau << D.topRightCorner<3, 1>(), wd;
    const M3D R_cw = T_prior.topLeftCorner<3, 3>();
    M3D Pci_x;
    Pci_x << SKEW_SYM_MATRX(Pci);
    M6D A = M6D::Zero();
    A.block<3, 3>(0, 0) = -Pci_x * Rci;
    A.block<3, 3>(0, 3) = -R_cw;
    A.block<3, 3>(3, 0) = -Rci;
    const M6D Ainv = A.inverse();

    // Measurement covariance in tau: pixel information plus the uncertainty of the reference map.
    M6D Sigma_map = M6D::Zero();
    // Half a pixel of the reference map, at least visual_sigma_trans: far away the map is less certain.
    sigma_t = std::max(gs_visual_sigma_trans, gs_visual_sigma_px * info.depth / fx);
    Sigma_map.topLeftCorner<3, 3>() = pow(sigma_t, 2) * M3D::Identity();
    Sigma_map.bottomRightCorner<3, 3>() = pow(gs_visual_sigma_rot_deg * deg, 2) * M3D::Identity();
    const M6D C_tau = info.H.ldlt().solve(M6D::Identity()) + Sigma_map;
    const M6D R = Ainv * C_tau * Ainv.transpose();
    const V6D xi = Ainv * tau;

    const MD(DIM_STATE, DIM_STATE) P = prior.cov;
    const M6D S = P.block<6, 6>(0, 0) + R;
    const M6D S_inv = S.ldlt().solve(M6D::Identity());
    nis = xi.dot(S_inv * xi);
    if (nis < 22.46) // 99.9 % for 6 degrees of freedom
    {
      const MD(DIM_STATE, 6) K_g = P.block<DIM_STATE, 6>(0, 0) * S_inv;
      const VD(DIM_STATE) delta = K_g * xi;
      rot_deg = delta.block<3, 1>(0, 0).norm() / deg;
      trans = delta.block<3, 1>(3, 0).norm();
      if (delta.allFinite() && rot_deg < 5 && trans < 0.5)
      {
        MD(DIM_STATE, DIM_STATE) KH = MD(DIM_STATE, DIM_STATE)::Zero();
        KH.block<DIM_STATE, 6>(0, 0) = K_g;
        const MD(DIM_STATE, DIM_STATE) I_KH = MD(DIM_STATE, DIM_STATE)::Identity() - KH;
        *state += delta;
        state->cov = I_KH * P * I_KH.transpose() + K_g * R * K_g.transpose();
        state->cov = (0.5 * (state->cov + state->cov.transpose())).eval();
        accepted = true;
      }
    }
  }

  if (!fout_visual.is_open()) fout_visual.open(DEBUG_FILE_DIR("visual_update.txt"), std::ios::out);
  fout_visual << frame_count << " " << accepted << " " << nis << " " << rot_deg << " " << trans * 100 << " " << info.n_pixels << " " << info.sigma
              << " " << info.gain << " " << sqrt(prior.cov.block<3, 3>(0, 0).trace()) / deg << " " << sqrt(prior.cov.block<3, 3>(3, 3).trace()) * 100 << " " << sigma_t << std::endl;
}

// One mapping step: maintain the window, optionally refine the mapping pose via rasterizer gradients, optimise, and insert new Gaussians.
void GaussianMapper::mappingStep(GsJob &&job)
{
  std::lock_guard<std::mutex> lock(map_mutex_);
  gs_job_ = std::move(job);
  const double t_start = omp_get_wtime();
  maintainWindow(gs_job_.pg);
  time_maintain = omp_get_wtime() - t_start;

  if (windowSize() > 0)
  {
    // The window goes to the GPU, is optimised there and comes back.
    double t0 = omp_get_wtime();
    gaussians.Create_from_our_format(sub_GSMap);
    time_transfer = omp_get_wtime() - t0;
    gaussians.Training_setup(gs_params);

    scene->_scene_infos->_cameras[0]._img_data = gs_job_.img_undistort.data;
    scene->UpdateFirstCameraImage();
    scene->UpdateFirstCameraPose(gs_job_.Rcw.transpose().cast<float>(), gs_job_.Pcw.cast<float>());
    auto &view = scene->Get_training_camera(0);
    auto gt_image = view.Get_original_image().to(torch::kCUDA);
    if (img_valid_tensor.defined()) gt_image = gt_image * img_valid_tensor;
    if (pose_refine_iterations > 0 && windowSize() > 5000) refinePose(gt_image);

    time_optimize = 0;
    const int n_iterations = gs_params.iterations;
    for (int i = 0; i < n_iterations; i++)
    {
      const double t_iteration = omp_get_wtime();
      auto [rendered_image, viewspace_point_tensor, visibility_filter, radii] = render(view, gaussians, background);
      const torch::Tensor image = img_valid_tensor.defined() ? rendered_image * img_valid_tensor : rendered_image;
      torch::Tensor loss = gaussian_splatting::l1_loss(image, gt_image);
      loss.backward();
      gaussians.Optimizer_step();
      time_optimize += omp_get_wtime() - t_iteration;

      if (i == n_iterations - 1)
      {
        const cv::Mat rendered = tensorToMat(rendered_image);
        img_rendered = rendered;
        psnr = gaussian_splatting::psnr_metric_with_mask(image, gt_image);
        psnr_full = gaussian_splatting::psnr_metric(image, gt_image) + 10 * std::log10(img_valid_fraction);
        cout << RED << "psnr_val " << psnr << RESET << endl;
        if (save_rendered) cv::imwrite(DEBUG_FILE_DIR("rendered_image/") + std::to_string(gs_job_.frame_count) + ".png", rendered);
      }
    }

    t0 = omp_get_wtime();
    gaussians.Dump_to_our_format(sub_GSMap, sub_GSMap.size());
    time_transfer += omp_get_wtime() - t0;
  }

  const double t_insert = omp_get_wtime();
  insertGaussians(gs_job_.pg);
  time_insert = omp_get_wtime() - t_insert;

  if (gs_viewer.running())
  {
    gs_viewer.addPose(gs_job_.Rcw, gs_job_.Pcw);
    if (gs_viewer.wanted()) updateViewer((omp_get_wtime() - t_start) * 1e3);
    else gs_viewer.skip();
  }
}

void GaussianMapper::startViewer()
{
  if (viewer_port == 0) return;
  // Without a running mapping step (e.g. the bag has ended) the viewer thread copies the map itself.
  gs_viewer.refresh = [this] {
    std::unique_lock<std::mutex> lock(map_mutex_, std::try_to_lock);
    if (lock && !gs_all.empty()) updateViewer(0);
  };
  M3D intrinsics;
  intrinsics << fx, 0, cx, 0, fy, cy, 0, 0, 1;
  gs_viewer.start(viewer_address, viewer_port, viewer_max_fps, std::string(ROOT_DIR) + "web/viewer.html", intrinsics, width, height, 0);
}

// The window is optimised in sub_GSMap, whose rows have the layout the viewer copies; Gaussians outside it do not change.
void GaussianMapper::updateViewer(double step_ms)
{
  const long n = (long)gs_all.size(), m = (long)sub_GSMap.size();
  const torch::Tensor window =
      m == 0 ? torch::Tensor() : torch::from_blob(sub_GSMap.data(), {m, (long)(sizeof(GS_point) / sizeof(float))}, torch::kFloat32).to(torch::kCUDA);
  gs_viewer.update(window, torch::Tensor(), n, [this](long i) -> const GS_point * { return gs_all[i]; }, [](long) -> const float * { return nullptr; },
                   gs_job_.img_undistort, img_rendered, {psnr_full, step_ms});
}

// Photometric refinement of the camera pose of this mapping step, with the Gaussians frozen.
// Tcw (world to camera) is updated by a LEFT perturbation, Tcw <- Exp(tau) Tcw, tau = (rho, theta) in the camera frame.
// dL/dtau comes analytically from the rasterizer (Eqs. 11-14 of the paper).
// The pose of the odometry is the prior; the filter state is not touched.
void GaussianMapper::refinePose(const torch::Tensor &gt_image)
{
  typedef Eigen::Matrix<double, 6, 1> V6D;
  auto &view = (*scene).Get_training_camera(0);
  const SE3 T_prior(gs_job_.Rcw, gs_job_.Pcw);
  SE3 T = T_prior, T_best = T_prior;
  double best_loss = std::numeric_limits<double>::max();
  V6D m = V6D::Zero(), v = V6D::Zero();
  const double deg = M_PI / 180.0;
  auto set_view = [&](const SE3 &pose) {
    scene->UpdateFirstCameraPose(pose.rotation_matrix().transpose().cast<float>(), pose.translation().cast<float>());
  };
  auto log_wrt_prior = [&](const SE3 &pose) {
    const SE3 d = pose * T_prior.inverse();
    const M3D R = d.rotation_matrix();
    V6D xi;
    xi << d.translation(), 0.5 * V3D(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    return xi;
  };

  const int n_iter = pose_refine_iterations;
  for (int it = 1; it <= n_iter; it++)
  {
    set_view(T);
    auto tau = torch::zeros({6}, torch::TensorOptions().device(torch::kCUDA)).set_requires_grad(true);
    auto [image, viewspace_point_tensor, visibility_filter, radii] = render(view, gaussians, background, 1.0, torch::empty({}), tau);
    auto mask = (std::get<0>(image.detach().min(0)) < 0.98).to(torch::kFloat32);
    if (img_valid_tensor.defined()) mask = mask * img_valid_tensor[0];
    auto loss = (torch::abs(image - gt_image) * mask).sum() / (mask.sum() * 3 + 1);
    loss.backward();

    const V6D xi = log_wrt_prior(T);
    V6D w;
    w << V3D::Constant(1.0 / pow(pose_refine_prior_trans, 2)), V3D::Constant(1.0 / pow(pose_refine_prior_rot_deg * deg, 2));
    w *= pose_refine_prior_weight;
    const double total = loss.item<double>() + 0.5 * xi.dot(w.cwiseProduct(xi));
    if (total < best_loss) { best_loss = total; T_best = T; }

    const auto g = tau.grad().to(torch::kCPU).to(torch::kFloat64);
    gaussians.Zero_grad();

    V6D G;
    for (int k = 0; k < 6; k++) G[k] = g[k].item<double>();
    G += w.cwiseProduct(xi);
    if (!G.allFinite()) break;
    m = 0.7 * m + 0.3 * G;
    v = 0.9 * v + 0.1 * G.cwiseProduct(G);
    const double decay = 1.0 - 0.9 * (it - 1) / n_iter;
    V6D step;
    for (int k = 0; k < 6; k++)
      step[k] = -(k < 3 ? 0.003 : 0.001) * decay * (m[k] / (1 - pow(0.7, it))) / (sqrt(v[k] / (1 - pow(0.9, it))) + 1e-12);
    SE3 T_next = SE3(Sophus::SO3::exp(step.tail<3>()), step.head<3>()) * T;
    const V6D xi_next = log_wrt_prior(T_next);
    if (xi_next.head<3>().norm() > pose_refine_max_trans || xi_next.tail<3>().norm() > pose_refine_max_rot_deg * deg) break;
    T = T_next;
  }

  gs_job_.T_cw = T_best;
  gs_job_.Rcw = T_best.rotation_matrix();
  gs_job_.Pcw = T_best.translation();
  set_view(T_best);
  const V6D xi = log_wrt_prior(T_best);
  if (!fout_refined.is_open()) fout_refined.open(DEBUG_FILE_DIR("pose_refined.txt"), std::ios::out);
  fout_refined << gs_job_.frame_count << " " << xi.transpose() << std::endl;
}

// Projection into the undistorted image, where the Gaussian map lives: pinhole without distortion, integer pixel centers.
V2D GaussianMapper::project(const V3D &p_c) const
{
  return V2D(fx * p_c[0] / p_c[2] + cx, fy * p_c[1] / p_c[2] + cy);
}

bool GaussianMapper::voxelInFov(const VOXEL_LOCATION &key) const
{
  V3D center((key.x + 0.5) * root_voxel_size, (key.y + 0.5) * root_voxel_size, (key.z + 0.5) * root_voxel_size);
  V3D pf = gs_job_.T_cw * center;
  const double half_diag = 0.87 * root_voxel_size;
  if (pf[2] + half_diag <= 0.0) return false;
  if (pf[2] <= 0.05) return pf.head<2>().norm() <= half_diag;
  // The image is widened by the projected half diagonal of the voxel, so partly visible voxels count as visible.
  int margin = gs_fov_margin + (int)std::min((double)width, half_diag * fx / std::max(pf[2], 0.1));
  return cam->isInFrame(project(pf).cast<int>(), border_gs - margin);
}

// Brings the window up to date with the scan: voxels out of view leave when the window is too large, voxels hit by the scan enter.
void GaussianMapper::maintainWindow(vector<GsPoint> &pg)
{
  if (gsmap_manager->gs_map_.empty()) return;
  auto &global_map = gsmap_manager->gs_map_;
  const int frame = gs_job_.frame_count;
  size_t n_delete = 0, n_add = 0;

  // Steps 1-2: only when the window exceeds its size, hand voxels outside the FoV back to the global map,
  // least recently hit first, until the window is back at 90 % of its size.
  if (sub_GSMap.size() > (size_t)gs_window_size)
  {
    vector<std::pair<int, VOXEL_LOCATION>> outside;
    for (const auto &kv : sub_gs_map)
      if (!voxelInFov(kv.first)) outside.emplace_back(kv.second, kv.first);
    std::sort(outside.begin(), outside.end(), [](const auto &a, const auto &b) { return a.first < b.first; });

    const size_t n_target = sub_GSMap.size() - (size_t)(0.9 * gs_window_size);
    size_t n_dead = 0;
    vector<char> dead(sub_GSMap.size(), 0);
    for (const auto &o : outside)
    {
      if (n_dead >= n_target) break;
      for (GSVoxelOctree *leaf : global_map.at(o.second)->leaf_node_list)
      {
        for (GS_point *pt : leaf->gs_points_)
        {
          if (pt->index < 0) continue;
          const size_t slot = (size_t)pt->index;
          *pt = sub_GSMap[slot];
          pt->index = -1;
          dead[slot] = 1;
          ++n_dead;
        }
      }
      sub_gs_map.erase(o.second);
      ++n_delete;
    }

    // Live entries from the rear fill the dead slots, then the rear is cut off once.
    size_t head = 0, tail = sub_GSMap.size();
    while (n_dead > 0)
    {
      while (head < tail && !dead[head]) ++head;
      while (head < tail && dead[tail - 1]) --tail;
      if (head >= tail) break;
      --tail;
      sub_GSMap[head] = sub_GSMap[tail];
      sub_octree_ptr_list[head] = sub_octree_ptr_list[tail];
      for (GS_point *pt : sub_octree_ptr_list[head]->gs_points_)
        if (pt->index == (float)tail) pt->index = head;
      ++head;
    }
    sub_GSMap.resize(tail);
    sub_octree_ptr_list.resize(tail);
  }

  // Steps 3-4: voxels hit by the current scan and inside the FoV are appended at the rear, with all their leaves.
  VOXEL_LOCATION last_key(INT64_MAX, 0, 0);
  for (const auto &p : pg)
  {
    VOXEL_LOCATION key((int64_t)floor(p.point_w[0] / root_voxel_size), (int64_t)floor(p.point_w[1] / root_voxel_size),
                       (int64_t)floor(p.point_w[2] / root_voxel_size));
    if (key == last_key) continue;
    last_key = key;
    auto entry = sub_gs_map.find(key);
    if (entry != sub_gs_map.end() && entry->second == frame) continue;
    auto voxel = global_map.find(key);
    if (voxel == global_map.end()) continue;
    if (entry == sub_gs_map.end())
    {
      // The key is registered only together with its Gaussians.
      if (!voxelInFov(key)) continue;
      sub_gs_map[key] = frame;
      ++n_add;
    }
    else entry->second = frame;

    for (GSVoxelOctree *leaf : voxel->second->leaf_node_list)
    {
      for (GS_point *pt : leaf->gs_points_)
      {
        if (pt->index >= 0) continue;
        pt->index = sub_GSMap.size();
        sub_GSMap.push_back(*pt);
        sub_octree_ptr_list.push_back(leaf);
      }
    }
  }

  publishStats(global_map.size(), sub_gs_map.size(), n_add, n_delete);
}

// Rotation that turns the x axis, the thin axis of a new Gaussian, onto the normal.
static Quaternions quaternionFromNormal(const Eigen::Vector3f &normal)
{
  Eigen::Quaternionf q;
  q.setFromTwoVectors(Eigen::Vector3f(1, 0, 0), normal.normalized());
  Quaternions result;
  result.qw = q.w();
  result.qx = q.x();
  result.qy = q.y();
  result.qz = q.z();
  return result;
}

// New Gaussians for the points of the scan that fall into empty leaves.
void GaussianMapper::insertGaussians(const std::vector<GsPoint> &pg)
{
  for (const GsPoint &p : pg)
  {
    const V3D &p_w = p.point_w;
    const V3D pf = gs_job_.T_cw * p_w;
    if (pf[2] < 0) continue;
    const V2D pc = project(pf);
    if (!cam->isInFrame(pc.cast<int>(), border_gs)) continue;
    if (!img_valid.empty() && !img_valid.at<uchar>((int)pc[1], (int)pc[0])) continue; // no color there
    const V3F normal = p.normal.cast<float>();
    if (std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]) < normal_rejecter) continue;
    gs_total++;
    if (!(psnr_full < save_GS_iter) || !gsmap_manager->hasRoom(p_w)) continue;

    const V3F pixel = samplePixel(gs_job_.img_undistort, pc);
    GS_point *g = new GS_point;
    g->_points = {(float)p_w[0], (float)p_w[1], (float)p_w[2]};
    g->_normals = {normal[0], normal[1], normal[2]};
    g->_distance = {0.01f, (float)init_scale, (float)init_scale};
    g->_quaternion = quaternionFromNormal(normal);
    g->_colors.r = pixel[0];
    g->_colors.g = pixel[1];
    g->_colors.b = pixel[2];
    g->_opacity = 1.0;
    g->plane_offset = (float)p.normal.dot(p_w);
    g->id = gs_created++;
    gs_all.push_back(g);
    gsmap_manager->UpdateGSMap(g);
  }
}

// Bilinear sample of a BGR image with the width of the camera.
V3F GaussianMapper::samplePixel(const cv::Mat &img, const V2D &pc) const
{
  const float u = std::clamp((float)pc[0], 0.f, (float)(width - 1));
  const float v = std::clamp((float)pc[1], 0.f, (float)(height - 1));
  const int u0 = std::min((int)floorf(u), width - 2);
  const int v0 = std::min((int)floorf(v), height - 2);
  const float du = u - u0, dv = v - v0;
  const float w00 = (1.0f - du) * (1.0f - dv), w01 = du * (1.0f - dv), w10 = (1.0f - du) * dv, w11 = du * dv;
  const uint8_t *p = img.data + (v0 * width + u0) * 3;
  V3F bgr;
  for (int c = 0; c < 3; c++) bgr[c] = w00 * p[c] + w01 * p[c + 3] + w10 * p[c + width * 3] + w11 * p[c + width * 3 + 3];
  return bgr;
}

// CHW float image in [0, 1] on the GPU to an 8-bit HWC image.
cv::Mat GaussianMapper::tensorToMat(torch::Tensor tensor)
{
  torch::NoGradGuard no_grad;
  // Converted before it leaves the GPU.
  tensor = tensor.mul(255).clamp(0, 255).to(torch::kU8).permute({1, 2, 0}).contiguous().to(torch::kCPU);
  if (tensor.size(2) != 3) throw std::runtime_error("Expected 3 channels for RGB image");
  return cv::Mat(tensor.size(0), tensor.size(1), CV_8UC3, tensor.data_ptr()).clone();
}

void GaussianMapper::publishStats(size_t n_roots, size_t n_window_roots, size_t n_add, size_t n_delete)
{
  points_stats_msg.data[0] = n_roots;
  points_stats_msg.data[1] = n_add;
  points_stats_msg.data[2] = n_delete;
  points_stats_msg.data[3] = windowSize();
  points_stats_msg.data[4] = n_window_roots;
  points_stats_pub.publish(points_stats_msg);

  performance_msg.data[0] = psnr;
  performance_msg.data[1] = time_optimize;
  performance_msg.data[2] = time_maintain;
  performance_msg.data[3] = time_transfer;
  performance_msg.data[4] = (time_maintain + time_optimize + time_transfer + time_insert);
  performance_pub.publish(performance_msg);

  performance_file << gs_job_.frame_count << "," << psnr << "," << n_roots << "," << time_maintain << "," << windowSize() << "," << time_optimize << ","
                   << time_transfer << "," << time_insert << "," << gs_total << "," << n_add << "," << n_delete << "\n";
}

// Tcw of every frame into Log/nerf.txt: "index qw qx qy qz tx ty tz".
void GaussianMapper::logCameraPose()
{
  static int cnt = 0;
  Eigen::Quaterniond q(T_cw.rotation_matrix());
  V3D t = T_cw.translation();
  fout_nerf << std::setw(5) << std::setfill('0') << cnt << " " << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << " " << t[0] << " " << t[1] << " " << t[2] << endl;
  cnt++;
}

// Writes all Gaussians (window and global map) in the 3D Gaussian Splatting PLY layout of SH degree 3; the higher degrees are zero.
void GaussianMapper::saveMap(const std::string &path)
{
  const int n_rest = 45, n_cols = 6 + 3 + n_rest + 1 + 3 + 4;
  vector<float> data;
  size_t n = 0, n_skipped = 0;
  auto write = [&](const GS_point &g) {
    // Colors are stored in BGR order.
    const float dc[3] = {g._colors.b, g._colors.g, g._colors.r};
    float row[n_cols] = {g._points.x, g._points.y, g._points.z, 0.f, 0.f, 0.f};
    for (int k = 0; k < 3; k++) row[6 + k] = (dc[k] / 255.f - 0.5f) / 0.28209479177387814f;
    float *tail = row + 9 + n_rest;
    tail[0] = g._opacity;
    tail[1] = std::log(g._distance.r1); tail[2] = std::log(g._distance.r2); tail[3] = std::log(g._distance.r3);
    tail[4] = g._quaternion.qw; tail[5] = g._quaternion.qx; tail[6] = g._quaternion.qy; tail[7] = g._quaternion.qz;
    bool finite = true;
    for (int k = 0; k < n_cols; k++) finite = finite && std::isfinite(row[k]);
    if (!finite) { ++n_skipped; return; }
    data.insert(data.end(), row, row + n_cols);
    ++n;
  };
  for (const auto &kv : gsmap_manager->gs_map_)
    for (const GSVoxelOctree *leaf : kv.second->leaf_node_list)
      for (const GS_point *pt : leaf->gs_points_) write(pt->index >= 0 ? sub_GSMap[(size_t)pt->index] : *pt);
  std::ofstream f(path, std::ios::binary);
  f << "ply\nformat binary_little_endian 1.0\nelement vertex " << n << "\n";
  for (const char *name : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"}) f << "property float " << name << "\n";
  for (int k = 0; k < n_rest; k++) f << "property float f_rest_" << k << "\n";
  for (const char *name : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}) f << "property float " << name << "\n";
  f << "end_header\n";
  f.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
  fprintf(stderr, "[ GS ] %zu Gaussians saved to %s (%zu non-finite skipped)\n", n, path.c_str(), n_skipped);
}
