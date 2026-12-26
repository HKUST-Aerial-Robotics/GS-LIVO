/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#ifndef GAUSSIAN_MAPPER_H_
#define GAUSSIAN_MAPPER_H_

// Must precede common_lib.h: its "using namespace std" makes optional/nullopt ambiguous inside ATen.
#include <torch/torch.h>

#include "voxel_map.h"

#include "GSVoxelOctree.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <vikit/abstract_camera.h>
#include <vikit/math_utils.h>

#include "gaussian.cuh"
#include "loss_utils.cuh"
#include "parameters.cuh"
#include "render_utils.cuh"
#include "scene.cuh"
#include "gs_photometric.h"
#include "gs_viewer.h"
#include <ros/ros.h>
#include <std_msgs/Float64MultiArray.h>

// Gaussian map of the odometry: the global map in a hash-indexed octree, a sliding window of Gaussians optimised on the GPU
// against every image, and the visual update of the filter.
class GaussianMapper
{
public:
  // What the mapping needs of a LiDAR point, both in the world frame.
  struct GsPoint
  {
    V3D point_w, normal;
  };
  // Everything one mapping step needs.
  struct GsJob
  {
    cv::Mat img_undistort;
    vector<GsPoint> pg;
    SE3 T_cw;
    M3D Rcw;
    V3D Pcw;
    int frame_count;
  };

  // Setup, in this order; cam and state have to be set before init().
  void readParameters(ros::NodeHandle &nh);
  void setLidarImuExtrinsic(const V3D &transl, const M3D &rot);
  void setLidarCameraExtrinsic(vector<double> &R, vector<double> &P);
  void init(ros::NodeHandle &nh);

  void processFrame(cv::Mat &img, vector<pointWithVar> &pg);
  void saveMap(const std::string &path);
  V3F samplePixel(const cv::Mat &img, const V2D &pc) const;

  vk::AbstractCamera *cam = nullptr;
  StatesGroup *state = nullptr; // state of the filter, corrected by the visual update
  SE3 T_cw;                     // world to camera, follows the state of the odometry
  cv::Mat img_raw;              // the current image as it arrived, resized
  int width = 0, height = 0;
  double image_scale = 1;
  bool gs_save_ply = false;

private:
  void initValidMask();
  void updateCameraPose(const StatesGroup &s);
  void visualUpdate();
  void mappingStep(GsJob &&job);
  void refinePose(const torch::Tensor &gt_image);

  V2D project(const V3D &p_c) const;
  bool voxelInFov(const VOXEL_LOCATION &key) const;
  size_t windowSize() const { return sub_GSMap.size(); }
  void maintainWindow(vector<GsPoint> &pg);
  void insertGaussians(const std::vector<GsPoint> &pg);

  cv::Mat tensorToMat(torch::Tensor tensor);
  void publishStats(size_t n_roots, size_t n_window_roots, size_t n_add, size_t n_delete);
  void logCameraPose();
  void startViewer();
  void updateViewer(double step_ms);

  // Parameters, see readParameters().
  gs::param::OptimizationParameters gs_params;
  double root_voxel_size = 0.5, init_scale = 0;
  int octree_max_level = 3;
  double normal_rejecter = 0; // LiDAR points whose plane normal is shorter get no Gaussian
  int save_GS_iter = 150;     // new Gaussians are added only while the PSNR of the current render is below this
  int border_gs = 0, gs_window_size = 100000, gs_fov_margin = 0, gs_max_leaves = 0;
  bool gs_visual_update = true;
  int gs_visual_iterations = 1, pose_refine_iterations = 0;
  // Uncertainty of the reference map (camera frame), bounds the information of the visual measurement.
  double gs_visual_sigma_trans = 0.02, gs_visual_sigma_rot_deg = 0.3, gs_visual_sigma_px = 0;
  double pose_refine_max_trans = 0.03, pose_refine_max_rot_deg = 0.5;
  double pose_refine_prior_trans = 0.01, pose_refine_prior_rot_deg = 0.2, pose_refine_prior_weight = 0.002;
  int viewer_port = 0;
  std::string viewer_address;
  double viewer_max_fps = 10;

  // Extrinsics and poses: l LiDAR, i IMU, c camera, w world; p_x = Rxy p_y + Pxy.
  M3D Rli, Rci, Rcl, Rcw;
  V3D Pli, Pci, Pcl, Pcw;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  cv::Mat img_undistort, img_rendered;
  // Pixels of the undistorted image that come from the raw image; empty if all of them do.
  cv::Mat img_valid;
  torch::Tensor img_valid_tensor; // 1 x H x W, undefined if img_valid is empty
  double img_valid_fraction = 1.0;
  int frame_count = 1;

  // Global map: root voxels in a hash map, an octree inside each of them, at most one Gaussian per leaf.
  // Window: sub_GSMap holds its Gaussians, sub_octree_ptr_list the leaf of each; a Gaussian of the global map keeps its slot in
  // the window in index (-1: not in the window). sub_gs_map: root voxels in the window and the frame they were last hit in.
  std::unordered_map<VOXEL_LOCATION, GSVoxelOctree *> gs_octree;
  GSMapManagerPtr gsmap_manager;
  std::vector<GS_point> sub_GSMap;
  std::vector<GSVoxelOctree *> sub_octree_ptr_list;
  unordered_map<VOXEL_LOCATION, int> sub_gs_map;
  int64 gs_total = 0, gs_created = 0;
  std::vector<GS_point *> gs_all; // every Gaussian in the order of creation, gs_all[i]->id == i
  std::mutex map_mutex_;          // held while a mapping step changes the map; the viewer thread takes it before reading

  // The window on the GPU during a mapping step.
  torch::Tensor background;
  GaussianModel gaussians;
  std::unique_ptr<Scene> scene;
  GsJob gs_job_;

  // Output.
  float psnr = 0, psnr_full = 0;
  bool save_rendered = false;
  float time_maintain = 0, time_optimize = 0, time_transfer = 0, time_insert = 0; // seconds, of the last mapping step
  ros::Publisher points_stats_pub, performance_pub;
  std_msgs::Float64MultiArray points_stats_msg, performance_msg;
  std::ofstream fout_nerf, performance_file, fout_visual, fout_refined;
  // Last member: destroyed first, so that its threads stop before the map goes away.
  GsViewer gs_viewer;
};
typedef std::shared_ptr<GaussianMapper> GaussianMapperPtr;

#endif // GAUSSIAN_MAPPER_H_
