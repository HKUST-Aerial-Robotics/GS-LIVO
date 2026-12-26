/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Sensor synchronisation and LiDAR-inertial odometry adapted from FAST-LIVO2
 * (LIVMapper.h, Chunran Zheng, HKU MaRS Lab, GPL-2.0).
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#ifndef GS_LIVO_H
#define GS_LIVO_H

// Must precede common_lib.h: its "using namespace std" makes optional/nullopt ambiguous inside ATen.
#include <torch/torch.h>

#include "IMU_Processing.h"
#include "gaussian_mapper.h"
#include "preprocess.h"
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <nav_msgs/Path.h>
#include <pcl/filters/voxel_grid.h>
#include <vikit/camera_loader.h>

// The node: synchronises LiDAR, IMU and camera, runs the LiDAR-inertial odometry and hands every image to the Gaussian mapper.
class GsLivo
{
public:
  GsLivo(ros::NodeHandle &nh);
  void initializeSubscribersAndPublishers(ros::NodeHandle &nh, image_transport::ImageTransport &it);
  void run();

private:
  void readParameters(ros::NodeHandle &nh);
  void initializeComponents(ros::NodeHandle &nh);
  void initializeFiles();

  void pointCloudCallback(const sensor_msgs::PointCloud2::ConstPtr &msg);
  void livoxCallback(const livox_ros_driver::CustomMsg::ConstPtr &msg_in);
  void imuCallback(const sensor_msgs::Imu::ConstPtr &msg_in);
  void imageCallback(const sensor_msgs::ImageConstPtr &msg_in);
  cv::Mat imageFromMsg(const sensor_msgs::ImageConstPtr &img_msg);
  bool syncPackages(LidarMeasureGroup &meas);

  void handleFirstFrame();
  void processImu();
  void gravityAlignment();
  void processMeasurement();
  void handleLidar();
  void handleImage();
  void transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud);
  void transformPoint(PointType const *const pi, PointType *const po);

  void saveTrajectory();
  void savePCD();
  geometry_msgs::Pose currentPose() const;
  void publishOdometry();
  void publishPath();
  void publishCloud();
  void publishEffectivePoints();
  void publishImage();

  // Parameters, see readParameters().
  SLAM_MODE slam_mode;
  string lid_topic, imu_topic, img_topic;
  int lidar_en = 1, img_en = 1, dense_map_en = 1, imu_int_frame = 3;
  bool imu_en = false, gravity_est_en = true, ba_bg_est_en = true, gravity_align_en = false, ros_driver_fix_en = false;
  bool effect_point_pub = false, traj_save_en = false, pcd_save_en = false;
  int pcd_save_interval = -1;
  double gyr_cov = 0, acc_cov = 0, filter_size_surf_min = 0;
  double imu_time_offset = 0.0, delta_time = 0.0;
  vector<double> extrinT, extrinR, cameraextrinT, cameraextrinR;
  // LiDAR to IMU: p_I = extR p_L + extT
  V3D extT = V3D::Zero();
  M3D extR = M3D::Identity();

  // Sensor data between the callbacks and the main loop.
  std::mutex mtx_buffer;
  std::condition_variable sig_buffer;
  deque<PointCloudXYZI::Ptr> lidar_buffer;
  deque<double> lidar_time_buffer;
  deque<sensor_msgs::Imu::ConstPtr> imu_buffer;
  deque<cv::Mat> img_buffer;
  deque<double> img_time_buffer;
  double last_timestamp_lidar = -1.0, last_timestamp_imu = -1.0, last_timestamp_img = -1.0;
  bool lidar_pushed = false;

  // Odometry.
  LidarMeasureGroup lidar_meas;
  StatesGroup state, state_propagat;
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> voxel_map;
  PreprocessPtr p_pre;
  ImuProcessPtr p_imu;
  VoxelMapManagerPtr voxelmap_manager;
  GaussianMapperPtr gs_mapper;
  pcl::VoxelGrid<PointType> voxel_filter;
  PointCloudXYZI::Ptr feats_undistort, feats_down_body, feats_down_world;
  int feats_down_size = 0;
  vector<pointWithVar> pv_list; // the scan after the LiDAR update: world frame, with plane normals
  bool first_frame_handled = false, lidar_map_inited = false, gravity_align_finished = false;

  // Output.
  PointCloudXYZI::Ptr cloud_world;
  PointCloudXYZRGBNormal::Ptr cloud_to_save;
  int pcd_index = 0, pcd_scan_count = 0;
  ofstream fout_pcd_pos, fout_traj;
  bool traj_pending = false; // the pose of this frame is updated but not written yet
  nav_msgs::Path path;
  ros::Subscriber sub_pcl, sub_imu, sub_img;
  ros::Publisher pub_cloud, pub_effective_points, pub_odometry, pub_path;
  image_transport::Publisher pub_image;
};
#endif
