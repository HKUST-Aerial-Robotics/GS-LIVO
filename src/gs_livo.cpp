/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Sensor synchronisation and LiDAR-inertial odometry adapted from FAST-LIVO2
 * (LIVMapper.cpp, Chunran Zheng, HKU MaRS Lab, GPL-2.0).
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */
#include "gs_livo.h"

GsLivo::GsLivo(ros::NodeHandle &nh)
{
  p_pre.reset(new Preprocess());
  p_imu.reset(new ImuProcess());
  readParameters(nh);
  VoxelMapConfig voxel_config;
  loadVoxelConfig(nh, voxel_config);

  feats_undistort.reset(new PointCloudXYZI());
  feats_down_body.reset(new PointCloudXYZI());
  feats_down_world.reset(new PointCloudXYZI());
  cloud_world.reset(new PointCloudXYZI());
  cloud_to_save.reset(new PointCloudXYZRGBNormal());

  voxelmap_manager.reset(new VoxelMapManager(voxel_config, voxel_map));
  gs_mapper.reset(new GaussianMapper());
  gs_mapper->readParameters(nh);
  initializeFiles();
  initializeComponents(nh);
  path.header.stamp = ros::Time::now();
  path.header.frame_id = "camera_init";
}

void GsLivo::readParameters(ros::NodeHandle &nh)
{
  nh.param<int>("lidar_enable", lidar_en, 1);
  nh.param<int>("img_enable", img_en, 1);
  nh.param<int>("dense_map_enable", dense_map_en, 1);
  nh.param<string>("common/lid_topic", lid_topic, "/livox/lidar");
  nh.param<string>("common/imu_topic", imu_topic, "/livox/imu");
  nh.param<bool>("common/ros_driver_bug_fix", ros_driver_fix_en, false);
  nh.param<string>("camera/img_topic", img_topic, "/usb_cam/image_raw");
  nh.param<vector<double>>("camera/Pcl", cameraextrinT, vector<double>());
  nh.param<vector<double>>("camera/Rcl", cameraextrinR, vector<double>());
  nh.param<double>("delta_time", delta_time, 0.0);
  nh.param<int>("preprocess/lidar_type", p_pre->lidar_type, AVIA);
  nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 6);
  nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
  nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false);
  nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);
  nh.param<double>("filter_size_surf", filter_size_surf_min, 0.5);
  nh.param<bool>("mapping/imu_en", imu_en, false);
  nh.param<int>("mapping/imu_int_frame", imu_int_frame, 3);
  nh.param<double>("mapping/gyr_cov", gyr_cov, 1.0);
  nh.param<double>("mapping/acc_cov", acc_cov, 1.0);
  nh.param<bool>("mapping/gravity_est_en", gravity_est_en, true);
  nh.param<bool>("mapping/ba_bg_est_en", ba_bg_est_en, true);
  nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
  nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());
  nh.param<double>("uav/imu_time_offset", imu_time_offset, 0.0);
  nh.param<bool>("uav/gravity_align_en", gravity_align_en, false);
  nh.param<bool>("publish/effect_point_pub", effect_point_pub, false);
  nh.param<bool>("traj_save/traj_save_en", traj_save_en, false);
  nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false);
  nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
  p_pre->blind_sqr = p_pre->blind * p_pre->blind;
}

void GsLivo::initializeComponents(ros::NodeHandle &nh)
{
  if (extrinT.size() != 3 || extrinR.size() != 9)
  {
    ROS_FATAL("Missing or invalid mapping/extrinsic_T (len 3) or mapping/extrinsic_R (len 9).");
    throw std::runtime_error("Missing LiDAR-IMU extrinsics.");
  }
  if (img_en && (cameraextrinT.size() != 3 || cameraextrinR.size() != 9))
  {
    ROS_FATAL("Missing or invalid camera/Pcl (len 3) or camera/Rcl (len 9).");
    throw std::runtime_error("Missing LiDAR-camera extrinsics.");
  }
  if (img_en && lidar_en && !imu_en)
  {
    ROS_FATAL("LIVO mode requires mapping/imu_en: true.");
    throw std::runtime_error("IMU must be enabled in LIVO mode.");
  }
  voxel_filter.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
  extT << VEC_FROM_ARRAY(extrinT);
  extR << MAT_FROM_ARRAY(extrinR);
  voxelmap_manager->extT_ << VEC_FROM_ARRAY(extrinT);
  voxelmap_manager->extR_ << MAT_FROM_ARRAY(extrinR);

  if (!vk::camera_loader::loadFromRosNs("gs_livo", gs_mapper->cam)) throw std::runtime_error("Camera model not correctly specified.");
  gs_mapper->setLidarImuExtrinsic(extT, extR);
  gs_mapper->setLidarCameraExtrinsic(cameraextrinR, cameraextrinT);
  gs_mapper->state = &state;
  gs_mapper->init(nh);

  p_imu->set_extrinsic(extT, extR);
  p_imu->set_gyr_cov_scale(V3D(gyr_cov, gyr_cov, gyr_cov));
  p_imu->set_acc_cov_scale(V3D(acc_cov, acc_cov, acc_cov));
  p_imu->set_gyr_bias_cov(V3D(0.0001, 0.0001, 0.0001));
  p_imu->set_acc_bias_cov(V3D(0.0001, 0.0001, 0.0001));
  p_imu->set_imu_init_frame_num(imu_int_frame);
  // The inverse exposure time in the state vector of the odometry core is not estimated here.
  p_imu->disable_exposure_est();
  if (!imu_en) p_imu->disable_imu();
  if (!gravity_est_en) p_imu->disable_gravity_est();
  if (!ba_bg_est_en) p_imu->disable_bias_est();

  slam_mode = (img_en && lidar_en) ? LIVO : imu_en ? ONLY_LIO : ONLY_LO;
}

void GsLivo::initializeFiles()
{
  if (pcd_save_en) fout_pcd_pos.open(std::string(ROOT_DIR) + "PCD/scan_poses.txt", std::ios::out);
  if (traj_save_en)
  {
    fout_traj.open(DEBUG_FILE_DIR("traj_tum.txt"), std::ios::out);
    fout_traj << std::fixed;
    if (!fout_traj.is_open()) ROS_ERROR("cannot write Log/traj_tum.txt");
  }
}

void GsLivo::initializeSubscribersAndPublishers(ros::NodeHandle &nh, image_transport::ImageTransport &it)
{
  sub_pcl = p_pre->lidar_type == AVIA ?
            nh.subscribe(lid_topic, 200000, &GsLivo::livoxCallback, this):
            nh.subscribe(lid_topic, 200000, &GsLivo::pointCloudCallback, this);
  sub_imu = nh.subscribe(imu_topic, 200000, &GsLivo::imuCallback, this);
  sub_img = nh.subscribe(img_topic, 200000, &GsLivo::imageCallback, this);

  pub_cloud = nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered", 100);
  pub_effective_points = nh.advertise<sensor_msgs::PointCloud2>("/cloud_effected", 100);
  pub_odometry = nh.advertise<nav_msgs::Odometry>("/aft_mapped_to_init", 10);
  pub_path = nh.advertise<nav_msgs::Path>("/path", 10);
  pub_image = it.advertise("/rgb_img", 1);
}

void GsLivo::pointCloudCallback(const sensor_msgs::PointCloud2::ConstPtr &msg)
{
  if (!lidar_en) return;
  mtx_buffer.lock();
  if (msg->header.stamp.toSec() < last_timestamp_lidar)
  {
    ROS_ERROR("lidar loop back, clear buffer");
    lidar_buffer.clear();
  }
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);
  // e.g. all points closer than "blind" after a landing
  if (ptr->points.empty())
  {
    ROS_WARN_THROTTLE(1.0, "empty LiDAR scan dropped");
    mtx_buffer.unlock();
    return;
  }
  lidar_buffer.push_back(ptr);
  lidar_time_buffer.push_back(msg->header.stamp.toSec());
  last_timestamp_lidar = msg->header.stamp.toSec();

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

void GsLivo::livoxCallback(const livox_ros_driver::CustomMsg::ConstPtr &msg_in)
{
  if (!lidar_en) return;
  mtx_buffer.lock();
  livox_ros_driver::CustomMsg::Ptr msg(new livox_ros_driver::CustomMsg(*msg_in));
  if (abs(last_timestamp_imu - msg->header.stamp.toSec()) > 1.0 && !imu_buffer.empty())
  {
    double timediff_imu_wrt_lidar = last_timestamp_imu - msg->header.stamp.toSec();
    cout << "\033[95m";
    printf("Self sync IMU and LiDAR, HARD time lag is %.10lf \n \n", timediff_imu_wrt_lidar - 0.100);
    cout << "\033[0m";
  }

  double cur_head_time = msg->header.stamp.toSec();
  ROS_INFO("get LiDAR, its header time: %.6f", cur_head_time);
  if (cur_head_time < last_timestamp_lidar)
  {
    ROS_ERROR("lidar loop back, clear buffer");
    lidar_buffer.clear();
  }
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);
  // e.g. all points closer than "blind" after a landing
  if (ptr->points.empty())
  {
    ROS_WARN_THROTTLE(1.0, "empty LiDAR scan dropped");
    mtx_buffer.unlock();
    return;
  }
  lidar_buffer.push_back(ptr);
  lidar_time_buffer.push_back(cur_head_time);
  last_timestamp_lidar = cur_head_time;

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

void GsLivo::imuCallback(const sensor_msgs::Imu::ConstPtr &msg_in)
{
  if (!imu_en) return;

  if (last_timestamp_lidar < 0.0) return;
  sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));
  msg->header.stamp = ros::Time().fromSec(msg->header.stamp.toSec() - imu_time_offset);
  double timestamp = msg->header.stamp.toSec();

  if (fabs(last_timestamp_lidar - timestamp) > 0.5 && (!ros_driver_fix_en))
  {
    ROS_WARN("IMU and LiDAR not synced! delta time: %lf .\n", last_timestamp_lidar - timestamp);
  }

  if (ros_driver_fix_en) timestamp += std::round(last_timestamp_lidar - timestamp);
  msg->header.stamp = ros::Time().fromSec(timestamp);

  mtx_buffer.lock();

  if (last_timestamp_imu > 0.0 && timestamp < last_timestamp_imu)
  {
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    ROS_ERROR("imu loop back, offset: %lf \n", last_timestamp_imu - timestamp);
    return;
  }

  last_timestamp_imu = timestamp;

  imu_buffer.push_back(msg);
  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

cv::Mat GsLivo::imageFromMsg(const sensor_msgs::ImageConstPtr &img_msg)
{
  const cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(img_msg, "bgr8");
  const cv::Mat &full = cv_ptr->image;
  const cv::Size scaled(full.cols * gs_mapper->image_scale, full.rows * gs_mapper->image_scale);
  cv::Mat img;
  // Resized here as processFrame() would do it: a queue of full-size images costs gigabytes when the system lags.
  if (full.size() != scaled && scaled == cv::Size(gs_mapper->width, gs_mapper->height)) cv::resize(full, img, scaled, 0, 0, cv::INTER_LINEAR);
  else full.copyTo(img);
  return img;
}

void GsLivo::imageCallback(const sensor_msgs::ImageConstPtr &msg_in)
{
  if (!img_en) return;
  sensor_msgs::Image::Ptr msg(new sensor_msgs::Image(*msg_in));
  double msg_header_time = msg->header.stamp.toSec() + delta_time;
  if (abs(msg_header_time - last_timestamp_img) < 0.001) return;
  ROS_INFO("get image at time: %.6f. \n", msg_header_time);
  if (last_timestamp_lidar < 0) return;

  if (msg_header_time < last_timestamp_img)
  {
    ROS_ERROR("image loop back. \n");
    return;
  }

  mtx_buffer.lock();

  double img_time_correct = msg_header_time;

  if (img_time_correct - last_timestamp_img < 0.02)
  {
    ROS_WARN("Image need Jumps: %.6f", img_time_correct);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    return;
  }

  cv::Mat img_cur = imageFromMsg(msg);
  img_buffer.push_back(img_cur);
  img_time_buffer.push_back(img_time_correct);

  last_timestamp_img = img_time_correct;
  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

bool GsLivo::syncPackages(LidarMeasureGroup &meas)
{
  if (lidar_buffer.empty() && lidar_en) return false;
  if (img_buffer.empty() && img_en) return false;
  if (imu_buffer.empty() && imu_en) return false;

  switch (slam_mode)
  {
  case ONLY_LIO:
  {
    if (meas.last_lio_update_time < 0.0) meas.last_lio_update_time = lidar_time_buffer.front();
    if (!lidar_pushed)
    {
      meas.lidar = lidar_buffer.front(); // push the first lidar topic
      if (meas.lidar->points.size() <= 1) return false;

      meas.lidar_frame_beg_time = lidar_time_buffer.front();
      meas.lidar_frame_end_time = meas.lidar_frame_beg_time + meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
      meas.pcl_proc_cur = meas.lidar;
      lidar_pushed = true;
    }

    // The IMU has to cover the whole scan before it can be propagated.
    if (imu_en && last_timestamp_imu < meas.lidar_frame_end_time) return false;

    struct MeasureGroup m; // standard method to keep imu message.

    m.imu.clear();
    m.lio_time = meas.lidar_frame_end_time;
    mtx_buffer.lock();
    while (!imu_buffer.empty())
    {
      if (imu_buffer.front()->header.stamp.toSec() > meas.lidar_frame_end_time) break;
      m.imu.push_back(imu_buffer.front());
      imu_buffer.pop_front();
    }
    lidar_buffer.pop_front();
    lidar_time_buffer.pop_front();
    mtx_buffer.unlock();
    sig_buffer.notify_all();

    meas.lio_vio_flg = LIO; // process lidar topic, so timestamp should be lidar scan end.
    meas.measures.push_back(m);
    lidar_pushed = false; // sync one whole lidar scan.
    return true;

    break;
  }

  case LIVO:
  {
    // The LiDAR update of a frame ends at the capture time of its image; the image stage follows at once.
    EKF_STATE last_lio_vio_flg = meas.lio_vio_flg;
    switch (last_lio_vio_flg)
    {
    case WAIT:
    case VIO:
    {
      double img_capture_time = img_time_buffer.front();
      if (meas.last_lio_update_time < 0.0) meas.last_lio_update_time = lidar_time_buffer.front();

      double lid_newest_time = lidar_time_buffer.back() + lidar_buffer.back()->points.back().curvature / double(1000);
      double imu_newest_time = imu_buffer.back()->header.stamp.toSec();

      if (img_capture_time < meas.last_lio_update_time + 0.00001)
      {
        img_buffer.pop_front();
        img_time_buffer.pop_front();
        ROS_ERROR("[ Data Cut ] Throw one image frame! \n");
        return false;
      }

      if (img_capture_time > lid_newest_time || img_capture_time > imu_newest_time)
      {
        return false;
      }

      struct MeasureGroup m;

      m.imu.clear();
      m.lio_time = img_capture_time;
      mtx_buffer.lock();
      while (!imu_buffer.empty())
      {
        if (imu_buffer.front()->header.stamp.toSec() > m.lio_time) break;

        if (imu_buffer.front()->header.stamp.toSec() > meas.last_lio_update_time) m.imu.push_back(imu_buffer.front());

        imu_buffer.pop_front();
      }
      mtx_buffer.unlock();
      sig_buffer.notify_all();

      *(meas.pcl_proc_cur) = *(meas.pcl_proc_next);
      PointCloudXYZI().swap(*meas.pcl_proc_next);

      int lid_frame_num = lidar_buffer.size();
      int max_size = meas.pcl_proc_cur->size() + 24000 * lid_frame_num;
      meas.pcl_proc_cur->reserve(max_size);
      meas.pcl_proc_next->reserve(max_size);

      while (!lidar_buffer.empty())
      {
        if (lidar_time_buffer.front() > img_capture_time) break;
        auto pcl(lidar_buffer.front()->points);
        double frame_header_time(lidar_time_buffer.front());
        float max_offs_time_ms = (m.lio_time - frame_header_time) * 1000.0f;

        for (int i = 0; i < pcl.size(); i++)
        {
          auto pt = pcl[i];
          if (pcl[i].curvature < max_offs_time_ms)
          {
            pt.curvature += (frame_header_time - meas.last_lio_update_time) * 1000.0f;
            meas.pcl_proc_cur->points.push_back(pt);
          }
          else
          {
            pt.curvature += (frame_header_time - m.lio_time) * 1000.0f;
            meas.pcl_proc_next->points.push_back(pt);
          }
        }
        lidar_buffer.pop_front();
        lidar_time_buffer.pop_front();
      }

      meas.measures.push_back(m);
      meas.lio_vio_flg = LIO;
      return true;
    }

    case LIO:
    {
      double img_capture_time = img_time_buffer.front();
      meas.lio_vio_flg = VIO;
      meas.measures.clear();

      struct MeasureGroup m;
      m.vio_time = img_capture_time;
      m.lio_time = meas.last_lio_update_time;
      m.img = img_buffer.front();
      mtx_buffer.lock();
      img_buffer.pop_front();
      img_time_buffer.pop_front();
      mtx_buffer.unlock();
      sig_buffer.notify_all();
      meas.measures.push_back(m);
      lidar_pushed = false; // after VIO update, the _lidar_frame_end_time will be refresh.
      return true;
    }

    default:
    {
      return false;
    }
    }
    break;
  }

  default:
  {
    printf("!! WRONG SLAM TYPE !!");
    return false;
  }
  }
  ROS_ERROR("out sync");
}

void GsLivo::run()
{
  ros::Rate rate(5000);
  while (ros::ok())
  {
    ros::spinOnce();
    if (!syncPackages(lidar_meas))
    {
      rate.sleep();
      continue;
    }
    handleFirstFrame();

    processImu();

    processMeasurement();
  }
  if (!img_buffer.empty() || !lidar_buffer.empty())
    ROS_WARN("[ GS-LIVO ] Stopped with %zu image(s) and %zu LiDAR scan(s) still queued.", img_buffer.size(), lidar_buffer.size());
  savePCD();
  if (gs_mapper->gs_save_ply) gs_mapper->saveMap(std::string(ROOT_DIR) + "Log/point_cloud.ply");
}

void GsLivo::handleFirstFrame()
{
  if (first_frame_handled) return;
  first_frame_handled = true;
  p_imu->first_lidar_time = lidar_meas.last_lio_update_time; // only for the IMU log
  cout << "FIRST LIDAR FRAME!" << endl;
}

void GsLivo::processImu()
{
  p_imu->Process2(lidar_meas, state, feats_undistort);

  gravityAlignment();

  state_propagat = state;
  voxelmap_manager->state_ = state;
  voxelmap_manager->feats_undistort_ = feats_undistort;
}

void GsLivo::gravityAlignment()
{
  if (gravity_align_en)
  {
    if (!p_imu->imu_need_init_ && !gravity_align_finished)
    {
      std::cout << "Gravity Alignment Starts" << std::endl;
      V3D ez(0, 0, -1), gz(state.gravity);
      Quaterniond G_q_I0 = Quaterniond::FromTwoVectors(gz, ez);
      M3D G_R_I0 = G_q_I0.toRotationMatrix();

      state.pos_end = G_R_I0 * state.pos_end;
      state.rot_end = G_R_I0 * state.rot_end;
      state.vel_end = G_R_I0 * state.vel_end;
      state.gravity = G_R_I0 * state.gravity;
      gravity_align_finished = true;
      std::cout << "Gravity Alignment Finished" << std::endl;
    }
  }
}

// The two stages of a frame keep the names of the odometry core: LIO for the LiDAR, VIO for the image.
void GsLivo::processMeasurement()
{
  switch (lidar_meas.lio_vio_flg)
  {
    case VIO:
      handleImage();
      saveTrajectory();
      break;
    case LIO:
      handleLidar();
      // With images the pose of a frame is final only after the visual stage.
      if (slam_mode != LIVO) saveTrajectory();
      break;
  }
}

// LiDAR stage of a frame: state estimation against the voxel map, then the scan enters the map.
void GsLivo::handleLidar()
{
  if (feats_undistort->empty())
  {
    std::cout << "[ LIO ]: No point!!!" << std::endl;
    return;
  }

  voxel_filter.setInputCloud(feats_undistort);
  voxel_filter.filter(*feats_down_body);
  feats_down_size = feats_down_body->points.size();
  voxelmap_manager->feats_down_body_ = feats_down_body;
  transformLidar(state.rot_end, state.pos_end, feats_down_body, feats_down_world);
  voxelmap_manager->feats_down_world_ = feats_down_world;
  voxelmap_manager->feats_down_size_ = feats_down_size;

  if (!lidar_map_inited)
  {
    lidar_map_inited = true;
    voxelmap_manager->BuildVoxelMap();
  }

  voxelmap_manager->StateEstimation(state_propagat);
  state = voxelmap_manager->state_;
  traj_pending = true;

  publishOdometry();

  PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI());
  transformLidar(state.rot_end, state.pos_end, feats_down_body, world_lidar);
  for (size_t i = 0; i < world_lidar->points.size(); i++)
  {
    voxelmap_manager->pv_list_[i].point_w << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;
    M3D point_crossmat = voxelmap_manager->cross_mat_list_[i];
    M3D var = voxelmap_manager->body_cov_list_[i];
    var = (state.rot_end * extR) * var * (state.rot_end * extR).transpose() +
          (-point_crossmat) * state.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() + state.cov.block<3, 3>(3, 3);
    voxelmap_manager->pv_list_[i].var = var;
  }
  voxelmap_manager->UpdateVoxelMap(voxelmap_manager->pv_list_);
  pv_list = voxelmap_manager->pv_list_;

  const PointCloudXYZI::Ptr scan(dense_map_en ? feats_undistort : feats_down_body);
  const int size = scan->points.size();
  PointCloudXYZI::Ptr scan_world(new PointCloudXYZI(size, 1));
  for (int i = 0; i < size; i++) transformPoint(&scan->points[i], &scan_world->points[i]);
  *cloud_world = *scan_world;

  if (!img_en) publishCloud();
  if (effect_point_pub) publishEffectivePoints();
  publishPath();
}

// Image stage of a frame: visual update of the state and one step of the Gaussian mapping.
void GsLivo::handleImage()
{
  if (cloud_world->empty())
  {
    std::cout << "[ GS ]: No point!!!" << std::endl;
    return;
  }
  gs_mapper->processFrame(lidar_meas.measures.back().img, pv_list);
  publishCloud();
  publishImage();
}

void GsLivo::transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud)
{
  PointCloudXYZI().swap(*trans_cloud);
  trans_cloud->reserve(input_cloud->size());
  for (size_t i = 0; i < input_cloud->size(); i++)
  {
    pcl::PointXYZINormal p_c = input_cloud->points[i];
    Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
    p = (rot * (extR * p + extT) + t);
    PointType pi;
    pi.x = p(0);
    pi.y = p(1);
    pi.z = p(2);
    pi.intensity = p_c.intensity;
    trans_cloud->points.push_back(pi);
  }
}

void GsLivo::transformPoint(PointType const *const pi, PointType *const po)
{
  V3D p_body(pi->x, pi->y, pi->z);
  V3D p_global(state.rot_end * (extR * p_body + extT) + state.pos_end);
  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = pi->intensity;
}

// TUM line "time x y z qx qy qz qw" per frame: IMU in the world frame (T_wi) after the last update of the frame, sensor time.
void GsLivo::saveTrajectory()
{
  if (!traj_save_en || !traj_pending) return;
  traj_pending = false;
  const Eigen::Quaterniond q(state.rot_end);
  fout_traj << lidar_meas.last_lio_update_time << " " << state.pos_end[0] << " " << state.pos_end[1] << " " << state.pos_end[2] << " "
            << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
}

// With pcd_save/interval < 0 all scans go into one file when the node stops.
void GsLivo::savePCD()
{
  if (!pcd_save_en || pcd_save_interval >= 0 || cloud_to_save->empty()) return;
  const std::string file = std::string(ROOT_DIR) + "PCD/all_scans.pcd";
  pcl::PCDWriter().writeBinary(file, *cloud_to_save);
  std::cout << cloud_to_save->size() << " points saved to " << file << std::endl;
}

// Pose of the IMU in the world frame (T_wi).
geometry_msgs::Pose GsLivo::currentPose() const
{
  const Eigen::Quaterniond q(state.rot_end);
  geometry_msgs::Pose pose;
  pose.position.x = state.pos_end(0);
  pose.position.y = state.pos_end(1);
  pose.position.z = state.pos_end(2);
  pose.orientation.x = q.x();
  pose.orientation.y = q.y();
  pose.orientation.z = q.z();
  pose.orientation.w = q.w();
  return pose;
}

void GsLivo::publishOdometry()
{
  nav_msgs::Odometry odometry;
  odometry.header.frame_id = "camera_init";
  odometry.child_frame_id = "aft_mapped";
  odometry.header.stamp = ros::Time::now();
  odometry.pose.pose = currentPose();
  pub_odometry.publish(odometry);

  static tf::TransformBroadcaster br;
  tf::Transform transform;
  transform.setOrigin(tf::Vector3(odometry.pose.pose.position.x, odometry.pose.pose.position.y, odometry.pose.pose.position.z));
  transform.setRotation(tf::Quaternion(odometry.pose.pose.orientation.x, odometry.pose.pose.orientation.y,
                                       odometry.pose.pose.orientation.z, odometry.pose.pose.orientation.w));
  br.sendTransform(tf::StampedTransform(transform, odometry.header.stamp, "camera_init", "aft_mapped"));
}

void GsLivo::publishPath()
{
  geometry_msgs::PoseStamped pose;
  pose.pose = currentPose();
  pose.header.stamp = ros::Time::now();
  pose.header.frame_id = "camera_init";
  path.poses.push_back(pose);
  pub_path.publish(path);
}

// The scan in the world frame for RViz, coloured by the image when there is one; with pcd_save also written to PCD/.
void GsLivo::publishCloud()
{
  if (cloud_world->empty()) return;
  PointCloudXYZRGBNormal::Ptr cloud_rgb(new PointCloudXYZRGBNormal());
  if (img_en)
  {
    cloud_rgb->reserve(pv_list.size());
    for (const pointWithVar &pv : pv_list)
    {
      const V3D p_c = gs_mapper->T_cw * V3D(pv.point_w[0], pv.point_w[1], pv.point_w[2]);
      if (p_c[2] < 0) continue;
      const V2D px = gs_mapper->cam->world2cam(p_c);
      if (!gs_mapper->cam->isInFrame(px.cast<int>(), 3)) continue;
      const V3F bgr = gs_mapper->samplePixel(gs_mapper->img_raw, px);
      PointTypeRGBNormal point;
      point.x = pv.point_w[0];
      point.y = pv.point_w[1];
      point.z = pv.point_w[2];
      point.r = bgr[2];
      point.g = bgr[1];
      point.b = bgr[0];
      point.normal_x = pv.normal[0];
      point.normal_y = pv.normal[1];
      point.normal_z = pv.normal[2];
      cloud_rgb->push_back(point);
    }
  }

  sensor_msgs::PointCloud2 msg;
  if (img_en) pcl::toROSMsg(*cloud_rgb, msg);
  else pcl::toROSMsg(*cloud_world, msg);
  msg.header.stamp = ros::Time::now();
  msg.header.frame_id = "camera_init";
  pub_cloud.publish(msg);

  if (pcd_save_en)
  {
    *cloud_to_save += *cloud_rgb;
    pcd_scan_count++;
    if (!cloud_to_save->empty() && pcd_save_interval > 0 && pcd_scan_count >= pcd_save_interval)
    {
      const std::string file = std::string(ROOT_DIR) + "PCD/" + std::to_string(++pcd_index) + ".pcd";
      pcl::PCDWriter().writeBinary(file, *cloud_to_save);
      std::cout << cloud_to_save->size() << " points saved to " << file << std::endl;
      PointCloudXYZRGBNormal().swap(*cloud_to_save);
      // One line per file, the pose of the IMU when it was written: "x y z qw qx qy qz" (T_wi).
      const Eigen::Quaterniond q(state.rot_end);
      fout_pcd_pos << state.pos_end[0] << " " << state.pos_end[1] << " " << state.pos_end[2] << " " << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << std::endl;
      pcd_scan_count = 0;
    }
  }
  PointCloudXYZI().swap(*cloud_world);
}

// The points of the scan that were matched to a plane of the voxel map.
void GsLivo::publishEffectivePoints()
{
  const std::vector<PointToPlane> &matches = voxelmap_manager->ptpl_list_;
  PointCloudXYZI::Ptr cloud(new PointCloudXYZI(matches.size(), 1));
  for (size_t i = 0; i < matches.size(); i++)
  {
    cloud->points[i].x = matches[i].point_w_[0];
    cloud->points[i].y = matches[i].point_w_[1];
    cloud->points[i].z = matches[i].point_w_[2];
  }
  sensor_msgs::PointCloud2 msg;
  pcl::toROSMsg(*cloud, msg);
  msg.header.stamp = ros::Time::now();
  msg.header.frame_id = "camera_init";
  pub_effective_points.publish(msg);
}

void GsLivo::publishImage()
{
  cv_bridge::CvImage out_msg;
  out_msg.header.stamp = ros::Time::now();
  out_msg.encoding = sensor_msgs::image_encodings::BGR8;
  out_msg.image = gs_mapper->img_raw;
  pub_image.publish(out_msg.toImageMsg());
}
