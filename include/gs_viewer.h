/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#ifndef GS_VIEWER_H_
#define GS_VIEWER_H_

#include <torch/torch.h>
#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "point_cloud.cuh"

// Live view of the Gaussian map in a web browser: the browser sends a camera, the GPU renders the map, a JPEG goes back.
// Costs nothing while no browser is connected. Poses are Tcw (world to camera, x right, y down, z forward).
class GsViewer
{
public:
  struct Stats { double psnr = 0, step_ms = 0; };

  ~GsViewer() { stop(); }
  bool start(const std::string &address, int port, double max_fps, const std::string &page, const Eigen::Matrix3d &K, int width, int height, int sh_degree);
  void stop();
  bool running() const { return running_; }
  // A browser asked for a frame within the last seconds.
  bool wanted() const;
  // Called from a viewer thread when the copy of the map is out of date; has to call update() if the mapping is idle.
  std::function<void()> refresh;

  void addPose(const Eigen::Matrix3d &Rcw, const Eigen::Vector3d &Pcw);
  // window: rows of GS_point on the GPU; row(i), i < n: every Gaussian, row(i)->id == i.
  // With sh_degree > 0, window_sh and sh_row(i) hold the spherical harmonics above degree 0 of the same Gaussians.
  void update(const torch::Tensor &window, const torch::Tensor &window_sh, long n, const std::function<const GS_point *(long)> &row,
              const std::function<const float *(long)> &sh_row, const cv::Mat &image, const cv::Mat &rendered, const Stats &stats);
  void skip() { stale_ = true; }

private:
  struct Connection { std::thread thread; std::atomic<bool> done{false}; };
  struct View
  {
    int width = 960, height = 540, shape = 0, color = 0, background = 0, pick_x = -1, pick_y = -1;
    double fovy = 1.0, size = 1.0, pixel = 1.5, min_opacity = 0.05, max = 1.0;
    Eigen::Matrix4d Tcw = Eigen::Matrix4d::Identity();
  };
  void acceptLoop();
  void serve(int fd, Connection *connection);
  bool respond(int fd, const std::string &target);
  static bool parseView(const std::string &query, View &view);
  void copyMap(const torch::Tensor &window, const torch::Tensor &window_sh, long n, const std::function<const GS_point *(long)> &row,
               const std::function<const float *(long)> &sh_row);
  bool render(const View &view, std::vector<unsigned char> &jpeg, double &depth);
  std::string state();
  std::string trajectory(size_t from);

  std::atomic<bool> running_{false}, stale_{true};
  std::atomic<double> last_request_{-1e9};
  std::atomic<long> sequence_{0};
  int listen_fd_ = -1;
  std::thread accept_thread_;
  std::vector<std::unique_ptr<Connection>> connections_;
  std::string page_;
  double min_period_ = 0.1, last_render_ = -1e9;
  std::atomic<double> render_ms_{0};
  Eigen::Matrix3d K_ = Eigen::Matrix3d::Identity();
  int width_ = 0, height_ = 0;

  std::mutex map_mutex_, render_mutex_;
  torch::Tensor map_, window_ids_, lut_;
  torch::Tensor sh_; // with sh_degree_ > 0: all coefficients of every Gaussian as the rasterizer reads them
  int sh_degree_ = 0;
  long n_rows_ = 0;
  cv::Mat image_, rendered_;
  Stats stats_;
  std::vector<float> centers_;
  Eigen::Matrix<double, 3, 4> Tcw_ = Eigen::Matrix<double, 3, 4>::Zero();
};
#endif
