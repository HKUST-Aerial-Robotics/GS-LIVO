/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#include "gs_viewer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "camera_utils.cuh"
#include "rasterizer.cuh"
#include "sh_utils.cuh"

namespace
{
constexpr long kColumns = sizeof(GS_point) / sizeof(float);
constexpr size_t kMaxConnections = 16, kMaxRequest = 8192;
// Above this opacity a splat saturates up to about 2.45 sigma: it looks like a solid ellipsoid.
constexpr float kSolid = 20.f, kSolidRadius = 2.45f;

double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool sendAll(int fd, const void *data, size_t size)
{
  const char *p = static_cast<const char *>(data);
  while (size > 0)
  {
    const ssize_t n = ::send(fd, p, size, MSG_NOSIGNAL);
    if (n <= 0) return false;
    p += n;
    size -= n;
  }
  return true;
}

bool sendResponse(int fd, const char *status, const char *type, const std::string &extra, const void *body, size_t size)
{
  std::ostringstream head;
  head << "HTTP/1.1 " << status << "\r\nContent-Type: " << type << "\r\nContent-Length: " << size
       << "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n" << extra << "\r\n";
  const std::string h = head.str();
  return sendAll(fd, h.data(), h.size()) && (size == 0 || sendAll(fd, body, size));
}

std::string queryValue(const std::string &query, const std::string &key)
{
  size_t pos = 0;
  while (pos < query.size())
  {
    const size_t end = std::min(query.find('&', pos), query.size()), eq = query.find('=', pos);
    if (eq < end && query.compare(pos, eq - pos, key) == 0 && eq - pos == key.size()) return query.substr(eq + 1, end - eq - 1);
    pos = end + 1;
  }
  return "";
}

double queryNumber(const std::string &query, const char *key, double fallback, double lo, double hi)
{
  const std::string s = queryValue(query, key);
  char *end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (s.empty() || end == s.c_str() || !std::isfinite(v)) return fallback;
  return std::min(hi, std::max(lo, v));
}

torch::Tensor toTensor(const Eigen::Matrix4d &m)
{
  Eigen::Matrix<float, 4, 4, Eigen::RowMajor> r = m.cast<float>();
  return torch::from_blob(r.data(), {4, 4}).clone().to(torch::kCUDA);
}

// Viridis in BGR, interpolated between five control points.
torch::Tensor makeLut()
{
  const float c[5][3] = {{84, 1, 68}, {139, 82, 59}, {140, 145, 33}, {98, 201, 94}, {37, 231, 253}};
  auto lut = torch::empty({256, 3});
  for (int i = 0; i < 256; i++)
  {
    const float x = i / 255.f * 4;
    const int k = std::min(3, (int)x);
    for (int j = 0; j < 3; j++) lut[i][j] = (c[k][j] + (x - k) * (c[k + 1][j] - c[k][j])) / 255.f;
  }
  return lut.to(torch::kCUDA);
}

// Unit direction of the shortest axis of every Gaussian.
torch::Tensor thinAxis(const torch::Tensor &q, const torch::Tensor &scales)
{
  const auto w = q.select(1, 0), x = q.select(1, 1), y = q.select(1, 2), z = q.select(1, 3);
  const auto a0 = torch::stack({1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)}, 1);
  const auto a1 = torch::stack({2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)}, 1);
  const auto a2 = torch::stack({2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)}, 1);
  const auto axes = torch::stack({a0, a1, a2}, 1);
  const auto index = scales.argmin(1).view({-1, 1, 1}).expand({-1, 1, 3});
  return axes.gather(1, index).squeeze(1);
}
} // namespace

bool GsViewer::start(const std::string &address, int port, double max_fps, const std::string &page, const Eigen::Matrix3d &K, int width, int height, int sh_degree)
{
  sh_degree_ = sh_degree;
  page_ = page;
  K_ = K;
  width_ = width;
  height_ = height;
  min_period_ = 1.0 / std::max(0.5, max_fps);

  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (port <= 0 || port > 65535 || inet_pton(AF_INET, address.c_str(), &a.sin_addr) != 1)
  {
    fprintf(stderr, "[ GS viewer ] invalid address %s:%d\n", address.c_str(), port);
    return false;
  }
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  const int one = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0 || ::listen(listen_fd_, 8) != 0)
  {
    fprintf(stderr, "[ GS viewer ] cannot listen on %s:%d: %s\n", address.c_str(), port, strerror(errno));
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  running_ = true;
  accept_thread_ = std::thread(&GsViewer::acceptLoop, this);
  fprintf(stderr, "[ GS viewer ] http://%s:%d\n", address == "0.0.0.0" ? "<this host>" : address.c_str(), port);
  return true;
}

void GsViewer::stop()
{
  if (!running_.exchange(false)) return;
  if (accept_thread_.joinable()) accept_thread_.join();
  for (auto &c : connections_)
    if (c->thread.joinable()) c->thread.join();
  connections_.clear();
  ::close(listen_fd_);
  listen_fd_ = -1;
}

bool GsViewer::wanted() const { return running_ && now() - last_request_ < 3.0; }

void GsViewer::addPose(const Eigen::Matrix3d &Rcw, const Eigen::Vector3d &Pcw)
{
  std::lock_guard<std::mutex> lock(map_mutex_);
  const Eigen::Vector3d Cw = -Rcw.transpose() * Pcw;
  for (int k = 0; k < 3; k++) centers_.push_back(Cw[k]);
  Tcw_.leftCols<3>() = Rcw;
  Tcw_.col(3) = Pcw;
}

void GsViewer::copyMap(const torch::Tensor &window, const torch::Tensor &window_sh, long n, const std::function<const GS_point *(long)> &row,
                       const std::function<const float *(long)> &sh_row)
{
  torch::NoGradGuard no_grad;
  if (stale_) n_rows_ = 0;
  const long n_new = n - n_rows_, sh_columns = sh_degree_ > 0 ? 3 * (sh_degree_ + 1) * (sh_degree_ + 1) : 0;
  if (n_new > 0)
  {
    auto rows = torch::empty({n_new, kColumns}, torch::kFloat32);
    float *p = rows.data_ptr<float>();
    for (long i = 0; i < n_new; i++) std::memcpy(p + i * kColumns, row(n_rows_ + i), sizeof(GS_point));
    if (!map_.defined() || map_.size(0) < n)
    {
      const long capacity = std::max(200000L, n + n / 2);
      auto grown = torch::empty({capacity, kColumns}, torch::TensorOptions().device(torch::kCUDA));
      torch::Tensor grown_sh;
      if (sh_columns > 0) grown_sh = torch::empty({capacity, sh_columns}, torch::TensorOptions().device(torch::kCUDA));
      if (n_rows_ > 0) grown.narrow(0, 0, n_rows_).copy_(map_.narrow(0, 0, n_rows_));
      if (n_rows_ > 0 && sh_columns > 0) grown_sh.narrow(0, 0, n_rows_).copy_(sh_.narrow(0, 0, n_rows_));
      map_ = grown;
      sh_ = grown_sh;
    }
    map_.narrow(0, n_rows_, n_new).copy_(rows);
    if (sh_columns > 0)
    {
      // Coefficient 0 is the colour of the row, the others follow.
      auto sh_rows = torch::empty({n_new, sh_columns}, torch::kFloat32);
      float *q = sh_rows.data_ptr<float>();
      for (long i = 0; i < n_new; i++, q += sh_columns)
      {
        for (int c = 0; c < 3; c++) q[c] = (p[i * kColumns + 13 + c] / 255.f - 0.5f) / (float)C0;
        std::memcpy(q + 3, sh_row(n_rows_ + i), (sh_columns - 3) * sizeof(float));
      }
      sh_.narrow(0, n_rows_, n_new).copy_(sh_rows);
    }
    n_rows_ = n;
  }
  window_ids_ = torch::Tensor();
  if (window.defined() && window.size(0) > 0)
  {
    const auto ids = window.select(1, kColumns - 1).to(torch::kLong);
    map_.index_copy_(0, ids, window);
    if (sh_columns > 0) sh_.index_copy_(0, ids, torch::cat({RGB2SH(window.narrow(1, 13, 3) / 255.f), window_sh}, 1));
    window_ids_ = ids;
  }
}

void GsViewer::update(const torch::Tensor &window, const torch::Tensor &window_sh, long n, const std::function<const GS_point *(long)> &row,
                      const std::function<const float *(long)> &sh_row, const cv::Mat &image, const cv::Mat &rendered, const Stats &stats)
{
  std::lock_guard<std::mutex> lock(map_mutex_);
  try
  {
    copyMap(window, window_sh, n, row, sh_row);
    stale_ = false;
  }
  catch (const std::exception &e)
  {
    // The viewer must never stop the mapping.
    fprintf(stderr, "[ GS viewer ] %s\n", e.what());
    n_rows_ = 0;
    stale_ = true;
  }
  image_ = image;
  rendered_ = rendered;
  stats_ = stats;
  ++sequence_;
}

bool GsViewer::parseView(const std::string &query, View &v)
{
  v.width = queryNumber(query, "w", 960, 64, 1920);
  v.height = queryNumber(query, "h", 540, 64, 1200);
  v.fovy = queryNumber(query, "fov", 1.0, 0.1, 2.5);
  v.shape = queryNumber(query, "shape", 0, 0, 2);
  v.color = queryNumber(query, "color", 0, 0, 9);
  v.background = queryNumber(query, "bg", 0, 0, 1);
  v.size = queryNumber(query, "size", 1, 0.02, 10);
  v.pixel = queryNumber(query, "px", 1.5, 0.3, 20);
  v.min_opacity = queryNumber(query, "op", 0.05, 0, 1);
  v.max = queryNumber(query, "max", 1, 1e-4, 1e4);
  v.pick_x = queryNumber(query, "u", -1, -1, v.width - 1);
  v.pick_y = queryNumber(query, "v", -1, -1, v.height - 1);
  std::istringstream s(queryValue(query, "T"));
  std::string item;
  for (int k = 0; k < 12; k++)
  {
    if (!std::getline(s, item, ',')) return false;
    char *end = nullptr;
    v.Tcw(k / 4, k % 4) = std::strtod(item.c_str(), &end);
    if (end == item.c_str() || !std::isfinite(v.Tcw(k / 4, k % 4))) return false;
  }
  const Eigen::Matrix3d R = v.Tcw.topLeftCorner<3, 3>();
  return (R * R.transpose() - Eigen::Matrix3d::Identity()).norm() < 1e-2 && R.determinant() > 0;
}

bool GsViewer::render(const View &v, std::vector<unsigned char> &jpeg, double &depth)
{
  torch::NoGradGuard no_grad;
  std::lock_guard<std::mutex> render_lock(render_mutex_);
  const bool pick = v.pick_x >= 0 && v.pick_y >= 0;
  const double wait = last_render_ + min_period_ - now();
  if (!pick && wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
  const double t0 = now();
  if (!pick) last_render_ = t0;

  torch::Tensor map, sh, window_ids;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!map_.defined() || n_rows_ == 0) return false;
    map = map_.narrow(0, 0, n_rows_);
    if (sh_.defined()) sh = sh_.narrow(0, 0, n_rows_).view({n_rows_, -1, 3});
    window_ids = window_ids_;
  }
  // Splats in their own colour are rendered as in the mapping, with their spherical harmonics.
  const bool use_sh = sh.defined() && v.shape == 0 && v.color == 0 && !pick;
  if (!lut_.defined()) lut_ = makeLut();

  const auto T = toTensor(v.Tcw);
  const auto xyz = map.narrow(1, 0, 3).contiguous();
  const auto scales_raw = map.narrow(1, 6, 3).contiguous();
  const auto rotations_raw = torch::nn::functional::normalize(map.narrow(1, 9, 4).contiguous());
  const auto alpha = torch::sigmoid(map.narrow(1, 16, 1)).contiguous();
  const auto z = (xyz.matmul(T.slice(0, 0, 3).slice(1, 0, 3).t()) + T.slice(0, 0, 3).select(1, 3)).narrow(1, 2, 1);
  const auto center = toTensor(v.Tcw.inverse()).slice(0, 0, 3).select(1, 3).contiguous();
  const float focal = 0.5f * v.height / std::tan(0.5 * v.fovy);

  // Shape: 0 splats as they are optimised, 1 solid ellipsoids, 2 points of constant size on the screen.
  auto scales = scales_raw, rotations = rotations_raw, opacity = alpha;
  if (v.shape == 0) scales = scales_raw * v.size;
  if (v.shape == 1) scales = scales_raw * (v.size * 2.0 / kSolidRadius);
  if (v.shape == 2)
  {
    scales = (z.clamp_min(0.05) * (v.pixel / (focal * kSolidRadius))).expand({-1, 3}).contiguous();
    rotations = torch::zeros_like(rotations_raw);
    rotations.select(1, 0).fill_(1);
  }
  if (v.shape != 0) opacity = (alpha >= v.min_opacity).to(torch::kFloat32) * kSolid;

  // Colour, BGR like everything in the map.
  torch::Tensor colors, scalar;
  const auto normals = map.narrow(1, 3, 3);
  switch (v.color)
  {
    case 1: colors = thinAxis(rotations_raw, scales_raw).abs().flip(1); break;
    case 2: colors = normals.abs().flip(1); break;
    case 3: // angle between the thin axis and the LiDAR normal
      scalar = torch::acos((thinAxis(rotations_raw, scales_raw) * torch::nn::functional::normalize(normals)).sum(1).abs().clamp_max(1.0)) * (180.0 / M_PI);
      break;
    case 4: // distance to the LiDAR plane, cm
      scalar = ((xyz * normals).sum(1) - map.select(1, 18)).abs() * 100.0;
      break;
    case 5: scalar = std::get<0>(scales_raw.max(1)) * 100.0; break; // longest axis, cm
    case 6: scalar = std::get<0>(scales_raw.min(1)) * 100.0; break;  // shortest axis, cm
    case 7: scalar = alpha.squeeze(1); break;
    case 8: scalar = z.squeeze(1); break; // depth, m
    default: colors = map.narrow(1, 13, 3) / 255.f; break;
  }
  if (scalar.defined()) colors = lut_.index_select(0, ((scalar / v.max).clamp(0, 1) * 255).to(torch::kLong));
  if (v.color == 9)
  {
    // Gaussians in the sliding window in green, the rest of the map in grey.
    colors = (colors.mean(1, true) * 0.5f).expand({-1, 3}).contiguous();
    if (window_ids.defined()) colors.index_copy_(0, window_ids, colors.index_select(0, window_ids) * torch::tensor({0.6f, 2.f, 0.6f}).to(torch::kCUDA));
  }
  if (v.shape == 1)
  {
    const auto view_dir = torch::nn::functional::normalize(xyz - center);
    colors = colors * (0.45 + 0.55 * (thinAxis(rotations_raw, scales_raw) * view_dir).sum(1, true).abs());
  }
  if (pick) colors = torch::cat({z, torch::ones_like(z), torch::zeros_like(z)}, 1);

  const float tan_y = std::tan(0.5 * v.fovy), tan_x = tan_y * v.width / v.height;
  const auto view = T.t().contiguous();
  const auto full = view.matmul(getProjectionMatrix(0.01f, 100.f, 2 * std::atan(tan_x), v.fovy).to(torch::kCUDA)).contiguous();
  const float g = pick ? 0.f : v.background == 0 ? 0.08f : 1.f;
  GaussianRasterizationSettings st = {.image_height = v.height, .image_width = v.width, .tanfovx = tan_x, .tanfovy = tan_y,
                                      .bg = torch::full({3}, g).to(torch::kCUDA), .scale_modifier = 1.f, .viewmatrix = view, .projmatrix = full,
                                      .sh_degree = use_sh ? sh_degree_ : 0, .camera_center = center, .prefiltered = false};
  GaussianRasterizer rasterizer(st);
  auto [color_image, radii] = rasterizer.forward(xyz, torch::zeros_like(xyz), opacity.contiguous(), use_sh ? sh : torch::Tensor(),
                                                           use_sh ? torch::Tensor() : colors.contiguous(), scales.contiguous(), rotations.contiguous(),
                                                           torch::Tensor());
  if (pick)
  {
    const auto px = color_image.select(1, v.pick_y).select(1, v.pick_x).to(torch::kCPU);
    const double covered = px[1].item<double>();
    depth = covered > 0.3 ? px[0].item<double>() / covered : -1;
    return true;
  }
  const auto bytes = (color_image.clamp(0, 1) * 255).to(torch::kU8).permute({1, 2, 0}).contiguous().to(torch::kCPU);
  render_ms_ = (now() - t0) * 1e3;
  return cv::imencode(".jpg", cv::Mat(v.height, v.width, CV_8UC3, bytes.data_ptr()), jpeg, {cv::IMWRITE_JPEG_QUALITY, 85});
}

std::string GsViewer::state()
{
  std::ostringstream s;
  std::lock_guard<std::mutex> lock(map_mutex_);
  s.precision(7);
  s << "{\"seq\":" << sequence_ << ",\"n\":" << n_rows_ << ",\"win\":" << (window_ids_.defined() ? window_ids_.size(0) : 0) << ",\"poses\":" << centers_.size() / 3
    << ",\"psnr\":" << (std::isfinite(stats_.psnr) ? stats_.psnr : 0.0) << ",\"step\":" << stats_.step_ms << ",\"render\":" << render_ms_
    << ",\"cam\":[" << K_(0, 0) << "," << K_(1, 1) << "," << K_(0, 2) << "," << K_(1, 2) << "," << width_ << "," << height_ << "],\"T\":[";
  for (int k = 0; k < 12; k++) s << (k ? "," : "") << Tcw_(k / 4, k % 4);
  s << "]";
  s << "}";
  return s.str();
}

std::string GsViewer::trajectory(size_t from)
{
  std::ostringstream s;
  std::lock_guard<std::mutex> lock(map_mutex_);
  s.precision(7);
  s << "[";
  for (size_t k = from * 3; k < centers_.size(); k++) s << (k > from * 3 ? "," : "") << centers_[k];
  s << "]";
  return s.str();
}

bool GsViewer::respond(int fd, const std::string &target)
{
  const size_t q = target.find('?');
  const std::string path = target.substr(0, q), query = q == std::string::npos ? "" : target.substr(q + 1);
  if (path == "/")
  {
    std::ifstream f(page_, std::ios::binary);
    const std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (body.empty()) return sendResponse(fd, "500 Internal Server Error", "text/plain", "", page_.data(), page_.size());
    return sendResponse(fd, "200 OK", "text/html; charset=utf-8", "", body.data(), body.size());
  }
  if (path == "/frame" || path == "/pick")
  {
    View view;
    if (!parseView(query, view)) return sendResponse(fd, "400 Bad Request", "text/plain", "", "bad view", 8);
    if (path == "/frame") view.pick_x = view.pick_y = -1;
    else if (view.pick_x < 0 || view.pick_y < 0) return sendResponse(fd, "400 Bad Request", "text/plain", "", "bad pixel", 9);
    last_request_ = now();
    if (stale_ && refresh) refresh();
    const bool same = path == "/frame" && queryValue(query, "same") == "1" && queryNumber(query, "seq", -1, -1, 1e15) == sequence_;
    if (same) return sendResponse(fd, "204 No Content", "image/jpeg", "X-State: " + state() + "\r\n", nullptr, 0);
    std::vector<unsigned char> jpeg;
    double depth = -1;
    const std::string before = state();
    const bool ok = render(view, jpeg, depth);
    if (path == "/pick")
    {
      const std::string body = std::to_string(depth);
      return sendResponse(fd, "200 OK", "application/json", "", body.data(), body.size());
    }
    if (!ok) return sendResponse(fd, "204 No Content", "image/jpeg", "X-State: " + before + "\r\n", nullptr, 0);
    // The state of before the rendering: a newer map is then fetched with the next request.
    return sendResponse(fd, "200 OK", "image/jpeg", "X-State: " + before + "\r\n", jpeg.data(), jpeg.size());
  }
  if (path == "/trajectory")
  {
    const std::string body = trajectory((size_t)queryNumber(query, "from", 0, 0, 1e9));
    return sendResponse(fd, "200 OK", "application/json", "", body.data(), body.size());
  }
  if (path == "/image")
  {
    cv::Mat image, small;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      image = queryValue(query, "k") == "1" ? rendered_ : image_;
    }
    if (image.empty() || image.type() != CV_8UC3) return sendResponse(fd, "204 No Content", "image/jpeg", "", nullptr, 0);
    cv::resize(image, small, cv::Size(400, std::max(1, 400 * image.rows / image.cols)), 0, 0, cv::INTER_AREA);
    std::vector<unsigned char> jpeg;
    cv::imencode(".jpg", small, jpeg, {cv::IMWRITE_JPEG_QUALITY, 85});
    return sendResponse(fd, "200 OK", "image/jpeg", "", jpeg.data(), jpeg.size());
  }
  return sendResponse(fd, "404 Not Found", "text/plain", "", "not found", 9);
}

void GsViewer::serve(int fd, Connection *connection)
{
  const int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  timeval timeout{5, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  std::string buffer;
  char chunk[4096];
  double last = now();
  while (running_ && now() - last < 30)
  {
    const size_t end = buffer.find("\r\n\r\n");
    if (end == std::string::npos)
    {
      if (buffer.size() > kMaxRequest) break;
      pollfd p{fd, POLLIN, 0};
      const int r = ::poll(&p, 1, 200);
      if (r < 0 && errno != EINTR) break;
      if (r <= 0) continue;
      const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
      if (n <= 0) break;
      buffer.append(chunk, n);
      continue;
    }
    const std::string line = buffer.substr(0, buffer.find("\r\n"));
    buffer.erase(0, end + 4);
    last = now();
    const size_t a = line.find(' '), b = line.rfind(' ');
    if (line.compare(0, 4, "GET ") != 0 || b <= a)
    {
      sendResponse(fd, "405 Method Not Allowed", "text/plain", "", "GET only", 8);
      break;
    }
    try
    {
      if (!respond(fd, line.substr(a + 1, b - a - 1))) break;
    }
    catch (const std::exception &e)
    {
      fprintf(stderr, "[ GS viewer ] %s\n", e.what());
      break;
    }
  }
  ::close(fd);
  connection->done = true;
}

void GsViewer::acceptLoop()
{
  while (running_)
  {
    for (size_t i = 0; i < connections_.size();)
    {
      if (!connections_[i]->done) { ++i; continue; }
      connections_[i]->thread.join();
      connections_.erase(connections_.begin() + i);
    }
    pollfd p{listen_fd_, POLLIN, 0};
    if (::poll(&p, 1, 200) <= 0) continue;
    const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) continue;
    if (connections_.size() >= kMaxConnections) { ::close(fd); continue; }
    connections_.emplace_back(new Connection);
    Connection *c = connections_.back().get();
    c->thread = std::thread(&GsViewer::serve, this, fd, c);
  }
}
