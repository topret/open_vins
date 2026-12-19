// Deterministic, fast OpenVINS flight-core coverage harness.
// It exercises public APIs directly so the unit/integration test layer can
// cover core algorithms without needing a ROS graph or hardware.

#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include <Eigen/Eigen>
#include <opencv2/opencv.hpp>
#if ENABLE_ARUCO_TAGS
#include <opencv2/aruco.hpp>
#endif

#include "cam/CamBase.h"
#include "cam/CamEqui.h"
#include "cam/CamRadtan.h"
#include "core/VioManager.h"
#include "cpi/CpiV1.h"
#include "cpi/CpiV2.h"
#include "dynamic/DynamicInitializer.h"
#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "feat/FeatureInitializer.h"
#include "feat/FeatureInitializerOptions.h"
#include "init/InertialInitializer.h"
#include "init/InertialInitializerOptions.h"
#include "ros/ROS2Visualizer.h"
#include "ros/ROSVisualizerHelper.h"
#include "sim/Simulator.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "static/StaticInitializer.h"
#include "track/TrackAruco.h"
#include "track/TrackBase.h"
#include "track/TrackDescriptor.h"
#include "track/TrackKLT.h"
#include "track/TrackSIM.h"
#include "types/IMU.h"
#include "types/Landmark.h"
#include "types/LandmarkRepresentation.h"
#include "types/PoseJPL.h"
#include "update/UpdaterZeroVelocity.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"

#include <cv_bridge/cv_bridge.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <image_transport/image_transport.h>
#include <chrono>

using namespace ov_core;
using namespace ov_init;
using namespace ov_msckf;
using namespace ov_type;

static int g_checks = 0;

static void check(bool ok, const char *what) {
  ++g_checks;
  if (!ok) {
    std::cerr << "CHECK FAILED: " << what << std::endl;
    std::exit(2);
  }
}

static std::shared_ptr<CamBase> make_cam(int w, int h, bool equidistant) {
  std::shared_ptr<CamBase> cam;
  if (equidistant) {
    cam = std::make_shared<CamEqui>(w, h);
  } else {
    cam = std::make_shared<CamRadtan>(w, h);
  }
  Eigen::Matrix<double, 8, 1> calib;
  calib << 500.0, 500.0, w / 2.0, h / 2.0, 0.05, -0.02, 0.001, 0.0;
  cam->set_value(calib);
  return cam;
}

static cv::Mat make_scene(int w, int h, int dx, int dy, int seed) {
  cv::Mat img(h, w, CV_8UC1, cv::Scalar(20));
  cv::RNG rng(seed);
  for (int i = 0; i < 140; ++i) {
    int x = 20 + rng.uniform(0, w - 40);
    int y = 20 + rng.uniform(0, h - 40);
    int r = 2 + rng.uniform(0, 7);
    int kind = rng.uniform(0, 3);
    if (kind == 0) {
      cv::circle(img, cv::Point(x + dx, y + dy), r, cv::Scalar(255), -1);
    } else if (kind == 1) {
      cv::rectangle(img, cv::Rect(x + dx, y + dy, 6 + r, 5 + r), cv::Scalar(240), -1);
    } else {
      cv::line(img, cv::Point(x + dx, y + dy), cv::Point(x + dx + 8, y + dy + 6), cv::Scalar(230), 2);
    }
  }
  return img;
}

static CameraData make_camera_msg(double t, const std::vector<cv::Mat> &imgs, const std::vector<cv::Mat> &masks) {
  CameraData msg;
  msg.timestamp = t;
  msg.images = imgs;
  msg.masks = masks;
  for (size_t i = 0; i < imgs.size(); ++i) {
    msg.sensor_ids.push_back((int)i);
  }
  return msg;
}

static void exercise_trackers() {
  auto cams = std::unordered_map<size_t, std::shared_ptr<CamBase>>{{0, make_cam(640, 480, false)},
                                                                    {1, make_cam(640, 480, false)}};
  cv::Mat mask_zero = cv::Mat::zeros(480, 640, CV_8UC1);
  cv::Mat mask_roi = cv::Mat::zeros(480, 640, CV_8UC1);
  mask_roi(cv::Rect(0, 0, 100, 100)).setTo(255);

  // KLT monocular: NONE/HISTOGRAM/CLAHE and display/tracking helpers.
  for (int mode = 0; mode < 3; ++mode) {
    TrackKLT::HistogramMethod hm = mode == 0 ? TrackKLT::NONE : (mode == 1 ? TrackKLT::HISTOGRAM : TrackKLT::CLAHE);
    TrackKLT tracker(cams, 80, 0, false, hm, 10, 8, 6, 5);
    for (int f = 0; f < 5; ++f) {
      cv::Mat img = make_scene(640, 480, f * 2, f, 77);
      CameraData msg = make_camera_msg(1.0 + 0.05 * f, {img}, {f == 0 ? mask_zero : mask_roi});
      tracker.feed_new_camera(msg);
    }
    tracker.get_last_obs();
    tracker.get_last_ids();
    tracker.get_num_features();
    tracker.set_num_features(60);
    tracker.get_num_features();
    cv::Mat display;
    tracker.display_active(display, 0, 255, 0, 255, 0, 0, "ov");
    cv::Mat display2(480, 640 * 2, CV_8UC3);
    tracker.display_active(display2, 0, 255, 0, 255, 0, 0, "");
    cv::Mat history;
    std::vector<size_t> highlighted;
    auto ids = tracker.get_last_ids();
    if (!ids.empty() && !ids.begin()->second.empty()) {
      highlighted.push_back(ids.begin()->second.front());
      tracker.change_feat_id(ids.begin()->second.front(), 777777);
    }
    tracker.display_history(history, 0, 255, 0, 255, 0, 0, highlighted, "hist");
    cv::Mat history2(480, 640 * 2, CV_8UC3);
    tracker.display_history(history2, 0, 255, 0, 255, 0, 0, {}, "");
  }

  // KLT stereo tracking and matching.
  {
    TrackKLT tracker(cams, 80, 4, true, TrackKLT::HISTOGRAM, 10, 8, 6, 5);
    for (int f = 0; f < 5; ++f) {
      cv::Mat left = make_scene(640, 480, f * 2, f, 77);
      cv::Mat right = make_scene(640, 480, f * 2 + 4, f, 77);
      CameraData msg = make_camera_msg(2.0 + 0.05 * f, {left, right}, {mask_zero, mask_zero});
      tracker.feed_new_camera(msg);
    }
    cv::Mat display;
    tracker.display_active(display, 0, 255, 0, 255, 0, 0, "");
    cv::Mat history;
    tracker.display_history(history, 0, 255, 0, 255, 0, 0, {});
    // Exercise TrackSIM update/database path as well.
    auto sim = std::make_shared<TrackSIM>(cams, 0);
    std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> feats(2);
    for (size_t i = 0; i < 20; ++i) {
      Eigen::VectorXf uv(2);
      uv << 50.0f + 10.0f * i, 60.0f + 5.0f * i;
      feats[0].push_back({i, uv});
      feats[1].push_back({i, uv});
    }
    sim->feed_measurement_simulation(1.0, {0, 1}, feats);
    sim->get_last_ids();
  }

  // Descriptor tracker mono/stereo.
  for (int stereo = 0; stereo < 2; ++stereo) {
    TrackDescriptor tracker(cams, 100, 4, stereo != 0, TrackDescriptor::HISTOGRAM, 10, 8, 6, 5, 0.8);
    for (int f = 0; f < 4; ++f) {
      if (!stereo) {
        cv::Mat img = make_scene(640, 480, f * 2, f, 91);
        CameraData msg = make_camera_msg(3.0 + 0.05 * f, {img}, {mask_zero});
        tracker.feed_new_camera(msg);
      } else {
        cv::Mat left = make_scene(640, 480, f * 2, f, 91);
        cv::Mat right = make_scene(640, 480, f * 2 + 5, f, 91);
        CameraData msg = make_camera_msg(4.0 + 0.05 * f, {left, right}, {mask_zero, mask_zero});
        tracker.feed_new_camera(msg);
      }
    }
    cv::Mat display;
    tracker.display_active(display, 0, 255, 0, 255, 0, 0, "");
    tracker.display_history(display, 0, 255, 0, 255, 0, 0, {});
  }

  // Empty tracker display and no-feature/masked frames (early-return paths).
  {
    TrackKLT empty_tracker(cams, 50, 0, false, TrackKLT::HISTOGRAM, 10, 6, 4, 5);
    cv::Mat out;
    empty_tracker.display_active(out, 0, 255, 0, 255, 0, 0, "");
    empty_tracker.display_history(out, 0, 255, 0, 255, 0, 0, {});
    cv::Mat blank(480, 640, CV_8UC1, cv::Scalar(0));
    cv::Mat all_mask(480, 640, CV_8UC1, cv::Scalar(255));
    for (int f = 0; f < 2; ++f) {
      CameraData msg = make_camera_msg(6.5 + 0.05 * f, {blank}, {all_mask});
      empty_tracker.feed_new_camera(msg);
    }
    cv::Mat left = make_scene(640, 480, 0, 0, 55);
    cv::Mat right = make_scene(640, 480, 250, 120, 56);
    CameraData mis = make_camera_msg(6.8, {left, right}, {mask_zero, mask_zero});
    empty_tracker.feed_new_camera(mis);
    empty_tracker.display_active(out, 0, 255, 0, 255, 0, 0, "");
  }

#if ENABLE_ARUCO_TAGS
  // ArUco tracker: marker detection, downsize path, mask skipping, display.
  {
    cv::Ptr<cv::aruco::Dictionary> dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
    cv::Mat marker;
    cv::aruco::drawMarker(dict, 0, 200, marker, 1);
    cv::Mat scene(480, 640, CV_8UC1, cv::Scalar(255));
    marker.copyTo(scene(cv::Rect(220, 140, 200, 200)));
    cv::Mat mask = cv::Mat::zeros(480, 640, CV_8UC1);
    TrackAruco tracker(cams, 1000, false, TrackAruco::HISTOGRAM, true);
    CameraData msg = make_camera_msg(5.0, {scene}, {mask});
    tracker.feed_new_camera(msg);
    cv::Mat display;
    tracker.display_active(display, 0, 255, 0, 255, 0, 0, "");
    cv::Mat display2(480, 640 * 2, CV_8UC3);
    tracker.display_active(display2, 0, 255, 0, 255, 0, 0, "tags");
    auto ids = tracker.get_last_ids();
    check(!ids.empty(), "aruco feed produced camera id map");
  }
  {
    cv::Ptr<cv::aruco::Dictionary> dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
    cv::Mat marker;
    cv::aruco::drawMarker(dict, 1, 180, marker, 1);
    cv::Mat scene(480, 640, CV_8UC1, cv::Scalar(255));
    marker.copyTo(scene(cv::Rect(200, 140, 180, 180)));
    cv::Mat mask = cv::Mat::ones(480, 640, CV_8UC1) * 255;
    TrackAruco tracker(cams, 0, false, TrackAruco::NONE, false);
    CameraData msg = make_camera_msg(6.0, {scene}, {mask});
    tracker.feed_new_camera(msg);
    cv::Mat display;
    tracker.display_active(display, 0, 255, 0, 255, 0, 0, "");
  }
#endif
}

static void exercise_feature_db() {
  auto make_db = []() {
    auto db = std::make_shared<FeatureDatabase>();
    db->update_feature(1, 1.0, 0, 10, 20, 0.1f, 0.2f);
    db->update_feature(1, 2.0, 0, 11, 21, 0.11f, 0.21f);
    db->update_feature(1, 2.0, 1, 12, 22, 0.12f, 0.22f);
    db->update_feature(2, 1.5, 1, 30, 40, 0.3f, 0.4f);
    db->update_feature(3, 3.0, 0, 50, 60, 0.5f, 0.6f);
    db->get_feature(3)->to_delete = true;
    return db;
  };

  auto db = make_db();
  check(db->size() == 3, "feature db size");
  check(db->get_feature(1) != nullptr, "get_feature found");
  check(db->get_feature(99) == nullptr, "get_feature missing");
  Feature clone;
  check(db->get_feature_clone(1, clone), "get_feature_clone found");
  check(!db->get_feature_clone(99, clone), "get_feature_clone missing");
  check(db->get_oldest_timestamp() == 1.0, "oldest timestamp");
  auto empty_db = std::make_shared<FeatureDatabase>();
  check(empty_db->get_oldest_timestamp() == -1, "empty oldest timestamp");

  db = make_db();
  check(!db->features_not_containing_newer(2.0, false, false).empty(), "not containing newer");
  check(!db->features_not_containing_newer(2.5, false, true).empty(), "skip deleted newer");
  db = make_db();
  check(!db->features_not_containing_newer(2.5, true, true).empty(), "remove newer");
  db = make_db();
  check(!db->features_containing_older(2.0, false, false).empty(), "containing older");
  check(!db->features_containing_older(4.0, false, true).empty(), "skip deleted older");
  check(!db->features_containing_older(2.0, true, false).empty(), "remove older");
  db = make_db();
  check(!db->features_containing(2.0, false, false).empty(), "containing timestamp");
  check(db->features_containing(2.0, false, true).size() >= 1, "skip deleted containing");
  check(!db->features_containing(2.0, true, false).empty(), "remove containing");
  db = make_db();
  db->cleanup();
  check(db->size() == 2, "cleanup deletes flagged feature");
  db = make_db();
  db->cleanup_measurements(1.0);
  check(db->size() >= 1, "cleanup_measurements");
  db = make_db();
  db->cleanup_measurements_exact(2.0);
  check(db->size() >= 1, "cleanup_measurements_exact");

  auto other = std::make_shared<FeatureDatabase>();
  other->update_feature(1, 3.0, 0, 13, 23, 0.13f, 0.23f);
  other->update_feature(1, 4.0, 2, 14, 24, 0.14f, 0.24f);
  other->update_feature(4, 5.0, 0, 70, 80, 0.7f, 0.8f);
  db = make_db();
  db->append_new_measurements(other);
  check(db->size() == 4, "append_new_measurements");
  check(db->get_feature(1)->timestamps.at(0).size() == 3, "append existing cam");
  check(db->get_feature(1)->timestamps.find(2) != db->get_feature(1)->timestamps.end(), "append new cam");

  // Destructive get_feature.
  db = make_db();
  auto removed = db->get_feature(1, true);
  check(removed != nullptr && db->size() == 2, "get_feature remove");

  // Feature cleanup helpers on a standalone feature.
  Feature f;
  f.timestamps[0] = {1.0, 2.0, 3.0};
  f.uvs[0] = {Eigen::Vector2f::Zero(), Eigen::Vector2f::Ones(), Eigen::Vector2f::Zero()};
  f.uvs_norm[0] = {Eigen::Vector2f::Zero(), Eigen::Vector2f::Ones(), Eigen::Vector2f::Zero()};
  f.clean_old_measurements({2.0, 3.0});
  check(f.timestamps[0].size() == 2, "Feature clean_old_measurements");
  f.clean_invalid_measurements({2.0});
  check(f.timestamps[0].size() == 1, "Feature clean_invalid_measurements");
  f.clean_older_measurements(3.0);
  check(f.timestamps[0].empty(), "Feature clean_older_measurements");
}

static void exercise_feature_initializer() {
  FeatureInitializerOptions opts;
  FeatureInitializer fi(opts);
  using CP = FeatureInitializer::ClonePose;
  const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  std::unordered_map<size_t, std::unordered_map<double, CP>> clones;
  clones[0][0.0] = CP(I3, Eigen::Vector3d(0, 0, 0));
  clones[0][1.0] = CP(I3, Eigen::Vector3d(1, 0, 0));
  clones[0][2.0] = CP(I3, Eigen::Vector3d(2, 0, 0));
  clones[1][0.0] = CP(I3, Eigen::Vector3d(0.1, 0, 0));
  clones[1][1.0] = CP(I3, Eigen::Vector3d(1.1, 0, 0));

  auto make_feat = [](bool two_cams) {
    auto feat = std::make_shared<Feature>();
    feat->featid = 5;
    feat->timestamps[0] = {0.0, 1.0, 2.0};
    feat->uvs_norm[0] = {Eigen::Vector2f(0.0f, 0.0f), Eigen::Vector2f(-0.2f, 0.0f), Eigen::Vector2f(-0.4f, 0.0f)};
    feat->uvs[0] = feat->uvs_norm[0];
    if (two_cams) {
      feat->timestamps[1] = {0.0, 1.0};
      feat->uvs_norm[1] = {Eigen::Vector2f(0.02f, 0.0f), Eigen::Vector2f(-0.18f, 0.0f)};
      feat->uvs[1] = feat->uvs_norm[1];
    }
    return feat;
  };

  auto f1 = make_feat(true);
  bool ok = fi.single_triangulation(f1, clones);
  check(ok, "single_triangulation success");
  check(fi.single_gaussnewton(f1, clones), "single_gaussnewton success");

  auto f2 = make_feat(false);
  check(fi.single_triangulation_1d(f2, clones), "single_triangulation_1d success");

  auto f3 = make_feat(false);
  FeatureInitializerOptions tight = opts;
  tight.max_cond_number = 1e-12;
  FeatureInitializer fi_fail(tight);
  fi_fail.single_triangulation(f3, clones);
  tight.max_dist = 0.001;
  FeatureInitializer fi_fail2(tight);
  fi_fail2.single_triangulation(f3, clones);
  tight.min_dist = 1000.0;
  FeatureInitializer fi_fail3(tight);
  fi_fail3.single_triangulation_1d(f3, clones);

  // Degenerate baseline: identical camera poses.
  std::unordered_map<size_t, std::unordered_map<double, CP>> same;
  same[0][0.0] = CP(I3, Eigen::Vector3d::Zero());
  same[0][1.0] = CP(I3, Eigen::Vector3d::Zero());
  auto f4 = make_feat(false);
  f4->timestamps[0] = {0.0, 1.0};
  f4->uvs_norm[0] = {Eigen::Vector2f(0.0f, 0.0f), Eigen::Vector2f(0.0f, 0.0f)};
  f4->uvs[0] = f4->uvs_norm[0];
  fi.single_triangulation(f4, same);
  fi.single_triangulation_1d(f4, same);
}

static void exercise_cameras_and_cpi() {
  for (int equi = 0; equi < 2; ++equi) {
    auto cam = make_cam(640, 480, equi != 0);
    Eigen::Vector2f raw(320.0f + 10.0f, 240.0f - 5.0f);
    Eigen::Vector2f norm = cam->undistort_f(raw);
    Eigen::Vector2d raw_d = raw.cast<double>();
    Eigen::Vector2d norm_d = cam->undistort_d(raw_d);
    check(cam->w() == 640 && cam->h() == 480, "camera dimensions");
    check(cam->get_value().size() == 8, "camera calibration size");
    cv::Point2f raw_cv(320.0f + 10.0f, 240.0f - 5.0f);
    cv::Point2f norm_cv = cam->undistort_cv(raw_cv);
    Eigen::Vector2f raw2 = cam->distort_f(norm);
    Eigen::Vector2d raw2_d = cam->distort_d(norm_d);
    cv::Point2f raw2_cv = cam->distort_cv(norm_cv);
    (void)raw2;
    (void)raw2_d;
    (void)raw2_cv;
    Eigen::MatrixXd H_dz_dzn, H_dz_dzeta;
    cam->compute_distort_jacobian(norm_d, H_dz_dzn, H_dz_dzeta);
    // small-radius branch for equidistant inverse distortion
    Eigen::Vector2f tiny(0.0f, 0.0f);
    cam->distort_f(tiny);
  }

  for (int avg = 0; avg < 2; ++avg) {
    CpiV1 v1(0.01, 0.001, 0.1, 0.01, avg != 0);
    CpiV2 v2(0.01, 0.001, 0.1, 0.01, avg != 0);
    Eigen::Matrix<double, 3, 1> bw = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 3, 1> ba = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 4, 1> qk = Eigen::Vector4d(0, 0, 0, 1);
    Eigen::Matrix<double, 3, 1> grav(0, 0, 9.81);
    v1.setLinearizationPoints(bw, ba, qk, grav);
    v2.setLinearizationPoints(bw, ba, qk, grav);
    Eigen::Matrix<double, 3, 1> w0(0.01, -0.02, 0.03), a0(0.1, 0.2, 9.9), w1(0.02, -0.01, 0.04), a1(0.2, 0.1, 9.8);
    v1.feed_IMU(0.0, 0.005, w0, a0, w1, a1);
    v2.feed_IMU(0.0, 0.005, w0, a0, w1, a1);
    v2.state_transition_jacobians = false;
    v2.feed_IMU(0.005, 0.010, w1, a1, w0, a0);
    v1.feed_IMU(0.005, 0.010, w1, a1, w0, a0);
    // Zero-dt and small-angle branches.
    Eigen::Matrix<double, 3, 1> w_small(0.001, 0.002, 0.003);
    v1.feed_IMU(0.010, 0.010, w_small, a0, w_small, a1);
    v2.feed_IMU(0.010, 0.010, w_small, a0, w_small, a1);
    v1.feed_IMU(0.010, 0.015, w_small, a0, w_small, a1);
    v2.state_transition_jacobians = true;
    v2.feed_IMU(0.010, 0.015, w_small, a0, w_small, a1);
  }
}

static void exercise_landmarks_and_quaternions() {
  std::vector<LandmarkRepresentation::Representation> reps = {
      LandmarkRepresentation::GLOBAL_3D,
      LandmarkRepresentation::GLOBAL_FULL_INVERSE_DEPTH,
      LandmarkRepresentation::ANCHORED_3D,
      LandmarkRepresentation::ANCHORED_FULL_INVERSE_DEPTH,
      LandmarkRepresentation::ANCHORED_MSCKF_INVERSE_DEPTH,
      LandmarkRepresentation::ANCHORED_INVERSE_DEPTH_SINGLE,
      LandmarkRepresentation::UNKNOWN};
  for (auto rep : reps) {
    std::string name = LandmarkRepresentation::as_string(rep);
    auto parsed = LandmarkRepresentation::from_string(name);
    (void)parsed;
    LandmarkRepresentation::is_relative_representation(rep);
    if (rep == LandmarkRepresentation::UNKNOWN)
      continue;
    int dim = (rep == LandmarkRepresentation::ANCHORED_INVERSE_DEPTH_SINGLE) ? 1 : 3;
    auto lm = std::make_shared<Landmark>(dim);
    lm->_feat_representation = rep;
    lm->_featid = 12;
    lm->uv_norm_zero = Eigen::Vector3d(0.1, 0.2, 1.0).normalized();
    lm->uv_norm_zero_fej = lm->uv_norm_zero;
    Eigen::Vector3d p(1.0, 2.0, 5.0);
    lm->set_from_xyz(p, false);
    lm->set_from_xyz(p, true);
    Eigen::Vector3d xyz = lm->get_xyz(false);
    Eigen::Vector3d xyz_fej = lm->get_xyz(true);
    (void)xyz;
    (void)xyz_fej;
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(dim);
    lm->update(dx);
    if (rep == LandmarkRepresentation::ANCHORED_INVERSE_DEPTH_SINGLE) {
      Landmark bad(1);
      bad._feat_representation = rep;
      bad.set_value(Eigen::VectorXd::Zero(1));
      (void)bad.get_xyz(false);
    }
  }

  Eigen::Matrix<double, 3, 1> w(0.1, -0.2, 0.05);
  Eigen::Matrix<double, 3, 1> zero = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R = exp_so3(w);
  Eigen::Matrix<double, 4, 1> q = rot_2_quat(R);
  quat_2_Rot(q);
  quat_multiply(q, q);
  Inv(q);
  quatnorm(Eigen::Vector4d(1, 2, 3, 4));
  log_so3(R);
  vee(skew_x(w));
  Jl_so3(w);
  Jr_so3(w);
  exp_so3(zero);
  log_so3(Eigen::Matrix3d::Identity());
  log_so3(rot_z(M_PI));
  exp_so3(Eigen::Vector3d(1e-12, 0, 0));
  Jl_so3(Eigen::Vector3d::Zero());
  Jr_so3(Eigen::Vector3d::Zero());
  Eigen::Matrix<double, 6, 1> se3;
  se3 << w, Eigen::Vector3d(1, 2, 3);
  auto T = exp_se3(se3);
  log_se3(T);
  hat_se3(se3);
  Inv_se3(T);
  Omega(w);
  rot2rpy(R);
  rot_x(0.1);
  rot_y(-0.2);
  rot_z(0.3);
}

static void exercise_static_and_inertial_initializer() {
  InertialInitializerOptions opts;
  opts.init_window_time = 2.0;
  opts.init_imu_thresh = 1.0;
  opts.init_max_disparity = 0.0;
  opts.init_dyn_use = false;
  opts.gravity_mag = 9.81;
  opts.calib_camimu_dt = 0.0;

  auto imu_data = std::make_shared<std::vector<ov_core::ImuData>>();
  for (int i = 0; i <= 200; ++i) {
    ov_core::ImuData d;
    d.timestamp = 10.0 + 0.01 * i;
    d.wm = Eigen::Vector3d::Zero();
    d.am << 0.0, 0.0, 9.81;
    imu_data->push_back(d);
  }
  auto db = std::make_shared<FeatureDatabase>();

  // StaticInitializer early exits and successful static initialization.
  {
    auto empty = std::make_shared<std::vector<ov_core::ImuData>>();
    StaticInitializer si(opts, db, empty);
    double ts = -1;
    Eigen::MatrixXd cov;
    std::vector<std::shared_ptr<Type>> order;
    auto t_imu = std::make_shared<IMU>();
    check(!si.initialize(ts, cov, order, t_imu, false), "static empty imu rejected");
  }
  {
    auto short_data = std::make_shared<std::vector<ov_core::ImuData>>(imu_data->begin(), imu_data->begin() + 5);
    StaticInitializer si(opts, db, short_data);
    double ts = -1;
    Eigen::MatrixXd cov;
    std::vector<std::shared_ptr<Type>> order;
    auto t_imu = std::make_shared<IMU>();
    check(!si.initialize(ts, cov, order, t_imu, false), "static short window rejected");
  }
  {
    StaticInitializer si(opts, db, imu_data);
    double ts = -1;
    Eigen::MatrixXd cov;
    std::vector<std::shared_ptr<Type>> order;
    auto t_imu = std::make_shared<IMU>();
    check(si.initialize(ts, cov, order, t_imu, false), "static initializer succeeds");
    check(order.size() == 1 && cov.rows() == 15, "static initializer output");
  }
  {
    // wait_for_jerk branch: zero excitation returns false.
    StaticInitializer si(opts, db, imu_data);
    double ts = -1;
    Eigen::MatrixXd cov;
    std::vector<std::shared_ptr<Type>> order;
    auto t_imu = std::make_shared<IMU>();
    check(!si.initialize(ts, cov, order, t_imu, true), "static wait_for_jerk rejects still data");
  }

  // InertialInitializer static path.
  {
    auto ini = std::make_shared<InertialInitializer>(opts, db);
    for (const auto &d : *imu_data)
      ini->feed_imu(d, -1);
    double ts = -1;
    Eigen::MatrixXd cov;
    std::vector<std::shared_ptr<Type>> order;
    auto t_imu = std::make_shared<IMU>();
    check(ini->initialize(ts, cov, order, t_imu, false), "inertial initializer static path");
    ini->feed_imu(imu_data->front(), 11.0); // trims old IMU data
    auto t_imu2 = std::make_shared<IMU>();
    double ts2 = -1;
    Eigen::MatrixXd cov2;
    std::vector<std::shared_ptr<Type>> order2;
    ini->initialize(ts2, cov2, order2, t_imu2, false);
  }

  // Empty database triggers the disparity/no-feature early return.
  {
    InertialInitializerOptions disp_opts = opts;
    disp_opts.init_max_disparity = 1.5;
    auto empty_db = std::make_shared<FeatureDatabase>();
    auto ini = std::make_shared<InertialInitializer>(disp_opts, empty_db);
    for (const auto &d : *imu_data)
      ini->feed_imu(d, -1);
    double ts = -1;
    Eigen::MatrixXd cov;
    std::vector<std::shared_ptr<Type>> order;
    auto t_imu = std::make_shared<IMU>();
    check(!ini->initialize(ts, cov, order, t_imu, false), "inertial initializer no-feature disparity path");
  }
}

static void exercise_state_and_zupt() {
  StateOptions sopts;
  sopts.num_cameras = 2;
  sopts.do_calib_imu_intrinsics = true;
  sopts.do_calib_imu_g_sensitivity = true;
  sopts.do_calib_camera_timeoffset = true;
  sopts.do_calib_camera_pose = true;
  sopts.do_calib_camera_intrinsics = true;
  sopts.max_clone_size = 2;
  auto state = std::make_shared<State>(sopts);
  for (int i = 0; i < sopts.num_cameras; ++i) {
    state->_cam_intrinsics_cameras[i] = make_cam(640, 480, false);
  }
  state->_timestamp = 1.0;
  Eigen::Matrix<double, 16, 1> imu_state = Eigen::Matrix<double, 16, 1>::Zero();
  imu_state(3) = 1.0;
  state->_imu->set_value(imu_state);
  state->_imu->set_fej(imu_state);
  check(state->imu_intrinsic_size() > 0, "state intrinsic size");
  StateHelper::get_full_covariance(state);
  StateHelper::get_marginal_covariance(state, {state->_imu});
  Eigen::MatrixXd cov0 = Eigen::MatrixXd::Identity(state->_imu->size(), state->_imu->size()) * 1e-4;
  StateHelper::set_initial_covariance(state, cov0, {state->_imu});
  int imu_sz = state->_imu->size();
  StateHelper::EKFPropagation(state, {state->_imu}, {state->_imu}, Eigen::MatrixXd::Identity(imu_sz, imu_sz),
                              Eigen::MatrixXd::Zero(imu_sz, imu_sz));
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, imu_sz);
  H(0, 0) = 1.0;
  Eigen::VectorXd res = Eigen::VectorXd::Zero(1);
  StateHelper::EKFUpdate(state, {state->_imu}, H, res, Eigen::MatrixXd::Identity(1, 1));
  StateHelper::augment_clone(state, Eigen::Vector3d::Zero());
  state->_timestamp = 1.1;
  StateHelper::augment_clone(state, Eigen::Vector3d(0.01, 0.02, 0.03));
  state->_timestamp = 1.2;
  StateHelper::augment_clone(state, Eigen::Vector3d::Zero());
  StateHelper::marginalize_old_clone(state);
  StateHelper::marginalize_slam(state);
  // Initialize a new 1D variable through the invertible initialization path.
  auto new_var = std::make_shared<Vec>(1);
  Eigen::MatrixXd H_R = Eigen::MatrixXd::Zero(1, imu_sz);
  Eigen::MatrixXd H_L = Eigen::MatrixXd::Identity(1, 1);
  Eigen::MatrixXd R = Eigen::MatrixXd::Identity(1, 1);
  Eigen::VectorXd res_init = Eigen::VectorXd::Zero(1);
  StateHelper::initialize_invertible(state, new_var, {state->_imu}, H_R, H_L, R, res_init);

  // UpdaterZeroVelocity: empty, same timestamp, and normal update attempts.
  NoiseManager noises;
  noises.sigma_w = 0.01;
  noises.sigma_wb = 0.0001;
  noises.sigma_a = 0.1;
  noises.sigma_ab = 0.001;
  UpdaterOptions uopt;
  uopt.chi2_multipler = 1.0;
  auto db = std::make_shared<FeatureDatabase>();
  auto prop = std::make_shared<Propagator>(noises, 9.81);
  UpdaterZeroVelocity zupt_empty(uopt, noises, db, prop, 9.81, 100.0, 1.0, 100.0);
  StateOptions default_opts;
  auto state_empty = std::make_shared<State>(default_opts);
  state_empty->_timestamp = 0.0;
  Eigen::Matrix<double, 16, 1> st0 = Eigen::Matrix<double, 16, 1>::Zero();
  st0(3) = 1.0;
  state_empty->_imu->set_value(st0);
  state_empty->_imu->set_fej(st0);
  check(!zupt_empty.try_update(state_empty, 0.1), "zupt empty imu rejected");

  UpdaterZeroVelocity zupt(uopt, noises, db, prop, 9.81, 100.0, 1.0, 100.0);
  auto state_z = std::make_shared<State>(default_opts);
  state_z->_timestamp = 0.0;
  state_z->_imu->set_value(st0);
  state_z->_imu->set_fej(st0);
  for (int i = 0; i <= 200; ++i) {
    ov_core::ImuData d;
    d.timestamp = 0.005 * i;
    d.wm = Eigen::Vector3d::Zero();
    d.am << 0.0, 0.0, 9.81;
    zupt.feed_imu(d, -1);
  }
  zupt.try_update(state_z, 0.0); // same timestamp
  zupt.try_update(state_z, 0.05); // normal update path
  zupt.clean_old_imu_measurements(0.2);
}

static void exercise_print_levels() {
  Printer::setPrintLevel("ALL");
  Printer::setPrintLevel("DEBUG");
  PRINT_ALL("all %d\n", 1);
  PRINT_DEBUG("debug %d\n", 2);
  PRINT_INFO("info %d\n", 3);
  PRINT_WARNING("warning %d\n", 4);
  PRINT_ERROR("error %d\n", 5);
  Printer::setPrintLevel("INFO");
  PRINT_ALL("suppressed all\n");
  Printer::setPrintLevel("WARNING");
  PRINT_INFO("suppressed info\n");
  Printer::setPrintLevel("ERROR");
  PRINT_WARNING("suppressed warning\n");
  Printer::setPrintLevel("SILENT");
  PRINT_ERROR("suppressed error\n");
  Printer::setPrintLevel(Printer::PrintLevel::DEBUG);
  Printer::debugPrint(Printer::PrintLevel::ALL, "a/very/long/directory/structure/that_exceeds_the_limit/test_name.cpp", "99", "long path %d\n", 6);
  Printer::debugPrint(Printer::PrintLevel::DEBUG, "short.cpp", "100", "short path %d\n", 7);
  Printer::setPrintLevel("WARNING");
}

static void exercise_vio_and_visualizer(const std::string &config_path) {
  auto parser = std::make_shared<ov_core::YamlParser>(config_path);
  rclcpp::NodeOptions options;
  options.allow_undeclared_parameters(true);
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<rclcpp::Node>("ov_coverage_node", options);
  node->declare_parameter<std::string>("camera_info_path", "/tmp/ov_cov_camera_info.yaml");
  node->declare_parameter<bool>("save_total_state", true);
  node->declare_parameter<std::string>("filepath_est", "/tmp/ov_cov_state_est.txt");
  node->declare_parameter<std::string>("filepath_std", "/tmp/ov_cov_state_std.txt");
  node->declare_parameter<std::string>("filepath_gt", "/tmp/ov_cov_state_gt.txt");
  node->declare_parameter<std::string>("path_gt", "/tmp/ov_cov_gt.csv");
  node->declare_parameter<bool>("publish_global_to_imu_tf", true);
  node->declare_parameter<bool>("publish_calibration_tf", true);
  parser->set_node(node);

  {
    std::ofstream gt("/tmp/ov_cov_gt.csv");
    gt << "timestamp,px,py,pz,qw,qx,qy,qz,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n";
    gt << "10000000000,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0\n";
  }

  VioManagerOptions params;
  params.print_and_load(parser);
  auto sys = std::make_shared<VioManager>(params);
  Eigen::Matrix<double, 17, 1> gt_state;
  gt_state.setZero();
  gt_state(0) = 10.0;
  gt_state(4) = 1.0;
  gt_state(7) = 1.0;
  sys->initialize_with_gt(gt_state);
  check(sys->initialized(), "VioManager initialized");
  sys->initialized_time();
  sys->get_params();
  double active_t = -1;
  cv::Mat active_img;
  std::unordered_map<size_t, Eigen::Vector3d> active_pos, active_uvd;
  sys->get_active_image(active_t, active_img);
  sys->get_active_tracks(active_t, active_pos, active_uvd);
  sys->get_historical_viz_image();
  sys->get_features_SLAM();
  sys->get_features_ARUCO();
  sys->get_good_features_MSCKF();

  auto viz = std::make_shared<ROS2Visualizer>(node, sys, nullptr);
  viz->setup_subscribers(parser);

  // Add subscriptions and SLAM landmarks to exercise publish paths.
  auto sub_node = std::make_shared<rclcpp::Node>("ov_cov_subscribers");
  auto sub_pc = sub_node->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/points_msckf", 10, [](const sensor_msgs::msg::PointCloud2::SharedPtr) {});
  auto sub_loop = sub_node->create_subscription<sensor_msgs::msg::PointCloud>(
      "/loop_feats", 10, [](const sensor_msgs::msg::PointCloud::SharedPtr) {});
  auto sub_loop_pose = sub_node->create_subscription<nav_msgs::msg::Odometry>(
      "/loop_pose", 10, [](const nav_msgs::msg::Odometry::SharedPtr) {});
  auto sub_loop_intr = sub_node->create_subscription<sensor_msgs::msg::CameraInfo>(
      "/loop_intrinsics", 10, [](const sensor_msgs::msg::CameraInfo::SharedPtr) {});
  image_transport::ImageTransport sub_transport(sub_node);
  std::function<void(const sensor_msgs::msg::Image::ConstSharedPtr &)> img_cb =
      [](const sensor_msgs::msg::Image::ConstSharedPtr &) {};
  auto sub_tracks = sub_transport.subscribe("/trackhist", 10, img_cb);
  auto sub_depth = sub_transport.subscribe("/loop_depth", 10, img_cb);
  (void)sub_pc;
  (void)sub_loop;
  (void)sub_loop_pose;
  (void)sub_loop_intr;
  (void)sub_tracks;
  (void)sub_depth;
  rclcpp::sleep_for(std::chrono::milliseconds(500));

  auto state = sys->get_state();
  auto pose_clone = std::make_shared<PoseJPL>();
  Eigen::Matrix<double, 7, 1> clone_val;
  clone_val << 0, 0, 0, 1, 0, 0, 1;
  pose_clone->set_value(clone_val);
  pose_clone->set_fej(clone_val);
  state->_clones_IMU[10.0] = pose_clone;
  auto lm_global = std::make_shared<Landmark>(3);
  lm_global->_featid = 1000;
  lm_global->_feat_representation = LandmarkRepresentation::GLOBAL_3D;
  lm_global->set_from_xyz(Eigen::Vector3d(1, 2, 5), false);
  state->_features_SLAM[1000] = lm_global;
  auto lm_rel = std::make_shared<Landmark>(3);
  lm_rel->_featid = 5000;
  lm_rel->_feat_representation = LandmarkRepresentation::ANCHORED_3D;
  lm_rel->_anchor_cam_id = 0;
  lm_rel->_anchor_clone_timestamp = 10.0;
  lm_rel->set_from_xyz(Eigen::Vector3d(0.5, 0.2, 4), false);
  state->_features_SLAM[5000] = lm_rel;
  auto lm_aruco = std::make_shared<Landmark>(3);
  lm_aruco->_featid = 1;
  lm_aruco->_feat_representation = LandmarkRepresentation::GLOBAL_3D;
  lm_aruco->set_from_xyz(Eigen::Vector3d(1, 1, 2), false);
  state->_features_SLAM[1] = lm_aruco;
  auto lm_aruco_rel = std::make_shared<Landmark>(3);
  lm_aruco_rel->_featid = 2;
  lm_aruco_rel->_feat_representation = LandmarkRepresentation::ANCHORED_3D;
  lm_aruco_rel->_anchor_cam_id = 0;
  lm_aruco_rel->_anchor_clone_timestamp = 10.0;
  lm_aruco_rel->set_from_xyz(Eigen::Vector3d(0.2, 0.3, 2.5), false);
  state->_features_SLAM[2] = lm_aruco_rel;
  sys->get_features_SLAM();
  sys->get_features_ARUCO();

  // Exercise core visualization methods (single-threaded publishers in config).
  viz->visualize();
  viz->visualize_odometry(10.0);
  viz->visualize_odometry(11.0);

  sensor_msgs::msg::Imu::SharedPtr imu = std::make_shared<sensor_msgs::msg::Imu>();
  imu->header.frame_id = "imu";
  imu->linear_acceleration.x = 0.0;
  imu->linear_acceleration.y = 0.0;
  imu->linear_acceleration.z = 9.81;
  imu->header.stamp.sec = 10;
  imu->header.stamp.nanosec = 100000000;
  viz->callback_inertial(imu);
  imu->header.stamp.nanosec = 200000000;
  viz->callback_inertial(imu);

  auto make_img = [](int sec, int nsec) {
    cv::Mat img = make_scene(640, 480, 2, 1, 99);
    std_msgs::msg::Header header;
    header.frame_id = "cam0";
    header.stamp.sec = sec;
    header.stamp.nanosec = nsec;
    return cv_bridge::CvImage(header, "mono8", img).toImageMsg();
  };
  sensor_msgs::msg::Image::SharedPtr img0 = make_img(10, 300000000);
  sensor_msgs::msg::Image::SharedPtr img1 = make_img(10, 450000000);
  viz->callback_monocular(img0, 0);
  viz->callback_stereo(img1, img1, 0, 1);
  state->_timestamp = 10.6;
  viz->visualize();
  viz->visualize_final();

  // Direct helper coverage with non-empty feature clouds and transforms.
  std::vector<Eigen::Vector3d> points = {Eigen::Vector3d(1, 2, 3), Eigen::Vector3d(-1, -2, -3)};
  ROSVisualizerHelper::get_ros_pointcloud(node, points);
  auto pose = std::make_shared<PoseJPL>();
  pose->set_value(clone_val);
  ROSVisualizerHelper::get_stamped_transform_from_pose(node, pose, false);
  ROSVisualizerHelper::get_stamped_transform_from_pose(node, pose, true);
  ROSVisualizerHelper::get_time_from_seconds(12.5);

  // Alternate VioManager configuration: descriptor tracker, ArUco, ZUPT and timing file.
  VioManagerOptions params2 = params;
  params2.use_klt = false;
  params2.use_aruco = true;
  params2.try_zupt = true;
  params2.downsample_cameras = true;
  params2.record_timing_information = true;
  params2.record_timing_filepath = "/tmp/ov_cov_timing.txt";
  auto sys2 = std::make_shared<VioManager>(params2);
  sys2->initialize_with_gt(gt_state);
  for (int i = 0; i <= 90; ++i) {
    ov_core::ImuData imu_data;
    imu_data.timestamp = 10.0 + 0.0025 * i;
    imu_data.wm = Eigen::Vector3d::Zero();
    imu_data.am << 0.0, 0.0, 9.81;
    sys2->feed_measurement_imu(imu_data);
  }
  cv::Mat cam_img = make_scene(640, 480, 0, 0, 124);
  cv::Mat cam_mask = cv::Mat::zeros(480, 640, CV_8UC1);
  CameraData cam_msg = make_camera_msg(10.2, {cam_img, cam_img}, {cam_mask, cam_mask});
  sys2->feed_measurement_camera(cam_msg);
  sys2->get_historical_viz_image();
  sys2->get_features_SLAM();
  sys2->get_features_ARUCO();
  sys2->get_good_features_MSCKF();

  // Uninitialized VioManager: static initialization through the normal camera path.
  {
    VioManagerOptions params3 = params;
    params3.try_zupt = true;
    params3.use_aruco = true;
    params3.init_options.init_max_disparity = 0.0;
    auto sys3 = std::make_shared<VioManager>(params3);
    for (int i = 0; i <= 220; ++i) {
      ov_core::ImuData imu_data;
      imu_data.timestamp = 100.0 + 0.01 * i;
      imu_data.wm = Eigen::Vector3d::Zero();
      imu_data.am << 0.0, 0.0, 9.81;
      sys3->feed_measurement_imu(imu_data);
    }
    cv::Mat img = make_scene(640, 480, 0, 0, 123);
    cv::Mat mask = cv::Mat::zeros(480, 640, CV_8UC1);
    CameraData msg = make_camera_msg(102.0, {img, img}, {mask, mask});
    sys3->feed_measurement_camera(msg);
    msg.timestamp = 102.1;
    sys3->feed_measurement_camera(msg);
    check(sys3->initialized(), "uninitialized VioManager static init succeeded");
    sys3->get_historical_viz_image();
    sys3->get_features_SLAM();
    sys3->get_features_ARUCO();
    sys3->get_good_features_MSCKF();
  }

  viz.reset();
}

int main(int argc, char **argv) {
  ov_core::Printer::setPrintLevel("WARNING");
  exercise_print_levels();
  exercise_trackers();
  exercise_feature_db();
  exercise_feature_initializer();
  exercise_cameras_and_cpi();
  exercise_landmarks_and_quaternions();
  exercise_static_and_inertial_initializer();
  exercise_state_and_zupt();
  if (argc > 1) {
    rclcpp::init(argc, argv);
    exercise_vio_and_visualizer(argv[1]);
    rclcpp::shutdown();
  } else {
    std::cerr << "Missing OpenVINS config path; skipping VioManager/visualizer coverage" << std::endl;
    return 3;
  }
  std::cout << "OpenVINS flight-core coverage harness passed (" << g_checks << " checks)" << std::endl;
  return 0;
}
