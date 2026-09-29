/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include <fstream>
#include <memory>
#include <opencv2/opencv.hpp>

#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "cam/CamEqui.h"
#include "cam/CamRadtan.h"
#include "utils/dataset_reader.h"

#if ROS_AVAILABLE == 1
#include "ros/ROS1Visualizer.h"
#include <ros/ros.h>
#elif ROS_AVAILABLE == 2
#include "ros/ROS2Visualizer.h"
#include <rclcpp/rclcpp.hpp>
#endif

static bool load_camera_info(const std::string &path, ov_msckf::VioManagerOptions &params) {
  if (path.empty()) {
    return true;
  }
  if (!std::ifstream(path).good()) {
    PRINT_WARNING("camera_info_path does not exist, using estimator config: %s\n", path.c_str());
    return true;
  }
  cv::FileStorage file(path, cv::FileStorage::READ);
  if (!file.isOpened()) {
    PRINT_ERROR("unable to open camera_info_path: %s\n", path.c_str());
    return false;
  }
  int width = 0, height = 0;
  std::string distortion_model;
  file["image_width"] >> width;
  file["image_height"] >> height;
  file["distortion_model"] >> distortion_model;
  std::vector<double> k, d;
  file["camera_matrix"]["data"] >> k;
  file["distortion_coefficients"]["data"] >> d;
  if (width <= 0 || height <= 0 || k.size() != 9 || d.size() < 4 || params.camera_intrinsics.count(0) == 0) {
    PRINT_ERROR("invalid cam0 CameraInfo YAML: %s\n", path.c_str());
    return false;
  }
  if (distortion_model == "plumb_bob") {
    params.camera_intrinsics[0] = std::make_shared<ov_core::CamRadtan>(width, height);
  } else if (distortion_model == "equidistant") {
    params.camera_intrinsics[0] = std::make_shared<ov_core::CamEqui>(width, height);
  } else {
    PRINT_ERROR("unsupported cam0 distortion_model '%s' in %s\n", distortion_model.c_str(), path.c_str());
    return false;
  }
  Eigen::VectorXd values = Eigen::VectorXd::Zero(8);
  values(0) = k[0];
  values(1) = k[4];
  values(2) = k[2];
  values(3) = k[5];
  for (int i = 0; i < 4; ++i)
    values(4 + i) = d[i];
  params.camera_intrinsics.at(0)->set_value(values);
  PRINT_INFO("loaded cam0 intrinsics from %s\n", path.c_str());
  return true;
}

using namespace ov_msckf;

std::shared_ptr<VioManager> sys;
#if ROS_AVAILABLE == 1
std::shared_ptr<ROS1Visualizer> viz;
#elif ROS_AVAILABLE == 2
std::shared_ptr<ROS2Visualizer> viz;
#endif

// Main function
int main(int argc, char **argv) {

  // Ensure we have a path, if the user passes it then we should use it
  std::string config_path = "unset_path_to_config.yaml";
  std::string camera_info_path = "/userdata/config/camera_info_cam0_1920x1080.yaml";
  if (argc > 1) {
    config_path = argv[1];
  }

#if ROS_AVAILABLE == 1
  // Launch our ros node
  ros::init(argc, argv, "run_subscribe_msckf");
  auto nh = std::make_shared<ros::NodeHandle>("~");
  nh->param<std::string>("config_path", config_path, config_path);
  nh->param<std::string>("camera_info_path", camera_info_path, camera_info_path);
#elif ROS_AVAILABLE == 2
  // Launch our ros node
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions options;
  options.allow_undeclared_parameters(true);
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<rclcpp::Node>("run_subscribe_msckf", options);
  if (!node->has_parameter("camera_info_path"))
    node->declare_parameter<std::string>("camera_info_path", camera_info_path);
  node->get_parameter<std::string>("config_path", config_path);
  node->get_parameter<std::string>("camera_info_path", camera_info_path);
#endif

  // Load the config
  auto parser = std::make_shared<ov_core::YamlParser>(config_path);
#if ROS_AVAILABLE == 1
  parser->set_node_handler(nh);
#elif ROS_AVAILABLE == 2
  parser->set_node(node);
#endif

  // Verbosity
  std::string verbosity = "DEBUG";
  parser->parse_config("verbosity", verbosity);
  ov_core::Printer::setPrintLevel(verbosity);

  // Create our VIO system
  VioManagerOptions params;
  params.print_and_load(parser);
  if (!load_camera_info(camera_info_path, params))
    return EXIT_FAILURE;
  sys = std::make_shared<VioManager>(params);
#if ROS_AVAILABLE == 1
  viz = std::make_shared<ROS1Visualizer>(nh, sys);
  viz->setup_subscribers(parser);
#elif ROS_AVAILABLE == 2
  viz = std::make_shared<ROS2Visualizer>(node, sys);
  viz->setup_subscribers(parser);
#endif

  // Ensure we read in all parameters required
  if (!parser->successful()) {
    PRINT_ERROR(RED "unable to parse all parameters, please fix\n" RESET);
    std::exit(EXIT_FAILURE);
  }

  // Spin off to ROS
  PRINT_DEBUG("done...spinning to ros\n");
#if ROS_AVAILABLE == 1
  // ros::spin();
  ros::AsyncSpinner spinner(0);
  spinner.start();
  ros::waitForShutdown();
#elif ROS_AVAILABLE == 2
  // The ROS2 visualizer already serializes the camera queue when
  // multi_threading_subs=false. Use the matching executor here as well so an
  // IMU callback cannot race an image callback while OpenVINS propagates and
  // updates the same state. This is important for the SIL input stream, where
  // both topics use Gazebo simulation timestamps.
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
#endif

  // Final visualization
  viz->visualize_final();
#if ROS_AVAILABLE == 1
  ros::shutdown();
#elif ROS_AVAILABLE == 2
  rclcpp::shutdown();
#endif

  // Done!
  return EXIT_SUCCESS;
}
