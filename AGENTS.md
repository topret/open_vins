# OpenVINS — Visual-Inertial Navigation

Open-source visual-inertial state estimation library. Monorepo with 5 ROS2-buildable modules.

## STRUCTURE

```
open_vins/
├── ov_msckf/        # MSCKF VIO pipeline (core estimator)
│   └── src/         # run_subscribe_msckf.cpp (main), core/, update/, state/, sim/
├── ov_core/         # Shared types, filters, features, utilities
│   └── src/         # state/, feat/, filters/, sim/, utils/
├── ov_init/         # Visual-inertial initialization
│   └── src/         # initialization, calibration
├── ov_eval/         # Evaluation tools (ATE, RPE, metrics)
│   └── src/         # alignment, metrics, plotting
├── ov_data/         # Static data (calibration, configs, vocab)
├── config/          # Dataset-specific configs (euroc, kaist, rpng_*, etc.)
├── docs/            # Sphinx/mkdocs documentation source
└── Dockerfile_ros2_*  # Docker builds for various Ubuntu/ROS versions
```

## WHERE TO LOOK

| Task | Location | Notes |
|------|----------|-------|
| Main VIO pipeline | `ov_msckf/src/run_subscribe_msckf.cpp` | ROS2 subscriber entry |
| State propagation | `ov_msckf/src/update/` | EKF predict/update |
| Feature tracking | `ov_core/src/feat/` | Feature detectors/trackers |
| State definition | `ov_core/src/state/` | State helper, JPL quaternion |
| MSCKF update | `ov_msckf/src/update/` | Null-space MSCKF, ESKF |
| ZUPT update | `ov_msckf/src/update/` | Zero-velocity updates |
| Configuration | `config/rpng_sim/` | Example config for sim |
| Evaluation | `ov_eval/src/` | Trajectory alignment, error metrics |

## CONVENTIONS

- **Build**: CMake-based; supports both ROS1 and ROS2. Detects via `find_package(ament_cmake)` vs `find_package(catkin)`
- **C++ standard**: C++14 (`CMAKE_CXX_STANDARD 14`)
- **Dependencies**: Eigen3, OpenCV (3 or 4), Boost, Ceres Solver
- **Config format**: ROS2 YAML parameter files; loaded at launch
- **Dual ROS support**: `cmake/ROS1.cmake` and `cmake/ROS2.cmake` are conditionally included
- **ArUco tags**: Optional, controlled by `ENABLE_ARUCO_TAGS` CMake option

## ANTI-PATTERNS

- Do NOT mix ROS1 and ROS2 builds in the same workspace
- Do NOT modify `ov_data/` files at runtime (static calibration data)
- Do NOT use OpenCV 4 API without checking `#if` guards (must support OpenCV 3)
- Do NOT hardcode dataset paths — use config YAML files

## NOTES

- Eigen3 is required for all modules; quaternion convention is JPL (not Hamilton)
- The `ov_msckf/src/run_subscribe_msckf.cpp` is the primary ROS2 entry point
- Config files under `config/` are dataset-specific; copy and modify for new setups
- Evaluation tools (`ov_eval`) can work standalone without ROS
- Docker files provided for reproducible builds across Ubuntu 18.04–22.04
