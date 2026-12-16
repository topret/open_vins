#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cam/CamRadtan.h"
#include "cpi/CpiV2.h"
#include "feat/FeatureDatabase.h"
#include "feat/Feature.h"
#include "track/TrackSIM.h"
#include "types/JPLQuat.h"

namespace
{

std::shared_ptr<ov_core::CamRadtan> makeCamera()
{
  auto cam = std::make_shared<ov_core::CamRadtan>(640, 480);
  Eigen::MatrixXd calib(8, 1);
  calib << 460.0, 458.0, 320.0, 240.0, 0.12, -0.06, 0.0015, 0.0008;
  cam->set_value(calib);
  return cam;
}

}  // namespace

TEST(OvCoreContract, CameraDistortUndistortRoundTripAndJacobian)
{
  auto cam = makeCamera();
  const Eigen::Vector2d normalized(0.25, -0.15);
  const Eigen::Vector2d distorted = cam->distort_d(normalized);
  const Eigen::Vector2d recovered = cam->undistort_d(distorted);
  EXPECT_TRUE(distorted.allFinite());
  EXPECT_NEAR(recovered.x(), normalized.x(), 1e-4);
  EXPECT_NEAR(recovered.y(), normalized.y(), 1e-4);

  Eigen::MatrixXd H_dz_dzn;
  Eigen::MatrixXd H_dz_dzeta;
  cam->compute_distort_jacobian(normalized, H_dz_dzn, H_dz_dzeta);
  EXPECT_EQ(H_dz_dzn.rows(), 2);
  EXPECT_EQ(H_dz_dzn.cols(), 2);
  EXPECT_EQ(H_dz_dzeta.rows(), 2);
  EXPECT_EQ(H_dz_dzeta.cols(), 8);
  EXPECT_TRUE(H_dz_dzn.allFinite());
  EXPECT_TRUE(H_dz_dzeta.allFinite());

  const double eps = 1e-5;
  const Eigen::Vector2d dx_plus =
    cam->distort_d(normalized + Eigen::Vector2d(eps, 0.0));
  const Eigen::Vector2d dx_minus =
    cam->distort_d(normalized - Eigen::Vector2d(eps, 0.0));
  const double numeric_dx = (dx_plus.x() - dx_minus.x()) / (2.0 * eps);
  EXPECT_NEAR(H_dz_dzn(0, 0), numeric_dx, 1.0);
  const Eigen::Vector2d dy_plus =
    cam->distort_d(normalized + Eigen::Vector2d(0.0, eps));
  const Eigen::Vector2d dy_minus =
    cam->distort_d(normalized - Eigen::Vector2d(0.0, eps));
  const double numeric_dy = (dy_plus.y() - dy_minus.y()) / (2.0 * eps);
  EXPECT_NEAR(H_dz_dzn(1, 1), numeric_dy, 1.0);
}

TEST(OvCoreContract, FeatureDatabaseTracksMeasurementsAndCleanup)
{
  ov_core::FeatureDatabase db;
  db.update_feature(7, 1.0, 0, 100.0f, 110.0f, 0.1f, 0.2f);
  db.update_feature(7, 2.0, 0, 101.0f, 111.0f, 0.2f, 0.3f);
  db.update_feature(8, 2.0, 1, 50.0f, 60.0f, 0.3f, 0.4f);
  EXPECT_EQ(db.size(), 2u);
  EXPECT_DOUBLE_EQ(db.get_oldest_timestamp(), 1.0);

  ov_core::Feature clone;
  ASSERT_TRUE(db.get_feature_clone(7, clone));
  EXPECT_EQ(clone.featid, 7u);
  ASSERT_EQ(clone.timestamps.count(0), 1u);
  EXPECT_EQ(clone.timestamps.at(0).size(), 2u);
  EXPECT_FALSE(db.get_feature_clone(999, clone));

  EXPECT_EQ(db.features_containing(2.0).size(), 2u);
  EXPECT_EQ(db.features_containing_older(2.0).size(), 1u);
  EXPECT_EQ(db.features_not_containing_newer(2.0).size(), 0u);
  EXPECT_EQ(db.features_not_containing_newer(1.5).size(), 0u);
  EXPECT_EQ(db.features_not_containing_newer(3.0).size(), 2u);

  // 新测量合并：7 追加 2.5 秒，9 新增到数据库。
  auto extra = std::make_shared<ov_core::FeatureDatabase>();
  extra->update_feature(7, 2.5, 0, 102.0f, 112.0f, 0.25f, 0.35f);
  extra->update_feature(9, 3.0, 0, 10.0f, 20.0f, 0.0f, 0.0f);
  db.append_new_measurements(extra);
  ASSERT_EQ(db.get_feature(7)->timestamps.at(0).size(), 3u);
  ASSERT_NE(db.get_feature(9), nullptr);

  // cleanup_measurements(1.5) 删除 7 的 1.0 秒旧测量，但保留后续测量。
  db.cleanup_measurements(1.5);
  ASSERT_NE(db.get_feature(7), nullptr);
  EXPECT_EQ(db.get_feature(7)->timestamps.at(0).size(), 2u);
  EXPECT_DOUBLE_EQ(db.get_oldest_timestamp(), 2.0);

  // remove 标志删除指定特征；精确时间清理清空其余特征。
  ASSERT_NE(db.get_feature(8, true), nullptr);
  EXPECT_EQ(db.size(), 2u);
  db.cleanup_measurements_exact(2.0);
  db.cleanup_measurements_exact(2.5);
  db.cleanup_measurements_exact(3.0);
  EXPECT_EQ(db.size(), 0u);
}

TEST(OvCoreContract, TrackSimFeedsFeatureDatabaseAndPreservesCurrentIds)
{
  std::unordered_map<size_t, std::shared_ptr<ov_core::CamBase>> cameras;
  cameras[0] = makeCamera();
  ov_core::TrackSIM tracker(cameras, 0);
  Eigen::VectorXf uv0(2);
  uv0 << 100.0f, 120.0f;
  Eigen::VectorXf uv1(2);
  uv1 << 200.0f, 220.0f;
  std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> frame(1);
  frame[0].push_back({10, uv0});
  frame[0].push_back({11, uv1});
  tracker.feed_measurement_simulation(10.0, {0}, frame);

  const auto ids = tracker.get_last_ids();
  ASSERT_EQ(ids.count(0), 1u);
  ASSERT_EQ(ids.at(0).size(), 2u);
  EXPECT_EQ(ids.at(0)[0], 11u);  // TrackBase currid=1 (numaruco=0)
  EXPECT_EQ(ids.at(0)[1], 12u);
  auto db = tracker.get_feature_database();
  EXPECT_EQ(db->size(), 2u);
  auto feature = db->get_feature(11);
  ASSERT_NE(feature, nullptr);
  ASSERT_EQ(feature->timestamps.count(0), 1u);
  EXPECT_DOUBLE_EQ(feature->timestamps.at(0).front(), 10.0);
  ASSERT_EQ(feature->uvs.at(0).size(), 1u);
  EXPECT_FLOAT_EQ(feature->uvs.at(0).front().x(), 100.0f);

  tracker.feed_measurement_simulation(10.1, {0}, frame);
  feature = db->get_feature(11);
  ASSERT_EQ(feature->timestamps.at(0).size(), 2u);
  EXPECT_DOUBLE_EQ(feature->timestamps.at(0).back(), 10.1);
}

TEST(OvCoreContract, CpiV2PreintegrationStaysFiniteAndTracksDt)
{
  ov_core::CpiV2 cpi(0.01, 0.001, 0.1, 0.01, false);
  Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  Eigen::Vector4d q_identity;
  q_identity << 0.0, 0.0, 0.0, 1.0;
  cpi.setLinearizationPoints(zero, zero, q_identity, Eigen::Vector3d(0.0, 0.0, 9.81));
  cpi.feed_IMU(0.0, 0.01, zero, zero);
  EXPECT_NEAR(cpi.DT, 0.01, 1e-12);
  EXPECT_TRUE(cpi.P_meas.allFinite());
  EXPECT_TRUE(cpi.R_k2tau.allFinite());
  EXPECT_TRUE(cpi.alpha_tau.allFinite());
  EXPECT_TRUE(cpi.beta_tau.allFinite());
  EXPECT_NEAR(cpi.R_k2tau.determinant(), 1.0, 1e-9);

  Eigen::Vector3d w(0.1, -0.2, 0.3);
  Eigen::Vector3d a(0.2, 0.0, 9.81);
  cpi.feed_IMU(0.01, 0.02, w, a, w, a);
  EXPECT_NEAR(cpi.DT, 0.02, 1e-12);
  EXPECT_TRUE(cpi.P_meas.allFinite());
  EXPECT_TRUE(cpi.alpha_tau.allFinite());
  EXPECT_TRUE(cpi.beta_tau.allFinite());
  EXPECT_TRUE(cpi.J_q.allFinite());
  EXPECT_TRUE(cpi.H_a.allFinite());
}

TEST(OvCoreContract, JplQuatUpdatesRotationAndClonesState)
{
  ov_type::JPLQuat quat;
  Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
  EXPECT_TRUE(quat.Rot().isApprox(identity, 1e-12));
  Eigen::VectorXd dx(3);
  dx << 0.1, -0.2, 0.05;
  quat.update(dx);
  EXPECT_NEAR(quat.value().norm(), 1.0, 1e-12);
  EXPECT_NEAR(quat.Rot().determinant(), 1.0, 1e-9);
  EXPECT_NEAR(
    (quat.Rot() * quat.Rot().transpose() - Eigen::Matrix3d::Identity()).norm(),
    0.0, 1e-9);
  auto clone = quat.clone();
  EXPECT_TRUE(clone->value().isApprox(quat.value(), 1e-12));
  EXPECT_TRUE(clone->fej().isApprox(quat.fej(), 1e-12));
}
