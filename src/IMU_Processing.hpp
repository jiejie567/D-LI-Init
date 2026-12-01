#ifndef _IMU_PROCESSING_HPP
#define _IMU_PROCESSING_HPP

#include <cmath>
#include <math.h>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <fstream>
#include <csignal>
#include <ros/ros.h>
#include <so3_math.h>
#include <Eigen/Eigen>
#include <common_lib.h>
#include <pcl/common/io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <condition_variable>
#include <nav_msgs/Odometry.h>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <tf/transform_broadcaster.h>
#include <eigen_conversions/eigen_msg.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <lidar_imu_init/States.h>
#include <geometry_msgs/Vector3.h>
#include <Dynamic_init/Dynamic_init_v2.hpp>
#include "integration_base.hpp"

/// *************Preconfiguration

#define MAX_INI_COUNT (200)

const bool time_list(PointType &x, PointType &y) {return (x.curvature < y.curvature);};

/// *************IMU Process and undistortion
class ImuProcess
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ImuProcess();
  ~ImuProcess();
  
  void Reset();
  void Reset(double start_timestamp, const sensor_msgs::ImuConstPtr &lastimu);
  void set_extrinsic(const V3D &transl, const M3D &rot);
  void set_R_LI_cov(const V3D &R_LI_cov);
  void set_T_LI_cov(const V3D &T_LI_cov);
  void set_gyr_cov(const V3D &scaler);
  void set_acc_cov(const V3D &scaler);
  void set_mean_acc_norm(const double &mean_acc_norm);
  void set_gyr_bias_cov(const V3D &b_g);
  void set_acc_bias_cov(const V3D &b_a);
  void Process(const MeasureGroup &meas, StatesGroup &state, PointCloudXYZI::Ptr pcl_un_, V3D ba, V3D bg);
  /// 去畸变
  void undistort_without_imu(StatesGroup &state_inout, PointCloudXYZI &pcl_out);
  void Reforward_propagation_without_imu(StatesGroup& last_state, StatesGroup &state_inout, V3D& cov_v, V3D& cov_omega);


//  ros::NodeHandle nh;
  ofstream fout_imu;
  V3D cov_acc;
  V3D cov_gyr;
  V3D cov_R_LI;
  V3D cov_T_LI;
  V3D cov_acc_scale;
  V3D cov_gyr_scale;
  V3D cov_bias_gyr;
  V3D cov_bias_acc;
  double first_lidar_time;
  int    lidar_type;
  bool   imu_en;
  bool   LGO_MODE = true;
  bool   LO_MODE = true;
  bool   LIO_MODE = true;
  bool Dynamic_init_done = true;

  // D-LI-Init V2 live integration state
  bool use_v2_init = false;
  bool v2_has_scan0_state = false;
  V3D v2_scan0_v0 = Zero3d;
  V3D v2_scan0_g = V3D(0, 0, -G_m_s2);
  V3D v2_scan0_ba = Zero3d;
  V3D v2_scan0_bg = Zero3d;
  std::shared_ptr<dli_init_v2::ImuPreintegratorV2> tmp_pre_integration_v2;
  
  double IMU_mean_acc_norm;
  double frame_dt = 0.0;
  double frame_end_time = 0.0;
  double dt = 0.0;
  bool   imu_need_init_ = true;
  V3D acc_0;
  V3D gyr_0;
  vector<GYR_> GYR_pose;
  std::shared_ptr<IntegrationBase> tmp_pre_integration;

  std::vector<dli_init_v2::ImuSample> collectImuSamplesV2(
      const std::deque<sensor_msgs::ImuConstPtr> &q,
      const sensor_msgs::ImuConstPtr &prev_imu) const {
    double acc_scale = (IMU_mean_acc_norm > 1e-6) ? (G_m_s2 / IMU_mean_acc_norm) : 1.0;
    std::vector<dli_init_v2::ImuSample> out;
    out.reserve(q.size() + 1);
    auto append_msg = [&](const sensor_msgs::ImuConstPtr &m) {
      if (!m) return;
      dli_init_v2::ImuSample s;
      s.stamp = m->header.stamp.toSec();
      if (s.stamp <= 0.0) return;
      s.acc << m->linear_acceleration.x * acc_scale,
               m->linear_acceleration.y * acc_scale,
               m->linear_acceleration.z * acc_scale;
      s.gyr << m->angular_velocity.x,
               m->angular_velocity.y,
               m->angular_velocity.z;
      if (out.empty() || s.stamp > out.back().stamp + 1e-9) {
        out.push_back(s);
      }
    };
    append_msg(prev_imu);
    for (const auto &m : q) append_msg(m);
    return out;
  }

  std::shared_ptr<dli_init_v2::ImuPreintegratorV2> buildIntervalPreintegrationV2(
      const std::vector<dli_init_v2::ImuSample> &samples,
      double t0, double t1, const V3D &ba, const V3D &bg) const {
    auto sampleAt = [&](double t) -> dli_init_v2::ImuSample {
      if (samples.empty()) {
        dli_init_v2::ImuSample s;
        s.stamp = t;
        return s;
      }
      if (t <= samples.front().stamp) {
        auto s = samples.front();
        s.stamp = t;
        return s;
      }
      if (t >= samples.back().stamp) {
        auto s = samples.back();
        s.stamp = t;
        return s;
      }
      auto it = std::lower_bound(samples.begin(), samples.end(), t,
          [](const dli_init_v2::ImuSample &a, double tv) { return a.stamp < tv; });
      if (it == samples.begin()) {
        auto s = *it;
        s.stamp = t;
        return s;
      }
      const auto &p1 = *it;
      const auto &p0 = *(it - 1);
      double denom = p1.stamp - p0.stamp;
      double alpha = (denom > 1e-9) ? (t - p0.stamp) / denom : 0.0;
      dli_init_v2::ImuSample s;
      s.stamp = t;
      s.acc = (1.0 - alpha) * p0.acc + alpha * p1.acc;
      s.gyr = (1.0 - alpha) * p0.gyr + alpha * p1.gyr;
      return s;
    };
    auto s0 = sampleAt(t0);
    // Calibrated continuous-time IMU noise densities for V2 preintegration
    // (mapping/acc_cov & mapping/gyr_cov are inflated discrete-step ESIKF covariances).
    const double acc_n = 0.08;
    const double gyr_n = 0.008;
    const double ba_w = 5e-4;
    const double bg_w = 1e-4;
    auto pi = std::make_shared<dli_init_v2::ImuPreintegratorV2>(
        s0.acc, s0.gyr, ba, bg, acc_n, gyr_n, ba_w, bg_w);
    double t_prev = t0;
    for (const auto &s : samples) {
      if (s.stamp > t0 + 1e-7 && s.stamp < t1 - 1e-7) {
        pi->push_back(s.stamp - t_prev, s.acc, s.gyr);
        t_prev = s.stamp;
      }
    }
    auto s1 = sampleAt(t1);
    if (t1 > t_prev + 1e-7) {
      pi->push_back(t1 - t_prev, s1.acc, s1.gyr);
    }
    return pi;
  }

private:
  void IMU_init(const MeasureGroup &meas, StatesGroup &state, int &N);
  void propagation_and_undist(const MeasureGroup &meas, StatesGroup &state_inout, PointCloudXYZI &pcl_in_out);
  void Forward_propagation_with_imu(const MeasureGroup &meas, StatesGroup &state_inout, PointCloudXYZI &pcl_out, V3D ba, V3D bg);
  void Forward_propagation_without_imu(const MeasureGroup &meas, StatesGroup &state_inout, PointCloudXYZI &pcl_out);
  PointCloudXYZI::Ptr cur_pcl_un_;
  sensor_msgs::ImuConstPtr last_imu_;
  deque<sensor_msgs::ImuConstPtr> v_imu_;
  vector<Pose6D> IMUpose;
  M3D Lidar_R_wrt_IMU;
  V3D Lidar_T_wrt_IMU;
  V3D mean_acc;
  V3D mean_gyr;
  V3D angvel_last;
  V3D acc_s_last;
  double last_lidar_end_time_;
  double time_last_scan;
  int    init_iter_num = 1;
  bool   b_first_frame_ = true;
};

ImuProcess::ImuProcess()
    : b_first_frame_(true), imu_need_init_(true)
{
  imu_en = true;
  init_iter_num = 1;
  cov_acc         = V3D(0.1, 0.1, 0.1);
  cov_gyr         = V3D(0.1, 0.1, 0.1);
  cov_R_LI        = V3D(0.00001, 0.00001, 0.00001);
  cov_T_LI        = V3D(0.0001, 0.0001, 0.0001);
  cov_bias_gyr    = V3D(0.0001, 0.0001, 0.0001);
  cov_bias_acc    = V3D(0.0001, 0.0001, 0.0001);
  mean_acc        = V3D(0, 0, -1.0);
  mean_gyr        = V3D(0, 0, 0);
  angvel_last     = Zero3d;
  Lidar_T_wrt_IMU = Zero3d;
  Lidar_R_wrt_IMU = Eye3d;
  last_imu_.reset(new sensor_msgs::Imu());
  fout_imu.open(DEBUG_FILE_DIR("imu.txt"),ios::out);
}

ImuProcess::~ImuProcess() = default;

void ImuProcess::Reset() 
{
  ROS_WARN("Reset ImuProcess");
  mean_acc      = V3D(0, 0, -1.0);
  mean_gyr      = V3D(0, 0, 0);
  angvel_last       = Zero3d;
  imu_need_init_    = true;
  init_iter_num     = 1;
  v_imu_.clear();
  IMUpose.clear();
  last_imu_.reset(new sensor_msgs::Imu());
  cur_pcl_un_.reset(new PointCloudXYZI());
  tmp_pre_integration_v2.reset();
}

void ImuProcess::set_extrinsic(const V3D &transl, const M3D &rot)
{
    Lidar_T_wrt_IMU = transl;
    Lidar_R_wrt_IMU = rot;
}

void ImuProcess::set_gyr_cov(const V3D &scaler)
{
  cov_gyr_scale = scaler;
}

void ImuProcess::set_acc_cov(const V3D &scaler)
{
  cov_acc_scale = scaler;
}

void ImuProcess::set_R_LI_cov(const V3D &R_LI_cov)
{
    cov_R_LI = R_LI_cov;
}

void ImuProcess::set_T_LI_cov(const V3D &T_LI_cov)
{
    cov_T_LI = T_LI_cov;
}

void ImuProcess::set_mean_acc_norm(const double &mean_acc_norm){
    IMU_mean_acc_norm = mean_acc_norm;
}

void ImuProcess::set_gyr_bias_cov(const V3D &b_g)
{
  cov_bias_gyr = b_g;
}

void ImuProcess::set_acc_bias_cov(const V3D &b_a)
{
  cov_bias_acc = b_a;
}

void ImuProcess::IMU_init(const MeasureGroup &meas, StatesGroup &state_inout, int &N)
{
  /** 1. initializing the gravity, gyro bias, acc and gyro covariance
   ** 2. normalize the acceleration measurements to unit gravity **/
  ROS_INFO("IMU Initializing: %.1f %%", double(N) / MAX_INI_COUNT * 100);
  V3D cur_acc, cur_gyr;
  
  if (b_first_frame_)
  {
    Reset();
    N = 1;
    b_first_frame_ = false;
    const auto &imu_acc = meas.imu.front()->linear_acceleration;
    const auto &gyr_acc = meas.imu.front()->angular_velocity;
    mean_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    mean_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;
    first_lidar_time = meas.lidar_beg_time;
  }

  for (const auto &imu : meas.imu)
  {
    const auto &imu_acc = imu->linear_acceleration;
    const auto &gyr_acc = imu->angular_velocity;
    cur_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    cur_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;

    mean_acc      += (cur_acc - mean_acc) / N;
    mean_gyr      += (cur_gyr - mean_gyr) / N;

    cov_acc = cov_acc * (N - 1.0) / N + (cur_acc - mean_acc).cwiseProduct(cur_acc - mean_acc) * (N - 1.0) / (N * N);
    cov_gyr = cov_gyr * (N - 1.0) / N + (cur_gyr - mean_gyr).cwiseProduct(cur_gyr - mean_gyr) * (N - 1.0) / (N * N);

    N ++;
  }

  state_inout.gravity = - mean_acc / mean_acc.norm() * G_m_s2;
  state_inout.rot_end = Eye3d;
  state_inout.bias_g.setZero();
  last_imu_ = meas.imu.back();
}

void ImuProcess::Forward_propagation_without_imu(const MeasureGroup &meas, StatesGroup &state_inout,
                             PointCloudXYZI &pcl_out) {
    pcl_out = *(meas.lidar);
    /*** sort point clouds by offset time ***/
    const double &pcl_beg_time = meas.lidar_beg_time;
    sort(pcl_out.points.begin(), pcl_out.points.end(), time_list);
    const double &pcl_end_offset_time = pcl_out.points.back().curvature / double(1000);

    MD(DIM_STATE, DIM_STATE) F_x, cov_w;

    if (b_first_frame_)
    {
        dt = 0.1;
        b_first_frame_ = false;
        frame_dt = pcl_out.points.back().curvature / double(1000) - pcl_out.points.front().curvature / double(1000);
        frame_end_time = pcl_out.points.back().curvature;
    }
    else
    {
        dt = pcl_beg_time - time_last_scan;
        time_last_scan = pcl_beg_time;
        frame_dt = pcl_out.points.back().curvature / double(1000) - pcl_out.points.front().curvature / double(1000);
        frame_end_time = pcl_out.points.back().curvature;

    }

    M3D Exp_f = Exp(state_inout.bias_g, dt);
    /** Forward propagation of attitude **/
    state_inout.rot_end = state_inout.rot_end * Exp_f;

    /** Position Propagation **/
    state_inout.pos_end += state_inout.rot_end * state_inout.vel_end * dt;

    /* covariance propagation */
    F_x.setIdentity();
    cov_w.setZero();
    /** In CV model, bias_g represents angular velocity **/
    /** In CV model，bias_a represents linear acceleration **/
    F_x.block<3, 3>(0, 0) = Exp(state_inout.bias_g, -dt);
    F_x.block<3, 3>(0, 15) = Eye3d * dt;
    F_x.block<3, 3>(3, 12) = state_inout.rot_end * dt;

    cov_w.block<3, 3>(15, 15).diagonal() = cov_gyr_scale * dt * dt;
    cov_w.block<3, 3>(12, 12).diagonal() = cov_acc_scale * dt * dt;
    /** Forward propagation of covariance**/
    state_inout.cov = F_x * state_inout.cov * F_x.transpose() + cov_w;
}

/*!
 * @brief
 * @param meas
 * @param state_inout
 * @param pcl_out
 */
void ImuProcess::Forward_propagation_with_imu(const MeasureGroup &meas, StatesGroup &state_inout, PointCloudXYZI &pcl_out, V3D ba, V3D bg) {
    pcl_out = *(meas.lidar);
    /*** sort point clouds by offset time ***/
    double pcl_beg_time = meas.lidar_beg_time;
    sort(pcl_out.points.begin(), pcl_out.points.end(), time_list);
    double pcl_end_time = pcl_beg_time + pcl_out.points.back().curvature / double(1000);
    V3D vel_imu(state_inout.vel_end), pos_imu(state_inout.pos_end);
    M3D rot_end;
    MD(DIM_STATE, DIM_STATE) F_x, cov_w;

    if (b_first_frame_)
    {
        dt = 0.1;
        b_first_frame_ = false;
        frame_dt = pcl_out.points.back().curvature / double(1000) - pcl_out.points.front().curvature / double(1000);
        frame_end_time = pcl_out.points.back().curvature;
        if(meas.imu.empty()){
          ROS_WARN("Empty IMU buffer on first frame in Forward_propagation_with_imu.");
          return;
        }
        last_imu_ = meas.imu.back();
        acc_0.x() = meas.imu.back()->linear_acceleration.x;
        acc_0.y() = meas.imu.back()->linear_acceleration.y;
        acc_0.z() = meas.imu.back()->linear_acceleration.z;
        gyr_0.x() = meas.imu.back()->angular_velocity.x;
        gyr_0.y() = meas.imu.back()->angular_velocity.y;
        gyr_0.z() = meas.imu.back()->angular_velocity.z;
        tmp_pre_integration = std::make_shared<IntegrationBase>(Zero3d, Zero3d, Zero3d, Zero3d);
        if (use_v2_init) {
          last_lidar_end_time_ = pcl_end_time;
          tmp_pre_integration_v2.reset();
        }
        return;
    }
    else
    {
        dt = pcl_beg_time - time_last_scan;
        time_last_scan = pcl_beg_time;
        frame_dt = pcl_out.points.back().curvature / double(1000) - pcl_out.points.front().curvature / double(1000);
        frame_end_time = pcl_out.points.back().curvature;
        auto v_imu = meas.imu;
        v_imu.push_front(last_imu_);
        double imu_end_time = v_imu.back()->header.stamp.toSec();
        /*** Initialize IMU pose ***/
        GYR_pose.clear();
        GYR_pose.push_back(imu_accumulative(0.0, angvel_last, state_inout.rot_end));
        V3D angvel_avr;
        M3D R_imu(state_inout.rot_end);
        /*** forward propagation at each imu point ***/
        double dt = 0;
        tmp_pre_integration = std::make_shared<IntegrationBase>(acc_0, gyr_0, ba, bg);
        for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++)
        {
            auto &&head = *(it_imu);
            auto &&tail = *(it_imu + 1);

            if (tail->header.stamp.toSec() < last_lidar_end_time_)
                continue;

            angvel_avr << 0.5 * (head->angular_velocity.x + tail->angular_velocity.x),
                0.5 * (head->angular_velocity.y + tail->angular_velocity.y),
                0.5 * (head->angular_velocity.z + tail->angular_velocity.z);
            if(head->header.stamp.toSec() < last_lidar_end_time_)
                dt = tail->header.stamp.toSec() - last_lidar_end_time_;
            else
                dt = tail->header.stamp.toSec() - head->header.stamp.toSec();
            R_imu = R_imu*Exp(angvel_avr, dt);
            V3D linear_acceleration_;
            V3D angular_velocity_;
            linear_acceleration_.x() = tail->linear_acceleration.x;
            linear_acceleration_.y() = tail->linear_acceleration.y;
            linear_acceleration_.z() = tail->linear_acceleration.z;
            angular_velocity_.x() = tail->angular_velocity.x;
            angular_velocity_.y() = tail->angular_velocity.y;
            angular_velocity_.z() = tail->angular_velocity.z;
            if(tail->header.stamp.toSec() > pcl_end_time){
                dt = pcl_end_time - head->header.stamp.toSec();
                double dt_ = tail->header.stamp.toSec() - pcl_end_time;
                double denom = dt + dt_;
                if (denom > 1e-9) {
                    double w1 = dt / denom;
                    double w2 = dt_ / denom;
                    linear_acceleration_.x() = w2 * head->linear_acceleration.x + w1 * tail->linear_acceleration.x;
                    linear_acceleration_.y() = w2 * head->linear_acceleration.y + w1 * tail->linear_acceleration.y;
                    linear_acceleration_.z() = w2 * head->linear_acceleration.z + w1 * tail->linear_acceleration.z;
                    angular_velocity_.x() = w2 * head->angular_velocity.x + w1 * tail->angular_velocity.x;
                    angular_velocity_.y() = w2 * head->angular_velocity.y + w1 * tail->angular_velocity.y;
                    angular_velocity_.z() = w2 * head->angular_velocity.z + w1 * tail->angular_velocity.z;
                }
                acc_0 = linear_acceleration_;
                gyr_0 = angular_velocity_;
            }

            /* covariance propagation */
            F_x.setIdentity();
            cov_w.setZero();
            /** In CV model, bias_g represents angular velocity **/
            /** In CV model，bias_a represents linear acceleration **/
            F_x.block<3, 3>(0, 0) = Exp(angvel_avr, -dt);
            F_x.block<3, 3>(0, 15) = - Eye3d * dt;
            F_x.block<3, 3>(3, 12) = R_imu * dt;

            pos_imu += R_imu * vel_imu * dt;
            cov_w.block<3, 3>(0, 0).diagonal() = cov_gyr_scale * dt * dt;
            cov_w.block<3, 3>(15, 15).diagonal() = cov_bias_gyr * dt * dt;
            // cov_w.block<3, 3>(12, 12) = R_imu * cov_acc_scale.asDiagonal() * R_imu.transpose() * dt * dt;
            cov_w.block<3, 3>(12, 12).diagonal() = cov_acc_scale * dt * dt;
            /** Forward propagation of covariance**/
            state_inout.cov = F_x * state_inout.cov * F_x.transpose() + cov_w;
            
            tmp_pre_integration->push_back(dt, linear_acceleration_ / IMU_mean_acc_norm * G_m_s2, angular_velocity_);
            angvel_last = angvel_avr;
            double &&offs_t = tail->header.stamp.toSec() - pcl_beg_time;
            GYR_pose.push_back(imu_accumulative(offs_t, angvel_last, R_imu));
        }
        /*** calculated the pos and attitude prediction at the frame-end ***/
        double note = pcl_end_time > imu_end_time ? 1.0 : -1.0;
        dt = note * (pcl_end_time - imu_end_time);
        rot_end = R_imu * Exp(V3D(note * angvel_avr), dt);

        if (use_v2_init) {
          V3D p_I_0 = state_inout.pos_end;
          double t_prev_end = (last_lidar_end_time_ > 0.0) ? last_lidar_end_time_ : pcl_beg_time;
          double dt_interval = std::max(0.0, pcl_end_time - t_prev_end);
          auto imu_v2 = collectImuSamplesV2(meas.imu, last_imu_);
          tmp_pre_integration_v2 = buildIntervalPreintegrationV2(
              imu_v2, t_prev_end, pcl_end_time, Zero3d, Zero3d);

          dli_init_v2::IntraScanImuTrajectory intra_traj;
          intra_traj.build(pcl_beg_time, pcl_end_time, imu_v2, Zero3d, Zero3d);

          M3D R_I_0 = rot_end * intra_traj.endDeltaR().transpose();
          V3D p_I_end = p_I_0 + state_inout.vel_end * dt_interval;
          state_inout.rot_end = rot_end;
          state_inout.pos_end = p_I_end;
          state_inout.cov.setZero();
          state_inout.cov.block<3, 3>(0, 0) = M3D::Identity() * 0.02;
          state_inout.cov.block<3, 3>(3, 3) = M3D::Identity() * 0.25;
          state_inout.cov.block<6, 6>(6, 6) = Eigen::Matrix<double, 6, 6>::Identity() * 1e-9;
          state_inout.cov.block<12, 12>(12, 12) = Eigen::Matrix<double, 12, 12>::Identity() * 1e-6;

          last_imu_ = meas.imu.back();
          last_lidar_end_time_ = pcl_end_time;

          for (size_t pi = 0; pi < pcl_out.points.size(); ++pi) {
            auto &pt = pcl_out.points[pi];
            double tau = static_cast<double>(pt.curvature) / 1000.0;
            V3D p_raw(pt.x, pt.y, pt.z);
            V3D p_comp = intra_traj.deskewPass0ToEnd(
                tau, p_raw, R_I_0, p_I_0, rot_end, p_I_end,
                state_inout.offset_R_L_I, state_inout.offset_T_L_I, true);
            pt.x = p_comp(0);
            pt.y = p_comp(1);
            pt.z = p_comp(2);
          }
          return;
        }

        pos_imu = pos_imu + note * rot_end * vel_imu * dt;
        // state_inout.vel_end = state_inout.rot_end.transpose() * rot_end * vel_imu;
        state_inout.rot_end = rot_end;    //imu

        /** Position Propagation **/
        state_inout.pos_end = pos_imu;

        last_imu_ = meas.imu.back();
        last_lidar_end_time_ = pcl_end_time;
        double dt_j = 0.0;
        /*** undistort each lidar point (backward propagation) ***/
        //for next:
        auto it_pcl = pcl_out.points.end() - 1; //a single point in k-th frame
        for (auto it_kp = GYR_pose.end() - 1; it_kp != GYR_pose.begin(); it_kp--)
        {
            auto head = it_kp - 1;
            R_imu = head->rot;
            angvel_avr << VEC_FROM_ARRAY(head->angvel);
            for (; it_pcl->curvature / double(1000) > head->offset_time; it_pcl--) {
                dt = it_pcl->curvature / double(1000) - head->offset_time; //dt = t_j - t_i > 0
                /* Transform to the 'scan-end' IMU frame（I_k frame)*/
                M3D R_i(R_imu * Exp(angvel_avr, dt));
                V3D p_in(it_pcl->x, it_pcl->y, it_pcl->z);
                M3D R_jk = state_inout.offset_R_L_I.transpose() * rot_end.transpose() * R_i * state_inout.offset_R_L_I;
                V3D P_compensate = R_jk * p_in; 
                /// save Undistorted points
                it_pcl->x = P_compensate(0);
                it_pcl->y = P_compensate(1);
                it_pcl->z = P_compensate(2);
                if (it_pcl == pcl_out.points.begin()) break;
            }
        }
    }

}

void ImuProcess::Reforward_propagation_without_imu(StatesGroup& last_state, StatesGroup &state_inout, V3D& cov_v, V3D& cov_omega)
{
    MD(DIM_STATE, DIM_STATE) F_x, cov_w;

    ///  前向传播更改为SE3传播
    /* covariance propagation */
    F_x.setIdentity();
    cov_w.setZero();

    StatesGroup temp_state;
    temp_state = last_state;
    M3D Exp_f = Exp(temp_state.bias_g, dt);
    temp_state.rot_end = temp_state.rot_end * Exp_f;

    F_x.block<3, 3>(0, 0) = Exp(temp_state.bias_g, -dt);
    F_x.block<3, 3>(0, 15) = Eye3d * dt;
    F_x.block<3, 3>(3, 12) = temp_state.rot_end * dt;

    cov_w.block<3, 3>(15, 15).diagonal() = cov_omega * dt * dt;
    cov_w.block<3, 3>(12, 12).diagonal() = cov_v * dt * dt;

    /** Forward propagation of covariance**/
    state_inout.cov = F_x * last_state.cov * F_x.transpose() + cov_w;
}

void ImuProcess::propagation_and_undist(const MeasureGroup &meas, StatesGroup &state_inout, PointCloudXYZI &pcl_out)
{
  /*** add the imu of the last frame-tail to the current frame-head ***/
  pcl_out = *(meas.lidar);
  auto v_imu = meas.imu;
  v_imu.push_front(last_imu_);
  double imu_end_time = v_imu.back()->header.stamp.toSec();
  double pcl_beg_time, pcl_end_time;

  if (lidar_type == L515)
  {
    pcl_beg_time = last_lidar_end_time_;
    pcl_end_time = meas.lidar_beg_time;
  }
  else
  {
    pcl_beg_time = meas.lidar_beg_time;
    /*** sort point clouds by offset time ***/
    sort(pcl_out.points.begin(), pcl_out.points.end(), time_list);
    pcl_end_time = pcl_beg_time + pcl_out.points.back().curvature / double(1000);
  }


  /*** Initialize IMU pose ***/
  IMUpose.clear();
  IMUpose.push_back(set_pose6d(0.0, acc_s_last, angvel_last, state_inout.vel_end, state_inout.pos_end, state_inout.rot_end));

  /*** forward propagation at each imu point ***/
  V3D acc_imu, angvel_avr, acc_avr, vel_imu(state_inout.vel_end), pos_imu(state_inout.pos_end);
  M3D R_imu(state_inout.rot_end);
  MD(DIM_STATE, DIM_STATE) F_x, cov_w;
  
  double dt = 0;
  for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++)
  {
    auto &&head = *(it_imu);
    auto &&tail = *(it_imu + 1);

    if (tail->header.stamp.toSec() < last_lidar_end_time_)    continue;
    
    angvel_avr<<0.5 * (head->angular_velocity.x + tail->angular_velocity.x),
                0.5 * (head->angular_velocity.y + tail->angular_velocity.y),
                0.5 * (head->angular_velocity.z + tail->angular_velocity.z);


    acc_avr   <<0.5 * (head->linear_acceleration.x + tail->linear_acceleration.x),
                0.5 * (head->linear_acceleration.y + tail->linear_acceleration.y),
                0.5 * (head->linear_acceleration.z + tail->linear_acceleration.z);

      V3D angvel_now(head->angular_velocity.x, head->angular_velocity.y, head->angular_velocity.z);
      V3D acc_now(head->linear_acceleration.x, head->linear_acceleration.y, head->linear_acceleration.z);
      fout_imu << setw(10) << head->header.stamp.toSec() << "  " << angvel_now.transpose()<< " " << acc_now.transpose() << endl;

    angvel_avr -= state_inout.bias_g;
    acc_avr     = acc_avr / IMU_mean_acc_norm * G_m_s2 - state_inout.bias_a;

    if(head->header.stamp.toSec() < last_lidar_end_time_)
        dt = tail->header.stamp.toSec() - last_lidar_end_time_;
    else
        dt = tail->header.stamp.toSec() - head->header.stamp.toSec();
    
    /* covariance propagation */
    M3D acc_avr_skew;
    M3D Exp_f   = Exp(angvel_avr, dt);
    acc_avr_skew<<SKEW_SYM_MATRX(acc_avr);

    F_x.setIdentity();
    cov_w.setZero();

    F_x.block<3,3>(0,0)  = Exp(angvel_avr, -dt);
    F_x.block<3,3>(0,15)  = - Eye3d * dt;
    F_x.block<3,3>(3,12)  = Eye3d * dt;
    F_x.block<3,3>(12,0)  = - R_imu * acc_avr_skew * dt;
    F_x.block<3,3>(12,18) = - R_imu * dt;
    F_x.block<3,3>(12,21) = Eye3d * dt;

    cov_w.block<3,3>(0,0).diagonal()   = cov_gyr * dt * dt;
    cov_w.block<3,3>(6,6).diagonal()   = cov_R_LI * dt * dt;
    cov_w.block<3,3>(9,9).diagonal()   = cov_T_LI * dt * dt;
    cov_w.block<3,3>(12,12)            = R_imu * cov_acc.asDiagonal() * R_imu.transpose() * dt * dt;
    cov_w.block<3,3>(15,15).diagonal() = cov_bias_gyr * dt * dt; // bias gyro covariance
    cov_w.block<3,3>(18,18).diagonal() = cov_bias_acc * dt * dt; // bias acc covariance

    state_inout.cov = F_x * state_inout.cov * F_x.transpose() + cov_w;

    /* propagation of IMU attitude (global frame)*/
    R_imu = R_imu * Exp_f;

    /* Specific acceleration (global frame) of IMU */
    acc_imu = R_imu * acc_avr + state_inout.gravity;

    /* propagation of IMU position (global frame)*/
    pos_imu = pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt;

    /* velocity of IMU (global frame)*/
    vel_imu = vel_imu + acc_imu * dt;

    /* save the poses at each IMU measurements (global frame)*/
    angvel_last = angvel_avr;
    acc_s_last  = acc_imu;
    double &&offs_t = tail->header.stamp.toSec() - pcl_beg_time;
    IMUpose.push_back(set_pose6d(offs_t, acc_imu, angvel_avr, vel_imu, pos_imu, R_imu));
  }

  /*** calculated the pos and attitude prediction at the frame-end ***/
  double note = pcl_end_time > imu_end_time ? 1.0 : -1.0;
  dt = note * (pcl_end_time - imu_end_time);
  state_inout.vel_end = vel_imu + note * acc_imu * dt;
  state_inout.rot_end = R_imu * Exp(V3D(note * angvel_avr), dt);
  state_inout.pos_end = pos_imu + note * vel_imu * dt + note * 0.5 * acc_imu * dt * dt;


  if (use_v2_init) {
    double t_prev_end = (last_lidar_end_time_ > 0.0) ? last_lidar_end_time_ : pcl_beg_time;
    auto imu_v2 = collectImuSamplesV2(meas.imu, last_imu_);
    tmp_pre_integration_v2 = buildIntervalPreintegrationV2(
        imu_v2, t_prev_end, pcl_end_time, state_inout.bias_a, state_inout.bias_g);
  }

  last_imu_ = meas.imu.back();
  last_lidar_end_time_ = pcl_end_time;

  if (lidar_type != L515)
  {
    #ifdef DEBUG_PRINT
      cout<<"[ IMU Process ]: vel "<<state_inout.vel_end.transpose()<<" pos "<<state_inout.pos_end.transpose()<<" ba"<<state_inout.bias_a.transpose()<<" bg "<<state_inout.bias_g.transpose()<<endl;
      cout<<"propagated cov: "<<state_inout.cov.diagonal().transpose()<<endl;
    #endif
    /*** un-distort each lidar point (backward propagation) ***/
    auto it_pcl = pcl_out.points.end() - 1; //a single point in k-th frame
    for (auto it_kp = IMUpose.end() - 1; it_kp != IMUpose.begin(); it_kp--)
    {
        auto head = it_kp - 1;
        R_imu << MAT_FROM_ARRAY(head->rot);
        acc_imu << VEC_FROM_ARRAY(head->acc);
        // cout<<"head imu acc: "<<acc_imu.transpose()<<endl;
        vel_imu << VEC_FROM_ARRAY(head->vel);
        pos_imu << VEC_FROM_ARRAY(head->pos);
        angvel_avr << VEC_FROM_ARRAY(head->gyr);
        for (; it_pcl->curvature / double(1000) > head->offset_time; it_pcl--) {
            dt = it_pcl->curvature / double(1000) - head->offset_time; //dt = t_j - t_i > 0
            /* Transform to the 'scan-end' IMU frame（I_k frame)*/
            M3D R_i(R_imu * Exp(angvel_avr, dt));
            V3D P_i = pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt;
            V3D p_in(it_pcl->x, it_pcl->y, it_pcl->z);
            V3D P_compensate = state_inout.offset_R_L_I.transpose() * (state_inout.rot_end.transpose() * (R_i * (state_inout.offset_R_L_I * p_in + state_inout.offset_T_L_I) + P_i - state_inout.pos_end) - state_inout.offset_T_L_I);
            /// save Undistorted points
            it_pcl->x = P_compensate(0);
            it_pcl->y = P_compensate(1);
            it_pcl->z = P_compensate(2);
            if (it_pcl == pcl_out.points.begin()) break;
        }
    }
  }
}


void ImuProcess::Process(const MeasureGroup &meas, StatesGroup &state, PointCloudXYZI::Ptr pcl_un_, V3D ba, V3D bg)
{
  if(LGO_MODE){
    if(LO_MODE){
      Forward_propagation_without_imu(meas, state, *pcl_un_);
    }else{
      Forward_propagation_with_imu(meas, state, *pcl_un_, ba, bg);
    }
  }else{
    if (imu_en)
    {
      if(meas.imu.empty())  return;
      ROS_ASSERT(meas.lidar != nullptr);

      if (imu_need_init_){
        if(!Dynamic_init_done){
            /// The very first lidar frame
            IMU_init(meas, state, init_iter_num);
            imu_need_init_ = true;
            last_imu_   = meas.imu.back();
            if (init_iter_num > MAX_INI_COUNT)
            {
                cov_acc *= pow(G_m_s2 / mean_acc.norm(), 2);
                imu_need_init_ = false;
                cov_acc = cov_acc_scale;
                cov_gyr = cov_gyr_scale;
                ROS_INFO("IMU Initialization Done: Gravity: %.4f %.4f %.4f, Acc norm: %.4f", state.gravity[0], state.gravity[1], state.gravity[2], mean_acc.norm());
                IMU_mean_acc_norm = mean_acc.norm();
            }
        }else{
            cout << endl;
            printf(BOLDMAGENTA "[Refinement] Switch to LIO mode, iteration begins.\n\n" RESET);
            imu_need_init_ = false;
            cov_acc = cov_acc_scale;
            cov_gyr = cov_gyr_scale;
            if(!LIO_MODE){
                *pcl_un_ = *(meas.lidar);
                if (use_v2_init && v2_has_scan0_state && !pcl_un_->empty()) {
                  sort(pcl_un_->points.begin(), pcl_un_->points.end(), time_list);
                  double pcl_beg_time = meas.lidar_beg_time;
                  double pcl_end_time = pcl_beg_time + pcl_un_->points.back().curvature / 1000.0;
                  auto imu_v2 = collectImuSamplesV2(meas.imu, last_imu_);
                  dli_init_v2::IntraScanImuTrajectory traj0;
                  traj0.build(pcl_beg_time, pcl_end_time, imu_v2, v2_scan0_ba, v2_scan0_bg);
                  double dt0 = traj0.scan_dt;
                  M3D R_0_beg = Eye3d * traj0.endDeltaR().transpose();
                  V3D v_0_beg = v2_scan0_v0 - v2_scan0_g * dt0 - R_0_beg * traj0.endDeltaVsf();
                  V3D p_0_beg = -v_0_beg * dt0 - 0.5 * v2_scan0_g * dt0 * dt0 -
                                R_0_beg * traj0.endDeltaPsf();
                  for (size_t pi = 0; pi < pcl_un_->points.size(); ++pi) {
                    auto &pt = pcl_un_->points[pi];
                    double tau = static_cast<double>(pt.curvature) / 1000.0;
                    V3D p_raw(pt.x, pt.y, pt.z);
                    V3D p_comp = traj0.deskewWithDynamicsToEnd(
                        tau, p_raw, R_0_beg, p_0_beg, v_0_beg, v2_scan0_g,
                        state.offset_R_L_I, state.offset_T_L_I);
                    pt.x = p_comp(0);
                    pt.y = p_comp(1);
                    pt.z = p_comp(2);
                  }
                  last_lidar_end_time_ = pcl_end_time;
                  angvel_last = v2_scan0_bg;
                  acc_s_last.setZero();
                }
            }
            tmp_pre_integration_v2.reset();
            last_imu_ = meas.imu.back();
        }
        return;
      }
      propagation_and_undist(meas, state, *pcl_un_);
    }
    else
    {
      Forward_propagation_with_imu(meas, state, *pcl_un_, ba, bg);
    }
  }
}
#endif