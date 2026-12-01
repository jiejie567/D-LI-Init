#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cassert>
#include <cmath>
#include <deque>
#include <iostream>
#include <vector>

using namespace Eigen;

namespace {

constexpr double kGravityNorm = 9.81;

MatrixXd TangentBasis(const Vector3d &g0) {
    Vector3d a = g0.normalized();
    Vector3d tmp(0, 0, 1);
    if (std::abs(a.dot(tmp)) > 0.99)
        tmp << 1, 0, 0;
    Vector3d b = (tmp - a * (a.transpose() * tmp)).normalized();
    Vector3d c = a.cross(b);
    MatrixXd bc(3, 2);
    bc.block<3, 1>(0, 0) = b;
    bc.block<3, 1>(0, 1) = c;
    return bc;
}

struct MiniPreintegration {
    Vector3d acc_0, gyr_0;
    Vector3d linearized_acc, linearized_gyr;
    Vector3d linearized_ba, linearized_bg;
    Matrix<double, 15, 15> jacobian;
    double sum_dt;
    Vector3d delta_p;
    Quaterniond delta_q;
    Vector3d delta_v;
    std::vector<double> dt_buf;
    std::vector<Vector3d> acc_buf;
    std::vector<Vector3d> gyr_buf;

    MiniPreintegration(const Vector3d &a0, const Vector3d &g0,
                       const Vector3d &ba, const Vector3d &bg)
        : acc_0(a0),
          gyr_0(g0),
          linearized_acc(a0),
          linearized_gyr(g0),
          linearized_ba(ba),
          linearized_bg(bg),
          jacobian(Matrix<double, 15, 15>::Identity()),
          sum_dt(0.0),
          delta_p(Vector3d::Zero()),
          delta_q(Quaterniond::Identity()),
          delta_v(Vector3d::Zero()) {}

    void push_back(double dt, const Vector3d &acc, const Vector3d &gyr) {
        dt_buf.push_back(dt);
        acc_buf.push_back(acc);
        gyr_buf.push_back(gyr);
        propagate(dt, acc, gyr);
    }

    void repropagate(const Vector3d &new_ba, const Vector3d &new_bg) {
        sum_dt = 0.0;
        acc_0 = linearized_acc;
        gyr_0 = linearized_gyr;
        delta_p.setZero();
        delta_q.setIdentity();
        delta_v.setZero();
        linearized_ba = new_ba;
        linearized_bg = new_bg;
        jacobian.setIdentity();
        for (size_t i = 0; i < dt_buf.size(); ++i) {
            propagate(dt_buf[i], acc_buf[i], gyr_buf[i]);
        }
    }

    void propagate(double dt, const Vector3d &acc_1, const Vector3d &gyr_1) {
        Vector3d un_acc_0 = delta_q * (acc_0 - linearized_ba);
        Vector3d un_gyr = 0.5 * (gyr_0 + gyr_1) - linearized_bg;
        Quaterniond result_delta_q =
            delta_q * Quaterniond(1.0, un_gyr(0) * dt / 2.0, un_gyr(1) * dt / 2.0,
                                  un_gyr(2) * dt / 2.0);
        Vector3d un_acc_1 = result_delta_q * (acc_1 - linearized_ba);
        Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        Vector3d result_delta_p = delta_p + delta_v * dt + 0.5 * un_acc * dt * dt;
        Vector3d result_delta_v = delta_v + un_acc * dt;

        Vector3d w_x = 0.5 * (gyr_0 + gyr_1) - linearized_bg;
        Vector3d a_0_x = acc_0 - linearized_ba;
        Vector3d a_1_x = acc_1 - linearized_ba;
        auto skew = [](const Vector3d &v) {
            Matrix3d m;
            m << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
            return m;
        };
        Matrix3d R_w_x = skew(w_x);
        Matrix3d R_a_0_x = skew(a_0_x);
        Matrix3d R_a_1_x = skew(a_1_x);

        Matrix<double, 15, 15> F = Matrix<double, 15, 15>::Zero();
        F.block<3, 3>(0, 0) = Matrix3d::Identity();
        F.block<3, 3>(0, 3) =
            -0.25 * delta_q.toRotationMatrix() * R_a_0_x * dt * dt -
            0.25 * result_delta_q.toRotationMatrix() * R_a_1_x *
                (Matrix3d::Identity() - R_w_x * dt) * dt * dt;
        F.block<3, 3>(0, 6) = Matrix3d::Identity() * dt;
        F.block<3, 3>(0, 9) =
            -0.25 * (delta_q.toRotationMatrix() + result_delta_q.toRotationMatrix()) *
            dt * dt;
        F.block<3, 3>(0, 12) =
            -0.25 * result_delta_q.toRotationMatrix() * R_a_1_x * dt * dt * (-dt);
        F.block<3, 3>(3, 3) = Matrix3d::Identity() - R_w_x * dt;
        F.block<3, 3>(3, 12) = -Matrix3d::Identity() * dt;
        F.block<3, 3>(6, 3) =
            -0.5 * delta_q.toRotationMatrix() * R_a_0_x * dt -
            0.5 * result_delta_q.toRotationMatrix() * R_a_1_x *
                (Matrix3d::Identity() - R_w_x * dt) * dt;
        F.block<3, 3>(6, 6) = Matrix3d::Identity();
        F.block<3, 3>(6, 9) =
            -0.5 * (delta_q.toRotationMatrix() + result_delta_q.toRotationMatrix()) *
            dt;
        F.block<3, 3>(6, 12) =
            -0.5 * result_delta_q.toRotationMatrix() * R_a_1_x * dt * (-dt);
        F.block<3, 3>(9, 9) = Matrix3d::Identity();
        F.block<3, 3>(12, 12) = Matrix3d::Identity();

        jacobian = F * jacobian;

        delta_p = result_delta_p;
        delta_q = result_delta_q.normalized();
        delta_v = result_delta_v;
        sum_dt += dt;
        acc_0 = acc_1;
        gyr_0 = gyr_1;
    }
};

struct FrameState {
    Matrix3d R;
    Vector3d T;
    MiniPreintegration *pre_integration;
};

void testTangentBasis() {
    std::vector<Vector3d> cases = {
        Vector3d(0, 0, 1),
        Vector3d(0, 0, -1),
        Vector3d(0, 0, 0.99999),
        Vector3d(0.3, -0.5, 0.8),
    };
    for (const auto &g : cases) {
        Vector3d g_scaled = g.normalized() * kGravityNorm;
        MatrixXd bc = TangentBasis(g_scaled);
        Vector3d a = g_scaled.normalized();
        Vector3d b = bc.col(0);
        Vector3d c = bc.col(1);
        assert(std::abs(b.norm() - 1.0) < 1e-12);
        assert(std::abs(c.norm() - 1.0) < 1e-12);
        assert(std::abs(a.dot(b)) < 1e-12);
        assert(std::abs(a.dot(c)) < 1e-12);
        assert(std::abs(b.dot(c)) < 1e-12);
    }
    std::cout << "[PASS] TangentBasis orthogonality & colinear/antiparallel edge cases\n";
}

void testPreintegrationDvDbgJacobian() {
    Vector3d a0(0.4, -0.3, 9.5);
    Vector3d g0(0.2, -0.1, 0.3);
    Vector3d bg(0.01, -0.02, 0.015);
    MiniPreintegration base(a0, g0, Vector3d::Zero(), bg);
    for (int k = 1; k <= 20; ++k) {
        double t = k * 0.005;
        Vector3d acc(0.4 + 0.5 * std::sin(t * 5.0), -0.3 + 0.3 * std::cos(t * 3.0), 9.6);
        Vector3d gyr(0.2 + 0.1 * std::cos(t * 4.0), -0.1 + 0.15 * std::sin(t * 2.0), 0.3);
        base.push_back(0.005, acc, gyr);
    }

    Matrix3d dv_dbg_analytical = base.jacobian.block<3, 3>(6, 12);
    Matrix3d wrong_slice = base.jacobian.block<3, 3>(4, 12);

    const double eps = 1e-6;
    Matrix3d dv_dbg_fd = Matrix3d::Zero();
    for (int col = 0; col < 3; ++col) {
        Vector3d d = Vector3d::Zero();
        d(col) = eps;
        MiniPreintegration p_plus = base;
        MiniPreintegration p_minus = base;
        p_plus.repropagate(Vector3d::Zero(), bg + d);
        p_minus.repropagate(Vector3d::Zero(), bg - d);
        dv_dbg_fd.col(col) = (p_plus.delta_v - p_minus.delta_v) / (2.0 * eps);
    }

    double err_correct = (dv_dbg_analytical - dv_dbg_fd).norm();
    double err_wrong = (wrong_slice - dv_dbg_fd).norm();
    assert(err_correct < 1e-3);
    assert(err_wrong > 1e-2);
    std::cout << "[PASS] IntegrationBase dv_dbg Jacobian slice (6,12) err=" << err_correct << "\n";
}

void testImuInterpolationWeights() {
    double t_head = 10.000;
    double t_tail = 10.005;
    double pcl_end_time = 10.002;
    double dt = pcl_end_time - t_head;
    double dt_ = t_tail - pcl_end_time;
    double denom = dt + dt_;
    double w1 = dt / denom;
    double w2 = dt_ / denom;

    Vector3d head_val(1.0, 2.0, 3.0);
    Vector3d tail_val(6.0, 7.0, 8.0);
    Vector3d interp = w2 * head_val + w1 * tail_val;
    Vector3d expected(3.0, 4.0, 5.0);
    assert((interp - expected).norm() < 1e-12);
    std::cout << "[PASS] Frame-end IMU linear interpolation weights\n";
}

void testDynamicAlignmentAndRefineGravity() {
    // Ground-truth trajectory in world/L0 frame:
    // p(t) = v0 * t + 0.5 * a_const * t^2 + sinusoidal excitation
    // R(t) = exp(omega * t) with non-trivial 3-axis rotation
    const Vector3d true_bg(0.015, -0.022, 0.012);
    const Vector3d base_v(1.4, -0.8, 0.35);
    // Physical gravity vector in world frame (pointing down)
    const Vector3d true_g_world = Vector3d(0.6, -0.9, -9.75).normalized() * kGravityNorm;
    // Dynamic_init::Grav_L0 follows VINS convention: specific_force = R^T * (a_w + Grav_L0),
    // i.e., Grav_L0 = -true_g_world (matches laserMapping.cpp: state.gravity = -R_LI^T * Grav_L0).
    const Vector3d expected_grav_L0 = -true_g_world;
    const Vector3d offset_T_L_I(0.05, -0.03, 0.04);

    auto pos_fn = [&](double t) -> Vector3d {
        return base_v * t + Vector3d(0.4 * t * t, -0.25 * t * t, 0.15 * std::sin(2.0 * t));
    };
    auto vel_fn = [&](double t) -> Vector3d {
        return base_v + Vector3d(0.8 * t, -0.5 * t, 0.3 * std::cos(2.0 * t));
    };
    const Vector3d true_v0 = vel_fn(0.0);
    auto acc_world_fn = [&](double t) -> Vector3d {
        return Vector3d(0.8, -0.5, -0.6 * std::sin(2.0 * t));
    };
    auto rot_fn = [&](double t) -> Matrix3d {
        AngleAxisd rx(0.35 * std::sin(1.7 * t), Vector3d::UnitX());
        AngleAxisd ry(0.40 * std::cos(1.3 * t) - 0.40, Vector3d::UnitY());
        AngleAxisd rz(0.55 * t, Vector3d::UnitZ());
        return (rz * ry * rx).toRotationMatrix();
    };
    auto omega_body_fn = [&](double t) -> Vector3d {
        const double h = 1e-6;
        Matrix3d R_m = rot_fn(t - h);
        Matrix3d R_p = rot_fn(t + h);
        Matrix3d dR = (R_p - R_m) / (2.0 * h);
        Matrix3d skew_w = rot_fn(t).transpose() * dR;
        return Vector3d(skew_w(2, 1), skew_w(0, 2), skew_w(1, 0));
    };

    const int num_frames = 20;
    const double frame_dt = 0.1;
    const int substeps = 20;
    const double imu_dt = frame_dt / substeps;

    std::vector<MiniPreintegration> preints;
    preints.reserve(num_frames);
    std::deque<FrameState> system_state;

    for (int k = 0; k < num_frames; ++k) {
        double t_k = k * frame_dt;
        Matrix3d R_k = rot_fn(t_k);
        // FrameState::T stores LiDAR origin in L0, while Dynamic_init expects IMU->L0 relationship:
        // T_I = T_L - R_I * offset_T_L_I  =>  T_L = p_I + R_I * offset_T_L_I
        Vector3d T_k = pos_fn(t_k) + R_k * offset_T_L_I;

        if (k == 0) {
            system_state.push_back({R_k, T_k, nullptr});
            continue;
        }

        double t_prev = (k - 1) * frame_dt;
        auto imu_meas = [&](double t) -> std::pair<Vector3d, Vector3d> {
            Matrix3d R = rot_fn(t);
            Vector3d specific_force_body = R.transpose() * (acc_world_fn(t) - true_g_world);
            Vector3d gyro_meas = omega_body_fn(t) + true_bg;
            return {specific_force_body, gyro_meas};
        };

        auto m0 = imu_meas(t_prev);
        preints.emplace_back(m0.first, m0.second, Vector3d::Zero(), Vector3d::Zero());
        for (int s = 1; s <= substeps; ++s) {
            auto m = imu_meas(t_prev + s * imu_dt);
            preints.back().push_back(imu_dt, m.first, m.second);
        }
        system_state.push_back({R_k, T_k, &preints.back()});
    }

    // 1) Gyro bias calibration (2 iterations of Gauss-Newton + repropagate)
    Vector3d est_bg = Vector3d::Zero();
    for (int iter = 0; iter < 2; ++iter) {
        Matrix3d A = Matrix3d::Zero();
        Vector3d b = Vector3d::Zero();
        for (size_t i = 0; i + 1 < system_state.size(); ++i) {
            Quaterniond q_ij(system_state[i].R.transpose() * system_state[i + 1].R);
            Matrix3d tmp_A = system_state[i + 1].pre_integration->jacobian.block<3, 3>(3, 12);
            Vector3d tmp_b = 2.0 * (system_state[i + 1].pre_integration->delta_q.inverse() * q_ij).vec();
            A += tmp_A.transpose() * tmp_A;
            b += tmp_A.transpose() * tmp_b;
        }
        est_bg += A.ldlt().solve(b);
        for (size_t i = 1; i < system_state.size(); ++i) {
            system_state[i].pre_integration->repropagate(Vector3d::Zero(), est_bg);
        }
    }
    double bg_err = (est_bg - true_bg).norm();
    assert(bg_err < 1e-4);

    // 2) LinearAlignment_withoutba
    int n_poses = static_cast<int>(system_state.size());
    int n_state = n_poses * 3 + 3;
    MatrixXd A = MatrixXd::Zero(n_state, n_state);
    VectorXd b = VectorXd::Zero(n_state);
    for (int i = 0; i + 1 < n_poses; ++i) {
        const auto &fi = system_state[i];
        const auto &fj = system_state[i + 1];
        double dt = fj.pre_integration->sum_dt;

        MatrixXd tmp_A = MatrixXd::Zero(6, 9);
        VectorXd tmp_b = VectorXd::Zero(6);
        tmp_A.block<3, 3>(0, 0) = -dt * Matrix3d::Identity();
        tmp_A.block<3, 3>(0, 6) = fi.R.transpose() * dt * dt / 2.0;
        tmp_b.block<3, 1>(0, 0) =
            fj.pre_integration->delta_p - offset_T_L_I -
            fi.R.transpose() * (fj.T - fi.T - fj.R * offset_T_L_I);

        tmp_A.block<3, 3>(3, 0) = -Matrix3d::Identity();
        tmp_A.block<3, 3>(3, 3) = fi.R.transpose() * fj.R;
        tmp_A.block<3, 3>(3, 6) = fi.R.transpose() * dt;
        tmp_b.block<3, 1>(3, 0) = fj.pre_integration->delta_v;

        MatrixXd r_A = tmp_A.transpose() * tmp_A;
        VectorXd r_b = tmp_A.transpose() * tmp_b;
        A.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
        b.segment<6>(i * 3) += r_b.head<6>();
        A.bottomRightCorner<3, 3>() += r_A.bottomRightCorner<3, 3>();
        b.tail<3>() += r_b.tail<3>();
        A.block<6, 3>(i * 3, n_state - 3) += r_A.topRightCorner<6, 3>();
        A.block<3, 6>(n_state - 3, i * 3) += r_A.bottomLeftCorner<3, 6>();
    }
    VectorXd x = (A * 1000.0).ldlt().solve(b * 1000.0);
    Vector3d est_g = x.segment<3>(n_state - 3);

    // 3) RefineGravity_withoutba with per-iteration A.setZero(); b.setZero();
    int n_ref = n_poses * 3 + 2;
    Vector3d g0 = est_g.normalized() * kGravityNorm;
    VectorXd x_ref(n_ref);
    for (int k = 0; k < 4; ++k) {
        MatrixXd A_ref = MatrixXd::Zero(n_ref, n_ref);
        VectorXd b_ref = VectorXd::Zero(n_ref);
        MatrixXd lxly = TangentBasis(g0);
        for (int i = 0; i + 1 < n_poses; ++i) {
            const auto &fi = system_state[i];
            const auto &fj = system_state[i + 1];
            double dt = fj.pre_integration->sum_dt;

            MatrixXd tmp_A = MatrixXd::Zero(6, 8);
            VectorXd tmp_b = VectorXd::Zero(6);
            tmp_A.block<3, 3>(0, 0) = -dt * Matrix3d::Identity();
            tmp_A.block<3, 2>(0, 6) = fi.R.transpose() * (dt * dt / 2.0) * lxly;
            tmp_b.block<3, 1>(0, 0) =
                fj.pre_integration->delta_p - offset_T_L_I -
                fi.R.transpose() * (fj.T - fi.T - fj.R * offset_T_L_I) -
                fi.R.transpose() * (dt * dt / 2.0) * g0;

            tmp_A.block<3, 3>(3, 0) = -Matrix3d::Identity();
            tmp_A.block<3, 3>(3, 3) = fi.R.transpose() * fj.R;
            tmp_A.block<3, 2>(3, 6) = fi.R.transpose() * dt * lxly;
            tmp_b.block<3, 1>(3, 0) =
                fj.pre_integration->delta_v - fi.R.transpose() * dt * g0;

            MatrixXd r_A = tmp_A.transpose() * tmp_A;
            VectorXd r_b = tmp_A.transpose() * tmp_b;
            A_ref.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
            b_ref.segment<6>(i * 3) += r_b.head<6>();
            A_ref.bottomRightCorner<2, 2>() += r_A.bottomRightCorner<2, 2>();
            b_ref.tail<2>() += r_b.tail<2>();
            A_ref.block<6, 2>(i * 3, n_ref - 2) += r_A.topRightCorner<6, 2>();
            A_ref.block<2, 6>(n_ref - 2, i * 3) += r_A.bottomLeftCorner<2, 6>();
        }
        x_ref = (A_ref * 1000.0).ldlt().solve(b_ref * 1000.0);
        Vector2d dg = x_ref.segment<2>(n_ref - 2);
        g0 = (g0 + lxly * dg).normalized() * kGravityNorm;
    }

    Vector3d est_v0_body = x_ref.segment<3>(0);
    Vector3d est_v0_world = system_state[0].R * est_v0_body;

    double g_dir_err_deg = std::acos(std::min(1.0, std::max(-1.0, g0.normalized().dot(expected_grav_L0.normalized())))) * 180.0 / M_PI;
    double v0_err = (est_v0_world - true_v0).norm();
    assert(std::abs(g0.norm() - kGravityNorm) < 1e-9);
    assert(g_dir_err_deg < 0.05);
    assert(v0_err < 0.02);

    std::cout << "[PASS] Synthetic 20-frame dynamic alignment: bg_err=" << bg_err
              << " rad/s, g_err=" << g_dir_err_deg << " deg, v0_err=" << v0_err << " m/s\n";
}

}  // namespace

int main() {
    testTangentBasis();
    testPreintegrationDvDbgJacobian();
    testImuInterpolationWeights();
    testDynamicAlignmentAndRefineGravity();
    std::cout << "All D-LI-Init math tests passed.\n";
    return 0;
}
