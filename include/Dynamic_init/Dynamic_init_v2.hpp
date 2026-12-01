#ifndef DYNAMIC_INIT_V2_HPP
#define DYNAMIC_INIT_V2_HPP

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

namespace dli_init_v2 {

struct ImuSample {
    double stamp = 0.0;
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyr = Eigen::Vector3d::Zero();
};

struct PoseState {
    double time = 0.0;
    Eigen::Matrix3d R_I = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_I = Eigen::Vector3d::Zero();
    // 3x3 world-frame position covariance from LiDAR ESIKF posterior
    Eigen::Matrix3d cov_p = Eigen::Matrix3d::Identity() * 1e-4;
};

inline Eigen::Matrix3d skewMat(const Eigen::Vector3d &v) {
    Eigen::Matrix3d m;
    m << 0.0, -v(2), v(1),
         v(2), 0.0, -v(0),
        -v(1), v(0), 0.0;
    return m;
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d &w) {
    double theta = w.norm();
    if (theta < 1e-8) {
        Eigen::Matrix3d W = skewMat(w);
        return Eigen::Matrix3d::Identity() + W + 0.5 * W * W;
    }
    Eigen::Vector3d axis = w / theta;
    return Eigen::AngleAxisd(theta, axis).toRotationMatrix();
}

inline Eigen::Matrix<double, 3, 2> tangentBasis(const Eigen::Vector3d &g0) {
    Eigen::Vector3d a = g0.normalized();
    Eigen::Vector3d tmp(0.0, 0.0, 1.0);
    if (std::abs(a.dot(tmp)) > 0.99) {
        tmp << 1.0, 0.0, 0.0;
    }
    Eigen::Vector3d b = (tmp - a * (a.transpose() * tmp)).normalized();
    Eigen::Vector3d c = a.cross(b);
    Eigen::Matrix<double, 3, 2> bc;
    bc.col(0) = b;
    bc.col(1) = c;
    return bc;
}

/**
 * Midpoint IMU pre-integrator tracking [dp, dq, dv, ba, bg] Jacobians and covariance.
 */
class ImuPreintegratorV2 {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    double sum_dt = 0.0;
    Eigen::Vector3d acc_0 = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyr_0 = Eigen::Vector3d::Zero();
    Eigen::Vector3d linearized_acc = Eigen::Vector3d::Zero();
    Eigen::Vector3d linearized_gyr = Eigen::Vector3d::Zero();
    Eigen::Vector3d linearized_ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d linearized_bg = Eigen::Vector3d::Zero();

    Eigen::Vector3d delta_p = Eigen::Vector3d::Zero();
    Eigen::Quaterniond delta_q = Eigen::Quaterniond::Identity();
    Eigen::Vector3d delta_v = Eigen::Vector3d::Zero();

    Eigen::Matrix<double, 15, 15> jacobian = Eigen::Matrix<double, 15, 15>::Identity();
    Eigen::Matrix<double, 15, 15> covariance = Eigen::Matrix<double, 15, 15>::Zero();
    Eigen::Matrix<double, 18, 18> noise = Eigen::Matrix<double, 18, 18>::Zero();

    std::vector<double> dt_buf;
    std::vector<Eigen::Vector3d> acc_buf;
    std::vector<Eigen::Vector3d> gyr_buf;

    ImuPreintegratorV2() = default;

    ImuPreintegratorV2(const Eigen::Vector3d &_acc_0, const Eigen::Vector3d &_gyr_0,
                       const Eigen::Vector3d &_ba, const Eigen::Vector3d &_bg,
                       double acc_n = 0.05, double gyr_n = 0.005,
                       double acc_w = 1e-3, double gyr_w = 1e-4)
        : acc_0(_acc_0),
          gyr_0(_gyr_0),
          linearized_acc(_acc_0),
          linearized_gyr(_gyr_0),
          linearized_ba(_ba),
          linearized_bg(_bg) {
        noise.setZero();
        noise.block<3, 3>(0, 0) = (acc_n * acc_n) * Eigen::Matrix3d::Identity();
        noise.block<3, 3>(3, 3) = (gyr_n * gyr_n) * Eigen::Matrix3d::Identity();
        noise.block<3, 3>(6, 6) = (acc_n * acc_n) * Eigen::Matrix3d::Identity();
        noise.block<3, 3>(9, 9) = (gyr_n * gyr_n) * Eigen::Matrix3d::Identity();
        noise.block<3, 3>(12, 12) = (acc_w * acc_w) * Eigen::Matrix3d::Identity();
        noise.block<3, 3>(15, 15) = (gyr_w * gyr_w) * Eigen::Matrix3d::Identity();
    }

    void push_back(double dt, const Eigen::Vector3d &acc_1, const Eigen::Vector3d &gyr_1) {
        if (dt <= 0.0) return;
        dt_buf.push_back(dt);
        acc_buf.push_back(acc_1);
        gyr_buf.push_back(gyr_1);
        propagate(dt, acc_1, gyr_1);
    }

    void repropagate(const Eigen::Vector3d &new_ba, const Eigen::Vector3d &new_bg) {
        sum_dt = 0.0;
        acc_0 = linearized_acc;
        gyr_0 = linearized_gyr;
        delta_p.setZero();
        delta_q.setIdentity();
        delta_v.setZero();
        linearized_ba = new_ba;
        linearized_bg = new_bg;
        jacobian.setIdentity();
        covariance.setZero();
        for (size_t i = 0; i < dt_buf.size(); ++i) {
            propagate(dt_buf[i], acc_buf[i], gyr_buf[i]);
        }
    }

    void propagate(double dt, const Eigen::Vector3d &acc_1, const Eigen::Vector3d &gyr_1) {
        Eigen::Vector3d un_acc_0 = delta_q * (acc_0 - linearized_ba);
        Eigen::Vector3d un_gyr = 0.5 * (gyr_0 + gyr_1) - linearized_bg;
        Eigen::Quaterniond result_delta_q =
            delta_q * Eigen::Quaterniond(1.0, 0.5 * un_gyr(0) * dt, 0.5 * un_gyr(1) * dt,
                                         0.5 * un_gyr(2) * dt);
        result_delta_q.normalize();
        Eigen::Vector3d un_acc_1 = result_delta_q * (acc_1 - linearized_ba);
        Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        Eigen::Vector3d result_delta_p = delta_p + delta_v * dt + 0.5 * un_acc * dt * dt;
        Eigen::Vector3d result_delta_v = delta_v + un_acc * dt;

        Eigen::Matrix3d R_w_x = skewMat(un_gyr);
        Eigen::Matrix3d R_a_0_x = skewMat(acc_0 - linearized_ba);
        Eigen::Matrix3d R_a_1_x = skewMat(acc_1 - linearized_ba);
        Eigen::Matrix3d R_0 = delta_q.toRotationMatrix();
        Eigen::Matrix3d R_1 = result_delta_q.toRotationMatrix();

        Eigen::Matrix<double, 15, 15> F = Eigen::Matrix<double, 15, 15>::Zero();
        F.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
        F.block<3, 3>(0, 3) =
            -0.25 * R_0 * R_a_0_x * dt * dt -
            0.25 * R_1 * R_a_1_x * (Eigen::Matrix3d::Identity() - R_w_x * dt) * dt * dt;
        F.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(0, 9) = -0.25 * (R_0 + R_1) * dt * dt;
        F.block<3, 3>(0, 12) = 0.25 * R_1 * R_a_1_x * dt * dt * dt;
        F.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() - R_w_x * dt;
        F.block<3, 3>(3, 12) = -Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(6, 3) =
            -0.5 * R_0 * R_a_0_x * dt -
            0.5 * R_1 * R_a_1_x * (Eigen::Matrix3d::Identity() - R_w_x * dt) * dt;
        F.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity();
        F.block<3, 3>(6, 9) = -0.5 * (R_0 + R_1) * dt;
        F.block<3, 3>(6, 12) = 0.5 * R_1 * R_a_1_x * dt * dt;
        F.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity();
        F.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity();

        Eigen::Matrix<double, 15, 18> V = Eigen::Matrix<double, 15, 18>::Zero();
        V.block<3, 3>(0, 0) = 0.25 * R_0 * dt * dt;
        V.block<3, 3>(0, 3) = -0.125 * R_1 * R_a_1_x * dt * dt * dt;
        V.block<3, 3>(0, 6) = 0.25 * R_1 * dt * dt;
        V.block<3, 3>(0, 9) = V.block<3, 3>(0, 3);
        V.block<3, 3>(3, 3) = 0.5 * Eigen::Matrix3d::Identity() * dt;
        V.block<3, 3>(3, 9) = 0.5 * Eigen::Matrix3d::Identity() * dt;
        V.block<3, 3>(6, 0) = 0.5 * R_0 * dt;
        V.block<3, 3>(6, 3) = -0.25 * R_1 * R_a_1_x * dt * dt;
        V.block<3, 3>(6, 6) = 0.5 * R_1 * dt;
        V.block<3, 3>(6, 9) = V.block<3, 3>(6, 3);
        V.block<3, 3>(9, 12) = Eigen::Matrix3d::Identity() * dt;
        V.block<3, 3>(12, 15) = Eigen::Matrix3d::Identity() * dt;

        jacobian = F * jacobian;
        covariance = F * covariance * F.transpose() + V * noise * V.transpose();

        delta_p = result_delta_p;
        delta_q = result_delta_q;
        delta_v = result_delta_v;
        sum_dt += dt;
        acc_0 = acc_1;
        gyr_0 = gyr_1;
    }

    Eigen::Matrix<double, 6, 6> pvCovariance() const {
        Eigen::Matrix<double, 6, 6> C;
        C.block<3, 3>(0, 0) = covariance.block<3, 3>(0, 0);
        C.block<3, 3>(0, 3) = covariance.block<3, 3>(0, 6);
        C.block<3, 3>(3, 0) = covariance.block<3, 3>(6, 0);
        C.block<3, 3>(3, 3) = covariance.block<3, 3>(6, 6);
        return C;
    }
};

/**
 * Improvement 1: Intra-scan 2nd-order IMU trajectory for rotational & nonlinear
 * translational deskewing (both Pass-0 without g/v0 and Pass-1+ with known g/v0).
 */
class IntraScanImuTrajectory {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    struct Node {
        double tau = 0.0;  // seconds from scan_beg
        Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
        Eigen::Vector3d dv_sf = Eigen::Vector3d::Zero();
        Eigen::Vector3d dp_sf = Eigen::Vector3d::Zero();
        Eigen::Vector3d dp_dev = Eigen::Vector3d::Zero();
        Eigen::Vector3d gyr = Eigen::Vector3d::Zero();
        Eigen::Vector3d acc_rot = Eigen::Vector3d::Zero();
    };

    double scan_beg = 0.0;
    double scan_dt = 0.0;
    Eigen::Vector3d mean_sf_acc = Eigen::Vector3d::Zero();
    std::vector<Node> nodes;

    void build(double t_beg, double t_end, const std::vector<ImuSample> &imu_samples,
               const Eigen::Vector3d &ba, const Eigen::Vector3d &bg) {
        nodes.clear();
        scan_beg = t_beg;
        scan_dt = std::max(0.0, t_end - t_beg);

        Node n0;
        n0.tau = 0.0;
        if (!imu_samples.empty()) {
            n0.gyr = imu_samples.front().gyr - bg;
            n0.acc_rot = imu_samples.front().acc - ba;
        }
        nodes.push_back(n0);

        if (imu_samples.size() < 2 || scan_dt <= 1e-6) {
            mean_sf_acc.setZero();
            return;
        }

        // Interpolate IMU at exact t_beg and t_end, collecting interior knots
        std::vector<ImuSample> seg;
        auto sampleAt = [&](double t) -> ImuSample {
            if (t <= imu_samples.front().stamp) {
                ImuSample s = imu_samples.front();
                s.stamp = t;
                return s;
            }
            if (t >= imu_samples.back().stamp) {
                ImuSample s = imu_samples.back();
                s.stamp = t;
                return s;
            }
            auto it = std::lower_bound(
                imu_samples.begin(), imu_samples.end(), t,
                [](const ImuSample &a, double tv) { return a.stamp < tv; });
            if (it == imu_samples.begin()) {
                ImuSample s = *it;
                s.stamp = t;
                return s;
            }
            const ImuSample &p1 = *it;
            const ImuSample &p0 = *(it - 1);
            double denom = p1.stamp - p0.stamp;
            double alpha = (denom > 1e-9) ? (t - p0.stamp) / denom : 0.0;
            ImuSample s;
            s.stamp = t;
            s.acc = (1.0 - alpha) * p0.acc + alpha * p1.acc;
            s.gyr = (1.0 - alpha) * p0.gyr + alpha * p1.gyr;
            return s;
        };

        seg.push_back(sampleAt(t_beg));
        for (const auto &s : imu_samples) {
            if (s.stamp > t_beg + 1e-7 && s.stamp < t_end - 1e-7) {
                seg.push_back(s);
            }
        }
        seg.push_back(sampleAt(t_end));

        nodes.clear();
        Node cur;
        cur.tau = 0.0;
        cur.gyr = seg.front().gyr - bg;
        cur.acc_rot = seg.front().acc - ba;
        nodes.push_back(cur);

        for (size_t i = 0; i + 1 < seg.size(); ++i) {
            double dt = seg[i + 1].stamp - seg[i].stamp;
            if (dt <= 1e-9) continue;
            Eigen::Vector3d w0 = seg[i].gyr - bg;
            Eigen::Vector3d w1 = seg[i + 1].gyr - bg;
            Eigen::Vector3d w_avg = 0.5 * (w0 + w1);

            Eigen::Vector3d a0_rot = cur.dR * (seg[i].acc - ba);
            Eigen::Matrix3d dR_next = cur.dR * expSO3(w_avg * dt);
            Eigen::Vector3d a1_rot = dR_next * (seg[i + 1].acc - ba);
            Eigen::Vector3d a_avg = 0.5 * (a0_rot + a1_rot);

            Node next_node;
            next_node.tau = seg[i + 1].stamp - t_beg;
            next_node.dR = dR_next;
            next_node.dp_sf = cur.dp_sf + cur.dv_sf * dt + 0.5 * a_avg * dt * dt;
            next_node.dv_sf = cur.dv_sf + a_avg * dt;
            next_node.gyr = w1;
            next_node.acc_rot = a1_rot;
            nodes.push_back(next_node);
            cur = next_node;
        }

        mean_sf_acc = (scan_dt > 1e-6)
                          ? Eigen::Vector3d(nodes.back().dv_sf / scan_dt)
                          : Eigen::Vector3d::Zero();
        for (auto &n : nodes) {
            n.dp_dev = n.dp_sf - 0.5 * mean_sf_acc * n.tau * n.tau;
        }
    }

    Eigen::Matrix3d endDeltaR() const {
        return nodes.empty() ? Eigen::Matrix3d::Identity() : nodes.back().dR;
    }

    Eigen::Vector3d endDeltaVsf() const {
        return nodes.empty() ? Eigen::Vector3d::Zero() : nodes.back().dv_sf;
    }

    Eigen::Vector3d endDeltaPsf() const {
        return nodes.empty() ? Eigen::Vector3d::Zero() : nodes.back().dp_sf;
    }

    void evalAtTau(double tau_in, Eigen::Matrix3d &dR_out,
                   Eigen::Vector3d &dp_sf_out, Eigen::Vector3d &dp_dev_out) const {
        if (nodes.empty()) {
            dR_out.setIdentity();
            dp_sf_out.setZero();
            dp_dev_out.setZero();
            return;
        }
        double tau = std::max(0.0, std::min(scan_dt, tau_in));
        if (nodes.size() == 1 || tau <= 0.0) {
            dR_out = nodes.front().dR;
            dp_sf_out = nodes.front().dp_sf;
            dp_dev_out = nodes.front().dp_dev;
            return;
        }
        auto it = std::lower_bound(
            nodes.begin(), nodes.end(), tau,
            [](const Node &n, double tv) { return n.tau < tv; });
        if (it == nodes.end()) {
            dR_out = nodes.back().dR;
            dp_sf_out = nodes.back().dp_sf;
            dp_dev_out = nodes.back().dp_dev;
            return;
        }
        if (it == nodes.begin()) {
            dR_out = it->dR;
            dp_sf_out = it->dp_sf;
            dp_dev_out = it->dp_dev;
            return;
        }
        const Node &n0 = *(it - 1);
        const Node &n1 = *it;
        double seg_dt = n1.tau - n0.tau;
        double dt = tau - n0.tau;
        double alpha = (seg_dt > 1e-9) ? (dt / seg_dt) : 0.0;
        dR_out = n0.dR * expSO3(0.5 * (n0.gyr + n1.gyr) * dt);
        dp_sf_out = n0.dp_sf + n0.dv_sf * dt + 0.5 * (0.5 * (n0.acc_rot + n1.acc_rot)) * dt * dt;
        dp_dev_out = (1.0 - alpha) * n0.dp_dev + alpha * n1.dp_dev;
    }

    /**
     * Pass-0 deskewing (to scan-end LiDAR frame):
     * - Rotation from exact IMU gyro;
     * - Translation from linear endpoint interpolation + nonlinear IMU deviation
     *   (when use_imu_nonlinear == true).
     */
    Eigen::Vector3d deskewPass0ToEnd(double tau, const Eigen::Vector3d &p_L_raw,
                                    const Eigen::Matrix3d &R_I_0,
                                    const Eigen::Vector3d &p_I_0,
                                    const Eigen::Matrix3d &R_I_end,
                                    const Eigen::Vector3d &p_I_end,
                                    const Eigen::Matrix3d &R_IL,
                                    const Eigen::Vector3d &t_IL,
                                    bool use_imu_nonlinear) const {
        Eigen::Matrix3d dR_tau, dR_end = endDeltaR();
        Eigen::Vector3d dp_sf_tau, dp_dev_tau;
        evalAtTau(tau, dR_tau, dp_sf_tau, dp_dev_tau);

        double s = (scan_dt > 1e-9) ? std::max(0.0, std::min(1.0, tau / scan_dt)) : 1.0;
        Eigen::Matrix3d R_I_tau = R_I_0 * dR_tau;
        Eigen::Vector3d p_I_tau = (1.0 - s) * p_I_0 + s * p_I_end;
        if (use_imu_nonlinear && !nodes.empty()) {
            Eigen::Vector3d dp_dev_end = nodes.back().dp_dev;
            p_I_tau += R_I_0 * (dp_dev_tau - s * dp_dev_end);
        }

        // Transform raw point in LiDAR(tau) -> World -> IMU(end) -> LiDAR(end)
        Eigen::Vector3d p_world = p_I_tau + R_I_tau * (R_IL * p_L_raw + t_IL);
        Eigen::Vector3d p_I_end_local = R_I_end.transpose() * (p_world - p_I_end);
        return R_IL.transpose() * (p_I_end_local - t_IL);
    }

    /**
     * Pass-1+ exact ballistic deskewing (to scan-end LiDAR frame) given v_I_0 and g_world.
     */
    Eigen::Vector3d deskewWithDynamicsToEnd(double tau, const Eigen::Vector3d &p_L_raw,
                                            const Eigen::Matrix3d &R_I_0,
                                            const Eigen::Vector3d &p_I_0,
                                            const Eigen::Vector3d &v_I_0,
                                            const Eigen::Vector3d &g_world,
                                            const Eigen::Matrix3d &R_IL,
                                            const Eigen::Vector3d &t_IL) const {
        Eigen::Matrix3d dR_tau;
        Eigen::Vector3d dp_sf_tau, dp_dev_tau;
        evalAtTau(tau, dR_tau, dp_sf_tau, dp_dev_tau);

        Eigen::Matrix3d R_I_tau = R_I_0 * dR_tau;
        Eigen::Vector3d p_I_tau = p_I_0 + v_I_0 * tau + 0.5 * g_world * tau * tau + R_I_0 * dp_sf_tau;

        Eigen::Matrix3d R_I_end = R_I_0 * endDeltaR();
        Eigen::Vector3d p_I_end =
            p_I_0 + v_I_0 * scan_dt + 0.5 * g_world * scan_dt * scan_dt + R_I_0 * endDeltaPsf();

        Eigen::Vector3d p_world = p_I_tau + R_I_tau * (R_IL * p_L_raw + t_IL);
        Eigen::Vector3d p_I_end_local = R_I_end.transpose() * (p_world - p_I_end);
        return R_IL.transpose() * (p_I_end_local - t_IL);
    }
};

/**
 * Global-optimal solver for min ||g||=g_norm  g^T M g - 2 m^T g
 * via eigendecomposition + safeguarded Newton-bisection on secular equation
 * (handles the hard case cleanly).
 */
inline Eigen::Vector3d solveSphericalQCQP(const Eigen::Matrix3d &M_in,
                                          const Eigen::Vector3d &m,
                                          double g_norm) {
    Eigen::Matrix3d M = 0.5 * (M_in + M_in.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(M);
    Eigen::Matrix3d Q = eig.eigenvectors();
    Eigen::Vector3d d = eig.eigenvalues();  // ascending d(0) <= d(1) <= d(2)
    Eigen::Vector3d m_tilde = Q.transpose() * m;

    if (m.norm() < 1e-14) {
        return Q.col(0) * g_norm;
    }

    auto secular = [&](double lambda) -> double {
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) {
            double denom = d(a) + lambda;
            sum += (m_tilde(a) * m_tilde(a)) / (denom * denom);
        }
        return sum - g_norm * g_norm;
    };

    auto secularDeriv = [&](double lambda) -> double {
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) {
            double denom = d(a) + lambda;
            sum += -2.0 * (m_tilde(a) * m_tilde(a)) / (denom * denom * denom);
        }
        return sum;
    };

    // Check hard-case condition when m_tilde(0) is near zero
    const double hard_eps = 1e-11 * (m_tilde.norm() + 1.0);
    if (std::abs(m_tilde(0)) <= hard_eps) {
        double lambda_hard = -d(0);
        double partial_sq = 0.0;
        Eigen::Vector3d g_tilde = Eigen::Vector3d::Zero();
        for (int a = 1; a < 3; ++a) {
            double gap = d(a) - d(0);
            if (gap > 1e-12) {
                g_tilde(a) = m_tilde(a) / gap;
                partial_sq += g_tilde(a) * g_tilde(a);
            }
        }
        if (partial_sq <= g_norm * g_norm) {
            double rem = std::sqrt(std::max(0.0, g_norm * g_norm - partial_sq));
            g_tilde(0) = (m_tilde(0) >= 0.0) ? rem : -rem;
            return (Q * g_tilde).normalized() * g_norm;
        }
    }

    // Solve secular(lambda) == 0 on (-d(0), +inf)
    double scale = std::max(1.0, d.cwiseAbs().maxCoeff());
    double lo = -d(0) + 1e-12 * scale;
    while (secular(lo) < 0.0 && (lo + d(0)) > 1e-16 * scale) {
        lo = -d(0) + 0.1 * (lo + d(0));
    }
    if (secular(lo) < 0.0) {
        // Fallback hard-case boundary
        Eigen::Vector3d g_tilde = Eigen::Vector3d::Zero();
        double partial_sq = 0.0;
        for (int a = 1; a < 3; ++a) {
            double gap = d(a) - d(0);
            if (gap > 1e-12) {
                g_tilde(a) = m_tilde(a) / gap;
                partial_sq += g_tilde(a) * g_tilde(a);
            }
        }
        double rem = std::sqrt(std::max(0.0, g_norm * g_norm - partial_sq));
        g_tilde(0) = (m_tilde(0) >= 0.0) ? rem : -rem;
        return (Q * g_tilde).normalized() * g_norm;
    }

    double hi = -d(0) + m_tilde.norm() / g_norm + scale;
    while (secular(hi) > 0.0) {
        hi = -d(0) + 2.0 * (hi + d(0));
    }

    double lambda = 0.5 * (lo + hi);
    for (int iter = 0; iter < 60; ++iter) {
        double f = secular(lambda);
        if (std::abs(f) < 1e-12 * g_norm * g_norm) break;
        if (f > 0.0) lo = lambda;
        else hi = lambda;

        double df = secularDeriv(lambda);
        double cand = (std::abs(df) > 1e-18) ? (lambda - f / df) : 0.5 * (lo + hi);
        if (cand <= lo || cand >= hi || !std::isfinite(cand)) {
            lambda = 0.5 * (lo + hi);
        } else {
            lambda = cand;
        }
        if (hi - lo < 1e-13 * (1.0 + std::abs(lambda))) break;
    }

    Eigen::Vector3d g_tilde;
    for (int a = 0; a < 3; ++a) {
        g_tilde(a) = m_tilde(a) / (d(a) + lambda);
    }
    return (Q * g_tilde).normalized() * g_norm;
}

struct InitConfigV2 {
    double gravity_norm = 9.81;
    bool use_imu_analytical_undistort = true;
    bool use_qcqp_map_ba = true;
    bool use_anisotropic_cov_irls = true;
    bool use_adaptive_window = true;
    bool use_mad_adaptive_cauchy = true;  // Scale-normalized Cauchy IRLS via chi2_6 median
    bool enable_ba_prior = true;          // Disable to test unregularized-ba degeneracy

    double sigma_ba_prior = 0.20;  // m/s^2 Gaussian MAP prior on accelerometer bias
    double sigma_bg_prior = 0.20;  // rad/s weak MAP prior on gyro bias
    double cauchy_c2 = 12.59;      // ~chi2_{6, 0.95} for 6-DoF pre-integration residual
    int irls_iters = 3;

    int min_window_frames = 10;       // ~1.0s physical 1/T^2 + MAD sweet spot
    int max_window_frames = 20;       // ~2.0s bounded latency cap
    double target_grav_cond_deg = 1.25;  // Fast-handoff gate on conditional sigma_{g|ba}
    double target_vel_sigma = 0.25;      // Fast-handoff gate on sigma_v0 (m/s)
};

struct InitResultV2 {
    bool success = false;
    int frames_used = 0;
    Eigen::Vector3d g_world = Eigen::Vector3d(0.0, 0.0, -9.81);
    Eigen::Vector3d v0_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> velocities_world;

    // Posterior handoff covariances for direct FAST-LIO2 ESIKF initialization
    Eigen::Matrix2d cov_g_tangent = Eigen::Matrix2d::Identity();
    Eigen::Matrix3d cov_v0 = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d cov_ba = Eigen::Matrix3d::Identity() * 0.04;

    // Uncertainty diagnostics
    double sigma_grav_deg = 180.0;       // Marginal gravity uncertainty (jointly with ba)
    double sigma_grav_cond_deg = 180.0;  // Conditional gravity uncertainty (fixing ba)
    double sigma_v0 = 100.0;
    double min_grav_info_eig = 0.0;
    double objective_cost = 0.0;
};

class DynamicInitializerV2 {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /**
     * Solve gyro bias using rotation constraints q_ij ~ delta_q(bg).
     */
    static Eigen::Vector3d solveGyroBias(
        const std::vector<PoseState> &states,
        std::vector<ImuPreintegratorV2> &preints,
        double sigma_bg_prior = 0.20,
        int gn_iters = 2) {
        if (states.size() < 2 || preints.size() != states.size() - 1) {
            return Eigen::Vector3d::Zero();
        }
        Eigen::Vector3d bg = preints.front().linearized_bg;
        double prior_w = (sigma_bg_prior > 0.0) ? 1.0 / (sigma_bg_prior * sigma_bg_prior) : 0.0;

        for (int it = 0; it < gn_iters; ++it) {
            Eigen::Matrix3d A = prior_w * Eigen::Matrix3d::Identity();
            Eigen::Vector3d b = -prior_w * bg;
            for (size_t k = 0; k < preints.size(); ++k) {
                Eigen::Quaterniond q_ij(states[k].R_I.transpose() * states[k + 1].R_I);
                Eigen::Matrix3d J_q_bg = preints[k].jacobian.block<3, 3>(3, 12);
                Eigen::Vector3d r_q = 2.0 * (preints[k].delta_q.inverse() * q_ij).vec();
                Eigen::Matrix3d W_q = Eigen::Matrix3d::Identity();
                Eigen::Matrix3d cov_q = preints[k].covariance.block<3, 3>(3, 3);
                if (cov_q.trace() > 1e-12) {
                    W_q = (cov_q + 1e-6 * Eigen::Matrix3d::Identity()).inverse();
                }
                A += J_q_bg.transpose() * W_q * J_q_bg;
                b += J_q_bg.transpose() * W_q * r_q;
            }
            Eigen::Vector3d delta_bg = A.ldlt().solve(b);
            if (!delta_bg.allFinite()) break;
            bg += delta_bg;
            for (auto &pi : preints) {
                pi.repropagate(pi.linearized_ba, bg);
            }
            if (delta_bg.norm() < 1e-6) break;
        }
        return bg;
    }

    /**
     * Baseline V1-style alignment: isotropic weights, no ba estimation,
     * unconstrained linear solve + 4-step tangent-space gravity refinement.
     */
    static InitResultV2 solveBaselineV1(
        const std::vector<PoseState> &states,
        const std::vector<ImuPreintegratorV2> &preints,
        const InitConfigV2 &cfg) {
        InitResultV2 res;
        int n_poses = static_cast<int>(states.size());
        if (n_poses < 2 || static_cast<int>(preints.size()) != n_poses - 1) return res;
        res.frames_used = n_poses;

        int n_state = n_poses * 3 + 3;
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n_state, n_state);
        Eigen::VectorXd b = Eigen::VectorXd::Zero(n_state);

        for (int i = 0; i < n_poses - 1; ++i) {
            const auto &fi = states[i];
            const auto &fj = states[i + 1];
            const auto &pi = preints[i];
            double dt = pi.sum_dt;

            Eigen::MatrixXd tmp_A = Eigen::MatrixXd::Zero(6, 9);
            Eigen::VectorXd tmp_b = Eigen::VectorXd::Zero(6);
            // Residual using world-frame velocities and physical gravity g_w:
            //   R_i^T v_i * dt + 0.5 * dt^2 * R_i^T g_w = R_i^T (p_j - p_i) - dp
            //  -R_i^T v_i + R_i^T v_j - dt * R_i^T g_w = dv
            tmp_A.block<3, 3>(0, 0) = dt * fi.R_I.transpose();
            tmp_A.block<3, 3>(0, 6) = 0.5 * dt * dt * fi.R_I.transpose();
            tmp_b.block<3, 1>(0, 0) = fi.R_I.transpose() * (fj.p_I - fi.p_I) - pi.delta_p;

            tmp_A.block<3, 3>(3, 0) = -fi.R_I.transpose();
            tmp_A.block<3, 3>(3, 3) = fi.R_I.transpose();
            tmp_A.block<3, 3>(3, 6) = -dt * fi.R_I.transpose();
            tmp_b.block<3, 1>(3, 0) = pi.delta_v;

            Eigen::MatrixXd r_A = tmp_A.transpose() * tmp_A;
            Eigen::VectorXd r_b = tmp_A.transpose() * tmp_b;
            A.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
            b.segment<6>(i * 3) += r_b.head<6>();
            A.bottomRightCorner<3, 3>() += r_A.bottomRightCorner<3, 3>();
            b.tail<3>() += r_b.tail<3>();
            A.block<6, 3>(i * 3, n_state - 3) += r_A.topRightCorner<6, 3>();
            A.block<3, 6>(n_state - 3, i * 3) += r_A.bottomLeftCorner<3, 6>();
        }

        Eigen::VectorXd x = (A * 1000.0).ldlt().solve(b * 1000.0);
        if (!x.allFinite()) return res;

        Eigen::Vector3d g = x.segment<3>(n_state - 3);
        if (g.norm() < 1e-3) return res;
        Eigen::Vector3d g0 = g.normalized() * cfg.gravity_norm;

        int n_ref = n_poses * 3 + 2;
        Eigen::VectorXd x_ref(n_ref);
        for (int k = 0; k < 4; ++k) {
            Eigen::MatrixXd A_ref = Eigen::MatrixXd::Zero(n_ref, n_ref);
            Eigen::VectorXd b_ref = Eigen::VectorXd::Zero(n_ref);
            Eigen::Matrix<double, 3, 2> lxly = tangentBasis(g0);
            for (int i = 0; i < n_poses - 1; ++i) {
                const auto &fi = states[i];
                const auto &fj = states[i + 1];
                const auto &pi = preints[i];
                double dt = pi.sum_dt;

                Eigen::MatrixXd tmp_A = Eigen::MatrixXd::Zero(6, 8);
                Eigen::VectorXd tmp_b = Eigen::VectorXd::Zero(6);
                tmp_A.block<3, 3>(0, 0) = dt * fi.R_I.transpose();
                tmp_A.block<3, 2>(0, 6) = 0.5 * dt * dt * fi.R_I.transpose() * lxly;
                tmp_b.block<3, 1>(0, 0) =
                    fi.R_I.transpose() * (fj.p_I - fi.p_I) - pi.delta_p -
                    0.5 * dt * dt * fi.R_I.transpose() * g0;

                tmp_A.block<3, 3>(3, 0) = -fi.R_I.transpose();
                tmp_A.block<3, 3>(3, 3) = fi.R_I.transpose();
                tmp_A.block<3, 2>(3, 6) = -dt * fi.R_I.transpose() * lxly;
                tmp_b.block<3, 1>(3, 0) = pi.delta_v + dt * fi.R_I.transpose() * g0;

                Eigen::MatrixXd r_A = tmp_A.transpose() * tmp_A;
                Eigen::VectorXd r_b = tmp_A.transpose() * tmp_b;
                A_ref.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
                b_ref.segment<6>(i * 3) += r_b.head<6>();
                A_ref.bottomRightCorner<2, 2>() += r_A.bottomRightCorner<2, 2>();
                b_ref.tail<2>() += r_b.tail<2>();
                A_ref.block<6, 2>(i * 3, n_ref - 2) += r_A.topRightCorner<6, 2>();
                A_ref.block<2, 6>(n_ref - 2, i * 3) += r_A.bottomLeftCorner<2, 6>();
            }
            x_ref = (A_ref * 1000.0).ldlt().solve(b_ref * 1000.0);
            if (!x_ref.allFinite()) return res;
            Eigen::Vector2d dg = x_ref.segment<2>(n_ref - 2);
            g0 = (g0 + lxly * dg).normalized() * cfg.gravity_norm;
        }

        res.success = true;
        res.g_world = g0;
        res.v0_world = x_ref.segment<3>(0);
        res.bg = preints.front().linearized_bg;
        res.ba = Eigen::Vector3d::Zero();
        res.velocities_world.resize(n_poses);
        for (int i = 0; i < n_poses; ++i) {
            res.velocities_world[i] = x_ref.segment<3>(i * 3);
        }
        return res;
    }

    /**
     * Improvements 2 & 3: Schur complement elimination + spherical QCQP global gravity
     * + MAP accelerometer bias prior + bidirectional anisotropic LiDAR+IMU covariance
     * + Cauchy IRLS robust kernel + observability metrics.
     */
    static InitResultV2 solveQCQPAndMAP(
        const std::vector<PoseState> &states,
        const std::vector<ImuPreintegratorV2> &preints,
        const InitConfigV2 &cfg) {
        InitResultV2 res;
        int n_poses = static_cast<int>(states.size());
        int n_edges = n_poses - 1;
        if (n_poses < 2 || static_cast<int>(preints.size()) != n_edges) return res;
        res.frames_used = n_poses;

        // Unconstrained u = [v_0, ..., v_{N-1}, b_a] (dim 3N + 3)
        int dim_u = n_poses * 3 + 3;
        int idx_ba = n_poses * 3;

        // Precompute per-edge information matrices W_k (6x6)
        std::vector<Eigen::Matrix<double, 6, 6>> base_W(n_edges);
        for (int k = 0; k < n_edges; ++k) {
            if (cfg.use_anisotropic_cov_irls) {
                Eigen::Matrix<double, 6, 6> Sigma = preints[k].pvCovariance();
                Eigen::Matrix3d cov_p_i =
                    states[k].R_I.transpose() * (states[k].cov_p + states[k + 1].cov_p) * states[k].R_I;
                Sigma.block<3, 3>(0, 0) += cov_p_i;
                Sigma += 1e-6 * Eigen::Matrix<double, 6, 6>::Identity();
                base_W[k] = Sigma.inverse();
            } else {
                Eigen::Matrix<double, 6, 6> Sigma = preints[k].pvCovariance();
                Sigma.block<3, 3>(0, 0) += 0.0004 * Eigen::Matrix3d::Identity();  // isotropic (2 cm)^2
                Sigma += 1e-6 * Eigen::Matrix<double, 6, 6>::Identity();
                base_W[k] = Sigma.inverse();
            }
        }

        std::vector<double> irls_weights(n_edges, 1.0);
        int max_irls = cfg.use_anisotropic_cov_irls ? std::max(1, cfg.irls_iters) : 1;

        Eigen::Vector3d g_star = Eigen::Vector3d(0.0, 0.0, -cfg.gravity_norm);
        Eigen::VectorXd u_star = Eigen::VectorXd::Zero(dim_u);
        Eigen::MatrixXd H_uu_last;
        Eigen::MatrixXd H_ug_last;
        Eigen::Matrix3d H_gg_last = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d M_last = Eigen::Matrix3d::Zero();

        for (int irls = 0; irls < max_irls; ++irls) {
            Eigen::MatrixXd H_uu = Eigen::MatrixXd::Zero(dim_u, dim_u);
            Eigen::MatrixXd H_ug = Eigen::MatrixXd::Zero(dim_u, 3);
            Eigen::Matrix3d H_gg = Eigen::Matrix3d::Zero();
            Eigen::VectorXd b_u = Eigen::VectorXd::Zero(dim_u);
            Eigen::Vector3d b_g = Eigen::Vector3d::Zero();

            // Gaussian MAP prior on b_a: ||b_a||^2 / sigma_ba_prior^2
            if (!cfg.enable_ba_prior) {
                H_uu.block<3, 3>(idx_ba, idx_ba) += 1e-4 * Eigen::Matrix3d::Identity();
            } else if (cfg.sigma_ba_prior > 0.0) {
                double w_ba = 1.0 / (cfg.sigma_ba_prior * cfg.sigma_ba_prior);
                H_uu.block<3, 3>(idx_ba, idx_ba) += w_ba * Eigen::Matrix3d::Identity();
            } else {
                H_uu.block<3, 3>(idx_ba, idx_ba) += 1e8 * Eigen::Matrix3d::Identity();
            }

            for (int k = 0; k < n_edges; ++k) {
                const auto &fi = states[k];
                const auto &fj = states[k + 1];
                const auto &pi = preints[k];
                double dt = pi.sum_dt;

                Eigen::Matrix<double, 6, 9> A_local = Eigen::Matrix<double, 6, 9>::Zero();
                Eigen::Matrix<double, 6, 3> A_g = Eigen::Matrix<double, 6, 3>::Zero();
                Eigen::Matrix<double, 6, 1> y_k = Eigen::Matrix<double, 6, 1>::Zero();

                Eigen::Matrix3d J_p_ba = pi.jacobian.block<3, 3>(0, 9);
                Eigen::Matrix3d J_v_ba = pi.jacobian.block<3, 3>(6, 9);
                Eigen::Matrix3d R_iT = fi.R_I.transpose();

                // Position equation:
                //   dt * R_i^T * v_i + J_p_ba * b_a + 0.5*dt^2 * R_i^T * g_w
                //   = R_i^T*(p_j - p_i) - (delta_p - J_p_ba * linearized_ba)
                A_local.block<3, 3>(0, 0) = dt * R_iT;
                A_local.block<3, 3>(0, 6) = J_p_ba;
                A_g.block<3, 3>(0, 0) = 0.5 * dt * dt * R_iT;
                y_k.block<3, 1>(0, 0) =
                    R_iT * (fj.p_I - fi.p_I) - (pi.delta_p - J_p_ba * pi.linearized_ba);

                // Velocity equation:
                //  -R_i^T * v_i + R_i^T * v_j - J_v_ba * b_a - dt * R_i^T * g_w
                //   = delta_v - J_v_ba * linearized_ba
                A_local.block<3, 3>(3, 0) = -R_iT;
                A_local.block<3, 3>(3, 3) = R_iT;
                A_local.block<3, 3>(3, 6) = -J_v_ba;
                A_g.block<3, 3>(3, 0) = -dt * R_iT;
                y_k.block<3, 1>(3, 0) = pi.delta_v - J_v_ba * pi.linearized_ba;

                Eigen::Matrix<double, 6, 6> W = irls_weights[k] * base_W[k];
                Eigen::Matrix<double, 9, 9> r_uu = A_local.transpose() * W * A_local;
                Eigen::Matrix<double, 9, 3> r_ug = A_local.transpose() * W * A_g;
                Eigen::Matrix<double, 9, 1> r_bu = A_local.transpose() * W * y_k;

                // Scatter 9x9 into [v_i, v_{i+1}, b_a]
                H_uu.block<6, 6>(k * 3, k * 3) += r_uu.block<6, 6>(0, 0);
                H_uu.block<6, 3>(k * 3, idx_ba) += r_uu.block<6, 3>(0, 6);
                H_uu.block<3, 6>(idx_ba, k * 3) += r_uu.block<3, 6>(6, 0);
                H_uu.block<3, 3>(idx_ba, idx_ba) += r_uu.block<3, 3>(6, 6);

                H_ug.block<6, 3>(k * 3, 0) += r_ug.block<6, 3>(0, 0);
                H_ug.block<3, 3>(idx_ba, 0) += r_ug.block<3, 3>(6, 0);

                b_u.segment<6>(k * 3) += r_bu.segment<6>(0);
                b_u.segment<3>(idx_ba) += r_bu.segment<3>(6);

                H_gg += A_g.transpose() * W * A_g;
                b_g += A_g.transpose() * W * y_k;
            }

            Eigen::LDLT<Eigen::MatrixXd> ldlt_uu(H_uu);
            if (ldlt_uu.info() != Eigen::Success) return res;

            Eigen::MatrixXd H_uu_inv_H_ug = ldlt_uu.solve(H_ug);
            Eigen::VectorXd H_uu_inv_b_u = ldlt_uu.solve(b_u);

            Eigen::Matrix3d M = H_gg - H_ug.transpose() * H_uu_inv_H_ug;
            Eigen::Vector3d m = b_g - H_ug.transpose() * H_uu_inv_b_u;

            g_star = solveSphericalQCQP(M, m, cfg.gravity_norm);
            u_star = H_uu_inv_b_u - H_uu_inv_H_ug * g_star;
            H_uu_last = H_uu;
            H_ug_last = H_ug;
            H_gg_last = H_gg;
            M_last = M;

            // Update Cauchy IRLS weights for next round
            if (cfg.use_anisotropic_cov_irls && irls + 1 < max_irls) {
                std::vector<double> d2_vec(n_edges, 0.0);
                for (int k = 0; k < n_edges; ++k) {
                    const auto &fi = states[k];
                    const auto &fj = states[k + 1];
                    const auto &pi = preints[k];
                    double dt = pi.sum_dt;
                    Eigen::Matrix3d R_iT = fi.R_I.transpose();
                    Eigen::Matrix3d J_p_ba = pi.jacobian.block<3, 3>(0, 9);
                    Eigen::Matrix3d J_v_ba = pi.jacobian.block<3, 3>(6, 9);

                    Eigen::Vector3d v_i = u_star.segment<3>(k * 3);
                    Eigen::Vector3d v_j = u_star.segment<3>((k + 1) * 3);
                    Eigen::Vector3d b_a = u_star.segment<3>(idx_ba);

                    Eigen::Matrix<double, 6, 1> r_k;
                    r_k.head<3>() =
                        dt * R_iT * v_i + 0.5 * dt * dt * R_iT * g_star + J_p_ba * b_a -
                        (R_iT * (fj.p_I - fi.p_I) - (pi.delta_p - J_p_ba * pi.linearized_ba));
                    r_k.tail<3>() =
                        -R_iT * v_i + R_iT * v_j - dt * R_iT * g_star - J_v_ba * b_a -
                        (pi.delta_v - J_v_ba * pi.linearized_ba);

                    d2_vec[k] = std::max(0.0, (r_k.transpose() * base_W[k] * r_k)(0, 0));
                }

                double robust_scale = 1.0;
                if (cfg.use_mad_adaptive_cauchy && n_edges >= 3) {
                    std::vector<double> d2_sorted = d2_vec;
                    size_t mid = d2_sorted.size() / 2;
                    std::nth_element(d2_sorted.begin(), d2_sorted.begin() + mid, d2_sorted.end());
                    double med_d2 = d2_sorted[mid];
                    robust_scale = std::max(1.0, med_d2 / 5.3481);  // median of chi2_6 is 5.3481
                }
                double weight_scale = std::min(robust_scale, 25.0);
                double c2_scaled = cfg.cauchy_c2 * robust_scale;
                for (int k = 0; k < n_edges; ++k) {
                    irls_weights[k] = (1.0 / weight_scale) / (1.0 + d2_vec[k] / c2_scaled);
                }
            }
        }

        if (!u_star.allFinite() || !g_star.allFinite()) return res;

        res.success = true;
        res.g_world = g_star;
        res.v0_world = u_star.segment<3>(0);
        res.ba = u_star.segment<3>(idx_ba);
        res.bg = preints.front().linearized_bg;
        res.velocities_world.resize(n_poses);
        for (int i = 0; i < n_poses; ++i) {
            res.velocities_world[i] = u_star.segment<3>(i * 3);
        }

        // Compute marginal tangent-plane gravity uncertainty (jointly with ba)
        Eigen::Matrix<double, 3, 2> Bg = tangentBasis(g_star);
        Eigen::Matrix2d H_theta = (cfg.gravity_norm * cfg.gravity_norm) * (Bg.transpose() * M_last * Bg);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_th(0.5 * (H_theta + H_theta.transpose()));
        double min_eig_th = std::max(1e-9, eig_th.eigenvalues()(0));
        res.min_grav_info_eig = min_eig_th;
        res.sigma_grav_deg = std::sqrt(1.0 / min_eig_th) * 180.0 / M_PI;

        // Conditional gravity uncertainty (fixing ba) via H_vv Schur complement
        int dim_v = n_poses * 3;
        Eigen::MatrixXd H_vv = H_uu_last.topLeftCorner(dim_v, dim_v);
        Eigen::MatrixXd H_vg = H_ug_last.topRows(dim_v);
        Eigen::LDLT<Eigen::MatrixXd> ldlt_vv(H_vv);
        if (ldlt_vv.info() == Eigen::Success) {
            Eigen::Matrix3d M_cond = H_gg_last - H_vg.transpose() * ldlt_vv.solve(H_vg);
            Eigen::Matrix2d H_theta_cond =
                (cfg.gravity_norm * cfg.gravity_norm) * (Bg.transpose() * M_cond * Bg);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_cond(
                0.5 * (H_theta_cond + H_theta_cond.transpose()));
            double min_eig_cond = std::max(1e-9, eig_cond.eigenvalues()(0));
            res.sigma_grav_cond_deg = std::sqrt(1.0 / min_eig_cond) * 180.0 / M_PI;
        } else {
            res.sigma_grav_cond_deg = res.sigma_grav_deg;
        }

        // Exact marginal covariances of (theta_g, v0, ba) for FAST-LIO2 handoff
        Eigen::MatrixXd H_uu_inv = H_uu_last.ldlt().solve(Eigen::MatrixXd::Identity(dim_u, dim_u));
        Eigen::Matrix<double, Eigen::Dynamic, 2> K_ug_th =
            H_uu_inv * H_ug_last * (cfg.gravity_norm * Bg);
        Eigen::Matrix2d H_theta_inv =
            (0.5 * (H_theta + H_theta.transpose()) + 1e-9 * Eigen::Matrix2d::Identity()).inverse();
        Eigen::Matrix3d cov_v0 = H_uu_inv.block<3, 3>(0, 0) +
                                 K_ug_th.topRows<3>() * H_theta_inv * K_ug_th.topRows<3>().transpose();
        Eigen::Matrix3d cov_ba = H_uu_inv.block<3, 3>(idx_ba, idx_ba) +
                                 K_ug_th.bottomRows<3>() * H_theta_inv * K_ug_th.bottomRows<3>().transpose();
        res.cov_g_tangent = 0.5 * (H_theta_inv + H_theta_inv.transpose());
        res.cov_v0 = 0.5 * (cov_v0 + cov_v0.transpose());
        res.cov_ba = 0.5 * (cov_ba + cov_ba.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_v(res.cov_v0);
        res.sigma_v0 = std::sqrt(std::max(0.0, eig_v.eigenvalues()(2)));
        return res;
    }

    static bool isObservabilitySatisfied(const InitResultV2 &res, const InitConfigV2 &cfg) {
        if (!res.success) return false;
        if (res.frames_used < cfg.min_window_frames) return false;
        if (res.frames_used >= cfg.max_window_frames) return true;
        return (res.sigma_grav_cond_deg <= cfg.target_grav_cond_deg) &&
               (res.sigma_v0 <= cfg.target_vel_sigma);
    }
};

}  // namespace dli_init_v2

#endif
