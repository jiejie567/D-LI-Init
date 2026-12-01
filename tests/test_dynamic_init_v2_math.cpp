#include "Dynamic_init/Dynamic_init_v2.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace Eigen;
using namespace dli_init_v2;

namespace {

constexpr double kG = 9.81;

void testSphericalQCQPOptimality() {
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);

    // Brute-force spherical grid check on general random PSD matrices and hard-case matrices
    for (int trial = 0; trial < 20; ++trial) {
        Matrix3d A;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                A(i, j) = nd(rng);
        Matrix3d M = A.transpose() * A + 0.05 * Matrix3d::Identity();
        Vector3d m(nd(rng) * 5.0, nd(rng) * 5.0, nd(rng) * 5.0);

        if (trial >= 15) {
            // Hard case: make m orthogonal to smallest eigenvector of M
            SelfAdjointEigenSolver<Matrix3d> eig(M);
            Vector3d v0 = eig.eigenvectors().col(0);
            m = m - m.dot(v0) * v0;
            m *= 0.2;  // Keep small so partial_sq < g_norm^2 triggers hard case
        }

        Vector3d g_opt = solveSphericalQCQP(M, m, kG);
        assert(std::abs(g_opt.norm() - kG) < 1e-9);
        double opt_val = (g_opt.transpose() * M * g_opt)(0, 0) - 2.0 * m.dot(g_opt);

        // Brute-force check over Fibonacci sphere (5000 points)
        double min_grid = 1e30;
        const int N = 5000;
        const double golden = M_PI * (3.0 - std::sqrt(5.0));
        for (int k = 0; k < N; ++k) {
            double y = 1.0 - (k / double(N - 1)) * 2.0;
            double r = std::sqrt(std::max(0.0, 1.0 - y * y));
            double theta = golden * k;
            Vector3d g(std::cos(theta) * r * kG, y * kG, std::sin(theta) * r * kG);
            double val = (g.transpose() * M * g)(0, 0) - 2.0 * m.dot(g);
            min_grid = std::min(min_grid, val);
        }
        assert(opt_val <= min_grid + 1e-4);
    }
    std::cout << "[PASS] solveSphericalQCQP global optimality (general & hard cases)\n";
}

struct SynthData {
    std::vector<PoseState> states;
    std::vector<ImuPreintegratorV2> preints;
    Vector3d true_g_world;
    Vector3d true_v0;
    Vector3d true_bg;
    Vector3d true_ba;
};

SynthData makeSynthData(int num_frames, bool planar_degenerate, const Vector3d &true_ba) {
    SynthData d;
    d.true_bg = Vector3d(0.015, -0.020, 0.012);
    d.true_ba = true_ba;
    d.true_g_world = Vector3d(0.5, -0.8, -9.76).normalized() * kG;
    Vector3d base_v(1.2, -0.7, 0.25);

    auto pos_fn = [&](double t) -> Vector3d {
        return base_v * t + Vector3d(0.45 * t * t, -0.3 * t * t,
                                     planar_degenerate ? 0.0 : 0.25 * std::sin(2.5 * t));
    };
    auto vel_fn = [&](double t) -> Vector3d {
        return base_v + Vector3d(0.9 * t, -0.6 * t,
                                 planar_degenerate ? 0.0 : 0.625 * std::cos(2.5 * t));
    };
    auto acc_fn = [&](double t) -> Vector3d {
        return Vector3d(0.9, -0.6, planar_degenerate ? 0.0 : -1.5625 * std::sin(2.5 * t));
    };
    auto rot_fn = [&](double t) -> Matrix3d {
        if (planar_degenerate) {
            return AngleAxisd(0.4 * t, Vector3d::UnitZ()).toRotationMatrix();
        }
        AngleAxisd rx(0.45 * std::sin(2.1 * t), Vector3d::UnitX());
        AngleAxisd ry(0.50 * std::cos(1.7 * t) - 0.50, Vector3d::UnitY());
        AngleAxisd rz(0.65 * t, Vector3d::UnitZ());
        return (rz * ry * rx).toRotationMatrix();
    };
    auto omega_fn = [&](double t) -> Vector3d {
        const double h = 1e-6;
        Matrix3d dR = (rot_fn(t + h) - rot_fn(t - h)) / (2.0 * h);
        Matrix3d S = rot_fn(t).transpose() * dR;
        return Vector3d(S(2, 1), S(0, 2), S(1, 0));
    };

    d.true_v0 = vel_fn(0.0);
    const double frame_dt = 0.1;
    const int substeps = 20;
    const double imu_dt = frame_dt / substeps;

    for (int k = 0; k < num_frames; ++k) {
        double tk = k * frame_dt;
        PoseState ps;
        ps.time = tk;
        ps.R_I = rot_fn(tk);
        ps.p_I = pos_fn(tk);
        ps.cov_p = Matrix3d::Identity() * 1e-5;
        d.states.push_back(ps);

        if (k == 0) continue;
        double tp = (k - 1) * frame_dt;
        auto meas = [&](double t) {
            Matrix3d R = rot_fn(t);
            Vector3d a = R.transpose() * (acc_fn(t) - d.true_g_world) + d.true_ba;
            Vector3d w = omega_fn(t) + d.true_bg;
            return std::make_pair(a, w);
        };
        auto m0 = meas(tp);
        ImuPreintegratorV2 pi(m0.first, m0.second, Vector3d::Zero(), Vector3d::Zero(),
                              0.02, 0.002, 1e-3, 1e-4);
        for (int s = 1; s <= substeps; ++s) {
            auto m = meas(tp + s * imu_dt);
            pi.push_back(imu_dt, m.first, m.second);
        }
        d.preints.push_back(pi);
    }
    return d;
}

void testMAPAccelerometerBiasAndDegeneracy() {
    // 1) Rich 3D rotation excitation: MAP recovers true ba = (0.25, -0.20, 0.15)
    SynthData d3d = makeSynthData(18, false, Vector3d(0.25, -0.20, 0.15));
    InitConfigV2 cfg;
    cfg.sigma_ba_prior = 0.35;
    DynamicInitializerV2::solveGyroBias(d3d.states, d3d.preints, cfg.sigma_bg_prior);
    InitResultV2 r3d = DynamicInitializerV2::solveQCQPAndMAP(d3d.states, d3d.preints, cfg);
    assert(r3d.success);
    double g_err_3d = std::acos(std::min(1.0, std::max(-1.0,
                        r3d.g_world.normalized().dot(d3d.true_g_world.normalized())))) * 180.0 / M_PI;
    double ba_err_3d = (r3d.ba - d3d.true_ba).norm();
    double v0_err_3d = (r3d.v0_world - d3d.true_v0).norm();
    assert(g_err_3d < 0.5);
    assert(ba_err_3d < 0.1);
    assert(v0_err_3d < 0.03);

    // Compare against V1 baseline (which ignores ba)
    InitResultV2 r_v1 = DynamicInitializerV2::solveBaselineV1(d3d.states, d3d.preints, cfg);
    double g_err_v1 = std::acos(std::min(1.0, std::max(-1.0,
                        r_v1.g_world.normalized().dot(d3d.true_g_world.normalized())))) * 180.0 / M_PI;
    assert(g_err_3d < g_err_v1 * 0.3);

    // 2) Planar degenerate motion with realistic LiDAR position noise:
    //    MAP prior keeps ba bounded while unregularized drifts along z/degenerate subspace
    SynthData d2d = makeSynthData(15, true, Vector3d(0.0, 0.0, 0.15));
    std::mt19937 rng_noise(123);
    std::normal_distribution<double> pos_noise(0.0, 0.015);
    SynthData d2d_noisy = d2d;
    for (size_t k = 1; k < d2d_noisy.states.size(); ++k) {
        d2d_noisy.states[k].p_I += Vector3d(pos_noise(rng_noise), pos_noise(rng_noise), pos_noise(rng_noise));
        d2d_noisy.states[k].cov_p = Matrix3d::Identity() * (0.015 * 0.015);
    }
    DynamicInitializerV2::solveGyroBias(d2d_noisy.states, d2d_noisy.preints, cfg.sigma_bg_prior);
    InitResultV2 r2d = DynamicInitializerV2::solveQCQPAndMAP(d2d_noisy.states, d2d_noisy.preints, cfg);
    assert(r2d.success);
    assert(r2d.ba.norm() < 0.25);
    double g_err_2d = std::acos(std::min(1.0, std::max(-1.0,
                        r2d.g_world.normalized().dot(d2d.true_g_world.normalized())))) * 180.0 / M_PI;
    assert(g_err_2d < 1.5);

    // Unregularized ba (enable_ba_prior = false) under noisy planar motion
    InitConfigV2 cfg_unreg = cfg;
    cfg_unreg.enable_ba_prior = false;
    InitResultV2 r2d_unreg = DynamicInitializerV2::solveQCQPAndMAP(d2d_noisy.states, d2d_noisy.preints, cfg_unreg);
    assert(r2d_unreg.success);
    assert(r2d.ba.norm() < r2d_unreg.ba.norm());

    // Observability & subspace covariance handoff checks:
    // 1) Conditional <= marginal sigma_grav, and 3D rotation reduces coupled sigma_grav
    assert(r3d.sigma_grav_cond_deg <= r3d.sigma_grav_deg + 1e-6);
    assert(r2d.sigma_grav_cond_deg <= r2d.sigma_grav_deg + 1e-6);
    assert(r3d.sigma_grav_deg < r2d.sigma_grav_deg);

    // 2) Posterior handoff covariances are finite & SPD
    SelfAdjointEigenSolver<Matrix2d> eig_g3(r3d.cov_g_tangent);
    SelfAdjointEigenSolver<Matrix3d> eig_v3(r3d.cov_v0);
    SelfAdjointEigenSolver<Matrix3d> eig_ba2(r2d.cov_ba);
    SelfAdjointEigenSolver<Matrix3d> eig_ba3(r3d.cov_ba);
    assert(r3d.cov_g_tangent.allFinite() && eig_g3.eigenvalues()(0) > 0.0);
    assert(r3d.cov_v0.allFinite() && eig_v3.eigenvalues()(0) > 0.0);
    assert(r2d.cov_ba.allFinite() && eig_ba2.eigenvalues()(0) > 0.0);
    assert(r3d.cov_ba.allFinite() && eig_ba3.eigenvalues()(0) > 0.0);

    // 3) Under planar motion, vertical ba variance (along gravity) shrinks well below prior,
    //    while horizontal ba uncertainty stays larger than 3D for downstream FAST-LIO2 refinement
    Vector3d g_hat_2d = d2d.states.front().R_I.transpose() * r2d.g_world.normalized();
    Vector3d g_hat_3d = d3d.states.front().R_I.transpose() * r3d.g_world.normalized();
    double var_ba_vert_2d = g_hat_2d.dot(r2d.cov_ba * g_hat_2d);
    assert(var_ba_vert_2d < cfg.sigma_ba_prior * cfg.sigma_ba_prior * 0.5);
    auto Bg2 = tangentBasis(g_hat_2d);
    auto Bg3 = tangentBasis(g_hat_3d);
    double horiz_max_2d = SelfAdjointEigenSolver<Matrix2d>(Bg2.transpose() * r2d.cov_ba * Bg2).eigenvalues()(1);
    double horiz_max_3d = SelfAdjointEigenSolver<Matrix2d>(Bg3.transpose() * r3d.cov_ba * Bg3).eigenvalues()(1);
    assert(horiz_max_2d > horiz_max_3d);

    // 4) Fast-handoff gate triggers on conditional sigma_{g|ba} & sigma_v0 without stalling on ba
    InitResultV2 r_fast = r2d;
    r_fast.frames_used = 12;
    r_fast.sigma_grav_deg = 3.5;  // coupled horizontal ba still unexcited
    r_fast.sigma_grav_cond_deg = 0.9;
    r_fast.sigma_v0 = 0.15;
    assert(DynamicInitializerV2::isObservabilitySatisfied(r_fast, cfg));
    r_fast.sigma_grav_cond_deg = 1.6;
    assert(!DynamicInitializerV2::isObservabilitySatisfied(r_fast, cfg));

    std::cout << "[PASS] MAP ba recovery (3D ba_err=" << ba_err_3d
              << " m/s^2, g_err=" << g_err_3d << " deg vs V1 " << g_err_v1
              << " deg) & planar degeneracy bound (MAP ||ba||=" << r2d.ba.norm()
              << " vs unreg=" << r2d_unreg.ba.norm()
              << ", sig_g 3D=" << r3d.sigma_grav_deg << " < 2D=" << r2d.sigma_grav_deg << " deg)\n";
}

void testCauchyIRLSAndAnisotropicCov() {
    SynthData d = makeSynthData(20, false, Vector3d(0.0, 0.0, 0.0));
    InitConfigV2 cfg;
    cfg.use_anisotropic_cov_irls = true;
    DynamicInitializerV2::solveGyroBias(d.states, d.preints, cfg.sigma_bg_prior);

    // Corrupt frame 10 with a 0.6 m positional outlier glitch
    SynthData d_outlier = d;
    d_outlier.states[10].p_I += Vector3d(0.6, -0.5, 0.4);

    InitConfigV2 cfg_iso = cfg;
    cfg_iso.use_anisotropic_cov_irls = false;
    InitResultV2 r_no_irls = DynamicInitializerV2::solveQCQPAndMAP(d_outlier.states, d_outlier.preints, cfg_iso);
    InitResultV2 r_irls = DynamicInitializerV2::solveQCQPAndMAP(d_outlier.states, d_outlier.preints, cfg);

    double err_no_irls = std::acos(std::min(1.0, std::max(-1.0,
                           r_no_irls.g_world.normalized().dot(d.true_g_world.normalized())))) * 180.0 / M_PI;
    double err_irls = std::acos(std::min(1.0, std::max(-1.0,
                        r_irls.g_world.normalized().dot(d.true_g_world.normalized())))) * 180.0 / M_PI;
    assert(err_irls < err_no_irls * 0.25);
    assert(err_irls < 0.2);

    // Corridor degeneracy: huge X-axis variance (10.0 m^2 var along corridor axis) + drift along X
    SynthData d_corridor = d;
    for (size_t k = 0; k < d_corridor.states.size(); ++k) {
        d_corridor.states[k].cov_p = Vector3d(10.0, 1e-5, 1e-5).asDiagonal();
        d_corridor.states[k].p_I.x() += 0.05 * k * std::sin(0.5 * k);
    }
    InitResultV2 r_no_cov = DynamicInitializerV2::solveQCQPAndMAP(d_corridor.states, d_corridor.preints, cfg_iso);
    InitResultV2 r_aniso = DynamicInitializerV2::solveQCQPAndMAP(d_corridor.states, d_corridor.preints, cfg);
    double err_no_cov = std::acos(std::min(1.0, std::max(-1.0,
                          r_no_cov.g_world.normalized().dot(d.true_g_world.normalized())))) * 180.0 / M_PI;
    double err_aniso = std::acos(std::min(1.0, std::max(-1.0,
                         r_aniso.g_world.normalized().dot(d.true_g_world.normalized())))) * 180.0 / M_PI;
    assert(err_aniso < err_no_cov * 0.35);

    // MAD-adaptive Cauchy test under globally 3x underestimated sensor noise
    SynthData d_inflated = d;
    std::mt19937 rng_inf(77);
    std::normal_distribution<double> inf_n(0.0, 0.02);
    for (size_t k = 1; k < d_inflated.states.size(); ++k) {
        d_inflated.states[k].p_I += Vector3d(inf_n(rng_inf), inf_n(rng_inf), inf_n(rng_inf));
        d_inflated.states[k].cov_p = Matrix3d::Identity() * 1e-6;  // underestimated covariance
    }
    InitResultV2 r_mad = DynamicInitializerV2::solveQCQPAndMAP(d_inflated.states, d_inflated.preints, cfg);
    double err_mad = std::acos(std::min(1.0, std::max(-1.0,
                        r_mad.g_world.normalized().dot(d.true_g_world.normalized())))) * 180.0 / M_PI;
    assert(r_mad.success && err_mad < 1.5 && r_mad.ba.norm() < 0.40);

    std::cout << "[PASS] Cauchy IRLS (outlier g_err: " << err_irls << " vs " << err_no_irls
              << " deg), Anisotropic Cov (corridor g_err: " << err_aniso << " vs " << err_no_cov
              << " deg) & MAD-scaled noisy test (g_err=" << err_mad << " deg)\n";
}

void testIntraScanTrajectoryAndFirstFrameUndistort() {
    // High acceleration trajectory: a_w = (3.0, -2.0, 1.0), g_w = (0, 0, -9.81)
    Vector3d g_w(0.0, 0.0, -kG);
    Vector3d v0(2.0, -1.0, 0.5);
    Vector3d a_w(3.0, -2.0, 1.0);
    Vector3d omega(0.4, -0.3, 0.8);
    double T = 0.1;

    std::vector<ImuSample> imu;
    for (int i = 0; i <= 40; ++i) {
        double t = i * (T / 40.0);
        Matrix3d R = expSO3(omega * t);
        ImuSample s;
        s.stamp = t;
        s.gyr = omega;
        s.acc = R.transpose() * (a_w - g_w);
        imu.push_back(s);
    }

    IntraScanImuTrajectory traj;
    traj.build(0.0, T, imu, Vector3d::Zero(), Vector3d::Zero());

    // Exact point observed at tau = 0.05 in world at fixed landmark p_world
    double tau = 0.05;
    Vector3d p_world(10.0, -4.0, 2.0);
    Matrix3d R_tau = expSO3(omega * tau);
    Vector3d p_tau = v0 * tau + 0.5 * a_w * tau * tau;
    Vector3d p_raw = R_tau.transpose() * (p_world - p_tau);

    Matrix3d R_end = expSO3(omega * T);
    Vector3d p_end = v0 * T + 0.5 * a_w * T * T;
    Vector3d p_end_true = R_end.transpose() * (p_world - p_end);

    Vector3d p_end_dyn = traj.deskewWithDynamicsToEnd(
        tau, p_raw, Matrix3d::Identity(), Vector3d::Zero(),
        v0, g_w, Matrix3d::Identity(), Vector3d::Zero());
    assert((p_end_dyn - p_end_true).norm() < 1e-4);

    // At rest, Pass-0 dp_dev must be near zero (no gravity sag!)
    std::vector<ImuSample> imu_rest;
    for (int i = 0; i <= 20; ++i) {
        imu_rest.push_back({i * 0.005, Vector3d(0.0, 0.0, kG), Vector3d::Zero()});
    }
    IntraScanImuTrajectory traj_rest;
    traj_rest.build(0.0, 0.1, imu_rest, Vector3d::Zero(), Vector3d::Zero());
    assert(traj_rest.nodes.back().dp_dev.norm() < 1e-12);

    std::cout << "[PASS] IntraScanImuTrajectory ballistic deskew (err="
              << (p_end_dyn - p_end_true).norm() << " m) & zero static sag\n";
}

}  // namespace

int main() {
    testSphericalQCQPOptimality();
    testMAPAccelerometerBiasAndDegeneracy();
    testCauchyIRLSAndAnisotropicCov();
    testIntraScanTrajectoryAndFirstFrameUndistort();
    std::cout << "All D-LI-Init V2 math tests passed.\n";
    return 0;
}
