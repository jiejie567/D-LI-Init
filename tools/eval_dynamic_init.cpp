#include "Dynamic_init/Dynamic_init_v2.hpp"
#include "tsl/robin_map.h"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace Eigen;
using namespace dli_init_v2;

namespace {

struct RawPoint {
    float x, y, z, tau;
};

struct RawScan {
    double t_beg = 0.0;
    double t_end = 0.0;
    std::vector<RawPoint> pts;
};

struct ClipData {
    std::string name;
    double voxel_size = 0.5;
    double blind = 0.8;
    double gravity_norm = 9.81;
    Matrix3d R_IL = Matrix3d::Identity();
    Vector3d t_IL = Vector3d::Zero();
    Vector3d gt_g_in_I0 = Vector3d(0.0, 0.0, -9.81);
    Vector3d gt_v0_in_I0 = Vector3d::Zero();
    double gt_speed_0 = 0.0;
    bool has_gt_v0 = false;
    bool has_gt_speed = true;
    std::vector<ImuSample> imu;
    std::vector<RawScan> scans;
};

bool loadClip(const std::string &dir, ClipData &clip) {
    std::ifstream meta(dir + "/meta.txt");
    if (!meta.is_open()) {
        std::cerr << "Failed to open " << dir << "/meta.txt\n";
        return false;
    }
    std::string line;
    while (std::getline(meta, line)) {
        auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        std::string k = line.substr(0, pos);
        std::string v = line.substr(pos + 1);
        std::istringstream iss(v);
        if (k == "clip_name") clip.name = v;
        else if (k == "voxel_size") iss >> clip.voxel_size;
        else if (k == "blind") iss >> clip.blind;
        else if (k == "gravity_norm") iss >> clip.gravity_norm;
        else if (k == "gt_speed_0") iss >> clip.gt_speed_0;
        else if (k == "has_gt_v0") { int h = 0; iss >> h; clip.has_gt_v0 = (h != 0); }
        else if (k == "has_gt_speed") { int h = 1; iss >> h; clip.has_gt_speed = (h != 0); }
        else if (k == "R_IL") {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    iss >> clip.R_IL(r, c);
        } else if (k == "t_IL") {
            iss >> clip.t_IL(0) >> clip.t_IL(1) >> clip.t_IL(2);
        } else if (k == "gt_g_in_I0") {
            iss >> clip.gt_g_in_I0(0) >> clip.gt_g_in_I0(1) >> clip.gt_g_in_I0(2);
        } else if (k == "gt_v0_in_I0") {
            iss >> clip.gt_v0_in_I0(0) >> clip.gt_v0_in_I0(1) >> clip.gt_v0_in_I0(2);
        }
    }

    std::ifstream f_imu(dir + "/imu.bin", std::ios::binary);
    if (!f_imu.is_open()) return false;
    uint32_t n_imu = 0;
    f_imu.read(reinterpret_cast<char *>(&n_imu), sizeof(n_imu));
    clip.imu.resize(n_imu);
    for (uint32_t i = 0; i < n_imu; ++i) {
        double buf[7];
        f_imu.read(reinterpret_cast<char *>(buf), sizeof(buf));
        clip.imu[i].stamp = buf[0];
        clip.imu[i].acc = Vector3d(buf[1], buf[2], buf[3]);
        clip.imu[i].gyr = Vector3d(buf[4], buf[5], buf[6]);
    }

    std::ifstream f_scans(dir + "/scans.bin", std::ios::binary);
    if (!f_scans.is_open()) return false;
    uint32_t n_scans = 0;
    f_scans.read(reinterpret_cast<char *>(&n_scans), sizeof(n_scans));
    clip.scans.resize(n_scans);
    for (uint32_t i = 0; i < n_scans; ++i) {
        double tb = 0.0, te = 0.0;
        uint32_t np = 0;
        f_scans.read(reinterpret_cast<char *>(&tb), sizeof(tb));
        f_scans.read(reinterpret_cast<char *>(&te), sizeof(te));
        f_scans.read(reinterpret_cast<char *>(&np), sizeof(np));
        clip.scans[i].t_beg = tb;
        clip.scans[i].t_end = te;
        clip.scans[i].pts.resize(np);
        if (np > 0) {
            f_scans.read(reinterpret_cast<char *>(clip.scans[i].pts.data()),
                         static_cast<std::streamsize>(np * sizeof(RawPoint)));
        }
    }
    return !clip.scans.empty() && !clip.imu.empty();
}

struct VoxelKey {
    int32_t x, y, z;
    bool operator==(const VoxelKey &o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VoxelKeyHash {
    std::size_t operator()(const VoxelKey &k) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ULL ^
                     static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ULL ^
                     static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ULL;
        return static_cast<std::size_t>(h);
    }
};

class VoxelMap {
public:
    explicit VoxelMap(double voxel_size) : inv_vs_(1.0 / voxel_size) {}

    void clear() { map_.clear(); }

    void addPoints(const std::vector<Vector3d> &pts_w) {
        for (const auto &p : pts_w) {
            VoxelKey key{static_cast<int32_t>(std::floor(p.x() * inv_vs_)),
                         static_cast<int32_t>(std::floor(p.y() * inv_vs_)),
                         static_cast<int32_t>(std::floor(p.z() * inv_vs_))};
            auto &bucket = map_[key];
            if (bucket.size() >= 10) continue;
            bool too_close = false;
            for (const auto &q : bucket) {
                if ((p - q).squaredNorm() < 0.04 * 0.04) {
                    too_close = true;
                    break;
                }
            }
            if (!too_close) bucket.push_back(p);
        }
    }

    bool fitPlane(const Vector3d &p_w, Vector4d &pabcd) const {
        int32_t cx = static_cast<int32_t>(std::floor(p_w.x() * inv_vs_));
        int32_t cy = static_cast<int32_t>(std::floor(p_w.y() * inv_vs_));
        int32_t cz = static_cast<int32_t>(std::floor(p_w.z() * inv_vs_));

        struct Cand {
            double d2;
            Vector3d pt;
        };
        Cand best[5];
        int n_best = 0;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = map_.find(VoxelKey{cx + dx, cy + dy, cz + dz});
                    if (it == map_.end()) continue;
                    for (const auto &q : it->second) {
                        double d2 = (p_w - q).squaredNorm();
                        if (d2 > 5.0) continue;
                        if (n_best < 5) {
                            best[n_best++] = {d2, q};
                            if (n_best == 5) {
                                std::sort(best, best + 5, [](const Cand &a, const Cand &b) {
                                    return a.d2 < b.d2;
                                });
                            }
                        } else if (d2 < best[4].d2) {
                            best[4] = {d2, q};
                            for (int m = 4; m > 0 && best[m].d2 < best[m - 1].d2; --m) {
                                std::swap(best[m], best[m - 1]);
                            }
                        }
                    }
                }
            }
        }
        if (n_best < 5) return false;

        // Fit plane A*[a,b,c] = -1
        Matrix<double, 5, 3> A;
        Matrix<double, 5, 1> b = -Matrix<double, 5, 1>::Ones();
        for (int i = 0; i < 5; ++i) {
            A.row(i) = best[i].pt.transpose();
        }
        Vector3d norm_abc = A.colPivHouseholderQr().solve(b);
        double n_norm = norm_abc.norm();
        if (n_norm < 1e-8) return false;
        norm_abc /= n_norm;
        double d = 1.0 / n_norm;

        for (int i = 0; i < 5; ++i) {
            if (std::abs(norm_abc.dot(best[i].pt) + d) > 0.12) {
                return false;
            }
        }
        pabcd << norm_abc, d;
        return true;
    }

private:
    double inv_vs_;
    tsl::robin_map<VoxelKey, std::vector<Vector3d>, VoxelKeyHash> map_;
};

std::vector<Vector3d> downsampleScan(const std::vector<Vector3d> &pts, double leaf_size) {
    double inv = 1.0 / leaf_size;
    tsl::robin_map<VoxelKey, Vector3d, VoxelKeyHash> grid;
    grid.reserve(pts.size() / 2 + 16);
    for (const auto &p : pts) {
        VoxelKey k{static_cast<int32_t>(std::floor(p.x() * inv)),
                   static_cast<int32_t>(std::floor(p.y() * inv)),
                   static_cast<int32_t>(std::floor(p.z() * inv))};
        if (grid.find(k) == grid.end()) {
            grid.emplace(k, p);
        }
    }
    std::vector<Vector3d> out;
    out.reserve(grid.size());
    for (const auto &kv : grid) out.push_back(kv.second);
    return out;
}

std::vector<RawPoint> downsampleRawScan(const std::vector<RawPoint> &pts,
                                        double blind, double leaf_size) {
    double inv = 1.0 / leaf_size;
    double blind2 = blind * blind;
    tsl::robin_map<VoxelKey, RawPoint, VoxelKeyHash> grid;
    grid.reserve(pts.size() / 2 + 16);
    for (const auto &p : pts) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        double r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        if (r2 < blind2 || r2 > 150.0 * 150.0) continue;
        VoxelKey k{static_cast<int32_t>(std::floor(p.x * inv)),
                   static_cast<int32_t>(std::floor(p.y * inv)),
                   static_cast<int32_t>(std::floor(p.z * inv))};
        if (grid.find(k) == grid.end()) {
            grid.emplace(k, p);
        }
    }
    std::vector<RawPoint> out;
    out.reserve(grid.size());
    for (const auto &kv : grid) out.push_back(kv.second);
    return out;
}

std::vector<ImuSample> sliceImu(const std::vector<ImuSample> &imu, double t0, double t1) {
    std::vector<ImuSample> out;
    auto it = std::lower_bound(imu.begin(), imu.end(), t0 - 0.02,
                               [](const ImuSample &s, double tv) { return s.stamp < tv; });
    for (; it != imu.end() && it->stamp <= t1 + 0.02; ++it) {
        out.push_back(*it);
    }
    return out;
}

ImuPreintegratorV2 buildIntervalPreintegration(const std::vector<ImuSample> &imu,
                                               double t0, double t1,
                                               const Vector3d &ba, const Vector3d &bg) {
    auto sampleAt = [&](double t) -> ImuSample {
        auto it = std::lower_bound(imu.begin(), imu.end(), t,
                                   [](const ImuSample &s, double tv) { return s.stamp < tv; });
        if (it == imu.begin()) return *it;
        if (it == imu.end()) return imu.back();
        const auto &p1 = *it;
        const auto &p0 = *(it - 1);
        double denom = p1.stamp - p0.stamp;
        double a = (denom > 1e-9) ? (t - p0.stamp) / denom : 0.0;
        return {t, (1.0 - a) * p0.acc + a * p1.acc, (1.0 - a) * p0.gyr + a * p1.gyr};
    };

    ImuSample s0 = sampleAt(t0);
    ImuPreintegratorV2 pi(s0.acc, s0.gyr, ba, bg, 0.04, 0.004, 1e-3, 1e-4);
    for (const auto &s : imu) {
        if (s.stamp > t0 + 1e-7 && s.stamp < t1 - 1e-7) {
            double dt = s.stamp - (pi.dt_buf.empty() ? t0 : (t0 + pi.sum_dt));
            if (dt > 1e-7) pi.push_back(dt, s.acc, s.gyr);
        }
    }
    ImuSample s1 = sampleAt(t1);
    double last_dt = t1 - (t0 + pi.sum_dt);
    if (last_dt > 1e-7) pi.push_back(last_dt, s1.acc, s1.gyr);
    return pi;
}

// Register scan_end IMU pose (R_I_end, p_I_end) against VoxelMap via 6-DoF ESIKF
void registerScanESIKF(const std::vector<RawPoint> &raw_ds,
                       const IntraScanImuTrajectory &intra,
                       const VoxelMap &map,
                       const Matrix3d &R_I_0,
                       const Vector3d &p_I_0,
                       const Matrix3d &R_IL,
                       const Vector3d &t_IL,
                       bool known_dynamics,
                       const Vector3d &v_I_0,
                       const Vector3d &g_world,
                       bool use_imu_nonlinear,
                       Matrix3d &R_I_end,
                       Vector3d &p_I_end,
                       Matrix3d &cov_p_world,
                       std::vector<Vector3d> &registered_world_pts) {
    Matrix3d R_pred = R_I_end;
    Vector3d p_pred = p_I_end;

    Matrix<double, 6, 6> P_prior = Matrix<double, 6, 6>::Zero();
    P_prior.block<3, 3>(0, 0) = Matrix3d::Identity() * 0.02;  // rad^2
    P_prior.block<3, 3>(3, 3) = Matrix3d::Identity() * 0.25;  // m^2
    Matrix<double, 6, 6> P_inv = P_prior.inverse();

    const double cov_lidar = 0.002;
    const int n_pts = static_cast<int>(raw_ds.size());
    std::vector<Vector3d> pts_L_end(n_pts);

    auto reundistort = [&](const Matrix3d &R_e, const Vector3d &p_e) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n_pts; ++i) {
            Vector3d pr(raw_ds[i].x, raw_ds[i].y, raw_ds[i].z);
            if (known_dynamics) {
                pts_L_end[i] = intra.deskewWithDynamicsToEnd(
                    raw_ds[i].tau, pr, R_I_0, p_I_0, v_I_0, g_world, R_IL, t_IL);
            } else {
                pts_L_end[i] = intra.deskewPass0ToEnd(
                    raw_ds[i].tau, pr, R_I_0, p_I_0, R_e, p_e, R_IL, t_IL, use_imu_nonlinear);
            }
        }
    };

    reundistort(R_I_end, p_I_end);

    Matrix<double, 6, 6> H_T_H = Matrix<double, 6, 6>::Zero();
    std::vector<uint8_t> valid(n_pts, 0);
    std::vector<Vector4d> planes(n_pts, Vector4d::Zero());
    std::vector<double> resids(n_pts, 0.0);

    for (int iter = 0; iter < 12; ++iter) {
        if (!known_dynamics && (iter == 3 || iter == 7)) {
            reundistort(R_I_end, p_I_end);
        }

        std::fill(valid.begin(), valid.end(), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (int i = 0; i < n_pts; ++i) {
            Vector3d p_I = R_IL * pts_L_end[i] + t_IL;
            Vector3d p_w = R_I_end * p_I + p_I_end;
            Vector4d pabcd;
            if (!map.fitPlane(p_w, pabcd)) continue;
            double pd2 = pabcd.head<3>().dot(p_w) + pabcd(3);
            double s = 1.0 - 0.9 * std::abs(pd2) / std::sqrt(std::max(1e-4, p_I.norm()));
            if (s > 0.9) {
                valid[i] = 1;
                planes[i] = pabcd;
                resids[i] = pd2;
            }
        }

        H_T_H.setZero();
        Matrix<double, 6, 1> H_T_z = Matrix<double, 6, 1>::Zero();
        int eff = 0;
        for (int i = 0; i < n_pts; ++i) {
            if (!valid[i]) continue;
            Vector3d p_I = R_IL * pts_L_end[i] + t_IL;
            Vector3d n_w = planes[i].head<3>();
            Matrix<double, 6, 1> h_row;
            h_row.head<3>() = skewMat(p_I) * R_I_end.transpose() * n_w;
            h_row.tail<3>() = n_w;
            H_T_H += (h_row * h_row.transpose()) / cov_lidar;
            H_T_z += h_row * (-resids[i] / cov_lidar);
            eff++;
        }
        if (eff < 15) break;

        Matrix<double, 6, 6> Info = H_T_H + P_inv;
        // Prior error state: x_pred - x_curr
        Vector3d dtheta_prior;
        AngleAxisd aa(R_I_end.transpose() * R_pred);
        dtheta_prior = aa.angle() * aa.axis();
        Matrix<double, 6, 1> dx_prior;
        dx_prior.head<3>() = dtheta_prior;
        dx_prior.tail<3>() = p_pred - p_I_end;

        Matrix<double, 6, 1> rhs = H_T_z + P_inv * dx_prior;
        Matrix<double, 6, 1> dx = Info.ldlt().solve(rhs);
        if (!dx.allFinite()) break;

        R_I_end = R_I_end * expSO3(dx.head<3>());
        p_I_end += dx.tail<3>();

        if (dx.head<3>().norm() * 57.3 < 0.02 && dx.tail<3>().norm() * 100.0 < 0.03) {
            break;
        }
    }

    if (!known_dynamics) {
        reundistort(R_I_end, p_I_end);
    }

    Matrix<double, 6, 6> P_post = (H_T_H + P_inv).inverse();
    // Account for intra-scan point correlation (~20x) + physical 1 cm registration floor
    cov_p_world = P_post.block<3, 3>(3, 3) * 20.0 + 1e-4 * Matrix3d::Identity();

    registered_world_pts.resize(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        registered_world_pts[i] = R_I_end * (R_IL * pts_L_end[i] + t_IL) + p_I_end;
    }
}

struct EvalMetrics {
    std::string mode;
    bool success = false;
    int frames_used = 0;
    double g_err_p0_deg = 180.0;
    double g_err_deg = 180.0;
    double v0_err = 999.0;
    double speed_err = 999.0;
    double bg_err = 999.0;
    double ba_err = 999.0;
    double sig_g = 180.0;
    double sig_gc = 180.0;
    double sig_v = 100.0;
    double elapsed_ms = 0.0;
};

EvalMetrics runModeOnClip(const ClipData &clip_in, const std::string &mode_name,
                          int max_frames, const Vector3d &ba_inject,
                          bool adaptive, int num_passes) {
    EvalMetrics m;
    m.mode = mode_name;

    ClipData clip = clip_in;
    if (static_cast<int>(clip.scans.size()) > max_frames) {
        clip.scans.resize(max_frames);
    }
    if (clip.scans.size() < 3) return m;

    if (ba_inject.norm() > 0.0) {
        for (auto &s : clip.imu) s.acc += ba_inject;
    }

    InitConfigV2 cfg;
    cfg.gravity_norm = clip.gravity_norm;
    cfg.max_window_frames = static_cast<int>(clip.scans.size());
    cfg.min_window_frames = std::min(cfg.min_window_frames, cfg.max_window_frames);

    if (mode_name == "v1_baseline") {
        cfg.use_imu_analytical_undistort = false;
        cfg.use_qcqp_map_ba = false;
        cfg.use_anisotropic_cov_irls = false;
        cfg.use_adaptive_window = false;
    } else if (mode_name == "v2_imp1") {
        cfg.use_imu_analytical_undistort = true;
        cfg.use_qcqp_map_ba = false;
        cfg.use_anisotropic_cov_irls = false;
        cfg.use_adaptive_window = false;
    } else if (mode_name == "v2_imp12") {
        cfg.use_imu_analytical_undistort = true;
        cfg.use_qcqp_map_ba = true;
        cfg.use_anisotropic_cov_irls = false;
        cfg.use_adaptive_window = false;
    } else if (mode_name == "v2_unreg_ba") {
        cfg.use_imu_analytical_undistort = true;
        cfg.use_qcqp_map_ba = true;
        cfg.use_anisotropic_cov_irls = true;
        cfg.enable_ba_prior = false;
        cfg.use_adaptive_window = false;
    } else if (mode_name == "v2_full") {
        cfg.use_imu_analytical_undistort = true;
        cfg.use_qcqp_map_ba = true;
        cfg.use_anisotropic_cov_irls = true;
        cfg.use_adaptive_window = adaptive;
    }

    auto t_start = std::chrono::steady_clock::now();

    const int N = static_cast<int>(clip.scans.size());
    std::vector<std::vector<RawPoint>> scans_ds(N);
    for (int k = 0; k < N; ++k) {
        scans_ds[k] = downsampleRawScan(clip.scans[k].pts, clip.blind, clip.voxel_size * 0.7);
    }

    // Pass 0: build LGO trajectory frame-by-frame
    VoxelMap vmap(clip.voxel_size);
    std::vector<PoseState> states;
    states.reserve(N);
    std::vector<ImuPreintegratorV2> preints;
    preints.reserve(N);
    std::vector<IntraScanImuTrajectory> intra_trajs(N);

    // Build initial intra-scan trajectories (bg=0, ba=0)
    for (int k = 0; k < N; ++k) {
        auto imu_sub = sliceImu(clip.imu, clip.scans[k].t_beg, clip.scans[k].t_end);
        intra_trajs[k].build(clip.scans[k].t_beg, clip.scans[k].t_end, imu_sub,
                             Vector3d::Zero(), Vector3d::Zero());
    }

    // Scan 0 establishes world = I_0(t_end); in Pass 0 Scan 0 is raw (inflated cov_p)
    PoseState s0;
    s0.time = clip.scans[0].t_end;
    s0.R_I = Matrix3d::Identity();
    s0.p_I = Vector3d::Zero();
    s0.cov_p = Matrix3d::Identity() * 2.5e-3;
    states.push_back(s0);

    {
        std::vector<Vector3d> pts0_w;
        pts0_w.reserve(scans_ds[0].size());
        for (const auto &p : scans_ds[0]) {
            Vector3d pr(p.x, p.y, p.z);
            pts0_w.push_back(clip.R_IL * pr + clip.t_IL);
        }
        vmap.addPoints(pts0_w);
    }

    auto refineWindow = [&](const std::vector<PoseState> &states_in,
                            std::vector<ImuPreintegratorV2> &preints_io,
                            const InitResultV2 &init_in,
                            std::vector<PoseState> &states_out,
                            InitResultV2 &res_out) {
        const int used_n = static_cast<int>(states_in.size());
        std::vector<PoseState> curr_states = states_in;
        res_out = init_in;
        for (int pass = 0; pass < num_passes && res_out.success; ++pass) {
            Vector3d ba_est = res_out.ba;
            Vector3d bg_est = res_out.bg;
            Vector3d g_est = res_out.g_world;

            for (int k = 0; k < used_n; ++k) {
                auto imu_sub = sliceImu(clip.imu, clip.scans[k].t_beg, clip.scans[k].t_end);
                intra_trajs[k].build(clip.scans[k].t_beg, clip.scans[k].t_end, imu_sub, ba_est, bg_est);
            }

            VoxelMap vmap_ref(clip.voxel_size);
            std::vector<Vector3d> pts0_w;
            pts0_w.reserve(scans_ds[0].size());
            if (cfg.use_imu_analytical_undistort) {
                double dt0 = intra_trajs[0].scan_dt;
                Matrix3d R_0_beg = curr_states[0].R_I * intra_trajs[0].endDeltaR().transpose();
                Vector3d v_0_beg = res_out.velocities_world[0] -
                                   g_est * dt0 - R_0_beg * intra_trajs[0].endDeltaVsf();
                Vector3d p_0_beg = curr_states[0].p_I - v_0_beg * dt0 - 0.5 * g_est * dt0 * dt0 -
                                   R_0_beg * intra_trajs[0].endDeltaPsf();
                for (const auto &p : scans_ds[0]) {
                    Vector3d pr(p.x, p.y, p.z);
                    Vector3d p_L_end = intra_trajs[0].deskewWithDynamicsToEnd(
                        p.tau, pr, R_0_beg, p_0_beg, v_0_beg, g_est, clip.R_IL, clip.t_IL);
                    pts0_w.push_back(curr_states[0].R_I * (clip.R_IL * p_L_end + clip.t_IL) + curr_states[0].p_I);
                }
            } else {
                for (const auto &p : scans_ds[0]) {
                    Vector3d pr(p.x, p.y, p.z);
                    pts0_w.push_back(clip.R_IL * pr + clip.t_IL);
                }
            }
            vmap_ref.addPoints(pts0_w);

            std::vector<PoseState> states_ref;
            states_ref.reserve(used_n);
            PoseState s0_ref = curr_states[0];
            s0_ref.cov_p = cfg.use_imu_analytical_undistort
                               ? (Matrix3d::Identity() * 1e-4)
                               : (Matrix3d::Identity() * 2.5e-3);
            states_ref.push_back(s0_ref);

            for (int k = 1; k < used_n; ++k) {
                double dt_ik = clip.scans[k].t_end - clip.scans[k - 1].t_end;
                preints_io[k - 1].repropagate(ba_est, bg_est);
                const auto &pi = preints_io[k - 1];

                Matrix3d R_pred = states_ref.back().R_I * pi.delta_q.toRotationMatrix();
                Vector3d p_pred = states_ref.back().p_I +
                                  res_out.velocities_world[k - 1] * dt_ik +
                                  0.5 * g_est * dt_ik * dt_ik +
                                  states_ref.back().R_I * pi.delta_p;

                double dtk = intra_trajs[k].scan_dt;
                Matrix3d R_k_beg = R_pred * intra_trajs[k].endDeltaR().transpose();
                Vector3d v_k_beg = res_out.velocities_world[k] -
                                   g_est * dtk - R_k_beg * intra_trajs[k].endDeltaVsf();
                Vector3d p_k_beg = p_pred - v_k_beg * dtk - 0.5 * g_est * dtk * dtk -
                                   R_k_beg * intra_trajs[k].endDeltaPsf();

                Matrix3d cov_pk;
                std::vector<Vector3d> pts_w;
                registerScanESIKF(scans_ds[k], intra_trajs[k], vmap_ref,
                                  R_k_beg, p_k_beg, clip.R_IL, clip.t_IL,
                                  true, v_k_beg, g_est,
                                  cfg.use_imu_analytical_undistort,
                                  R_pred, p_pred, cov_pk, pts_w);

                PoseState sk;
                sk.time = clip.scans[k].t_end;
                sk.R_I = R_pred;
                sk.p_I = p_pred;
                sk.cov_p = cov_pk;
                states_ref.push_back(sk);
                vmap_ref.addPoints(pts_w);
            }

            DynamicInitializerV2::solveGyroBias(states_ref, preints_io, cfg.sigma_bg_prior);
            InitResultV2 res_ref = cfg.use_qcqp_map_ba
                                       ? DynamicInitializerV2::solveQCQPAndMAP(states_ref, preints_io, cfg)
                                       : DynamicInitializerV2::solveBaselineV1(states_ref, preints_io, cfg);
            if (!res_ref.success) break;

            double cos_diff = std::min(1.0, std::max(-1.0,
                res_ref.g_world.normalized().dot(res_out.g_world.normalized())));
            double dg_deg = std::acos(cos_diff) * 180.0 / M_PI;
            double dv = (res_ref.v0_world - res_out.v0_world).norm();
            res_out = res_ref;
            curr_states = std::move(states_ref);
            if (dg_deg < 0.05 && dv < 0.01) break;
        }
        states_out = std::move(curr_states);
    };

    Vector3d v_cv = Vector3d::Zero();
    InitResultV2 init_res;
    bool already_refined = false;

    for (int k = 1; k < N; ++k) {
        double dt_frame = clip.scans[k].t_end - clip.scans[k - 1].t_end;
        // Propagate rotation using intra-scan gyro deltaR from scan[k].t_beg..t_end
        // Note: scans[k-1].t_end ~ scans[k].t_beg; bridge exact interval [t_end_{k-1}, t_end_k]
        ImuPreintegratorV2 pi = buildIntervalPreintegration(
            clip.imu, clip.scans[k - 1].t_end, clip.scans[k].t_end,
            Vector3d::Zero(), Vector3d::Zero());
        preints.push_back(pi);

        Matrix3d R_pred = states.back().R_I * pi.delta_q.toRotationMatrix();
        Vector3d p_pred = states.back().p_I + v_cv * dt_frame;

        // Pass-0 deskewing uses scan[k]'s trajectory anchored at R_I(t_beg) ~ R_pred * dR^T
        Matrix3d R_I_0_scan = R_pred * intra_trajs[k].endDeltaR().transpose();
        Vector3d p_I_0_scan = states.back().p_I;
        Matrix3d cov_pk;
        std::vector<Vector3d> pts_w;
        registerScanESIKF(scans_ds[k], intra_trajs[k], vmap,
                          R_I_0_scan, p_I_0_scan, clip.R_IL, clip.t_IL,
                          false, Vector3d::Zero(), Vector3d::Zero(),
                          cfg.use_imu_analytical_undistort,
                          R_pred, p_pred, cov_pk, pts_w);

        v_cv = (dt_frame > 1e-4) ? Vector3d((p_pred - states.back().p_I) / dt_frame) : Vector3d::Zero();
        PoseState sk;
        sk.time = clip.scans[k].t_end;
        sk.R_I = R_pred;
        sk.p_I = p_pred;
        sk.cov_p = cov_pk + Matrix3d::Identity() * 4e-4;  // Pass-0 deskewing uncertainty floor
        states.push_back(sk);
        vmap.addPoints(pts_w);

        // 3-stage Fast-Handoff check at 0.5s boundaries (N = 10, 15, ... before final N)
        int curr_N = static_cast<int>(states.size());
        if (cfg.use_adaptive_window && curr_N >= cfg.min_window_frames &&
            ((curr_N - cfg.min_window_frames) % 5 == 0) && curr_N < N) {
            std::vector<ImuPreintegratorV2> preints_tmp = preints;
            DynamicInitializerV2::solveGyroBias(states, preints_tmp, cfg.sigma_bg_prior);
            InitResultV2 cand_p0 = DynamicInitializerV2::solveQCQPAndMAP(states, preints_tmp, cfg);
            std::vector<PoseState> states_ref;
            InitResultV2 cand_ref;
            refineWindow(states, preints_tmp, cand_p0, states_ref, cand_ref);
            if (DynamicInitializerV2::isObservabilitySatisfied(cand_ref, cfg)) {
                if (cand_p0.success) {
                    double cos_p0 = std::min(1.0, std::max(-1.0,
                        cand_p0.g_world.normalized().dot(clip.gt_g_in_I0.normalized())));
                    m.g_err_p0_deg = std::acos(cos_p0) * 180.0 / M_PI;
                }
                init_res = cand_ref;
                preints = std::move(preints_tmp);
                already_refined = true;
                break;
            }
        }
    }

    int used_N = static_cast<int>(states.size());

    // Solve & refine at window end if not handed off early at a 0.5s checkpoint
    if (!already_refined) {
        DynamicInitializerV2::solveGyroBias(states, preints, cfg.sigma_bg_prior);
        init_res = cfg.use_qcqp_map_ba
                       ? DynamicInitializerV2::solveQCQPAndMAP(states, preints, cfg)
                       : DynamicInitializerV2::solveBaselineV1(states, preints, cfg);
        if (init_res.success) {
            double cos_p0 = std::min(1.0, std::max(-1.0,
                init_res.g_world.normalized().dot(clip.gt_g_in_I0.normalized())));
            m.g_err_p0_deg = std::acos(cos_p0) * 180.0 / M_PI;
        }
        std::vector<PoseState> states_out;
        InitResultV2 res_out;
        refineWindow(states, preints, init_res, states_out, res_out);
        init_res = res_out;
    }

    auto t_end = std::chrono::steady_clock::now();
    m.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    m.success = init_res.success;
    m.frames_used = used_N;

    if (init_res.success) {
        double cos_g = std::min(1.0, std::max(-1.0,
            init_res.g_world.normalized().dot(clip.gt_g_in_I0.normalized())));
        m.g_err_deg = std::acos(cos_g) * 180.0 / M_PI;
        m.ba_err = (init_res.ba - ba_inject).norm();
        if (clip.has_gt_speed) {
            m.speed_err = std::abs(init_res.v0_world.norm() - clip.gt_speed_0);
        } else {
            m.speed_err = -1.0;
        }
        if (clip.has_gt_v0) {
            m.v0_err = (init_res.v0_world - clip.gt_v0_in_I0).norm();
        } else {
            m.v0_err = m.speed_err;
        }
        m.bg_err = init_res.bg.norm();
        m.sig_g = init_res.sigma_grav_deg;
        m.sig_gc = init_res.sigma_grav_cond_deg;
        m.sig_v = init_res.sigma_v0;
    }
    return m;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: eval_dynamic_init <clip_dir> [--max_frames N] [--ba bx,by,bz] [--adaptive] [--with_unreg] [--v1_v2_only] [--passes P]\n";
        return 1;
    }
    std::string clip_dir = argv[1];
    int max_frames = 20;
    int num_passes = 1;
    bool adaptive = false;
    bool with_unreg = false;
    bool v1_v2_only = false;
    Vector3d ba_inject = Vector3d::Zero();
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--max_frames" || arg == "--n_frames") && i + 1 < argc) {
            max_frames = std::stoi(argv[++i]);
        } else if (arg == "--passes" && i + 1 < argc) {
            num_passes = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--adaptive") {
            adaptive = true;
        } else if (arg == "--with_unreg") {
            with_unreg = true;
        } else if (arg == "--v1_v2_only") {
            v1_v2_only = true;
        } else if (arg == "--ba" && i + 1 < argc) {
            std::string s = argv[++i];
            std::replace(s.begin(), s.end(), ',', ' ');
            std::istringstream iss(s);
            iss >> ba_inject(0) >> ba_inject(1) >> ba_inject(2);
        }
    }

    ClipData clip;
    if (!loadClip(clip_dir, clip)) {
        std::cerr << "Failed to load clip from " << clip_dir << "\n";
        return 2;
    }

    std::vector<std::string> modes;
    if (adaptive) {
        modes = {"v2_full"};
    } else if (v1_v2_only) {
        modes = {"v1_baseline", "v2_full"};
    } else {
        modes = {"v1_baseline", "v2_imp1", "v2_imp12", "v2_full"};
        if (with_unreg) modes.push_back("v2_unreg_ba");
    }

    std::cout << std::fixed << std::setprecision(4);
    for (const auto &mode : modes) {
        EvalMetrics m = runModeOnClip(clip, mode, max_frames, ba_inject, adaptive, num_passes);
        std::cout << clip.name
                  << " | mode=" << std::setw(11) << std::left << m.mode << std::right
                  << " | ok=" << (m.success ? 1 : 0)
                  << " | N=" << std::setw(2) << m.frames_used
                  << " | g_p0=" << std::setw(6) << m.g_err_p0_deg
                  << " | g_err=" << std::setw(7) << m.g_err_deg << " deg"
                  << " | v0_err=" << std::setw(7) << m.v0_err << " m/s"
                  << " | spd_err=" << std::setw(7) << m.speed_err << " m/s"
                  << " | ba_err=" << std::setw(7) << m.ba_err << " m/s2"
                  << " | sig_g=" << std::setw(6) << m.sig_g
                  << " | sig_gc=" << std::setw(6) << m.sig_gc
                  << " | sig_v=" << std::setw(6) << m.sig_v
                  << " | time=" << std::setw(7) << m.elapsed_ms << " ms\n";
    }
    return 0;
}
