// OVMiniBrain C++ inference harness (PhysX 5.6.1 SDK).
//
// Mirrors protomotions/inference_agent.py's fixed-cadence policy loop for the
// motion-tracker and fighting-mimic contracts: read PhysX state -> build the
// ONNX feed (current state + mimic future + action history, plus collision
// primitives / body contacts / stamina for the fight model) -> ONNX forward pass
// -> push raw actions to history -> write joint_pos_targets -> step physics by
// ceil(control_dt/physics_dt) substeps.
//
// Supports N policy-driven characters sharing one PhysxWorld (batched through a
// single dynamic-batch ONNX Run), a thrown-projectile pool, per-episode stamina
// randomization, and smooth reference re-anchoring. Optional NPZ parity dump
// (PPP_PARITY_DUMP_PATH / PPP_PARITY_MAX_STEPS) records character 0.

#include "CollisionPrimitives.h"
#include "Config.h"
#include "Evaluation.h"
#include "MjcfModel.h"
#include "MotionCache.h"
#include "ObsBuilder.h"
#include "OnnxPolicy.h"
#include "ParityDump.h"
#include "PhysxWorld.h"
#include "ProjectilePool.h"
#include "Realign.h"
#include "Renderer.h"
#include "SmplArticulation.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ovpp;

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Args {
    std::string eval_output;
    double eval_threshold = 0.5;
    std::string onnx;
    std::string yaml;
    std::string motion_cache;
    std::string mjcf = "assets/smpl_humanoid.xml";
    long max_steps = 0;       // 0 = run to motion end
    bool self_collision = true;
    int tracking_log_every = 30;
    double control_dt = -1.0;
    double physics_dt = -1.0;
    bool render = false;
    int width = 1280;
    int height = 720;
    double speed = 1.0;

    // Multi-character + fight knobs.
    int num_characters = 1;
    float spawn_radius = 1.0f;
    uint64_t seed = 0;
    bool projectiles = true;                 // enabled iff the model is a fight model
    int num_projectiles = 3;
    float auto_throw_prob = 0.01f;
    std::array<float, 2> projectile_speed = {12.0f, 22.0f};
    float projectile_density = 300.0f;
    bool randomize_stamina = false;
    std::array<float, 2> stamina_range = {0.2f, 1.0f};
    bool smooth_realign = false;

    // Articulation-only test mode (Raw PD vs Mini-Brain v4 vs Mini-Brain v5).
    bool articulation_test = false;
    int hold_tick = -1;            // -1 = auto-select highest foot apex frame
    float foot_mass_scale = 1.0f;  // multiplier on Ankle + Toe masses
    float test_stamina = 0.45f;    // uniform stamina scale in articulation_test mode
    bool random_leaf_weights = true; // periodically attach random weights to random leaf bodies
    float leaf_weight_max_kg = 10.0f;
    std::string minibrain_onnx;    // defaults to <onnx_dir>/shared_minibrain_v5.onnx (or shared_minibrain.onnx)
    std::string compare_onnx;      // optional second unified_pipeline.onnx for side-by-side (Blue=A, Red=B)
};

std::string arg_value(int argc, char** argv, int& i) {
    if (i + 1 >= argc) { std::cerr << "Missing value for " << argv[i] << "\n"; std::exit(2); }
    return argv[++i];
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--eval-output") a.eval_output = arg_value(argc, argv, i);
        else if (k == "--eval-threshold") a.eval_threshold = std::stod(arg_value(argc, argv, i));
        else if (k == "--onnx") a.onnx = arg_value(argc, argv, i);
        else if (k == "--yaml") a.yaml = arg_value(argc, argv, i);
        else if (k == "--motion-cache") a.motion_cache = arg_value(argc, argv, i);
        else if (k == "--mjcf") a.mjcf = arg_value(argc, argv, i);
        else if (k == "--max-steps") a.max_steps = std::stol(arg_value(argc, argv, i));
        else if (k == "--no-self-collision") a.self_collision = false;
        else if (k == "--tracking-log-every") a.tracking_log_every = std::stoi(arg_value(argc, argv, i));
        else if (k == "--control-dt") a.control_dt = std::stod(arg_value(argc, argv, i));
        else if (k == "--physics-dt") a.physics_dt = std::stod(arg_value(argc, argv, i));
        else if (k == "--render") a.render = true;
        else if (k == "--width") a.width = std::stoi(arg_value(argc, argv, i));
        else if (k == "--height") a.height = std::stoi(arg_value(argc, argv, i));
        else if (k == "--speed") a.speed = std::stod(arg_value(argc, argv, i));
        else if (k == "--num-characters") a.num_characters = std::stoi(arg_value(argc, argv, i));
        else if (k == "--spawn-radius") a.spawn_radius = std::stof(arg_value(argc, argv, i));
        else if (k == "--seed") a.seed = std::stoull(arg_value(argc, argv, i));
        else if (k == "--no-projectiles") a.projectiles = false;
        else if (k == "--num-projectiles") a.num_projectiles = std::stoi(arg_value(argc, argv, i));
        else if (k == "--auto-throw-prob") a.auto_throw_prob = std::stof(arg_value(argc, argv, i));
        else if (k == "--projectile-density") a.projectile_density = std::stof(arg_value(argc, argv, i));
        else if (k == "--projectile-speed") {
            a.projectile_speed[0] = std::stof(arg_value(argc, argv, i));
            a.projectile_speed[1] = std::stof(arg_value(argc, argv, i));
        } else if (k == "--randomize-stamina") a.randomize_stamina = true;
        else if (k == "--no-randomize-stamina") a.randomize_stamina = false;
        else if (k == "--stamina-range") {
            a.randomize_stamina = true;
            a.stamina_range[0] = std::stof(arg_value(argc, argv, i));
            a.stamina_range[1] = std::stof(arg_value(argc, argv, i));
        } else if (k == "--articulation-test") {
            a.articulation_test = true;
        } else if (k == "--hold-tick") {
            a.hold_tick = std::stoi(arg_value(argc, argv, i));
        } else if (k == "--foot-mass-scale") {
            a.foot_mass_scale = std::stof(arg_value(argc, argv, i));
        } else if (k == "--test-stamina") {
            a.test_stamina = std::stof(arg_value(argc, argv, i));
        } else if (k == "--random-leaf-weights") {
            a.random_leaf_weights = true;
        } else if (k == "--no-random-leaf-weights") {
            a.random_leaf_weights = false;
        } else if (k == "--leaf-weight-max-kg") {
            a.leaf_weight_max_kg = std::stof(arg_value(argc, argv, i));
        } else if (k == "--minibrain-onnx") {
            a.minibrain_onnx = arg_value(argc, argv, i);
        } else if (k == "--compare-onnx") {
            a.compare_onnx = arg_value(argc, argv, i);
        } else if (k == "--smooth-realign") {
            a.smooth_realign = true;
        } else if (k == "--no-smooth-realign") {
            a.smooth_realign = false;
        } else if (k == "-h" || k == "--help") {
            std::cout <<
                "Usage: ovminibrain --onnx model.onnx --yaml sidecar.yaml "
                "--motion-cache clip.pmc [--mjcf smpl_humanoid.xml]\n"
                "  Core:   [--max-steps N] [--no-self-collision] [--tracking-log-every N]\n"
                "          [--control-dt S] [--physics-dt S]\n"
                "  Evaluate: [--eval-output report.json] [--eval-threshold METRES] (full clip, healthy, fixed reference)\n"
                "  Viewer: [--render] [--width W] [--height H] [--speed X]  (J throws)\n"
                "  Compare:[--compare-onnx other/unified_pipeline.onnx]\n"
                "          (Spawns Blue = --onnx at Y-0.8m, Red = --compare-onnx at Y+0.8m)\n"
                "  Multi:  [--num-characters N] [--spawn-radius R] [--seed S]\n"
                "  Throw:  [--no-projectiles] [--num-projectiles K] [--auto-throw-prob P]\n"
                "          [--projectile-speed LO HI] [--projectile-density D]\n"
                "  Stamina:[--randomize-stamina] [--no-randomize-stamina] [--stamina-range LO HI]\n"
                "  Articulation Test (bypasses Main Brain; compares Raw PD vs v4 vs v5 side-by-side):\n"
                "          [--articulation-test] [--hold-tick TICK] [--foot-mass-scale MULT]\n"
                "          [--test-stamina S] [--random-leaf-weights] [--no-random-leaf-weights]\n"
                "          [--leaf-weight-max-kg KG] [--minibrain-onnx shared_minibrain.onnx]\n"
                "  Env:    PPP_PARITY_DUMP_PATH, PPP_PARITY_MAX_STEPS\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown arg: " << k << "\n";
            std::exit(2);
        }
    }
    if (a.onnx.empty() || a.motion_cache.empty()) {
        std::cerr << "--onnx and --motion-cache are required (see --help).\n";
        std::exit(2);
    }
    if (a.yaml.empty()) {
        std::string stem = a.onnx;
        auto dot = stem.rfind('.');
        if (dot != std::string::npos) stem = stem.substr(0, dot);
        a.yaml = stem + ".yaml";
    }
    if (a.num_characters < 1) a.num_characters = 1;
    if (a.articulation_test) {
        a.num_characters = 3;  // Char 0 = Raw PD, Char 1 = Mini-Brain v4, Char 2 = Mini-Brain v5
        a.projectiles = false;
        if (a.minibrain_onnx.empty()) {
            auto slash = a.onnx.find_last_of("/\\");
            std::string dir = (slash == std::string::npos) ? "." : a.onnx.substr(0, slash);
            a.minibrain_onnx = dir + "/shared_minibrain.onnx";
        }
    }
    if (!a.compare_onnx.empty() && !a.articulation_test) {
        a.num_characters = 2;  // Char 0 (Blue) = --onnx, Char 1 (Red) = --compare-onnx
        a.projectiles = false;
    }
    if (!a.eval_output.empty()) {
        a.num_characters=1; a.projectiles=false; a.randomize_stamina=false;
        a.seed=0;
    }
    return a;
}

// ---- reference placement (yaw + XY translate) -----------------------------
// Relocates the shared clip for one character: rotate about the clip's frame-0
// root anchor by ``yaw``, translate so the anchor lands on ``pivot``, then add
// the smooth realign ``offset`` (XY). N==1 is identity (parity path).
struct Placement {
    float cx = 1.0f, sx = 0.0f;      // cos/sin yaw
    float qzs = 0.0f, qzc = 1.0f;    // yaw half-quat (sin, cos)
    std::array<float, 2> anchor{{0, 0}};
    std::array<float, 2> pivot{{0, 0}};
    std::array<float, 2> offset{{0, 0}};
};

void setYaw(Placement& p, float yaw) {
    p.cx = std::cos(yaw);
    p.sx = std::sin(yaw);
    p.qzs = std::sin(0.5f * yaw);
    p.qzc = std::cos(0.5f * yaw);
}

std::array<float, 3> placePos(const Placement& p, const float* q, bool with_offset) {
    float dx = q[0] - p.anchor[0], dy = q[1] - p.anchor[1];
    float rx = p.cx * dx - p.sx * dy, ry = p.sx * dx + p.cx * dy;
    std::array<float, 3> o = {p.pivot[0] + rx, p.pivot[1] + ry, q[2]};
    if (with_offset) { o[0] += p.offset[0]; o[1] += p.offset[1]; }
    return o;
}

std::array<float, 4> placeRot(const Placement& p, const float* q) {  // q xyzw
    const float ax = 0, ay = 0, az = p.qzs, aw = p.qzc;
    const float bx = q[0], by = q[1], bz = q[2], bw = q[3];
    return {aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz};
}

std::array<float, 3> placeVec(const Placement& p, const float* v) {
    return {p.cx * v[0] - p.sx * v[1], p.sx * v[0] + p.cx * v[1], v[2]};
}

bool endsWith(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Opponent key bodies (regex [Head, Pelvis, .*_Shoulder, .*_Elbow, .*_Knee,
// .*_Ankle]), ascending body index.
std::vector<int> keyBodyIds(const Config& cfg) {
    std::vector<int> ids;
    for (int i = 0; i < cfg.num_bodies(); ++i) {
        const std::string& n = cfg.body_names[i];
        if (n == "Head" || n == "Pelvis" || endsWith(n, "_Shoulder") ||
            endsWith(n, "_Elbow") || endsWith(n, "_Knee") || endsWith(n, "_Ankle"))
            ids.push_back(i);
    }
    return ids;
}

// Frozen contact-body order (must match training exactly).
std::vector<int> contactBodyIds(const Config& cfg) {
    static const char* kOrder[] = {"L_Ankle", "L_Toe",  "R_Ankle", "R_Toe",
                                   "L_Hand",  "R_Hand", "Head",    "Torso"};
    std::vector<int> ids;
    std::vector<std::string> names=cfg.contact_body_names;
    if(names.empty())for(const char* n:kOrder)names.emplace_back(n);
    for (const auto& name : names) {
        int idx = cfg.body_index(name);
        if (idx < 0) throw std::runtime_error(std::string("contact body '") + name +
                                              "' not found in body_names");
        ids.push_back(idx);
    }
    return ids;
}

void staminaGains(const Config& cfg, const std::vector<float>& stamina,
                  std::vector<float>& k, std::vector<float>& d,
                  std::vector<float>* eff = nullptr) {
    const int D = cfg.num_dofs();
    const int S = (int)stamina.size();
    const int dpb = (S > 0) ? D / S : 1;
    k.resize(D);
    d.resize(D);
    if (eff) eff->resize(D);
    for (int i = 0; i < D; ++i) {
        int bi = (S > 0) ? std::min(i / dpb, S - 1) : 0;
        float sc = stamina[bi];
        k[i] = cfg.pd_stiffness[i] * sc;
        d[i] = cfg.pd_damping[i] * std::sqrt(sc);
        if (eff) {
            float base_eff = (i < (int)cfg.pd_effort_limit.size()) ? cfg.pd_effort_limit[i] : 500.0f;
            (*eff)[i] = base_eff * sc;
        }
    }
}

// ---- C++ 46-D Mini-Brain feature builder (v4 outward vs v5 support-blended) ----
std::array<float, 3> quatRotate(const std::array<float, 4>& q, const std::array<float, 3>& v) {
    float qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    float tx = 2.0f * (qy * v[2] - qz * v[1]);
    float ty = 2.0f * (qz * v[0] - qx * v[2]);
    float tz = 2.0f * (qx * v[1] - qy * v[0]);
    return {v[0] + qw * tx + (qy * tz - qz * ty),
            v[1] + qw * ty + (qz * tx - qx * tz),
            v[2] + qw * tz + (qx * ty - qy * tx)};
}

std::array<float, 3> quatRotateInv(const std::array<float, 4>& q, const std::array<float, 3>& v) {
    std::array<float, 4> qc = {-q[0], -q[1], -q[2], q[3]};
    return quatRotate(qc, v);
}

std::array<float, 3> cross3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

float wrapAngle(float a) {
    return std::atan2(std::sin(a), std::cos(a));
}

struct SubtreeTopoCpp {
    int B = 24;
    int J = 23;
    std::vector<int> parent;                 // [B]
    std::vector<std::vector<float>> maskOut; // [J][B]
    std::vector<std::vector<float>> maskIn;  // [J][B]

    explicit SubtreeTopoCpp(const MjcfModel& mjcf) {
        B = (int)mjcf.bodies.size();
        J = B - 1;
        parent.resize(B, -1);
        for (int b = 0; b < B; ++b) parent[b] = mjcf.bodies[b].parent;
        maskOut.assign(J, std::vector<float>(B, 0.0f));
        maskIn.assign(J, std::vector<float>(B, 1.0f));
        for (int b = 0; b < B; ++b) {
            int curr = b;
            while (curr > 0) {
                int j = curr - 1;
                maskOut[j][b] = 1.0f;
                maskIn[j][b] = 0.0f;
                curr = parent[curr];
            }
        }
    }
};

void buildMiniBrainFeatures46(
    const ArticulationState& st,
    const SubtreeTopoCpp& topo,
    const Config& cfg,
    const std::vector<float>& body_masses,
    const std::vector<std::array<float, 3>>& com_offsets,
    const float* q_des,
    const float* dq_des,
    float stamina_val,
    bool use_v5_blended,
    float* out_feat_23x46) {
    const int B = topo.B;
    const int J = topo.J;

    // 1. True body CoM world positions and velocities
    std::vector<std::array<float, 3>> c_b(B), v_b(B);
    float min_z = 1e9f;
    for (int b = 0; b < B; ++b) {
        auto off_w = quatRotate(st.body_rot[b], com_offsets[b]);
        c_b[b] = {st.body_pos[b][0] + off_w[0],
                  st.body_pos[b][1] + off_w[1],
                  st.body_pos[b][2] + off_w[2]};
        auto w_cross_r = cross3(st.body_ang_vel[b], off_w);
        v_b[b] = {st.body_lin_vel[b][0] + w_cross_r[0],
                  st.body_lin_vel[b][1] + w_cross_r[1],
                  st.body_lin_vel[b][2] + w_cross_r[2]};
        if (c_b[b][2] < min_z) min_z = c_b[b][2];
    }

    // 2. Softmax support-distribution weights per body & per joint
    std::vector<float> support_share_b(B, 0.0f);
    float sum_score = 0.0f;
    const float inv_sh2 = 1.0f / (0.08f * 0.08f);
    const float inv_sv2 = 1.0f / (0.80f * 0.80f);
    for (int b = 0; b < B; ++b) {
        float h = c_b[b][2] - min_z;
        float v2 = v_b[b][0] * v_b[b][0] + v_b[b][1] * v_b[b][1] + v_b[b][2] * v_b[b][2];
        float s = std::exp(-h * h * inv_sh2 - v2 * inv_sv2);
        support_share_b[b] = s;
        sum_score += s;
    }
    for (int b = 0; b < B; ++b) support_share_b[b] /= (sum_score + 0.15f);

    const std::array<float, 3> g_vec = {0.0f, 0.0f, -9.81f};
    const std::array<float, 3> unit_g = {0.0f, 0.0f, -1.0f};

    for (int j = 0; j < J; ++j) {
        int b_joint = j + 1;
        int b_parent = topo.parent[b_joint];
        const auto& p_j = st.body_pos[b_joint];
        const auto& v_j = st.body_lin_vel[b_joint];
        const auto& parent_rot = st.body_rot[b_parent];

        float w_sup = 0.0f;
        for (int b = 0; b < B; ++b) w_sup += topo.maskOut[j][b] * support_share_b[b];
        w_sup = std::clamp(w_sup, 0.0f, 1.0f);

        auto compute_mask_load = [&](const std::vector<float>& mask,
                                     std::array<float, 3>& tau_local,
                                     std::array<float, 3>& mom_local,
                                     float& m_sum,
                                     float& i_sum) {
            std::array<float, 3> weighted_r = {0, 0, 0};
            std::array<float, 3> ang_mom_w = {0, 0, 0};
            m_sum = 0.0f;
            i_sum = 0.0f;
            for (int b = 0; b < B; ++b) {
                float mw = mask[b] * body_masses[b];
                if (mw <= 0.0f) continue;
                m_sum += mw;
                std::array<float, 3> r = {c_b[b][0] - p_j[0], c_b[b][1] - p_j[1], c_b[b][2] - p_j[2]};
                std::array<float, 3> vr = {v_b[b][0] - v_j[0], v_b[b][1] - v_j[1], v_b[b][2] - v_j[2]};
                weighted_r[0] += mw * r[0];
                weighted_r[1] += mw * r[1];
                weighted_r[2] += mw * r[2];
                auto orb = cross3(r, vr);
                ang_mom_w[0] += mw * (orb[0] + 0.02f * st.body_ang_vel[b][0]);
                ang_mom_w[1] += mw * (orb[1] + 0.02f * st.body_ang_vel[b][1]);
                ang_mom_w[2] += mw * (orb[2] + 0.02f * st.body_ang_vel[b][2]);
                float r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                i_sum += mw * r2;
            }
            auto tau_w = cross3(weighted_r, g_vec);
            tau_local = quatRotateInv(parent_rot, tau_w);
            mom_local = quatRotateInv(parent_rot, ang_mom_w);
        };

        std::array<float, 3> tau_out, mom_out;
        float m_out = 0.0f, i_out = 0.0f;
        compute_mask_load(topo.maskOut[j], tau_out, mom_out, m_out, i_out);

        std::array<float, 3> tau_eff = tau_out;
        std::array<float, 3> mom_eff = mom_out;
        float m_eff = m_out;
        float i_eff = i_out;

        if (use_v5_blended) {
            std::array<float, 3> tau_in, mom_in;
            float m_in = 0.0f, i_in = 0.0f;
            compute_mask_load(topo.maskIn[j], tau_in, mom_in, m_in, i_in);
            float omw = 1.0f - w_sup;
            for (int k = 0; k < 3; ++k) {
                tau_eff[k] = omw * tau_out[k] - w_sup * tau_in[k];
                mom_eff[k] = omw * mom_out[k] - w_sup * mom_in[k];
            }
            m_eff = omw * m_out + w_sup * m_in;
            i_eff = omw * i_out + w_sup * i_in;
        }

        auto g_dir_local = quatRotateInv(parent_rot, unit_g);
        float* f = out_feat_23x46 + j * 46;
        float dist_min = 2.0f;
        for (int a = 0; a < 3; ++a) {
            int d = j * 3 + a;
            float q_ja = st.dof_pos[d];
            float dq_ja = st.dof_vel[d];
            float q_da = q_des[d];
            float dq_da = dq_des ? dq_des[d] : 0.0f;
            f[0 + a] = q_ja;
            f[3 + a] = dq_ja;
            f[6 + a] = wrapAngle(q_da - q_ja);
            f[9 + a] = dq_da - dq_ja;
            f[12 + a] = g_dir_local[a];
            f[15 + a] = tau_eff[a] * 0.01f;
            f[18 + a] = mom_eff[a] * 0.1f;
            f[23 + a] = 0.0f; // vel_pred_error
            f[26 + a] = stamina_val;
            float d_lo = (q_ja - (-kPi)) / kPi;
            float d_hi = (kPi - q_ja) / kPi;
            dist_min = std::min(dist_min, std::min(d_lo, d_hi));
            // v4 future features (34..46) for static pose hold:
            f[34 + a] = f[6 + a];
            f[37 + a] = (dq_da - dq_ja) * 0.1f;
            f[40 + a] = 0.0f;
            f[43 + a] = 0.0f;
        }
        f[21] = m_eff * 0.05f;
        f[22] = i_eff * 0.5f;
        // 34-D v3 block: [29]=kp_norm, [30]=kd_norm, [31]=effort_norm, [32]=omega_max_norm, [33]=dist_min
        // Normalize effort_norm against the nominal 500 Nm scale used during Mini-Brain pretraining.
        f[26] = 1.0f;
        f[27] = 1.0f;
        f[28] = 1.0f;
        int d0 = j * 3;
        f[29] = cfg.pd_stiffness[d0] / 1000.0f;
        f[30] = cfg.pd_damping[d0] / 100.0f;
        f[31] = 1.0f;
        f[32] = 2.0f;
        f[33] = dist_min;
    }
}

}  // namespace

int main(int argc, char** argv) try {
    Args args = parse_args(argc, argv);
    const bool evaluating = !args.eval_output.empty();
    Evaluation evaluation(args.eval_threshold);

    std::cout << "[ovpp] Loading config: " << args.yaml << "\n";
    Config cfg = Config::load(args.yaml);
    if (args.control_dt > 0.0) {
        std::cout << "[ovpp] override control_dt " << cfg.control_dt << " -> "
                  << args.control_dt << "\n";
        cfg.control_dt = args.control_dt;
    }
    if (args.physics_dt > 0.0) {
        std::cout << "[ovpp] override physics_dt " << cfg.physics_dt << " -> "
                  << args.physics_dt << "\n";
        cfg.physics_dt = args.physics_dt;
    }

    const bool fight = cfg.is_fight_model();
    const int N = args.num_characters;
    std::cout << "[ovpp] " << cfg.num_bodies() << " bodies, " << cfg.num_dofs()
              << " dofs, control_dt=" << cfg.control_dt
              << " physics_dt=" << cfg.physics_dt << " substeps=" << cfg.substeps()
              << " future=" << cfg.future_steps()
              << (cfg.has_input_key("current.dof_pos") ? " [hierarchical mini-brain]" : (fight ? " [FIGHT model]" : " [tracker model]"))
              << " num_characters=" << N << "\n";
    if (fight)
        std::cout << "[ovpp]   fight inputs: M=" << cfg.num_collision_primitives()
                  << " contacts=" << cfg.num_contact_bodies()
                  << " stamina=" << cfg.num_stamina_bodies() << "\n";
    if (N > 1 && !fight)
        std::cerr << "[warn] --num-characters " << N
                  << " with a non-fight model: characters will not observe each other.\n";

    std::cout << "[ovpp] Loading MJCF: " << args.mjcf << "\n";
    MjcfModel mjcf = MjcfModel::load(args.mjcf);
    if ((int)mjcf.bodies.size() != cfg.num_bodies()) {
        std::cerr << "MJCF body count " << mjcf.bodies.size() << " != config "
                  << cfg.num_bodies() << "\n";
        return 1;
    }

    std::cout << "[ovpp] Loading motion cache: " << args.motion_cache << "\n";
    MotionCache motion = MotionCache::load(args.motion_cache);
    if (motion.B != cfg.num_bodies() || motion.D != cfg.num_dofs()) {
        std::cerr << "Motion cache shape (B=" << motion.B << ",D=" << motion.D
                  << ") != config (B=" << cfg.num_bodies() << ",D=" << cfg.num_dofs()
                  << ")\n";
        return 1;
    }
    const float dt = motion.control_dt;
    if(evaluating && (motion.length<=0 || !std::isfinite(motion.length) || std::abs(dt-cfg.control_dt)>1e-6 || std::abs(cfg.substeps()*cfg.physics_dt-cfg.control_dt)>1e-6))
        throw std::runtime_error("Evaluation requires positive duration and matching cache/control/physics timing");
    if (std::abs((double)dt - cfg.control_dt) > 1e-6)
        std::cerr << "[warn] motion cache control_dt=" << dt
                  << " != config control_dt=" << cfg.control_dt
                  << " (using cache value for ticks)\n";

    if(evaluating && cfg.future_step_indices.empty())throw std::runtime_error("Evaluation requires future step indices");
    const int B = cfg.num_bodies();
    const int D = cfg.num_dofs();
    const int F = cfg.future_steps();
    if(evaluating) {
        if(motion.K < (int)std::ceil(motion.length / dt) + 1)
            throw std::runtime_error("Evaluation cache does not cover the full clip");
        for(const auto* values : {&motion.body_pos,&motion.body_rot,&motion.body_vel,&motion.body_ang_vel,&motion.dof_pos,&motion.dof_vel})
            for(float value:*values)if(!std::isfinite(value))throw std::runtime_error("Non-finite evaluation reference");
    }
    const int substeps = cfg.substeps();
    const float physics_dt = (float)cfg.physics_dt;

    // ---- world + characters -------------------------------------------------
    std::cout << "[ovpp] Building PhysX world + " << N << " character(s) (self_collision="
              << (args.self_collision ? "on" : "off") << ")\n";
    PhysxWorld world(/*enable_ground=*/true);
    std::vector<std::unique_ptr<SmplArticulation>> chars;
    for (int c = 0; c < N; ++c)
        chars.push_back(std::make_unique<SmplArticulation>(world, mjcf, cfg, c,
                                                           args.self_collision));
    world.ensureContactCapacity(N, B);

    // Placements: N==1 identity; in articulation_test mode line up along Y; otherwise circle.
    int resolved_hold_tick = args.hold_tick;
    if (args.articulation_test && resolved_hold_tick < 0) {
        // Auto-select frame with highest toe (L_Toe=4 or R_Toe=8)
        float best_z = -1e9f;
        resolved_hold_tick = 0;
        for (int k = 0; k < motion.K; ++k) {
            const float* bp = motion.bodyPos(k);
            float z_l = bp[4 * 3 + 2];
            float z_r = bp[8 * 3 + 2];
            float zm = std::max(z_l, z_r);
            if (zm > best_z) {
                best_z = zm;
                resolved_hold_tick = k;
            }
        }
    }
    const int init_tick = (args.articulation_test && resolved_hold_tick >= 0) ? resolved_hold_tick : 0;
    const float* p0 = motion.bodyPos(init_tick);
    std::array<float, 2> anchor = {p0[0], p0[1]};
    std::vector<Placement> place(N);
    for (int c = 0; c < N; ++c) {
        place[c].anchor = anchor;
        if (N == 1) {
            place[c].pivot = anchor;
            setYaw(place[c], 0.0f);
        } else if (args.articulation_test) {
            // Line up side-by-side along Y: c=0 at Y-1.4m, c=1 at Y, c=2 at Y+1.4m
            place[c].pivot = {anchor[0], anchor[1] + (float)(c - 1) * 1.4f};
            setYaw(place[c], 0.0f);
        } else if (!args.compare_onnx.empty()) {
            // Line up side-by-side along Y facing same direction:
            // Char 0 (Blue, --onnx) at Y - 0.8m; Char 1 (Red, --compare-onnx) at Y + 0.8m
            place[c].pivot = {anchor[0], anchor[1] + (c == 0 ? -0.8f : +0.8f)};
            setYaw(place[c], 0.0f);
        } else {
            float a = 2.0f * kPi * (float)c / (float)N;
            place[c].pivot = {args.spawn_radius * std::cos(a),
                              args.spawn_radius * std::sin(a)};
            setYaw(place[c], a + kPi);  // face inward
        }
    }

    if (args.articulation_test && std::abs(args.foot_mass_scale - 1.0f) > 1e-4f) {
        for (int c = 0; c < N; ++c) {
            for (int b_foot : {3, 4, 7, 8}) {  // L_Ankle, L_Toe, R_Ankle, R_Toe
                chars[c]->scaleBodyMass(b_foot, args.foot_mass_scale);
            }
        }
        std::cout << "[ovpp] Scaled Ankle + Toe masses by " << args.foot_mass_scale << "x\n";
    }

    // ---- ONNX + obs ---------------------------------------------------------
    std::cout << "[ovpp] Loading ONNX policy: "
              << (args.articulation_test ? args.minibrain_onnx : args.onnx) << "\n";
    OnnxPolicy policy(args.articulation_test ? args.minibrain_onnx : args.onnx);
    std::unique_ptr<OnnxPolicy> compare_policy;
    std::unique_ptr<Config> compare_cfg;
    std::unique_ptr<ObsBuilder> compare_obs;
    if (!args.compare_onnx.empty() && !args.articulation_test) {
        std::cout << "[ovpp] Loading Compare ONNX policy (Char 1, Red): " << args.compare_onnx << "\n";
        compare_policy = std::make_unique<OnnxPolicy>(args.compare_onnx);
        std::string comp_yaml = args.compare_onnx;
        auto dot = comp_yaml.rfind('.');
        if (dot != std::string::npos) comp_yaml = comp_yaml.substr(0, dot);
        comp_yaml += ".yaml";
        FILE* fp = std::fopen(comp_yaml.c_str(), "rb");
        if (fp) {
            std::fclose(fp);
            compare_cfg = std::make_unique<Config>(Config::load(comp_yaml));
            compare_obs = std::make_unique<ObsBuilder>(*compare_cfg, N);
        }
    }
    ObsBuilder obs(cfg, N);
    SubtreeTopoCpp topo_cpp(mjcf);

    // ---- fight subsystems ---------------------------------------------------
    std::mt19937_64 rng(args.seed);
    std::unique_ptr<ProjectilePool> projectiles;
    std::vector<int> key_ids, contact_ids;
    CollisionSceneInfo scene;
    const int S = cfg.num_stamina_bodies();
    std::vector<std::vector<float>> stamina(N, std::vector<float>(S, 1.0f));
    RealignParams realign_params;
    const bool use_projectiles = fight && args.projectiles && args.num_projectiles > 0;

    if (cfg.num_contact_bodies() > 0) {
        contact_ids = contactBodyIds(cfg);
        if ((int)contact_ids.size() != cfg.num_contact_bodies())
            throw std::runtime_error("Contact body names do not match policy input width");
    }
    if (fight) {
        key_ids = keyBodyIds(cfg);
        scene.ground_z = 0.0f;
        scene.opponent_key_body_ids = key_ids;
        scene.body_mass = chars[0]->bodyMasses();
        if (use_projectiles) {
            ProjectileParams pp;
            pp.num_projectiles = args.num_projectiles;
            pp.density = args.projectile_density;
            pp.speed_range = args.projectile_speed;
            pp.auto_throw_prob = args.auto_throw_prob;
            projectiles = std::make_unique<ProjectilePool>(world, pp, args.seed ^ 0x9E3779B9u);
        }
        std::cout << "[ovpp]   projectiles=" << (use_projectiles ? args.num_projectiles : 0)
                  << " auto_throw_prob=" << (use_projectiles ? args.auto_throw_prob : 0.0f)
                  << " randomize_stamina=" << (args.randomize_stamina ? "on" : "off") << "\n";
    }

    // Parity dump (optional; records character 0).
    std::unique_ptr<ParityDump> parity;
    long parity_max_steps = 0;
    if (const char* pth = std::getenv("PPP_PARITY_DUMP_PATH")) {
        parity = std::make_unique<ParityDump>(pth, args.motion_cache);
        if (const char* m = std::getenv("PPP_PARITY_MAX_STEPS"))
            parity_max_steps = std::stol(m);
        std::cout << "[ovpp] Parity dump -> " << pth
                  << " (max_steps=" << parity_max_steps << ")\n";
    }

    std::unique_ptr<Renderer> renderer;
    if (args.render) {
        std::cout << "[ovpp] Opening viewer (" << args.width << "x" << args.height
                  << ", speed=" << args.speed << "x). Space=pause, Right=step, "
                     "R=reset cam, J=throw, drag=orbit, scroll=zoom, Esc=quit.\n";
        renderer = std::make_unique<Renderer>(args.width, args.height, mjcf);
    }

    // ---- per-character reset ------------------------------------------------
    std::uniform_real_distribution<float> stamina_dist(args.stamina_range[0],
                                                       args.stamina_range[1]);
    auto resetChar = [&](int c) {
        const float* r0 = motion.bodyRot(init_tick);
        const float* v0 = motion.bodyVel(init_tick);
        const float* d0 = motion.dofPos(init_tick);
        place[c].offset = {0.0f, 0.0f};
        std::array<float, 3> root_pos = placePos(place[c], motion.bodyPos(init_tick), false);
        root_pos[2] += cfg.ref_respawn_offset_z;
        std::array<float, 4> root_rot = placeRot(place[c], r0);
        std::array<float, 3> root_lin = args.articulation_test ? std::array<float, 3>{0, 0, 0} : placeVec(place[c], v0);
        std::vector<float> dof0(d0, d0 + D);
        std::array<float,3> root_ang=placeVec(place[c],motion.bodyAngVel(init_tick));
        std::vector<float> dof_vel(motion.dofVel(init_tick),motion.dofVel(init_tick)+D);
        chars[c]->setRootState(root_pos, root_rot, &root_lin, evaluating ? &root_ang : nullptr);
        chars[c]->setDofPositions(dof0, evaluating ? &dof_vel : nullptr);
        chars[c]->setDofTargets(dof0);

        // Stamina (per episode) -> PhysX drive gains + body_stamina obs.
        if (S > 0) {
            for (int i = 0; i < S; ++i)
                stamina[c][i] = args.articulation_test ? args.test_stamina : (args.randomize_stamina ? stamina_dist(rng) : 1.0f);
            std::vector<float> ks, ds, effs;
            staminaGains(cfg, stamina[c], ks, ds, &effs);
            chars[c]->setDriveGains(ks, ds, &effs);
        }
        obs.resetHistory(c);
        if (compare_obs) compare_obs->resetHistory(c);
    };

    auto resetAll = [&]() {
        for (int c = 0; c < N; ++c) resetChar(c);
        if (projectiles) projectiles->reset();
    };
    resetAll();

    // ---- per-character scratch ----------------------------------------------
    std::vector<ArticulationState> states(N);
    std::vector<MotionFutureData> futures(N);
    std::vector<CollisionPrimitives> prims(N);
    std::vector<std::vector<uint8_t>> contacts(N, std::vector<uint8_t>(contact_ids.size(), 0));
    for (int c = 0; c < N; ++c) {
        futures[c].dof_pos.resize((size_t)F * D);
        futures[c].dof_vel.resize((size_t)F * D);
        futures[c].F = F;
        futures[c].B = B;
        futures[c].pos.resize((size_t)F * B * 3);
        futures[c].rot.resize((size_t)F * B * 4);
        futures[c].vel.resize((size_t)F * B * 3);
        futures[c].ang_vel.resize((size_t)F * B * 3);
    }

    long step_count = 0;
    long total_step_count = 0;
    double track_sum = 0.0;
    double track_sum_b = 0.0;
    long track_n = 0;
    const int max_motion_tick = motion.K - 1;

    // Render buffers.
    std::vector<std::vector<std::array<float, 3>>> refPos(N, std::vector<std::array<float, 3>>(B));
    std::vector<std::vector<std::array<float, 4>>> refRot(N, std::vector<std::array<float, 4>>(B));
    using clk = std::chrono::steady_clock;
    auto next_frame = clk::now();

    int active_leaf_body = -1;
    float active_leaf_extra_kg = 0.0f;
    int leaf_steps_remaining = 0;

    if (args.articulation_test) {
        const float* bp_init = motion.bodyPos(init_tick);
        int kick_b = (bp_init[4 * 3 + 2] >= bp_init[8 * 3 + 2]) ? 4 : 8;
        std::cout << "\n==============================================================================\n"
                  << "ARTICULATION POSE-HOLD TEST (No Main Brain; Pelvis XY Constrained)\n"
                  << "  Frame Tick       : " << init_tick << " (t=" << init_tick * dt << "s, "
                  << (kick_b == 4 ? "L_Toe" : "R_Toe") << " ref Z=" << bp_init[kick_b * 3 + 2] << "m)\n"
                  << "  Stamina Scale    : " << args.test_stamina << " | Foot Mass Scale: " << args.foot_mass_scale
                  << "x | Random Leaf Weights: " << (args.random_leaf_weights ? "ON" : "OFF") << " (press 'J' to cycle)\n"
                  << "  Char 0 (Blue,   Y-1.4m): Raw PD        (u_pd = q_ref)\n"
                  << "  Char 1 (Red,    Y+0.0m): Mini-Brain v4 (outward subtree load only)\n"
                  << "  Char 2 (Green,  Y+1.4m): Mini-Brain v5 (support-blended inward+outward load)\n"
                  << "  Ghost  (Orange)        : Target Reference Pose  |  Yellow Cube = Attached Leaf Weight\n"
                  << "==============================================================================\n";
    } else if (compare_policy) {
        std::cout << "\n==============================================================================\n"
                  << "SIDE-BY-SIDE FULL POLICY COMPARISON (OVMiniBrain)\n"
                  << "  Char 0 (BLUE, Left / Y-0.8m) : " << args.onnx << "\n"
                  << "  Char 1 (RED,  Right/ Y+0.8m) : " << args.compare_onnx << "\n"
                  << "  Ghost  (ORANGE)              : Reference Motion\n"
                  << "==============================================================================\n";
    } else {
        std::cout << "[ovpp] Starting policy loop (motion length=" << motion.length << "s, "
                  << (int)std::ceil(motion.length / dt) << " ticks).\n";
    }

    bool running = true;
    while (running) {
        const int tick = args.articulation_test ? init_tick : (int)step_count;

        // 1) Read all characters' states first (opponents observe each other).
        for (int c = 0; c < N; ++c) chars[c]->readState(states[c]);

        if (args.articulation_test) {
            const float* q_ref = motion.dofPos(tick);
            const float* bp_ref = motion.bodyPos(tick);
            const float* br_ref = motion.bodyRot(tick);
            int kick_b = (bp_ref[4 * 3 + 2] >= bp_ref[8 * 3 + 2]) ? 4 : 8;
            int stand_b = (kick_b == 4) ? 8 : 4;
            int stand_ank_b = stand_b - 1;
            int stand_hip_j = (stand_b == 8) ? 4 : 0;  // R_Hip=4, L_Hip=0
            int kick_hip_j = (kick_b == 4) ? 0 : 4;

            // Random Leaf Weight scheduler: attaches a random weight [2..max_kg] to a random
            // airborne leaf (kicking foot, left hand, right hand, or head) for a random duration [45..105] steps!
            bool manual_cycle = (renderer && renderer->throwRequested());
            if ((args.random_leaf_weights && leaf_steps_remaining <= 0) || manual_cycle) {
                // Restore all bodies to base mass (with foot_mass_scale on feet)
                for (int c = 0; c < N; ++c) {
                    const auto& base_m = chars[c]->baseBodyMasses();
                    for (int b = 0; b < B; ++b) {
                        float mult = (b == 3 || b == 4 || b == 7 || b == 8) ? args.foot_mass_scale : 1.0f;
                        chars[c]->setBodyMass(b, base_m[b] * mult);
                    }
                }
                const int candidate_leaves[4] = {kick_b, 18, 23, 13};  // Kick Toe, L_Hand, R_Hand, Head
                std::uniform_int_distribution<int> leaf_dist(0, 3);
                std::uniform_real_distribution<float> kg_dist(2.5f, std::max(2.6f, args.leaf_weight_max_kg));
                std::uniform_int_distribution<int> dur_dist(45, 95);
                active_leaf_body = candidate_leaves[leaf_dist(rng)];
                active_leaf_extra_kg = kg_dist(rng);
                leaf_steps_remaining = dur_dist(rng);
                for (int c = 0; c < N; ++c) {
                    float cur_m = chars[c]->bodyMasses()[active_leaf_body];
                    chars[c]->setBodyMass(active_leaf_body, cur_m + active_leaf_extra_kg);
                }
                std::cout << "[LeafWeight] Attached +" << active_leaf_extra_kg << " kg to leaf '"
                          << cfg.body_names[active_leaf_body] << "' (body " << active_leaf_body
                          << ") for " << leaf_steps_remaining << " steps ("
                          << leaf_steps_remaining * dt << "s)\n";
            }
            if (leaf_steps_remaining > 0) --leaf_steps_remaining;

            // Char 0: Raw PD (u_pd = q_ref)
            std::vector<float> u_pd_0(q_ref, q_ref + D);
            chars[0]->setDofTargets(u_pd_0);

            // Char 1 (v4 outward) & Char 2 (v5 support-blended): evaluate shared_minibrain.onnx
            std::vector<float> mb_feats(2 * 23 * 46, 0.0f);
            buildMiniBrainFeatures46(states[1], topo_cpp, cfg, chars[1]->bodyMasses(),
                                     chars[1]->bodyComOffsets(), q_ref, nullptr,
                                     args.test_stamina, /*use_v5_blended=*/false,
                                     mb_feats.data());
            buildMiniBrainFeatures46(states[2], topo_cpp, cfg, chars[2]->bodyMasses(),
                                     chars[2]->bodyComOffsets(), q_ref, nullptr,
                                     args.test_stamina, /*use_v5_blended=*/true,
                                     mb_feats.data() + 23 * 46);
            std::vector<float> mb_targets = policy.runLocalMiniBrain(mb_feats, 2, 23, 46);
            std::vector<float> u_pd_1(mb_targets.begin(), mb_targets.begin() + D);
            std::vector<float> u_pd_2(mb_targets.begin() + D, mb_targets.begin() + 2 * D);

            chars[1]->setDofTargets(u_pd_1);
            chars[2]->setDofTargets(u_pd_2);

            if (renderer) {
                for (int c = 0; c < N; ++c) {
                    for (int b = 0; b < B; ++b) {
                        refPos[c][b] = placePos(place[c], bp_ref + b * 3, false);
                        refRot[c][b] = placeRot(place[c], br_ref + b * 4);
                    }
                }
                // Build a visual ProjectileSnapshot showing a yellow cube on the weighted leaf body of each character
                ProjectileSnapshot weight_vis;
                if (active_leaf_body >= 0 && active_leaf_extra_kg > 0.0f) {
                    weight_vis.P = N;
                    float box_size = 0.08f + 0.012f * active_leaf_extra_kg;
                    weight_vis.pos.resize(N);
                    weight_vis.rot.resize(N);
                    weight_vis.lin_vel.assign(N, {0, 0, 0});
                    weight_vis.radius.assign(N, box_size * 0.5f);
                    weight_vis.extent_z.assign(N, box_size);
                    weight_vis.damage.assign(N, 0.0f);
                    weight_vis.mass.assign(N, active_leaf_extra_kg);
                    weight_vis.shape.assign(N, {1.0f, 0.0f});  // box
                    weight_vis.active.assign(N, 1.0f);
                    for (int c = 0; c < N; ++c) {
                        weight_vis.pos[c] = states[c].body_pos[active_leaf_body];
                        weight_vis.rot[c] = states[c].body_rot[active_leaf_body];
                    }
                }
                std::vector<const ArticulationState*> sims(N);
                for (int c = 0; c < N; ++c) sims[c] = &states[c];
                do {
                    renderer->drawFrame(sims, refPos, refRot,
                                        weight_vis.P > 0 ? &weight_vis : nullptr);
                    if (renderer->shouldClose()) { running = false; break; }
                } while (renderer->paused() && !renderer->stepRequested());
                if (!running) break;
                if (args.speed > 0.0) {
                    std::this_thread::sleep_until(next_frame);
                    auto now = clk::now();
                    auto period = std::chrono::duration<double>((double)dt / args.speed);
                    if (next_frame < now) next_frame = now;
                    next_frame += std::chrono::duration_cast<clk::duration>(period);
                }
            }

            // Step substeps with Pelvis XY vertical rail + standing foot ground pin,
            // while Pelvis Z and Pelvis 3D tilt are supported by the standing leg's hip/knee/ankle!
            world.clearContactFlags();
            for (int sub = 0; sub < substeps; ++sub) {
                for (int c = 0; c < N; ++c) {
                    chars[c]->readState(states[c]);
                    auto ref_pelvis = placePos(place[c], bp_ref + 0 * 3, false);
                    auto ref_stand_toe = placePos(place[c], bp_ref + stand_b * 3, false);
                    auto ref_stand_ank = placePos(place[c], bp_ref + stand_ank_b * 3, false);

                    // 1) Constrain Pelvis X & Y to the vertical rail (Z and 3D rotation are free!)
                    std::array<float, 3> f_pelvis = {
                        -2500.0f * (states[c].root_pos[0] - ref_pelvis[0]) - 150.0f * states[c].root_lin_vel[0],
                        -2500.0f * (states[c].root_pos[1] - ref_pelvis[1]) - 150.0f * states[c].root_lin_vel[1],
                        0.0f};
                    // Light angular damping on Pelvis to prevent undamped oscillation on the rail
                    std::array<float, 3> t_pelvis = {
                        -15.0f * states[c].root_ang_vel[0],
                        -15.0f * states[c].root_ang_vel[1],
                        -40.0f * states[c].root_ang_vel[2]};
                    chars[c]->addLinkForceAndTorque(0, f_pelvis, t_pelvis);

                    // 2) Pin standing foot (ankle + toe) to its floor position so it cannot slip
                    for (int sb : {stand_ank_b, stand_b}) {
                        auto ref_sb = placePos(place[c], bp_ref + sb * 3, false);
                        std::array<float, 3> f_foot = {
                            -1200.0f * (states[c].body_pos[sb][0] - ref_sb[0]) - 60.0f * states[c].body_lin_vel[sb][0],
                            -1200.0f * (states[c].body_pos[sb][1] - ref_sb[1]) - 60.0f * states[c].body_lin_vel[sb][1],
                            -1200.0f * (states[c].body_pos[sb][2] - ref_sb[2]) - 60.0f * states[c].body_lin_vel[sb][2]};
                        std::array<float, 3> t_foot = {
                            -15.0f * states[c].body_ang_vel[sb][0],
                            -15.0f * states[c].body_ang_vel[sb][1],
                            -15.0f * states[c].body_ang_vel[sb][2]};
                        chars[c]->addLinkForceAndTorque(sb, f_foot, t_foot);
                    }
                }
                world.step(1, physics_dt);
            }

            ++step_count;
            ++total_step_count;
            if (args.tracking_log_every > 0 && (step_count % args.tracking_log_every == 0 || step_count == 1)) {
                for (int c = 0; c < N; ++c) chars[c]->readState(states[c]);
                float ref_kz = bp_ref[kick_b * 3 + 2];
                auto hip_err_deg = [&](int c, int j_idx) {
                    float s2 = 0.0f;
                    for (int a = 0; a < 3; ++a) {
                        float d = wrapAngle(states[c].dof_pos[j_idx * 3 + a] - q_ref[j_idx * 3 + a]);
                        s2 += d * d;
                    }
                    return std::sqrt(s2) * 180.0f / kPi;
                };
                std::cout << "[ArticTest step " << step_count << "] KickFootZ (ref=" << ref_kz << "m): "
                          << "PD=" << states[0].body_pos[kick_b][2] << "m | "
                          << "v4=" << states[1].body_pos[kick_b][2] << "m | "
                          << "v5=" << states[2].body_pos[kick_b][2] << "m  ||  "
                          << "KickHipErr: PD=" << hip_err_deg(0, kick_hip_j) << "deg, "
                          << "v4=" << hip_err_deg(1, kick_hip_j) << "deg, "
                          << "v5=" << hip_err_deg(2, kick_hip_j) << "deg  ||  "
                          << "StandHipErr: PD=" << hip_err_deg(0, stand_hip_j) << "deg, "
                          << "v4=" << hip_err_deg(1, stand_hip_j) << "deg, "
                          << "v5=" << hip_err_deg(2, stand_hip_j) << "deg\n";
            }
            if (args.max_steps > 0 && total_step_count >= args.max_steps) {
                std::cout << "[ovpp] Reached --max-steps=" << args.max_steps << ", stopping.\n";
                running = false;
            }
            continue;
        }

        // 2) Realign offset update + reference ghosts (disabled by default to match training).
        if (args.smooth_realign && !evaluating) {
            for (int c = 0; c < N; ++c) {
                const float* rp = motion.bodyPos(tick);
                const float* rv = motion.bodyVel(tick);
                std::array<float, 3> refRoot = placePos(place[c], rp, false);
                std::array<float, 3> refRootVel = placeVec(place[c], rv);
                place[c].offset = computeSmoothRealignOffset(
                    place[c].offset,
                    {states[c].root_pos[0], states[c].root_pos[1]},
                    {states[c].root_lin_vel[0], states[c].root_lin_vel[1]},
                    {refRoot[0], refRoot[1]}, {refRootVel[0], refRootVel[1]},
                    realign_params, dt);
            }
        }

        // 3) Build per-character mimic future (placed + realigned XY).
        for (int c = 0; c < N; ++c) {
            for (int fi = 0; fi < F; ++fi) {
                int src = tick + cfg.future_step_indices[fi];
                // Local joint coordinates are invariant under root placement.
                std::copy_n(motion.dofPos(src), D, futures[c].dof_pos.begin() + (size_t)fi * D);
                std::copy_n(motion.dofVel(src), D, futures[c].dof_vel.begin() + (size_t)fi * D);
                const float* fp = motion.bodyPos(src);
                const float* fr = motion.bodyRot(src);
                const float* fv = motion.bodyVel(src);
                const float* fa = motion.bodyAngVel(src);
                for (int b = 0; b < B; ++b) {
                    auto pp = placePos(place[c], fp + b * 3, true);
                    auto rr = placeRot(place[c], fr + b * 4);
                    auto vv = placeVec(place[c], fv + b * 3);
                    auto aa = placeVec(place[c], fa + b * 3);
                    size_t o3 = ((size_t)fi * B + b) * 3;
                    size_t o4 = ((size_t)fi * B + b) * 4;
                    std::copy(pp.begin(), pp.end(), futures[c].pos.begin() + o3);
                    std::copy(rr.begin(), rr.end(), futures[c].rot.begin() + o4);
                    std::copy(vv.begin(), vv.end(), futures[c].vel.begin() + o3);
                    std::copy(aa.begin(), aa.end(), futures[c].ang_vel.begin() + o3);
                }
            }
        }

        // 4) Fight extras (collision primitives, contacts) per character.
        const ProjectileSnapshot* snap = projectiles ? &projectiles->snapshot() : nullptr;
        if (fight) {
            for (int c = 0; c < N; ++c) {
                std::vector<const ArticulationState*> opponents;
                for (int o = 0; o < N; ++o)
                    if (o != c) opponents.push_back(&states[o]);
                buildCollisionPrimitives(prims[c], cfg.num_collision_primitives(),
                                         states[c], scene.ground_z, snap, opponents,
                                         scene);
                for (size_t i = 0; i < contact_ids.size(); ++i)
                    contacts[c][i] = world.touched(c, contact_ids[i]) ? 1 : 0;
            }
        }

        // 5) Assemble the batched feed and run one ONNX pass for all N.
        std::vector<CharacterObsInputs> inputs(N);
        for (int c = 0; c < N; ++c) {
            inputs[c].state = &states[c];
            inputs[c].future = &futures[c];
            inputs[c].ground_height = 0.0f;
            for (size_t i = 0; i < contact_ids.size(); ++i)
                contacts[c][i] = world.touched(c, contact_ids[i]) ? 1 : 0;
            inputs[c].body_contacts = &contacts[c];
            inputs[c].body_stamina = &stamina[c];
            if (fight) {
                inputs[c].primitives = &prims[c];
                inputs[c].body_contacts = &contacts[c];
                inputs[c].body_stamina = &stamina[c];
            }
        }
        Feed feed = obs.build(inputs);
        PolicyOutputs out = policy.run(feed);
        PolicyOutputs out_b;
        if (compare_policy) {
            Feed feed_b = compare_obs ? compare_obs->build(inputs) : feed;
            out_b = compare_policy->run(feed_b);
        }

        for (int c = 0; c < N; ++c) {
            const PolicyOutputs& src_out = (compare_policy && c == 1) ? out_b : out;
            for(float v:src_out.actionRowVec(c))if(!std::isfinite(v))throw std::runtime_error("Non-finite policy action");
            for(float v:src_out.jointRowVec(c))if(!std::isfinite(v))throw std::runtime_error("Non-finite policy target");
            obs.pushAction(c, src_out.actionRowVec(c));
            if (compare_obs) compare_obs->pushAction(c, src_out.actionRowVec(c));
            chars[c]->setDofTargets(src_out.jointRowVec(c));
        }

        if (parity) parity->record(feed, out, states[0].dof_pos, states[0].dof_vel);

        // 6) Viewer (draw pre-step state), pacing, and manual throw.
        if (renderer) {
            for (int c = 0; c < N; ++c) {
                const float* rp = motion.bodyPos(tick);
                const float* rr = motion.bodyRot(tick);
                for (int b = 0; b < B; ++b) {
                    refPos[c][b] = placePos(place[c], rp + b * 3, true);
                    refRot[c][b] = placeRot(place[c], rr + b * 4);
                }
            }
            std::vector<const ArticulationState*> sims(N);
            for (int c = 0; c < N; ++c) sims[c] = &states[c];
            do {
                renderer->drawFrame(sims, refPos, refRot, snap);
                if (renderer->throwRequested() && projectiles)
                    projectiles->throwOne(states[0].root_pos, states[0].root_lin_vel);
                if (renderer->shouldClose()) { running = false; break; }
            } while (renderer->paused() && !renderer->stepRequested());
            if (!running) break;
            if (args.speed > 0.0) {
                std::this_thread::sleep_until(next_frame);
                auto now = clk::now();
                auto period = std::chrono::duration<double>((double)dt / args.speed);
                if (next_frame < now) next_frame = now;
                next_frame += std::chrono::duration_cast<clk::duration>(period);
            }
        }

        // 7) Auto-throw (targets character 0), then step physics.
        if (projectiles)
            projectiles->autoThrow(states[0].root_pos, states[0].root_lin_vel);
        world.clearContactFlags();
        world.step(substeps, physics_dt);
        if (projectiles) projectiles->update(dt);
        if(evaluating) {
            chars[0]->readState(states[0]);
            evaluation.add(states[0],motion,tick+1,(tick+1)*(double)dt);
        }

        // Tracking error (character 0, and character 1 when compare_policy is active) vs the placed+realigned ref at this tick.
        {
            const float* refp = motion.bodyPos(evaluating ? tick+1 : tick);
            double err = 0.0;
            for (int b = 0; b < B; ++b) {
                auto rp = placePos(place[0], refp + b * 3, true);
                double dx = states[0].body_pos[b][0] - rp[0];
                double dy = states[0].body_pos[b][1] - rp[1];
                double dz = states[0].body_pos[b][2] - rp[2];
                err += std::sqrt(dx * dx + dy * dy + dz * dz);
            }
            track_sum += err / B;
            if (compare_policy && N >= 2) {
                double err_b = 0.0;
                for (int b = 0; b < B; ++b) {
                    auto rp = placePos(place[1], refp + b * 3, true);
                    double dx = states[1].body_pos[b][0] - rp[0];
                    double dy = states[1].body_pos[b][1] - rp[1];
                    double dz = states[1].body_pos[b][2] - rp[2];
                    err_b += std::sqrt(dx * dx + dy * dy + dz * dz);
                }
                track_sum_b += err_b / B;
            }
            ++track_n;
        }

        ++step_count;
        ++total_step_count;
        double t_next = step_count * (double)dt;
        if (args.tracking_log_every > 0 && track_n >= args.tracking_log_every) {
            if (compare_policy && N >= 2) {
                std::cout << "[ovpp] tracking err (last " << track_n << "): "
                          << "Blue(v5)=" << (track_sum / track_n) << " m vs "
                          << "Red(v4)=" << (track_sum_b / track_n) << " m  [t=" << t_next << "/"
                          << motion.length << "]\n";
            } else {
                std::cout << "[ovpp] tracking err (char0, mean per-body L2, last " << track_n
                          << "): " << (track_sum / track_n) << " m  [t=" << t_next << "/"
                          << motion.length << "]\n";
            }
            track_sum = 0.0;
            track_sum_b = 0.0;
            track_n = 0;
        }

        if (parity && parity_max_steps > 0 && (long)parity->numRecords() >= parity_max_steps) {
            std::cout << "[ovpp] Reached PPP_PARITY_MAX_STEPS=" << parity_max_steps
                      << ", stopping.\n";
            running = false;
        } else if (args.max_steps > 0 && total_step_count >= args.max_steps) {
            std::cout << "[ovpp] Reached --max-steps=" << args.max_steps << ", stopping.\n";
            running = false;
        } else if (t_next >= motion.length || tick >= max_motion_tick) {
            std::cout << "[ovpp] Motion finished at step " << step_count << ".\n";
            if (evaluating || parity || (!args.render && args.max_steps <= 0)) running = false;  // one headless episode by default
            else { resetAll(); step_count = 0; }
        }
    }

    if(evaluating) evaluation.write(args.eval_output,motion,args.onnx,args.motion_cache,total_step_count*(double)dt);
    if (parity) {
        parity->write();
        std::cout << "[ovpp] Wrote parity dump (" << parity->numRecords() << " records).\n";
    }
    std::cout << "[ovpp] Done.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[ovpp] FATAL: " << e.what() << "\n";
    return 1;
}
