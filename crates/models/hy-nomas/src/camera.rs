//! Exact SE(3) camera trajectory normalization, $SO(3)$ Lie-algebra rotation scaling (`2.5×`),
//! interactive WASD/preset trajectory generation, and 4-frame latent packing (`[B, T_lat, 64]`)
//! matching `hymm/models/camera/geometry/{normalization,rotation_scale,keyboard_mouse_to_extrinsics}.py`.

use serde::{Deserialize, Serialize};
use strassen::{Error, Result};

use crate::config::{HY_NOMAS_ROTATION_SCALE, HY_NOMAS_TRANSLATION_SCALE};

/// Single 4×4 homogeneous SE(3) camera-to-world (`c2w`) transform in row-major order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraExtrinsics {
    pub m: [f64; 16],
}

impl Default for CameraExtrinsics {
    fn default() -> Self {
        Self::identity()
    }
}

impl CameraExtrinsics {
    /// 4×4 identity transform `I_4`.
    pub const fn identity() -> Self {
        Self {
            m: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
            ],
        }
    }

    /// Construct from a 3×3 rotation matrix (row-major) and 3D translation vector.
    pub const fn from_rt(r: [[f64; 3]; 3], t: [f64; 3]) -> Self {
        Self {
            m: [
                r[0][0], r[0][1], r[0][2], t[0], //
                r[1][0], r[1][1], r[1][2], t[1], //
                r[2][0], r[2][1], r[2][2], t[2], //
                0.0, 0.0, 0.0, 1.0, //
            ],
        }
    }

    /// Construct from yaw (around Y), pitch (around X), roll (around Z) in radians and translation.
    pub fn from_euler_xyz_t(pitch: f64, yaw: f64, roll: f64, t: [f64; 3]) -> Self {
        let (sx, cx) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();
        let (sz, cz) = roll.sin_cos();
        // R = R_y(yaw) * R_x(pitch) * R_z(roll)
        let r = [
            [cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx],
            [cx * sz, cx * cz, -sx],
            [-sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx],
        ];
        Self::from_rt(r, t)
    }

    #[inline]
    pub fn rotation(&self) -> [[f64; 3]; 3] {
        [
            [self.m[0], self.m[1], self.m[2]],
            [self.m[4], self.m[5], self.m[6]],
            [self.m[8], self.m[9], self.m[10]],
        ]
    }

    #[inline]
    pub fn translation(&self) -> [f64; 3] {
        [self.m[3], self.m[7], self.m[11]]
    }

    #[inline]
    pub fn set_rotation(&mut self, r: [[f64; 3]; 3]) {
        self.m[0] = r[0][0];
        self.m[1] = r[0][1];
        self.m[2] = r[0][2];
        self.m[4] = r[1][0];
        self.m[5] = r[1][1];
        self.m[6] = r[1][2];
        self.m[8] = r[2][0];
        self.m[9] = r[2][1];
        self.m[10] = r[2][2];
    }

    #[inline]
    pub fn set_translation(&mut self, t: [f64; 3]) {
        self.m[3] = t[0];
        self.m[7] = t[1];
        self.m[11] = t[2];
    }

    /// Analytical SE(3) inverse: `T^{-1} = [[R^T, -R^T t], [0, 1]]`.
    pub fn inverse(&self) -> Self {
        let r = self.rotation();
        let t = self.translation();
        let rt = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let t_inv = [
            -(rt[0][0] * t[0] + rt[0][1] * t[1] + rt[0][2] * t[2]),
            -(rt[1][0] * t[0] + rt[1][1] * t[1] + rt[1][2] * t[2]),
            -(rt[2][0] * t[0] + rt[2][1] * t[1] + rt[2][2] * t[2]),
        ];
        Self::from_rt(rt, t_inv)
    }

    /// Matrix product `self * rhs` in SE(3).
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [0.0_f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                let mut sum = 0.0_f64;
                for k in 0..4 {
                    sum += self.m[i * 4 + k] * rhs.m[k * 4 + j];
                }
                out[i * 4 + j] = sum;
            }
        }
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 1.0;
        Self { m: out }
    }
}

/// Logarithm map `SO(3) -> so(3)` returning axis-angle rotation vector `rotvec = theta * u`.
pub fn so3_log(r: [[f64; 3]; 3]) -> [f64; 3] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();

    if theta < 1e-8 {
        return [
            0.5 * (r[2][1] - r[1][2]),
            0.5 * (r[0][2] - r[2][0]),
            0.5 * (r[1][0] - r[0][1]),
        ];
    }

    if (std::f64::consts::PI - theta).abs() < 1e-5 {
        // Near-pi rotation: extract unit axis from the column of `0.5 * (R + I)` with largest diagonal.
        let b00 = (r[0][0] + 1.0).max(0.0);
        let b11 = (r[1][1] + 1.0).max(0.0);
        let b22 = (r[2][2] + 1.0).max(0.0);
        let mut axis = if b00 >= b11 && b00 >= b22 {
            let x = (b00 * 0.5).sqrt();
            let inv = if x > 1e-12 { 0.5 / x } else { 0.0 };
            [x, (r[0][1] + r[1][0]) * inv * 0.5, (r[0][2] + r[2][0]) * inv * 0.5]
        } else if b11 >= b22 {
            let y = (b11 * 0.5).sqrt();
            let inv = if y > 1e-12 { 0.5 / y } else { 0.0 };
            [(r[0][1] + r[1][0]) * inv * 0.5, y, (r[1][2] + r[2][1]) * inv * 0.5]
        } else {
            let z = (b22 * 0.5).sqrt();
            let inv = if z > 1e-12 { 0.5 / z } else { 0.0 };
            [(r[0][2] + r[2][0]) * inv * 0.5, (r[1][2] + r[2][1]) * inv * 0.5, z]
        };
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if norm > 1e-12 {
            axis[0] /= norm;
            axis[1] /= norm;
            axis[2] /= norm;
        }
        return [axis[0] * theta, axis[1] * theta, axis[2] * theta];
    }

    let factor = theta / (2.0 * theta.sin());
    [
        factor * (r[2][1] - r[1][2]),
        factor * (r[0][2] - r[2][0]),
        factor * (r[1][0] - r[0][1]),
    ]
}

/// Exponential map `so(3) -> SO(3)` via Rodrigues' formula:
/// `R = I + sin(phi) * [u]_x + (1 - cos(phi)) * [u]_x^2`.
pub fn so3_exp(rotvec: [f64; 3]) -> [[f64; 3]; 3] {
    let phi2 = rotvec[0] * rotvec[0] + rotvec[1] * rotvec[1] + rotvec[2] * rotvec[2];
    let phi = phi2.sqrt();
    if phi < 1e-8 {
        // First-order + second-order Taylor expansion near 0.
        let (x, y, z) = (rotvec[0], rotvec[1], rotvec[2]);
        let half = 0.5;
        return [
            [1.0 - half * (y * y + z * z), -z + half * x * y, y + half * x * z],
            [z + half * x * y, 1.0 - half * (x * x + z * z), -x + half * y * z],
            [-y + half * x * z, x + half * y * z, 1.0 - half * (x * x + y * y)],
        ];
    }

    let ux = rotvec[0] / phi;
    let uy = rotvec[1] / phi;
    let uz = rotvec[2] / phi;
    let (s, c) = phi.sin_cos();
    let omc = 1.0 - c;

    [
        [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
        [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
        [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
    ]
}

/// Amplify a 3×3 rotation matrix on $SO(3)$ via `exp(scale * log(R))` (Hy-Nomas default `scale = 2.5`).
pub fn scale_so3_rotation_matrix(r: [[f64; 3]; 3], scale: f64) -> [[f64; 3]; 3] {
    if (scale - 1.0).abs() < 1e-12 {
        return r;
    }
    let rv = so3_log(r);
    so3_exp([rv[0] * scale, rv[1] * scale, rv[2] * scale])
}

/// Interactive keyboard/mouse camera control velocity specification (per second).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct WasdCameraInput {
    /// Forward (`+1`, `W`) / backward (`-1`, `S`) motion speed (units/sec).
    #[serde(default)]
    pub forward: f64,
    /// Strafe right (`+1`, `D`) / left (`-1`, `A`) speed (units/sec).
    #[serde(default)]
    pub right: f64,
    /// Ascend (`+1`, `Space`/`E`) / descend (`-1`, `Ctrl`/`Q`) speed (units/sec).
    #[serde(default)]
    pub up: f64,
    /// Yaw angular speed in degrees/sec (`+` right, `-` left).
    #[serde(default)]
    pub yaw_deg_per_sec: f64,
    /// Pitch angular speed in degrees/sec (`+` up, `-` down).
    #[serde(default)]
    pub pitch_deg_per_sec: f64,
}

/// Built-in camera motion presets matching `hymm/models/camera/geometry/trajectories/*.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraPreset {
    #[default]
    Static,
    PanLeft,
    PanRight,
    TiltUp,
    TiltDown,
    DollyIn,
    DollyOut,
    TruckLeft,
    TruckRight,
    OrbitLeft,
    OrbitRight,
}

impl CameraPreset {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "" | "static" | "none" | "hold" => Ok(Self::Static),
            "pan_left" => Ok(Self::PanLeft),
            "pan_right" => Ok(Self::PanRight),
            "tilt_up" => Ok(Self::TiltUp),
            "tilt_down" => Ok(Self::TiltDown),
            "dolly" | "dolly_in" | "forward" | "push_in" => Ok(Self::DollyIn),
            "dolly_out" | "backward" | "pull_out" => Ok(Self::DollyOut),
            "truck_left" | "strafe_left" => Ok(Self::TruckLeft),
            "truck_right" | "strafe_right" => Ok(Self::TruckRight),
            "orbit" | "orbit_left" | "arc" => Ok(Self::OrbitLeft),
            "orbit_right" | "circular" => Ok(Self::OrbitRight),
            other => Err(Error::Config(format!(
                "unsupported Hy-Nomas camera preset {other:?}"
            ))),
        }
    }

    /// Generate `num_frames` camera-to-world SE(3) poses at `fps` (default 24 fps).
    pub fn generate_poses(self, num_frames: usize, fps: f64) -> Vec<CameraExtrinsics> {
        let n = num_frames.max(1);
        let dt = 1.0 / fps.max(1.0);
        let total_dur = ((n - 1) as f64) * dt;
        match self {
            Self::Static => vec![CameraExtrinsics::identity(); n],
            Self::PanLeft => generate_wasd_poses(
                WasdCameraInput {
                    yaw_deg_per_sec: -12.0,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::PanRight => generate_wasd_poses(
                WasdCameraInput {
                    yaw_deg_per_sec: 12.0,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::TiltUp => generate_wasd_poses(
                WasdCameraInput {
                    pitch_deg_per_sec: 8.0,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::TiltDown => generate_wasd_poses(
                WasdCameraInput {
                    pitch_deg_per_sec: -8.0,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::DollyIn => generate_wasd_poses(
                WasdCameraInput {
                    forward: 0.4,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::DollyOut => generate_wasd_poses(
                WasdCameraInput {
                    forward: -0.4,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::TruckLeft => generate_wasd_poses(
                WasdCameraInput {
                    right: -0.4,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::TruckRight => generate_wasd_poses(
                WasdCameraInput {
                    right: 0.4,
                    ..Default::default()
                },
                n,
                fps,
            ),
            Self::OrbitLeft | Self::OrbitRight => {
                let sign = if matches!(self, Self::OrbitLeft) {
                    1.0
                } else {
                    -1.0
                };
                let radius = 2.0_f64;
                let total_angle = sign * (45.0_f64.to_radians()) * (total_dur / 5.0).max(0.2);
                (0..n)
                    .map(|i| {
                        let frac = if n <= 1 {
                            0.0
                        } else {
                            (i as f64) / ((n - 1) as f64)
                        };
                        let theta = frac * total_angle;
                        let x = radius * theta.sin();
                        let z = radius * (1.0 - theta.cos());
                        // Rotate inward so camera continues facing the orbit center at (0, 0, radius).
                        CameraExtrinsics::from_euler_xyz_t(0.0, -theta, 0.0, [x, 0.0, z])
                    })
                    .collect()
            }
        }
    }
}

/// Integrate a WASD + mouse pitch/yaw input over `num_frames` at `fps` into raw SE(3) c2w poses.
pub fn generate_wasd_poses(
    input: WasdCameraInput,
    num_frames: usize,
    fps: f64,
) -> Vec<CameraExtrinsics> {
    let n = num_frames.max(1);
    let dt = 1.0 / fps.max(1.0);
    let mut poses = Vec::with_capacity(n);
    let mut yaw = 0.0_f64;
    let mut pitch = 0.0_f64;
    let mut pos = [0.0_f64; 3];
    for i in 0..n {
        if i > 0 {
            yaw += input.yaw_deg_per_sec.to_radians() * dt;
            pitch += input.pitch_deg_per_sec.to_radians() * dt;
            let cur_r = CameraExtrinsics::from_euler_xyz_t(pitch, yaw, 0.0, [0.0; 3]).rotation();
            // Camera-local axes: right = +X, up = +Y, forward = +Z.
            let local = [input.right * dt, input.up * dt, input.forward * dt];
            for ax in 0..3 {
                pos[ax] += cur_r[ax][0] * local[0]
                    + cur_r[ax][1] * local[1]
                    + cur_r[ax][2] * local[2];
            }
        }
        poses.push(CameraExtrinsics::from_euler_xyz_t(pitch, yaw, 0.0, pos));
    }
    poses
}

/// High-level camera trajectory input for one Hy-Nomas generation turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CameraTrajectory {
    /// Text-only turn: camera `ActionModule` is masked (`has_camera_mask = false`).
    None,
    /// Built-in cinematic camera preset.
    Preset { preset: CameraPreset },
    /// Interactive WASD + yaw/pitch velocity trajectory.
    Wasd { input: WasdCameraInput },
    /// Explicit per-frame 4×4 row-major c2w extrinsic matrices.
    Extrinsics { poses: Vec<CameraExtrinsics> },
}

impl Default for CameraTrajectory {
    fn default() -> Self {
        Self::None
    }
}

impl CameraTrajectory {
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Resolve raw per-pixel-frame SE(3) poses (length `num_frames`), or `None` for text-only turns.
    pub fn resolve_poses(&self, num_frames: usize, fps: f64) -> Result<Option<Vec<CameraExtrinsics>>> {
        match self {
            Self::None => Ok(None),
            Self::Preset { preset } => Ok(Some(preset.generate_poses(num_frames, fps))),
            Self::Wasd { input } => Ok(Some(generate_wasd_poses(*input, num_frames, fps))),
            Self::Extrinsics { poses } => {
                if poses.is_empty() {
                    return Err(Error::Config(
                        "CameraTrajectory::Extrinsics must contain at least 1 pose".into(),
                    ));
                }
                if poses.len() == num_frames {
                    Ok(Some(poses.clone()))
                } else {
                    // Resample / pad to requested `num_frames` by clamping index cleanly.
                    let mut out = Vec::with_capacity(num_frames);
                    for i in 0..num_frames {
                        let idx = i.min(poses.len() - 1);
                        out.push(poses[idx]);
                    }
                    Ok(Some(out))
                }
            }
        }
    }
}

/// Exact Hy-Nomas camera normalization pipeline (`configs/experiment/inference.yaml`):
///
/// 1. `normalize_relative_to_first_frame`: `T_rel[i] = T[0]^{-1} * T[i]`, forcing `T_rel[0] = I_4`.
/// 2. `normalize_framewise`: `T_fw[0] = I_4`, `T_fw[i] = T_rel[i-1]^{-1} * T_rel[i]` for `i >= 1`.
/// 3. `normalize_displacement`: divide translations `t_i` by `max_i ||t_i||_2` (when `> 0`).
/// 4. Apply inference gains: `translation_scale` (`1.0`) on `t_i`, and **`rotation_scale` (`2.5`)**
///    on `R_i` via $SO(3)$ Lie algebra `exp(rotation_scale * log(R_i))`.
pub fn normalize_camera_extrinsics(
    raw_poses: &[CameraExtrinsics],
    translation_scale: f64,
    rotation_scale: f64,
) -> Result<Vec<CameraExtrinsics>> {
    if raw_poses.is_empty() {
        return Err(Error::Config(
            "normalize_camera_extrinsics requires at least 1 pose".into(),
        ));
    }
    // 1. Relative to first frame.
    let inv0 = raw_poses[0].inverse();
    let mut rel = Vec::with_capacity(raw_poses.len());
    rel.push(CameraExtrinsics::identity());
    for pose in raw_poses.iter().skip(1) {
        rel.push(inv0.mul(pose));
    }

    // 2. Framewise relative poses: out[0] = I, out[i] = rel[i-1]^{-1} * rel[i].
    let mut fw = Vec::with_capacity(rel.len());
    fw.push(CameraExtrinsics::identity());
    for i in 1..rel.len() {
        fw.push(rel[i - 1].inverse().mul(&rel[i]));
    }

    // 3. Displacement normalization by max L2 norm.
    let max_disp = fw
        .iter()
        .map(|p| {
            let t = p.translation();
            (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
        })
        .fold(0.0_f64, f64::max);

    // 4. Apply translation_scale and SO(3) rotation_scale.
    let t_mult = if max_disp > 1e-12 {
        translation_scale / max_disp
    } else {
        translation_scale
    };
    for pose in &mut fw {
        let t = pose.translation();
        pose.set_translation([t[0] * t_mult, t[1] * t_mult, t[2] * t_mult]);
        let r_scaled = scale_so3_rotation_matrix(pose.rotation(), rotation_scale);
        pose.set_rotation(r_scaled);
    }
    Ok(fw)
}

/// Normalize with canonical Hy-Nomas gains (`translation_scale = 1.0`, `rotation_scale = 2.5`)
/// and front-pad + pack every 4 pixel frames into `[T_lat, 64]` FP32 features matching
/// `CPTHYNomasDiffusionTransformer::_preprocess_camera`.
///
/// Front-pads by repeating frame 0 `(4 - T_pix % 4) % 4` times so `T_pad % 4 == 0`, then flattens
/// each 4-frame group of row-major 4×4 matrices into 64 floats.
pub fn pack_extrinsics_to_latent_frames(
    norm_poses: &[CameraExtrinsics],
) -> Result<(Vec<f32>, usize)> {
    if norm_poses.is_empty() {
        return Err(Error::Config(
            "pack_extrinsics_to_latent_frames requires at least 1 pose".into(),
        ));
    }
    let pad = (4 - (norm_poses.len() % 4)) % 4;
    let total = norm_poses.len() + pad;
    let t_lat = total / 4;
    let mut out = Vec::with_capacity(t_lat * 64);

    for i in 0..pad {
        let _ = i;
        for &v in &norm_poses[0].m {
            out.push(v as f32);
        }
    }
    for pose in norm_poses {
        for &v in &pose.m {
            out.push(v as f32);
        }
    }
    debug_assert_eq!(out.len(), t_lat * 64);
    Ok((out, t_lat))
}

/// Convenience helper: normalize raw poses using canonical Hy-Nomas defaults (`1.0`, `2.5`)
/// and pack into `[T_lat, 64]` FP32 features.
pub fn normalize_and_pack_default(raw_poses: &[CameraExtrinsics]) -> Result<(Vec<f32>, usize)> {
    let norm = normalize_camera_extrinsics(
        raw_poses,
        HY_NOMAS_TRANSLATION_SCALE,
        HY_NOMAS_ROTATION_SCALE,
    )?;
    pack_extrinsics_to_latent_frames(&norm)
}
