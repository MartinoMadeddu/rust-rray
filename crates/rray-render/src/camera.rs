//! Cameras: the renderer's [`View`] (pinhole with full basis and film window)
//! and the GUI's orbit [`Camera`] controller that produces one.

use crate::geom::{P3, V3};

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: P3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_deg: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { target: P3::origin(), yaw: 0.6, pitch: 0.35, distance: 8.0, fov_deg: 45.0 }
    }
}

impl Camera {
    pub fn eye(&self) -> P3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + V3::new(cp * sy, sp, cp * cy) * self.distance
    }

    /// (forward, right, up)
    pub fn basis(&self) -> (V3, V3, V3) {
        let fwd = (self.target - self.eye()).normalize();
        let right = fwd.cross(&V3::y()).normalize();
        let up = right.cross(&fwd);
        (fwd, right, up)
    }

    pub fn frame(&mut self, min: P3, max: P3) {
        let radius = ((max - min).norm() * 0.5).max(1e-3);
        self.target = nalgebra::center(&min, &max);
        let half = (self.fov_deg.to_radians() * 0.5).max(0.05);
        self.distance = radius / half.sin() * 1.05;
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.55, 1.55);
    }

    /// dx/dy in screen points; viewport_h in points.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_h: f32) {
        let (_, right, up) = self.basis();
        let scale = 2.0 * self.distance * (self.fov_deg.to_radians() * 0.5).tan() / viewport_h.max(1.0);
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).max(1e-4);
    }

    /// The orbit camera as a renderer view (vertical FOV, no roll).
    pub fn view(&self, width: usize, height: usize) -> View {
        let (fwd, right, up) = self.basis();
        let tan_y = (self.fov_deg.to_radians() * 0.5).tan();
        let tan_x = tan_y * width as f32 / height.max(1) as f32;
        View { eye: self.eye(), fwd, right, up, tan_x, tan_y, offset: [0.0, 0.0], ..View::PINHOLE }
    }
}

/// What the renderer actually uses as a camera: a pinhole with its full basis
/// (so roll is kept) and the film window as half-extent tangents plus offsets.
/// The GUI orbit camera and USD cameras both produce one.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub eye: P3,
    pub fwd: V3,
    pub right: V3,
    pub up: V3,
    /// tan(half horizontal / vertical field of view)
    pub tan_x: f32,
    pub tan_y: f32,
    /// Film offset in tangent units (USD aperture offsets / focal length)
    pub offset: [f32; 2],
    /// Depth of field (thin lens): lens radius and the distance in focus along
    /// `fwd`, in world units. Radius 0 = a pinhole
    pub lens_radius: f32,
    pub focus: f32,
    /// Near clipping distance along `fwd` (camera rays start there)
    pub near: f32,
}

impl View {
    /// A pinhole at the origin looking down -Z: fill in what differs
    pub const PINHOLE: View = View {
        eye: P3::new(0.0, 0.0, 0.0),
        fwd: V3::new(0.0, 0.0, -1.0),
        right: V3::new(1.0, 0.0, 0.0),
        up: V3::new(0.0, 1.0, 0.0),
        tan_x: 1.0,
        tan_y: 1.0,
        offset: [0.0, 0.0],
        lens_radius: 0.0,
        focus: 0.0,
        near: 0.0,
    };

    /// The camera ray through film coordinates (sx, sy): from a point on the
    /// lens (`lens`, in [0, 1)², only read with depth of field) through the
    /// point in focus, starting at the near clipping plane.
    #[inline]
    pub fn ray(&self, sx: f32, sy: f32, lens: [f32; 2]) -> (P3, V3) {
        let d = self.direction(sx, sy);
        let (mut origin, mut dir) = (self.eye, d);
        if self.lens_radius > 0.0 && self.focus > 0.0 {
            // Concentric disk sample (Shirley-Chiu)
            let (a, b) = (2.0 * lens[0] - 1.0, 2.0 * lens[1] - 1.0);
            let (r, phi) = if a == 0.0 && b == 0.0 {
                (0.0, 0.0)
            } else if a.abs() > b.abs() {
                (a, std::f32::consts::FRAC_PI_4 * (b / a))
            } else {
                (b, std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_4 * (a / b))
            };
            let (s, c) = phi.sin_cos();
            // `d` has unit length along `fwd`: the point in focus is eye + d·focus
            let focus = self.eye + d * self.focus;
            origin = self.eye + (self.right * c + self.up * s) * (r * self.lens_radius);
            dir = focus - origin;
        }
        if self.near > 0.0 {
            // Along `dir`, the near plane is near / (its component along fwd)
            let along = dir.dot(&self.fwd);
            if along > 1e-6 {
                origin += dir * (self.near / along);
            }
        }
        (origin, dir)
    }
    /// The camera between two poses (motion blur): eye and basis interpolated
    /// linearly at `t` in [0, 1]; projection (field of view, offsets) from `self`.
    pub fn lerp(&self, other: &View, t: f32) -> View {
        View {
            eye: self.eye + (other.eye - self.eye) * t,
            fwd: self.fwd + (other.fwd - self.fwd) * t,
            right: self.right + (other.right - self.right) * t,
            up: self.up + (other.up - self.up) * t,
            ..*self
        }
    }

    /// Primary ray direction for film coordinates in [-1, 1] (x right, y up).
    #[inline]
    pub fn direction(&self, sx: f32, sy: f32) -> V3 {
        self.fwd + self.right * (sx * self.tan_x + self.offset[0]) + self.up * (sy * self.tan_y + self.offset[1])
    }

    /// Ray differential of the primary ray through film coordinates (sx, sy) for a
    /// `w`×`h` image: the change of origin and *unit* direction per pixel step,
    /// multiplied by `scale` (1/√spp in the renderer). Pinhole: origins don't move.
    pub fn differential(&self, sx: f32, sy: f32, w: usize, h: usize, scale: f32) -> crate::shading::RayDiff {
        let d = self.direction(sx, sy);
        // Film step per pixel: sx spans 2 over w pixels, sy decreases with image y
        let ddx = self.right * (self.tan_x * 2.0 / w.max(1) as f32 * scale);
        let ddy = self.up * (-self.tan_y * 2.0 / h.max(1) as f32 * scale);
        // Derivative of d/|d|: (dD·|d|² − d·(d·dD)) / |d|³
        let dd = d.dot(&d);
        let unit = |dd_: V3| (dd_ * dd - d * d.dot(&dd_)) / (dd * dd.sqrt());
        crate::shading::RayDiff { dodx: V3::zeros(), dddx: unit(ddx), dody: V3::zeros(), dddy: unit(ddy) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_rays_meet_at_the_focus_distance() {
        let v = View { lens_radius: 0.1, focus: 5.0, ..View::PINHOLE };
        let (sx, sy) = (0.3, -0.2);
        let target = v.eye + v.direction(sx, sy) * 5.0;
        for lens in [[0.1, 0.9], [0.5, 0.5], [0.95, 0.2]] {
            let (o, d) = v.ray(sx, sy, lens);
            // On the plane z = -5 the ray reaches the pinhole ray's point
            let t = (-5.0 - o.z) / d.z;
            assert!(((o + d * t) - target).norm() < 1e-4, "{lens:?}");
            assert!((o - v.eye).norm() <= 0.1 + 1e-6);
        }
        // Near clip: the ray starts on the plane z = -near
        let v = View { near: 2.0, ..View::PINHOLE };
        let (o, _) = v.ray(0.5, 0.5, [0.0, 0.0]);
        assert!((o.z + 2.0).abs() < 1e-5, "{o:?}");
    }
}
