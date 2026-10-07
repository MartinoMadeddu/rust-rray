//! Implicit gprims (Sphere, Cube, Cylinder, Cone, Capsule, Plane) and Points.

use crate::*;

impl<'s> Ctx<'s> {
    pub(crate) fn gprim(&mut self, prim: &Prim, ty: &str, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.gprims += 1;
        let axis = self.attr_tok(prim, "axis").unwrap_or_else(|| "Z".into());
        let axis_m = gprim_axis(&axis);
        let local: Vec<Geom> = match ty {
            "Sphere" => {
                let r = self.attr_f(prim, &["radius"], 1.0) as f32;
                vec![Geom::Sphere { center: P3::origin(), radius: r }]
            }
            "Cube" => cube(self.attr_f(prim, &["size"], 2.0) as f32 * 0.5),
            "Cylinder" | "Cylinder_1" => {
                let r = self.attr_f(prim, &["radius", "radiusBottom"], 1.0) as f32;
                let h = self.attr_f(prim, &["height"], 2.0) as f32;
                cylinder(r, h)
            }
            "Cone" => cone(self.attr_f(prim, &["radius"], 1.0) as f32, self.attr_f(prim, &["height"], 2.0) as f32),
            "Capsule" | "Capsule_1" => capsule(
                self.attr_f(prim, &["radius", "radiusBottom"], 0.5) as f32,
                self.attr_f(prim, &["height"], 1.0) as f32,
            ),
            "Plane" => plane(self.attr_f(prim, &["width"], 2.0) as f32, self.attr_f(prim, &["length"], 2.0) as f32),
            _ => return,
        };
        let key = self.surface_key(prim, inh);
        self.emit_gprim(local, ty == "Sphere", axis_m, key, world, inh, out);
    }

    /// Place and emit a gprim's local geometry (shared by both import paths).
    /// Spheres stay analytic and ignore the axis.
    pub(crate) fn emit_gprim(&mut self, local: Vec<Geom>, sphere: bool, axis_m: M4, key: Option<String>, world: &M4, inh: &Inherit, out: &mut Emit) {
        let (bake, place) = self.placement(world);
        let m = if sphere { bake } else { bake * axis_m };
        let nm = normal_matrix(&m);
        let geoms: Vec<Geom> = local.iter().filter_map(|g| transform_geom(g, &m, &nm)).collect();
        let mut part = Part::from_geoms(&geoms);
        part.shadow_opaque = inh.opaque;
        self.count(part.primitive_count());
        out.batches.push(Batch { key, part: PartSrc::Ready(part), node: self.cur_node, xform: place });
    }

    pub(crate) fn points(&mut self, prim: &Prim, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.gprims += 1;
        let Some(pts) = self.attr(prim, "points").and_then(vec3_array) else { return };
        let widths = self.attr(prim, "widths").and_then(float_array).unwrap_or_default();
        let key = self.surface_key(prim, inh);
        self.emit_points(pts, widths, key, world, inh, out);
    }

    /// Points as spheres (shared by both import paths).
    pub(crate) fn emit_points(&mut self, pts: Vec<[f32; 3]>, widths: Vec<f32>, key: Option<String>, world: &M4, inh: &Inherit, out: &mut Emit) {
        let (bake, place) = self.placement(world);
        let nm = normal_matrix(&bake);
        let geoms: Vec<Geom> = pts
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let w = widths.get(i).or(widths.first()).copied().unwrap_or(0.1);
                let s = Geom::Sphere { center: P3::new(p[0], p[1], p[2]), radius: (w * 0.5).max(1e-6) };
                transform_geom(&s, &bake, &nm)
            })
            .collect();
        let mut part = Part::from_geoms(&geoms);
        part.shadow_opaque = inh.opaque;
        self.count(part.primitive_count());
        out.batches.push(Batch { key, part: PartSrc::Ready(part), node: self.cur_node, xform: place });
    }
}

/// The axis-alignment matrix for a gprim's `axis` token (shapes are built along Z).
pub(crate) fn gprim_axis(axis: &str) -> M4 {
    match axis {
        "X" => rot_axis('Y', 90.0),
        "Y" => rot_axis('X', -90.0),
        _ => M4::identity(),
    }
}

pub(crate) fn quad(out: &mut Vec<Geom>, a: P3, b: P3, c: P3, d: P3, n: Option<[V3; 4]>) {
    out.extend(Geom::triangle(a, b, c, n.map(|n| [n[0], n[1], n[2]])));
    out.extend(Geom::triangle(a, c, d, n.map(|n| [n[0], n[2], n[3]])));
}

pub(crate) fn cube(h: f32) -> Vec<Geom> {
    let c = |i: usize| {
        P3::new(if i & 1 != 0 { h } else { -h }, if i & 2 != 0 { h } else { -h }, if i & 4 != 0 { h } else { -h })
    };
    let faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let mut out = Vec::with_capacity(12);
    for f in faces {
        quad(&mut out, c(f[0]), c(f[1]), c(f[2]), c(f[3]), None);
    }
    out
}

/// Surface of revolution around Z from (radius, z, normal_r, normal_z) samples.
pub(crate) fn revolve(profile: &[(f32, f32, f32, f32)], segs: usize) -> Vec<Geom> {
    let mut out = Vec::new();
    let tau = std::f32::consts::TAU;
    for i in 0..segs {
        let (s0, c0) = (i as f32 / segs as f32 * tau).sin_cos();
        let (s1, c1) = ((i + 1) as f32 / segs as f32 * tau).sin_cos();
        for w in profile.windows(2) {
            let (r0, z0, nr0, nz0) = w[0];
            let (r1, z1, nr1, nz1) = w[1];
            let p = |r: f32, z: f32, c: f32, s: f32| P3::new(r * c, r * s, z);
            let n = |nr: f32, nz: f32, c: f32, s: f32| V3::new(nr * c, nr * s, nz);
            quad(
                &mut out,
                p(r0, z0, c0, s0),
                p(r0, z0, c1, s1),
                p(r1, z1, c1, s1),
                p(r1, z1, c0, s0),
                Some([n(nr0, nz0, c0, s0), n(nr0, nz0, c1, s1), n(nr1, nz1, c1, s1), n(nr1, nz1, c0, s0)]),
            );
        }
    }
    out
}

pub(crate) fn disc(r: f32, z: f32, segs: usize) -> Vec<Geom> {
    let tau = std::f32::consts::TAU;
    (0..segs)
        .filter_map(|i| {
            let (s0, c0) = (i as f32 / segs as f32 * tau).sin_cos();
            let (s1, c1) = ((i + 1) as f32 / segs as f32 * tau).sin_cos();
            Geom::triangle(P3::new(0.0, 0.0, z), P3::new(r * c0, r * s0, z), P3::new(r * c1, r * s1, z), None)
        })
        .collect()
}

pub(crate) fn cylinder(r: f32, h: f32) -> Vec<Geom> {
    let mut v = revolve(&[(r, -h / 2.0, 1.0, 0.0), (r, h / 2.0, 1.0, 0.0)], 48);
    v.extend(disc(r, -h / 2.0, 48));
    v.extend(disc(r, h / 2.0, 48));
    v
}

pub(crate) fn cone(r: f32, h: f32) -> Vec<Geom> {
    let len = (r * r + h * h).sqrt().max(1e-6);
    let (nr, nz) = (h / len, r / len);
    let mut v = revolve(&[(r, -h / 2.0, nr, nz), (0.0, h / 2.0, nr, nz)], 48);
    v.extend(disc(r, -h / 2.0, 48));
    v
}

pub(crate) fn capsule(r: f32, h: f32) -> Vec<Geom> {
    let rings = 10;
    let mut prof = Vec::new();
    for i in 0..=rings {
        let phi = -std::f32::consts::FRAC_PI_2 + i as f32 / rings as f32 * std::f32::consts::FRAC_PI_2;
        prof.push((r * phi.cos(), -h / 2.0 + r * phi.sin(), phi.cos(), phi.sin()));
    }
    for i in 0..=rings {
        let phi = i as f32 / rings as f32 * std::f32::consts::FRAC_PI_2;
        prof.push((r * phi.cos(), h / 2.0 + r * phi.sin(), phi.cos(), phi.sin()));
    }
    revolve(&prof, 48)
}

pub(crate) fn plane(w: f32, l: f32) -> Vec<Geom> {
    let (x, y) = (w / 2.0, l / 2.0);
    let mut out = Vec::new();
    quad(&mut out, P3::new(-x, -y, 0.0), P3::new(x, -y, 0.0), P3::new(x, y, 0.0), P3::new(-x, y, 0.0), None);
    out
}
