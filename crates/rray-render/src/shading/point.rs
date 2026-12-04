//! Shading-point and path state: the single place hit, shading and path data
//! live, read by BSDF preparation, shading programs, lights and (later) AOVs.
//!
//! Modelled on Arnold's `AtShaderGlobals` and MoonRay's `Intersection` →
//! `shading::State` split, with OSL / Arnold naming:
//!
//! | field | Arnold | MoonRay | meaning |
//! |---|---|---|---|
//! | `P` | `P` | `getP()` | hit position (world) |
//! | `Po` | `Po` | — | hit position in the object's space |
//! | `N` | `N` | `getN()` | final shading normal (normal-mapped, adapted), facing the viewer |
//! | `Ns` | `Ns` | — | smooth interpolated normal, before normal maps |
//! | `Ng` | `Ng` / `Ngf` | `getNg()` | geometric normal, facing the viewer |
//! | `tangent`, `bitangent` | — | — | unit UV frame, orthonormal to `N` |
//! | `dPdu`, `dPdv` | `dPdu`, `dPdv` | `getdPds()`, `getdPdt()` | unnormalized UV derivatives |
//! | `uv` | `u`, `v` (st) | `getSt()` | primary texture coordinates |
//! | `bu`, `bv` | `bu`, `bv` | — | barycentric coordinates in the primitive |
//! | `Ro`, `Rd`, `Rl` | `Ro`, `Rd`, `Rl` | — | ray origin, unit direction, hit distance |
//! | `front` | — | `isEntering()` | the ray hit the outside of the surface |
//! | `instance`, `geometry`, `part`, `primitive` | `Op`, `fi` | — | identity (see fields) |
//! | `object_to_world`, `world_to_object` | `M`, `Minv` | — | the instance's transforms |
//! | `dPdx`, `dPdy`, `dNdx`, `dNdy` | same | — | derivatives with respect to the image |
//! | `dudx` … `dvdy` | same | `getdSdx()`… | UV derivatives (texture footprint) |
//!
//! Image derivatives are exact (ray differentials, Igehy 1999) on camera rays and
//! along chains of specular bounces; after the first non-specular bounce they're
//! approximated from the ray cone (isotropic), as PBRT-v4 and Cycles do.
//!
//! Path-level data (ray type, depths, ray cone, ray differential) is in
//! [`PathState`], not here. Primvar lookup and motion (`time`) come later.

use crate::geom::{Affine, P3, V3};

/// What was hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surf {
    /// A material slot
    Mat(u32),
    /// The analytic helper ground plane
    Ground,
}

/// Everything known about one shaded hit. Field names follow OSL / Arnold
/// (`P`, `N`, `Ng`, …), hence the non-snake-case names.
#[allow(non_snake_case)]
#[derive(Clone, Copy, Debug)]
pub struct ShadingPoint {
    // ---- geometry ----
    pub P: P3,
    /// Hit position in object space (the instance's inverse transform applied)
    pub Po: P3,
    /// Where rays leaving the front start: `P` lifted to the smooth surface
    /// the vertex normals imply (see `Surface::lift`); `P` elsewhere
    pub Ps: P3,
    /// On a triangle with vertex normals (see `Surface::smooth`)
    pub smooth: bool,
    /// Final shading normal (after normal maps and adaptation), facing the viewer
    pub N: V3,
    /// Smooth interpolated shading normal, before normal maps, facing the viewer
    pub Ns: V3,
    /// Geometric normal, facing the viewer
    pub Ng: V3,
    /// Unit UV tangent frame, orthonormal to `N` (curves: along the fibre)
    pub tangent: V3,
    pub bitangent: V3,
    /// Unnormalized ∂P/∂u and ∂P/∂v (zero without UVs)
    pub dPdu: V3,
    pub dPdv: V3,
    /// The ray hit the outside (front face) of the surface
    pub front: bool,
    /// Hit on a curve ribbon (its normal is a shading construct)
    pub curve: bool,

    // ---- parameterization ----
    /// Primary texture coordinates
    pub uv: [f32; 2],
    /// Barycentrics in the primitive (triangles: weights of vertices 1 and 2;
    /// curves: along / across the fibre; spheres: 0)
    pub bu: f32,
    pub bv: f32,
    /// Curves: along the whole curve (root 0 → tip 1) and the curve's index
    /// (`u32::MAX` off curves), for `rray:strandV` / `rray:strandRandom`
    pub strand_v: f32,
    pub strand: u32,
    /// Curves: Soft Bounces and Far Field set on the prim (`None` = settings)
    pub hair: crate::geom::HairPrim,
    /// UV units per world unit at the hit (texture footprints)
    pub uv_density: f32,
    /// Texture footprint at the hit in UV units (from the ray differentials, else
    /// the ray cone); selects the mip level
    pub uv_footprint: f32,

    // ---- derivatives with respect to the image (one pixel, scaled by the sample count) ----
    pub dPdx: V3,
    pub dPdy: V3,
    /// Derivatives of the smooth normal (`Ns`)
    pub dNdx: V3,
    pub dNdy: V3,
    pub dudx: f32,
    pub dudy: f32,
    pub dvdx: f32,
    pub dvdy: f32,
    /// The derivatives come from true ray differentials (else from the ray cone)
    pub diff_exact: bool,
    /// ∂P and ∂N with respect to the barycentrics (triangles; zero otherwise)
    pub dPdb: [V3; 2],
    pub dNdb: [V3; 2],

    // ---- ray ----
    pub Ro: P3,
    /// Unit ray direction (toward the surface)
    pub Rd: V3,
    /// Hit distance along the ray (Arnold `Rl`)
    pub Rl: f32,

    // ---- identity ----
    /// Stable instance id: a plain object's id, or `INSTANCED | n` for the n-th USD instance
    pub instance: u32,
    /// The BLAS (geometry / prototype) index
    pub geometry: u32,
    /// Part within the BLAS (one prim / material chunk)
    pub part: u32,
    /// Primitive within the BLAS
    pub primitive: u32,
    pub surf: Surf,

    /// Light linking: the surface's link group (`Scene::link_groups`; 0 =
    /// in every light's links)
    pub link: u16,

    // ---- transforms ----
    pub object_to_world: Affine,
    pub world_to_object: Affine,
}

impl ShadingPoint {
    /// Unit direction toward the viewer (−ray direction).
    #[inline]
    pub fn wo(&self) -> V3 {
        -self.Rd
    }
}

/// Ray differential (Igehy 1999): how the ray's origin and unit direction change
/// per pixel step in x and y (already scaled for the sample count).
#[derive(Clone, Copy, Debug, Default)]
pub struct RayDiff {
    pub dodx: V3,
    pub dddx: V3,
    pub dody: V3,
    pub dddy: V3,
}

impl RayDiff {
    pub fn is_finite(&self) -> bool {
        [self.dodx, self.dddx, self.dody, self.dddy].iter().all(|v| v.iter().all(|x| x.is_finite()))
    }
}

/// The kind of ray a path is currently tracing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RayType {
    #[default]
    Camera,
    Diffuse,
    Glossy,
    Transmission,
}

/// The class of lobe a BSDF sample came from (drives ray types and depths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LobeClass {
    Diffuse,
    Glossy,
    Transmission,
}

/// Per-path state carried from bounce to bounce.
#[derive(Clone, Copy, Debug, Default)]
pub struct PathState {
    /// Type of the ray currently being traced
    pub ray_type: RayType,
    /// Bounces so far (0 = the camera ray), in total and by lobe class
    pub depth: u32,
    pub diffuse_depth: u32,
    pub glossy_depth: u32,
    pub transmission_depth: u32,
    /// The path has bounced off a non-specular surface (path regularization)
    pub non_specular: bool,
    /// Ray cone: width at the current origin and angular spread (texture filtering)
    pub cone_width: f32,
    pub cone_spread: f32,
    /// Ray differential, while the path is exact (camera ray and specular chains);
    /// dropped at the first non-specular bounce, after which the cone is used
    pub diff: Option<RayDiff>,
}

impl PathState {
    /// A camera path whose ray cone starts with the pixel's angular spread, and
    /// whose differential (if any) is the camera's.
    pub fn camera(pixel_spread: f32, diff: Option<RayDiff>) -> Self {
        Self { cone_spread: pixel_spread, diff, ..Self::default() }
    }

    /// Record a bounce: the lobe class it was sampled from and whether that lobe
    /// was near-specular.
    pub fn bounce(&mut self, lobe: LobeClass, specular: bool) {
        self.depth += 1;
        self.ray_type = match lobe {
            LobeClass::Diffuse => {
                self.diffuse_depth += 1;
                RayType::Diffuse
            }
            LobeClass::Glossy => {
                self.glossy_depth += 1;
                RayType::Glossy
            }
            LobeClass::Transmission => {
                self.transmission_depth += 1;
                RayType::Transmission
            }
        };
        self.non_specular |= !specular;
    }
}
