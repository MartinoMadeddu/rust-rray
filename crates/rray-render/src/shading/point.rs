//! Shading-point and path state: the single place hit, shading and path data
//! live, read by BSDF preparation, shading programs, lights and (later) AOVs.
//!
//! Modelled on Arnold's `AtShaderGlobals` and MoonRay's `Intersection` →
//! `shading::State` split, with OSL / Arnold naming:
//!
//! | here | Arnold | MoonRay | meaning |
//! |---|---|---|---|
//! | `p` | `P` | `getP()` | hit position (world) |
//! | `po` | `Po` | — | hit position in the object's space |
//! | `n` | `N` | `getN()` | final shading normal (normal-mapped, adapted), facing the viewer |
//! | `ns` | `Ns` | — | smooth interpolated normal, before normal maps |
//! | `ng` | `Ng` / `Ngf` | `getNg()` | geometric normal, facing the viewer |
//! | `tangent`, `bitangent` | `dPdu`, `dPdv` normalized | `getdPds()`… | unit UV frame, orthonormal to `n` |
//! | `dpdu`, `dpdv` | `dPdu`, `dPdv` | `getdPds()`, `getdPdt()` | unnormalized UV derivatives |
//! | `uv` | `u`, `v` (st) | `getSt()` | primary texture coordinates |
//! | `bu`, `bv` | `bu`, `bv` | — | barycentric coordinates in the primitive |
//! | `ro`, `rd`, `t` | `Ro`, `Rd`, `Rl` | — | ray origin, unit direction, hit distance |
//! | `front` | — | `isEntering()` | the ray hit the outside of the surface |
//! | `instance`, `geometry`, `part`, `primitive` | `Op`, `fi` | — | identity (see fields) |
//! | `object_to_world`, `world_to_object` | `M`, `Minv` | — | the instance's transforms |
//!
//! Path-level data (ray type, depths, ray cone) is in [`PathState`], not here.
//! Derivatives with respect to the image (`dPdx`, …), primvar lookup and motion
//! (`time`) come in later steps.

use crate::geom::{Affine, P3, V3};

/// What was hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surf {
    /// A material slot
    Mat(u32),
    /// The analytic helper ground plane
    Ground,
}

/// Everything known about one shaded hit.
#[derive(Clone, Copy, Debug)]
pub struct ShadingPoint {
    // ---- geometry ----
    pub p: P3,
    /// Hit position in object space (the instance's inverse transform applied)
    pub po: P3,
    /// Final shading normal (after normal maps and adaptation), facing the viewer
    pub n: V3,
    /// Smooth interpolated shading normal, before normal maps, facing the viewer
    pub ns: V3,
    /// Geometric normal, facing the viewer
    pub ng: V3,
    /// Unit UV tangent frame, orthonormal to `n` (curves: along the fibre)
    pub tangent: V3,
    pub bitangent: V3,
    /// Unnormalized ∂P/∂u and ∂P/∂v (zero without UVs)
    pub dpdu: V3,
    pub dpdv: V3,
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
    /// UV units per world unit at the hit (texture footprints)
    pub uv_density: f32,
    /// Ray-cone width at the hit in UV units (set when the hit is shaded)
    pub uv_footprint: f32,

    // ---- ray ----
    pub ro: P3,
    /// Unit ray direction (toward the surface)
    pub rd: V3,
    /// Hit distance along the ray (Arnold `Rl`)
    pub t: f32,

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

    // ---- transforms ----
    pub object_to_world: Affine,
    pub world_to_object: Affine,
}

impl ShadingPoint {
    /// Unit direction toward the viewer (−ray direction).
    #[inline]
    pub fn wo(&self) -> V3 {
        -self.rd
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
}

impl PathState {
    /// A camera path whose ray cone starts with the pixel's angular spread.
    pub fn camera(pixel_spread: f32) -> Self {
        Self { cone_spread: pixel_spread, ..Self::default() }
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
