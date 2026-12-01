//! Shading library: the OpenPBR Surface uber-material.
//!
//! Split the way MoonRay splits `lib/rendering/shading` (a lobe library plus
//! material shaders that assemble lobes), following the OpenPBR 1.1 spec and the
//! lobe architecture of Adobe's reference implementation:
//!
//! | module        | contents                                                        |
//! |---------------|-----------------------------------------------------------------|
//! | [`material`]  | `Material`: the full OpenPBR parameter set (+ presets)          |
//! | [`openpbr`]   | `OpenPbrBsdf`: prepares the layer/mix structure as a lobe stack  |
//! |               | and exposes `eval` / `sample` / `pdf` to the integrator          |
//! | [`layered`]   | general layered BSDF from MaterialX pbrlib closure trees (used   |
//! |               | by `OpenPbrBsdf::prepare_layered`)                               |
//! | [`microfacet`]| anisotropic GGX: NDF, Smith masking, visible-normal sampling    |
//! | [`fresnel`]   | dielectric Fresnel, F82-tint metal Fresnel, IOR modulation,     |
//! |               | thin-film interference                                          |
//! | [`diffuse`]   | EON (energy-preserving Oren-Nayar) diffuse                      |
//! | [`fuzz`]      | sheen/fuzz lobe                                                 |
//! | [`tables`]    | directional-albedo lookup tables for energy compensation         |
//! | [`frame`]     | shading frame                                                   |
//! | [`point`]     | `ShadingPoint` (all hit / shading data) and `PathState`         |
//! | [`state`]     | the BSDF's view of a shading point (position, normal, ωo)      |
//! | [`maps`]      | procedural patterns (MoonRay "Maps")                            |
//! | [`network`]   | shader-node graphs (MaterialX-named nodes) bound to parameters  |

pub mod diffuse;
pub mod frame;
pub mod fresnel;
pub mod fuzz;
pub mod hair;
pub mod layered;
pub mod maps;
pub mod material;
pub mod microfacet;
pub mod network;
pub mod openpbr;
pub mod point;
pub mod state;
pub mod subsurface;
pub mod tables;

pub use frame::Frame;
pub use material::Material;
pub use openpbr::OpenPbrBsdf;
pub use point::{LobeClass, PathState, RayDiff, RayType, ShadingPoint, Surf};
pub use state::State;
