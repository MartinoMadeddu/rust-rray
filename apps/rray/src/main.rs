//! `rray`: command-line renderer.
//!
//!     rray my_scene.usd -o renders/my_render.1001.exr
//!
//! Options follow MoonRay's single-dash style (`--long` also works).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rray_render::camera::Camera;
use rray_render::film::display::ViewTransform;
use rray_render::film::PixelFilter;
use rray_render::film::output;
use rray_render::render::RenderSettings;
use rray_render::sampling::SamplerKind;
use rray_usd::session::{Session, SessionOptions};

const USAGE: &str = "\
Usage: rray <scene.usd> [options]

Options:
    -in scene.usd           Input USD stage (.usd/.usda/.usdc/.usdz); may also be given positionally.
    -out, -o image.exr      Output image. .exr = linear half-float RGBA; .png/.tif/.jpg = display-transformed.
                            Default: <scene>.exr
    -camera path            Camera prim path (or a suffix of it). Default: RenderSettings camera,
                            else the first camera on the stage.
    -frame n                USD time code. Default: the frame number in the output name
                            (e.g. my_render.1001.exr), else the stage start time.
    -size W H               Image size in pixels. Default: RenderSettings resolution, else 1280 720.
    -res d                  Resolution divisor (e.g. 2 renders at half size).
    -spp n                  Samples per pixel (default 16).
    -max-depth n            Maximum path depth (default 4).
    -hair-depth n           Bounces off hair, apart from those (default 10).
    -soft-hair 0|1          Hair lobes widened after the first bounce (default 1): far fewer
                            fireflies in grooms; the camera's view of the hair stays as sharp.
    -adaptive t             Adaptive sampling (on, 0.02): a pixel stops once its noise is under t
                            of its brightness (0.05 quicker); -spp is the most. 0: off.
    -adaptive-min n         Samples every pixel takes first (default 12).
    -far-hair 0|1           Hair averaged across each fibre (default 1): far less noise for
                            strands thinner than a pixel; 0 for close-ups of thick strands.
    -sampler name           zsobol4d (default; joint 4D stratification per bounce and light
                            sample), zsobol or random.
    -transmit-shadow 0|1    Transmissive shadows (default 1): shadow rays pass through glass
                            and cut-outs, tinted, refraction ignored, caustics off. 0 = shadow
                            rays stop at every surface. Per object: primvars:rray:opaque.
    -default-light 0|1      Default light (default 1): a sun and sky light a scene with no
                            lights and no environment map. 0 = never (black without lights).
    -legacy-rr              Previous Russian roulette (survival capped at 95 %, no refraction
                            correction), for comparisons.
    -filter name            Pixel filter: box (default) or mitchell.
    -filter-width w         Filter width in pixels (default: box 1, mitchell 4).
    -texture-footprint px   Texture footprint at camera hits in pixels (default 1; smaller is
                            sharper but reads finer mip levels, slower with large textures).
    -texture-cache MB       Texture tile cache budget (default 2048). Tiled EXRs and .tx
                            files are read on demand; least-recently-used tiles are evicted.
    -texture-aniso n        Maximum texture anisotropy (default 8; 1 = isotropic trilinear).
    -bucket n               Bucket size in pixels (default 32).
    -threads n              Threads: 0 every core (the default), N that many, -N every core but N.
    -max-triangles m        Import guard in millions of triangles (0 = unlimited, default).
    -subd-max n             Cap on per-mesh subdivision levels (default 3, 0 = never subdivide).
                            Only meshes that author subdivisionScheme catmullClark/loop are
                            subdivided; each gets its authored or adaptive level.
    -curve-primvars P       Curve / points primvars to read besides the standard ones (widths,
                            normals, st / uv, displayColor / displayOpacity): those named P…
                            (default 'user:', e.g. primvars:user:mask), or 'all'.
    -no-curves              Skip BasisCurves (hair, fur, grass) at import.
    -no-dome                Don't use the stage's DomeLight as environment.
    -dome-rotate deg        Extra rotation of the DomeLight around the up axis (degrees).
    -dome-pole auto|y|z     DomeLight pole axis: auto (USD spec, default), y (dome's +Y) or z.
    -path-regularisation    Turn path regularization on: roughens glossy lobes after a diffuse
                            bounce, giving soft caustics. Off (default) = caustics off: smooth
                            reflections aren't followed after a diffuse bounce (no reflective
                            caustic fireflies). Also -path-regularization.
    -clamp v                Firefly clamp on indirect light (default 20, 0 = off).
    -working-space S        Working colour space: acescg (default) or lin_rec709. Colour inputs
                            (textures, materials, lights, the HDRI) are converted into it; EXRs
                            are written in it (tagged with its chromaticities).
    -view NAME              Display view for 8-bit outputs (.png / .jpg / .tif): a baked ACES view
                            such as 'ACES 2.0 - SDR 100 nits (sRGB)' (any unique part of the name
                            works), 'sRGB' or 'Raw'. Default: ACES 2.0 SDR Rec.709 when baked,
                            else sRGB. EXRs are always linear.
    -list-views             List the available display views and exit.
    -dump-scene             Translate the stage into rray's scene layer (rray-scene) and print
                            a summary (prims by type, geometry sizes, animated values), then
                            exit without rendering. Honours -frame, -no-curves.
    -shutter OPEN CLOSE     Motion-blur shutter, in frames relative to the current one (e.g.
                            -0.25 0.25). Default: the render camera's shutter:open / close.
    -no-motion-blur         Render an instant even when the camera has a shutter
                            (also -motion-blur 0).
    -dof 0|1                Depth of field from the camera's fStop and focusDistance
                            (default 1). 0 = every camera a pinhole.
    -sss-walk 0|1           Subsurface by random walk (default 1); 0 = a diffuse lobe of
                            its colour (faster, flatter).
    -sss-guiding 0|1        The walk guided towards the way out (Dwivedi, as Cycles';
                            default 1): the same result, less noise on skin.
    -aov a,b,…              AOVs written beside the beauty in the EXR (diffuse.R, …, Z):
                            diffuse specular transmission sss coat sheen diffuse_albedo
                            direct indirect emission background light_groups P N restP Z,
                            or all. light_groups: one AOV per light group (its Light
                            Group, else the light's name) and emission's.
                            Default: the stage's RenderVars (sourceName).
    -lpe name=expr          A light path expression AOV, as OSL / Arnold write them
                            (C<RD>L, C<RS[^'coat''sheen']>.*, C.*<L.'key'>); again for
                            more, up to 16. Default: the stage's lpe RenderVars.
    -compare ref.exr        After rendering, print the error (RMSE, relMSE) against a reference.
                            Use EXR references for noise (linear light); a PNG / JPEG reference
                            is compared in display space, against the render encoded as PNG.
    -diff a.exr ref.exr     Only compare two images and exit (no scene needed). Also reports how
                            many pixels differ, their bounding box and the largest difference.
    -diff-image d.exr       With -diff: write the per-pixel absolute difference as an image.
    -info                   Verbose progress and statistics.
    -help, -h               Print this message.
    -version, -v            Print rray's version (0.3.4 · build 12 (a1b2c3d), or (local)).
";

struct Args {
    curve_primvars: Option<String>,
    working_space: rray_color::ColorSpace,
    view: Option<String>,
    list_views: bool,
    shutter: Option<(f64, f64)>,
    no_motion_blur: bool,
    /// Flags given on the command line (aliases normalized): they win over the stage's RenderSettings
    given: std::collections::HashSet<String>,
    diff_image: Option<PathBuf>,
    dump_scene: bool,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    camera: Option<String>,
    frame: Option<f64>,
    size: Option<[usize; 2]>,
    res: f32,
    spp: u32,
    max_depth: u32,
    hair_depth: u32,
    soft_hair: bool,
    far_hair: bool,
    adaptive: Option<f32>,
    adaptive_min: u32,
    sampler: SamplerKind,
    filter: PixelFilter,
    filter_width: f32,
    texture_footprint: f32,
    texture_cache_mb: usize,
    texture_max_aniso: u32,
    bucket: u32,
    threads: Option<i32>,
    max_triangles_m: usize,
    subd_max: u32,
    import_curves: bool,
    dome_pole: rray_usd::DomePole,
    use_dome: bool,
    dome_rotate: f32,
    regularize: bool,
    legacy_rr: bool,
    transmit_shadows: bool,
    default_light: bool,
    dof: bool,
    sss_walk: bool,
    sss_guiding: Option<bool>,
    aovs: Vec<rray_render::film::Aov>,
    lpes: Vec<(String, String)>,
    clamp: Option<f32>,
    compare: Option<PathBuf>,
    diff: Option<(PathBuf, PathBuf)>,
    info: bool,
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut a = Args {
        curve_primvars: Some(rray_usd::CURVE_PRIMVAR_PREFIX.to_string()),
        working_space: rray_color::ColorSpace::AcesCg,
        view: None,
        list_views: false,
        shutter: None,
        no_motion_blur: false,
        given: std::collections::HashSet::new(),
        diff_image: None,
        dump_scene: false,
        input: None,
        output: None,
        camera: None,
        frame: None,
        size: None,
        res: 1.0,
        spp: 16,
        max_depth: 4,
        hair_depth: 10,
        soft_hair: true,
        far_hair: true,
        adaptive: None,
        adaptive_min: 12,
        sampler: SamplerKind::ZSobol4D,
        filter: PixelFilter::Box,
        filter_width: 0.0,
        texture_footprint: 1.0,
        texture_cache_mb: 2048,
        texture_max_aniso: 8,
        bucket: 32,
        threads: None,
        max_triangles_m: 0,
        subd_max: 3,
        import_curves: true,
        dome_pole: rray_usd::DomePole::Auto,
        use_dome: true,
        dome_rotate: 0.0,
        regularize: false,
        legacy_rr: false,
        transmit_shadows: true,
        default_light: true,
        dof: true,
        sss_walk: true,
        sss_guiding: None,
        aovs: vec![],
        lpes: vec![],
        clamp: None,
        compare: None,
        diff: None,
        info: false,
    };
    let mut it = std::env::args().skip(1);
    let value = |it: &mut dyn Iterator<Item = String>, flag: &str| it.next().ok_or_else(|| format!("{flag} needs a value"));
    fn on_off(s: String, flag: &str) -> Result<bool, String> {
        match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Ok(true),
            "0" | "off" | "false" | "no" => Ok(false),
            other => Err(format!("{flag}: expected 0 or 1, got `{other}`")),
        }
    }
    fn num<T: std::str::FromStr>(s: String, flag: &str) -> Result<T, String> {
        s.parse().map_err(|_| format!("{flag}: invalid value `{s}`"))
    }
    while let Some(arg) = it.next() {
        a.given.insert(
            match arg.as_str() {
                "-pixel-samples" => "-spp",
                "-path-regularization" => "-path-regularisation",
                "-transmit-shadows" => "-transmit-shadow",
                other => other,
            }
            .to_string(),
        );
        // Accept MoonRay-style -flag and GNU-style --flag; '_' and '-' are interchangeable
        let flag = if arg.starts_with("--") { arg[1..].to_string() } else { arg.clone() };
        let flag = flag.replace('_', "-");
        match flag.as_str() {
            "-h" | "-help" => return Ok(None),
            "-version" | "-v" => {
                println!("rray {}", rray_render::version());
                std::process::exit(0);
            }
            "-in" => a.input = Some(value(&mut it, "-in")?.into()),
            "-o" | "-out" => a.output = Some(value(&mut it, "-out")?.into()),
            "-camera" => a.camera = Some(value(&mut it, "-camera")?),
            "-frame" => a.frame = Some(num(value(&mut it, "-frame")?, "-frame")?),
            "-size" => {
                let w = num(value(&mut it, "-size")?, "-size")?;
                let h = num(value(&mut it, "-size")?, "-size")?;
                a.size = Some([w, h]);
            }
            "-res" => a.res = num(value(&mut it, "-res")?, "-res")?,
            "-spp" | "-pixel-samples" => a.spp = num(value(&mut it, "-spp")?, "-spp")?,
            "-max-depth" => a.max_depth = num(value(&mut it, "-max-depth")?, "-max-depth")?,
            "-hair-depth" => a.hair_depth = num(value(&mut it, "-hair-depth")?, "-hair-depth")?,
            "-adaptive" => a.adaptive = Some(num(value(&mut it, "-adaptive")?, "-adaptive")?),
            "-adaptive-min" => a.adaptive_min = num(value(&mut it, "-adaptive-min")?, "-adaptive-min")?,
            "-far-hair" => a.far_hair = num::<u32>(value(&mut it, "-far-hair")?, "-far-hair")? != 0,
            "-soft-hair" => a.soft_hair = num::<u32>(value(&mut it, "-soft-hair")?, "-soft-hair")? != 0,
            "-sampler" => {
                a.sampler = match value(&mut it, "-sampler")?.to_ascii_lowercase().as_str() {
                    "zsobol" | "z-sobol" => SamplerKind::ZSobol,
                    "zsobol4d" | "z-sobol-4d" | "zsobol-4d" => SamplerKind::ZSobol4D,
                    "random" => SamplerKind::Random,
                    other => return Err(format!("-sampler: unknown sampler `{other}` (zsobol, zsobol4d, random)")),
                }
            }
            "-filter" => {
                a.filter = match value(&mut it, "-filter")?.to_ascii_lowercase().as_str() {
                    "box" => PixelFilter::Box,
                    "mitchell" => PixelFilter::Mitchell,
                    other => return Err(format!("-filter: unknown filter `{other}` (box, mitchell)")),
                }
            }
            "-filter-width" => a.filter_width = num(value(&mut it, "-filter-width")?, "-filter-width")?,
            "-shutter" => {
                let open: f64 = num(value(&mut it, "-shutter")?, "-shutter")?;
                let close: f64 = num(value(&mut it, "-shutter")?, "-shutter")?;
                a.shutter = Some((open, close));
            }
            "-no-motion-blur" => a.no_motion_blur = true,
            "-motion-blur" => a.no_motion_blur = !on_off(value(&mut it, "-motion-blur")?, "-motion-blur")?,
            "-dof" => a.dof = on_off(value(&mut it, "-dof")?, "-dof")?,
            "-sss-walk" => a.sss_walk = on_off(value(&mut it, "-sss-walk")?, "-sss-walk")?,
            "-sss-guiding" => a.sss_guiding = Some(on_off(value(&mut it, "-sss-guiding")?, "-sss-guiding")?),
            "-aov" => {
                let v = value(&mut it, "-aov")?;
                let (aovs, unknown) = if v == "all" { (rray_render::film::Aov::ALL.to_vec(), vec![]) } else { rray_render::film::aov::parse(&v) };
                if !unknown.is_empty() {
                    return Err(format!("-aov: unknown AOV {} (see -help)", unknown.join(", ")));
                }
                a.aovs = aovs;
            }
            "-lpe" => {
                let v = value(&mut it, "-lpe")?;
                let Some((name, expr)) = v.split_once('=').filter(|(n, e)| !n.trim().is_empty() && !e.trim().is_empty()) else {
                    return Err(format!("-lpe: name=expression expected, got {v}"));
                };
                rray_render::film::lpe::check(expr.trim()).map_err(|e| format!("-lpe {name}: {e}"))?;
                if a.lpes.len() >= rray_render::film::lpe::MAX {
                    return Err(format!("-lpe: {} at most", rray_render::film::lpe::MAX));
                }
                a.lpes.push((name.trim().to_string(), expr.trim().to_string()));
            }
            "-texture-footprint" => a.texture_footprint = num(value(&mut it, "-texture-footprint")?, "-texture-footprint")?,
            "-texture-aniso" => a.texture_max_aniso = num::<u32>(value(&mut it, "-texture-aniso")?, "-texture-aniso")?.clamp(1, 64),
            "-texture-cache" => a.texture_cache_mb = num::<f32>(value(&mut it, "-texture-cache")?, "-texture-cache")?.max(16.0) as usize,
            "-bucket" => a.bucket = num(value(&mut it, "-bucket")?, "-bucket")?,
            "-threads" => a.threads = Some(num(value(&mut it, "-threads")?, "-threads")?),
            "-max-triangles" => a.max_triangles_m = num(value(&mut it, "-max-triangles")?, "-max-triangles")?,
            "-dome-pole" => {
                a.dome_pole = match value(&mut it, "-dome-pole")?.to_ascii_lowercase().as_str() {
                    "auto" => rray_usd::DomePole::Auto,
                    "y" => rray_usd::DomePole::Y,
                    "z" => rray_usd::DomePole::Z,
                    other => return Err(format!("-dome-pole: expected auto, y or z, got `{other}`")),
                }
            }
            "-subd-max" | "-subd-level" => a.subd_max = num(value(&mut it, "-subd-max")?, "-subd-max")?,
            "-no-dome" => a.use_dome = false,
            "-no-curves" => a.import_curves = false,
            "-curve-primvars" => {
                let v = value(&mut it, "-curve-primvars")?;
                a.curve_primvars = if v == "all" { None } else { Some(v) };
            }
            "-path-regularisation" | "-path-regularization" => a.regularize = true,
            "-dump-scene" => a.dump_scene = true,
            "-view" => a.view = Some(value(&mut it, "-view")?),
            "-working-space" => {
                let v = value(&mut it, "-working-space")?;
                a.working_space = rray_color::ColorSpace::parse(&v).ok_or_else(|| format!("-working-space: unknown `{v}` (lin_rec709 or acescg)"))?;
            }
            "-list-views" => a.list_views = true,
            // The scene layer is the only import path; the old flag is still accepted
            "-scene-layer" => {}
            "-legacy-rr" => a.legacy_rr = true,
            "-transmit-shadow" | "-transmit-shadows" => {
                a.transmit_shadows = match value(&mut it, "-transmit-shadow")?.to_ascii_lowercase().as_str() {
                    "1" | "on" | "true" | "yes" => true,
                    "0" | "off" | "false" | "no" => false,
                    other => return Err(format!("-transmit-shadow: expected 0 or 1, got `{other}`")),
                }
            }
            "-default-light" => {
                a.default_light = match value(&mut it, "-default-light")?.to_ascii_lowercase().as_str() {
                    "1" | "on" | "true" | "yes" => true,
                    "0" | "off" | "false" | "no" => false,
                    other => return Err(format!("-default-light: expected 0 or 1, got `{other}`")),
                }
            }
            "-clamp" => a.clamp = Some(num(value(&mut it, "-clamp")?, "-clamp")?),
            "-compare" => a.compare = Some(value(&mut it, "-compare")?.into()),
            "-diff-image" => a.diff_image = Some(value(&mut it, "-diff-image")?.into()),
            "-diff" => {
                let x: PathBuf = value(&mut it, "-diff")?.into();
                let y: PathBuf = value(&mut it, "-diff")?.into();
                a.diff = Some((x, y));
            }
            "-dome-rotate" => a.dome_rotate = num(value(&mut it, "-dome-rotate")?, "-dome-rotate")?,
            "-info" => a.info = true,
            f if f.starts_with('-') => return Err(format!("unknown option `{arg}` (see -help)")),
            _ => {
                if a.input.is_some() {
                    return Err(format!("unexpected argument `{arg}`"));
                }
                a.input = Some(arg.into());
            }
        }
    }
    Ok(Some(a))
}

/// Frame number from an output name like `name.1001.exr` → 1001.
fn frame_from_output(path: &std::path::Path) -> Option<f64> {
    let stem = path.file_stem()?.to_str()?;
    let last = stem.rsplit('.').next()?;
    (stem.contains('.') && !last.is_empty() && last.chars().all(|c| c.is_ascii_digit() || c == '-')).then(|| last.parse().ok())?
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("rray: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some((a_path, b_path)) = &args.diff {
        return match diff_images(a_path, b_path, args.diff_image.as_deref()) {
            Ok(line) => {
                println!("{line}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("rray: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if args.list_views {
        let views = rray_render::film::display::Views::load();
        match &views.dir {
            Some(d) => println!("Display views (colour folder {}):", d.display()),
            None => println!("Display views (no colour folder found: set RRAY_COLOR_DIR, or bake with tools/bake_aces_luts.py):"),
        }
        for v in &views.views {
            println!("  {}", v.name);
        }
        for w in &views.warnings {
            println!("  note: {w}");
        }
        return ExitCode::SUCCESS;
    }
    let Some(input) = args.input.clone() else {
        eprint!("rray: no input scene\n\n{USAGE}");
        return ExitCode::from(2);
    };
    if args.dump_scene {
        // Translate into the scene layer and report what it holds (no render)
        let opts = rray_usd::SceneOptions { time: args.frame, shutter: (0.0, 0.0), import_curves: args.import_curves, curve_primvars: None };
        return match rray_usd::translate_to_scene(&input, opts) {
            Ok(t) => {
                let info = &t.scene.info;
                println!(
                    "Scene layer: {} · translated in {:.2} s · up axis {} · {} m/unit · time {}",
                    input.display(),
                    t.seconds,
                    if info.z_up { "Z" } else { "Y" },
                    info.meters_per_unit.map_or("?".to_string(), |m| format!("{m}")),
                    t.scene.time().time
                );
                println!("{}", t.scene.summary());
                for w in &t.warnings {
                    println!("  note: {w}");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("rray: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let output_path = args.output.clone().unwrap_or_else(|| {
        let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "render".into());
        PathBuf::from(format!("{stem}.exr"))
    });
    let info = args.info;
    let mut log = |msg: &str| {
        if info {
            println!("{msg}");
        }
    };

    let t0 = Instant::now();
    let frame = args.frame.or_else(|| frame_from_output(&output_path));
    log(&format!("Loading {}{}", input.display(), frame.map(|f| format!(" at frame {f}")).unwrap_or_default()));
    let opts = SessionOptions {
        time: frame,
        max_triangles: args.max_triangles_m * 1_000_000,
        subdiv_max_level: args.subd_max,
        dome_pole: args.dome_pole,
        import_curves: args.import_curves,
        use_dome: args.use_dome,
        // Exits right after writing: never free the stage or import data
        release: rray_usd::StageRelease::Keep,
        shutter: if args.no_motion_blur { Some((0.0, 0.0)) } else { args.shutter },
        // The shutter is read from this camera when it's given as a prim path
        camera: args.camera.clone().filter(|c| c.starts_with('/')),
        working_space: args.working_space,
        curve_primvars: args.curve_primvars.clone(),
        // Writes a file: no live edits, nothing kept
        live: false,
        dicing_view: None,
    };
    let session = match Session::load_usd(&input, &opts, &mut log) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rray: {e}");
            return ExitCode::FAILURE;
        }
    };
    if !session.warnings.is_empty() {
        if info {
            for w in &session.warnings {
                println!("  note: {w}");
            }
        } else {
            eprintln!("rray: {} import note(s) (use -info to list)", session.warnings.len());
        }
    }

    // Resolution: -size, else RenderSettings, else 1280×720; then the divisor
    let [w, h] = args
        .size
        .or_else(|| session.render_settings.as_ref().and_then(|r| r.resolution).map(|r| [r[0] as usize, r[1] as usize]))
        .unwrap_or([1280, 720]);
    let div = args.res.max(1e-3);
    let (w, h) = (((w as f32 / div).round() as usize).max(1), ((h as f32 / div).round() as usize).max(1));

    // Camera: the USD camera, or a framing fallback when the stage has none
    // Motion blur: on when the scene was translated with a shutter interval
    let motion_blur = !args.no_motion_blur && session.shutter.1 > session.shutter.0;
    let mut view_close: Option<rray_render::camera::View> = None;
    let view = match session.camera(args.camera.as_deref()) {
        Some(cam) => {
            log(&format!("Camera: {}", cam.name));
            if motion_blur {
                view_close = cam.at_close.as_ref().map(|c| rray_usd::view_from_usd(c, w, h));
            }
            rray_usd::view_from_usd(cam, w, h)
        }
        None => {
            if let Some(name) = &args.camera {
                eprintln!("rray: camera `{name}` not found");
                return ExitCode::FAILURE;
            }
            eprintln!("rray: stage has no camera; framing the whole scene");
            let mut orbit = Camera::default();
            if let Some((mn, mx)) = session.scene.bounds {
                orbit.frame(mn, mx);
            }
            orbit.view(w, h)
        }
    };

    let base = RenderSettings {
        spp: args.spp.max(1),
        max_bounces: args.max_depth,
        hair_bounces: args.hair_depth,
        soft_hair: args.soft_hair,
        far_hair: args.far_hair,
        adaptive: args.adaptive.is_none_or(|t| t > 0.0),
        adaptive_threshold: args.adaptive.filter(|t| *t > 0.0).unwrap_or(0.02),
        adaptive_min: args.adaptive_min,
        sampler: args.sampler,
        filter: args.filter,
        filter_width: args.filter_width.max(0.0),
        texture_footprint: args.texture_footprint.clamp(0.05, 8.0),
        texture_cache_mb: args.texture_cache_mb,
        texture_max_aniso: args.texture_max_aniso,
        bucket_size: args.bucket.max(8),
        ..RenderSettings::default()
    };
    let mut settings = session.settings_for(base);
    settings.env_rotation += args.dome_rotate;
    settings.regularize = args.regularize;
    settings.legacy_roulette = args.legacy_rr;
    settings.transmissive_shadows = args.transmit_shadows;
    settings.default_light = args.default_light;
    settings.depth_of_field = args.dof;
    settings.subsurface_walk = args.sss_walk;
    if let Some(g) = args.sss_guiding {
        settings.subsurface_guiding = g;
    }
    settings.aovs = args.aovs.clone();
    settings.lpes = args.lpes.clone();
    if let Some(c) = args.clamp {
        settings.clamp = c.max(0.0);
    }
    // The stage's RenderSettings (rray:* attributes), unless the flag was given
    if let Some(rs) = &session.render_settings {
        let given = &args.given;
        let keep = |attr: &str| (attr == "aovs" && given.contains("-aov")) || (attr == "lpes" && given.contains("-lpe")) || rray_usd::RRAY_SETTINGS.iter().any(|(a, flag)| *a == attr && given.contains(*flag));
        let applied = rray_usd::apply_render_settings(rs, &mut settings, &keep);
        if !applied.is_empty() {
            log(&format!("Render settings from {}: {}", rs.path, applied.join(", ")));
        }
    }
    settings.motion_blur = motion_blur;
    settings.working_space = session.working_space;
    if motion_blur {
        log(&format!(
            "Motion blur: shutter [{}, {}] frames{}",
            session.shutter.0,
            session.shutter.1,
            if view_close.is_some() { " · camera moves" } else { "" }
        ));
    }
    if session.working_space != rray_color::ColorSpace::LinRec709 {
        log(&format!("Working space: {}", session.working_space.label()));
    }
    log(&format!(
        "Rendering {w}×{h}, {} spp, depth {}, {} sampler, {} filter",
        settings.spp,
        settings.max_bounces,
        settings.sampler.label(),
        settings.filter.label()
    ));

    let t_render = Instant::now();
    let mut last = -1i32;
    // Threads: the flag, else the stage's (0 every core, N, -N every core but N)
    let threads = {
        let mut s = settings.clone();
        if let Some(t) = args.threads {
            s.threads = t;
        }
        s.thread_count()
    };
    let result = session.render(view, view_close, w, h, &settings, Some(threads), &mut |p| {
        let pct = (p * 100.0) as i32;
        if pct != last {
            last = pct;
            eprint!("\r  {pct:3}%");
        }
    });
    eprintln!("\r  100%");
    let out = match result {
        Ok(o) => o,
        Err(e) => {
            eprintln!("rray: {e}");
            return ExitCode::FAILURE;
        }
    };
    let render_s = t_render.elapsed().as_secs_f64();

    // EXR: linear as rendered. 8-bit formats: through the display view (-view; plain
    // sRGB by default)
    let views = rray_render::film::display::Views::load();
    let view = match &args.view {
        Some(name) => {
            match ViewTransform::named(&views, name) {
                Some(v) => {
                    if let Some(Err(e)) = v.view.lut() {
                        eprintln!("rray: view \"{}\": {e}; using sRGB", v.view.name);
                    }
                    v
                }
                None => {
                    eprintln!("rray: no display view matching \"{name}\" (see -list-views); using sRGB");
                    ViewTransform::default()
                }
            }
        }
        // Default: ACES SDR Rec.709 when baked (as the GUI), else plain sRGB
        None => ViewTransform { view: views.preferred(), ..ViewTransform::default() },
    };
    let view = ViewTransform { working: session.working_space, ..view };
    if !output_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr")) {
        log(&format!("Display view: {}", view.view.name));
    }
    let display = view.image(&out.linear, out.raw);
    if !out.aovs.is_empty() && !output_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr")) {
        eprintln!("rray: AOVs need an .exr output; only the beauty is written");
    }
    if let Err(e) = output::write_image_aovs(&output_path, out.width, out.height, &out.linear, &display, session.working_space, &out.aovs) {
        eprintln!("rray: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "Wrote {} ({}×{}) · render {:.1} s · {:.2} Mrays/s · total {:.1} s",
        output_path.display(),
        out.width,
        out.height,
        render_s,
        out.rays as f64 / render_s.max(1e-9) / 1e6,
        t0.elapsed().as_secs_f64()
    );
    if let Some(reference) = &args.compare {
        match output::read_for_compare(reference).and_then(|(rw, rh, r, display_ref)| {
            if (rw, rh) != (out.width, out.height) {
                return Err(format!("reference is {rw}×{rh}, render is {}×{}", out.width, out.height));
            }
            if display_ref {
                // A PNG / JPEG reference holds display values: compare in display space,
                // encoding the render exactly as rray writes PNGs
                let render_display: Vec<f32> = display.iter().map(|&b| b as f32 / 255.0).collect();
                output::compare(&render_display, &r).map(|e| (e, true))
            } else {
                output::compare(&out.linear, &r).map(|e| (e, false))
            }
        }) {
            Ok((e, display_space)) => {
                println!("{}", format_error(&e, render_s));
                if display_space {
                    println!("{DISPLAY_NOTE}");
                }
            }
            Err(e) => eprintln!("rray: -compare: {e}"),
        }
    }
    if out.counters.sss_lost > 0 {
        eprintln!(
            "rray: warning: {} subsurface walks found no way out of their mesh (open, or a single sheet): those points are shaded as diffuse",
            out.counters.sss_lost
        );
    }
    if info {
        let c = &out.counters;
        let per = |x: u64| x as f64 / c.total().max(1) as f64;
        println!(
            "Rays: {} camera · {} bounce · {} shadow · per ray {:.1} nodes, {:.1} tri tests, {:.2} instances",
            c.camera,
            c.bounce,
            c.shadow,
            per(c.nodes),
            per(c.tri_tests),
            per(c.instance_entries)
        );
        let t = rray_render::texturing::cache_stats();
        if t.hits + t.misses > 0 {
            println!(
                "Texture cache: {} tiles read ({:.1} MB) · {:.1}% hits · {:.1} MB in use (peak {:.1} of {:.0} MB) · {} evictions{}",
                t.tiles_read,
                t.bytes_read as f64 / 1048576.0,
                100.0 * t.hit_rate(),
                t.bytes as f64 / 1048576.0,
                t.peak_bytes as f64 / 1048576.0,
                t.budget_bytes as f64 / 1048576.0,
                t.evictions,
                if t.errors > 0 { format!(" · {} read errors", t.errors) } else { String::new() }
            );
        }
    }
    // Done: exit without tearing down the scene. Freeing millions of objects one by
    // one can take minutes on huge scenes; the OS reclaims the memory at once
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::process::exit(0)
}

fn format_error(e: &output::ImageError, seconds: f64) -> String {
    let mut line = format!(
        "Error vs reference: RMSE {:.6} · relMSE {:.6} · mean {:.6} (reference {:.6})",
        e.rmse, e.rel_mse, e.mean, e.mean_ref
    );
    if seconds > 0.0 {
        // Error × time: lower is better at equal time; comparable across settings
        line += &format!(" · relMSE × time {:.4}", e.rel_mse * seconds);
    }
    line
}

/// `-diff a.exr ref.exr`: compare two images without rendering.
/// Printed after comparisons done in display space (PNG / JPEG inputs).
const DISPLAY_NOTE: &str = "(compared in display space: PNG / JPEG values are tone-mapped and sRGB-encoded, so means \
and errors are of displayed values, not light. Renders encoded with a different view transform (e.g. the GUI's \
ACES look) can't match exactly. For noise measurement, compare linear EXRs.)";

fn diff_images(a: &std::path::Path, b: &std::path::Path, diff_out: Option<&std::path::Path>) -> Result<String, String> {
    let (aw, ah, ai, ad) = output::read_for_compare(a)?;
    let (bw, bh, bi, bd) = output::read_for_compare(b)?;
    if (aw, ah) != (bw, bh) {
        return Err(format!("sizes differ: {aw}×{ah} vs {bw}×{bh}"));
    }
    if ad != bd {
        let (lin, disp) = if ad { (b, a) } else { (a, b) };
        return Err(format!(
            "can't compare a linear image ({}) with a display-encoded one ({}): their values mean different \
             things (light vs displayed brightness), and tone mapping isn't reliably invertible. Compare two EXRs \
             (for noise) or two PNGs (for looks).",
            lin.display(),
            disp.display()
        ));
    }
    let mut line = format_error(&output::compare(&ai, &bi)?, 0.0);
    // Where the images differ: pixel count, bounding box, largest difference
    let (mut n, mut x0, mut y0, mut x1, mut y1) = (0usize, usize::MAX, usize::MAX, 0usize, 0usize);
    let (mut worst, mut worst_at) = (0.0f32, (0usize, 0usize));
    let mut diff = vec![0.0f32; aw * ah * 4];
    for y in 0..ah {
        for x in 0..aw {
            let i = (y * aw + x) * 4;
            let mut d = 0.0f32;
            for c in 0..3 {
                let e = (ai[i + c] - bi[i + c]).abs();
                diff[i + c] = e;
                d = d.max(e);
            }
            diff[i + 3] = 1.0;
            if d > 1e-6 {
                n += 1;
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                if d > worst {
                    (worst, worst_at) = (d, (x, y));
                }
            }
        }
    }
    if n == 0 {
        line.push_str("\nIdentical: no pixel differs");
    } else {
        line.push_str(&format!(
            "\nDiffering pixels: {n} of {} ({:.2}%) · within x {x0}–{x1}, y {y0}–{y1} · largest difference {worst:.4} at ({}, {})",
            aw * ah,
            100.0 * n as f64 / (aw * ah) as f64,
            worst_at.0,
            worst_at.1
        ));
    }
    if let Some(out) = diff_out {
        output::write_rgba_f32(out, aw, ah, diff)?;
        line.push_str(&format!("\nWrote the per-pixel difference to {}", out.display()));
    }
    Ok(if ad { format!("{line}\n{DISPLAY_NOTE}") } else { line })
}
