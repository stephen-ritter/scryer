//! Scene assembly: the wire's accumulated state becomes a renderable
//! [`Scene`].
//!
//! The GPU objects the scene draws with — one shared unit sphere for
//! every body, an albedo per body name, and a mesh and its paint per
//! spacecraft model — live in [`SceneGpu`] until frames recycle them.
//! Spacecraft draw at true physical size (Vizard's measured law below
//! its sprite threshold); their geometry comes from the wire's custom
//! model path, an assets-overlay obj, or a procedural stand-in for
//! Vizard's built-in keys. Their colour comes through the ladder in
//! [`resolve_paint`]: the image the wire names, the one the mesh's own
//! `.mtl` names, then a colour.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use renderer_vk::{
    model_matrix_rebased, uv_sphere, Frame, Material, Mesh, MeshData, PlanetInstance, Renderer,
    RendererError, Scene, SceneView, Texture,
};
use scene_assets::Catalog;
use scene_core::bodies::{self, CelestialBodyState};
use scene_core::camera::{CameraConfig, WorldPose};
use scene_core::math::{mat_mul, mat_transpose, mrp_to_dcm, Mat3, Vec3};
use scene_core::scene::{CustomModelSpec, SceneStore, SceneTick, SpacecraftState};
use scene_core::sun;
use scene_io::builtin::{builtin, primitive_model};
use scene_io::mtl::parse_mtl;
use scene_io::obj::{material_request, parse_obj, ObjMesh};
use tracing::{debug, error, warn};

/// Upper bound on requested image dimensions; larger requests are
/// rejected rather than allocated.
const MAX_DIMENSION: u32 = 8192;

/// Longitudes of the shared planet sphere.
const SPHERE_SEGMENTS: u32 = 48;

/// Latitudes of the shared planet sphere.
const SPHERE_RINGS: u32 = 24;

/// The sun lights the scene; it draws as sky, not as a planet.
const fn is_sun(name: &str) -> bool {
    name.eq_ignore_ascii_case("sun")
}

/// A body draws when it is not the sun and has a usable radius.
fn drawable(body: &CelestialBodyState) -> bool {
    !is_sun(&body.name) && body.radius_m > 0.0
}

/// Flat albedo per body until the asset slice brings textures. The
/// values sit near the mean disk colors of NASA's natural-color
/// panoramas so an untextured render still reads as the right planet.
fn flat_albedo(name: &str) -> [u8; 4] {
    match name.to_ascii_lowercase().as_str() {
        "earth" => [64, 120, 190, 255],
        "mars" => [168, 104, 72, 255],
        "moon" => [152, 150, 148, 255],
        "mercury" => [136, 132, 126, 255],
        "venus" => [214, 194, 152, 255],
        "jupiter" => [202, 172, 142, 255],
        "saturn" => [216, 200, 162, 255],
        "uranus" => [164, 212, 222, 255],
        "neptune" => [72, 104, 200, 255],
        "pluto" => [182, 162, 142, 255],
        _ => [136, 136, 136, 255],
    }
}

/// The GPU objects the renderer thread shares across frames.
pub struct SceneGpu {
    sphere: Mesh,
    albedos: HashMap<String, Texture>,
    /// Uploaded spacecraft, keyed by lower-cased model string: each with the
    /// paint that model was given.
    crafts: HashMap<String, Craft>,
    /// Equirectangular star panorama, when the catalog supplied one.
    panorama: Option<Texture>,
}

/// One uploaded spacecraft mesh, the paint it draws with, and the radius a
/// frustum must afford.
struct Craft {
    mesh: Mesh,
    /// Local mesh bound radius [m], before the model's scale.
    radius: f64,
    /// The uploaded albedo: the model's own image, or a 1x1 flat colour that
    /// every uv reads.
    albedo: Texture,
}

/// What a mesh is painted with, before it is uploaded.
#[derive(Debug)]
enum Paint {
    /// An image, with a colour multiplied over it. That is what the wire's two
    /// paint fields mean together: `color` is the material's albedo setting and
    /// `customTexturePath` the texture under it, so a texture with no colour
    /// reads unchanged (white over anything is that thing).
    Mapped { image: scene_assets::DecodedImage, tint: [u8; 4] },
    /// One colour. Uploaded as a 1x1, which is how a flat colour has always been
    /// drawn here.
    Flat([u8; 4]),
}

/// Multiplying white: a tint with nothing to say about the image under it.
const WHITE: [u8; 4] = [255, 255, 255, 255];

/// Vizard paints custom models "default gray" when `color` is unset;
/// the same neutral keeps un-painted craft readable against the sky.
const CRAFT_GRAY: [u8; 4] = [136, 136, 136, 255];

/// What the reference paints its OWN dictionary models, which is not the
/// default gray above. `default_model_probe.sh` in static mode flies the
/// built-in craft face-on to the sun at 100 m at both renderers: the reference's
/// silhouette reads median 219 levels across its lit pixels, while the same
/// geometry painted 136 reads a flat 159 — a 38 % shortfall no phase angle can
/// account for, because the lit face is the faced face.
///
/// 188 is measured, not derived: through this pipeline a craft byte of 136
/// reaches the frame as 159 and one of 200 as 233, and 188 lands on 219, where
/// the reference sits. The reference's own spread (mean 207, max 255) is its
/// lattice catching the light at several angles; scryer's flat plate is one
/// angle, and it is placed at the middle of that spread rather than at its top.
const BUILTIN_CRAFT: [u8; 4] = [188, 188, 188, 255];

impl SceneGpu {
    /// Upload the shared sphere and the catalog's panorama; body albedos and
    /// craft meshes and paint upload lazily, once per key.
    ///
    /// # Errors
    ///
    /// [`RendererError`] if the mesh upload fails.
    pub fn new(renderer: &mut Renderer, catalog: &Catalog) -> Result<Self, RendererError> {
        let panorama = catalog
            .panorama()
            .map(|image| {
                renderer.upload_texture(
                    &image.rgba,
                    image.width,
                    image.height,
                    renderer_vk::WrapU::Repeat,
                )
            })
            .transpose()?;
        Ok(Self {
            sphere: renderer.upload_mesh(&uv_sphere(SPHERE_SEGMENTS, SPHERE_RINGS))?,
            albedos: HashMap::new(),
            crafts: HashMap::new(),
            panorama,
        })
    }

    /// Free every GPU object this cache holds.
    pub fn destroy(self, renderer: &mut Renderer) {
        for (_, texture) in self.albedos {
            renderer.destroy_texture(texture);
        }
        for (_, craft) in self.crafts {
            renderer.destroy_mesh(craft.mesh);
            renderer.destroy_texture(craft.albedo);
        }
        if let Some(panorama) = self.panorama {
            // The sky is an upload like any other: leaving it behind is a leaked
            // image, which the driver reports only when the device is torn down.
            renderer.destroy_texture(panorama);
        }
        renderer.destroy_mesh(self.sphere);
    }

    /// Make sure `name` has an albedo uploaded: the catalog's texture
    /// when it has one, else a flat disk color. Failures are logged;
    /// the body is simply absent from frames until one succeeds.
    fn ensure_albedo(&mut self, renderer: &mut Renderer, catalog: &Catalog, name: &str) {
        let key = name.to_ascii_lowercase();
        if self.albedos.contains_key(&key) {
            return;
        }
        // A 1x1 flat color is a legitimate albedo: every uv reads the
        // same value, so the catalog entry is only an upgrade.
        let upload = match catalog.texture(&key) {
            Some(image) => renderer.upload_texture(
                &image.rgba,
                image.width,
                image.height,
                renderer_vk::WrapU::Repeat,
            ),
            None => renderer.upload_texture(
                flat_albedo(&key).as_slice(),
                1,
                1,
                renderer_vk::WrapU::Repeat,
            ),
        };
        match upload {
            Ok(texture) => {
                self.albedos.insert(key, texture);
            }
            Err(err) => error!(name, %err, "albedo upload failed; body skipped"),
        }
    }

    /// The uploaded albedo for `name`, if one exists.
    fn albedo(&self, name: &str) -> Option<&Texture> {
        self.albedos.get(&name.to_ascii_lowercase())
    }

    /// Upload the mesh and the paint for one resolved spacecraft model.
    /// Unknown or unreadable models warn once and fall back to the bskSat
    /// stand-in, the way Vizard keeps drawing its default; paint falls back
    /// along its own ladder, [`resolve_paint`]. A craft whose albedo cannot be
    /// uploaded is skipped rather than drawn without one.
    fn ensure_craft(&mut self, renderer: &mut Renderer, catalog: &Catalog, model: &ResolvedModel) {
        if self.crafts.contains_key(&model.key) {
            return;
        }
        let mesh = match load_craft_mesh(catalog, &model.source) {
            Ok(mesh) => mesh,
            Err(reason) => {
                warn!(model = %model.source, %reason, "craft mesh unavailable; drawing bskSat default");
                builtin("").expect("the default is built in")
            }
        };
        let radius = mesh.bound_radius();
        let albedo = match upload_paint(renderer, &resolve_paint(catalog, model, mesh.has_uvs())) {
            Ok(albedo) => albedo,
            Err(err) => {
                error!(model = %model.source, %err, "craft paint upload failed; craft skipped");
                return;
            }
        };
        match renderer.upload_mesh(&to_mesh_data(&mesh)) {
            Ok(mesh) => {
                self.crafts.insert(model.key.clone(), Craft { mesh, radius, albedo });
            }
            Err(err) => {
                renderer.destroy_texture(albedo);
                error!(model = %model.source, %err, "craft upload failed; craft skipped");
            }
        }
    }

    /// The uploaded craft for `key`, if one exists.
    fn craft(&self, key: &str) -> Option<&Craft> {
        self.crafts.get(key)
    }
}

/// Put [`Paint`] on the GPU: an image, multiplied by its tint, or a 1x1 colour.
fn upload_paint(renderer: &mut Renderer, paint: &Paint) -> Result<Texture, RendererError> {
    match paint {
        Paint::Mapped { image, tint } => renderer.upload_texture(
            &tinted(&image.rgba, *tint),
            image.width,
            image.height,
            renderer_vk::WrapU::Repeat,
        ),
        Paint::Flat(color) => {
            renderer.upload_texture(color.as_slice(), 1, 1, renderer_vk::WrapU::Repeat)
        }
    }
}

/// What to draw for one spacecraft: which model plus the transform and the
/// paint the wire asked for.
///
/// `color` and `texture` are what the world *named*, which is why they are
/// options: the answer to "what is this painted with" is only complete once the
/// model's own files have been asked too, and that happens in [`resolve_paint`].
#[derive(Debug, PartialEq)]
struct ResolvedModel {
    /// Cache key: the model string, lower-cased.
    key: String,
    /// Obj path, primitive name, or built-in model key.
    source: String,
    offset: Vec3,
    rotation_deg: Vec3,
    scale: Vec3,
    /// The colour the wire named, if it named one.
    color: Option<[u8; 4]>,
    /// The image the wire named, if it named one, as the wire wrote it.
    texture: Option<String>,
}

/// The upload cache's key for one model: its mesh string, lower-cased, and the
/// paint the wire named with it.
///
/// Paint belongs in the key because a mesh is uploaded once together with the
/// albedo it draws with. Two craft sharing a model file and named different
/// colours are then two entries; keying on the mesh alone would hand the second
/// craft the first one's colour.
fn cache_key(source: &str, color: Option<[u8; 4]>, texture: Option<&str>) -> String {
    format!("{}|{color:?}|{texture:?}", source.to_ascii_lowercase())
}

impl ResolvedModel {
    /// The biggest per-axis scale factor: bounds the mesh radius.
    const fn scale_max(&self) -> f64 {
        self.scale.x.max(self.scale.y).max(self.scale.z).max(f64::EPSILON)
    }
}

/// Resolve a craft's model: a custom-model entry wins over the
/// craft's own `modelDictionaryKey`; an empty key is bskSat, exactly
/// as Vizard defaults it — measured, not assumed, by
/// `default_model_probe.sh`, whose two vehicles (one naming nothing, one
/// naming `bskSat`) the reference draws 98 px and 98 px.
fn resolve_model(store: &SceneStore, craft: &SpacecraftState) -> ResolvedModel {
    store.model_override(&craft.name).map_or_else(
        || {
            let source = craft.model_key.as_deref().unwrap_or_default().to_ascii_lowercase();
            ResolvedModel {
                key: cache_key(&source, Some(BUILTIN_CRAFT), None),
                source,
                offset: Vec3::ZERO,
                rotation_deg: Vec3::ZERO,
                scale: Vec3::new(1.0, 1.0, 1.0),
                // The reference's own dictionary model, which brings no file
                // for us to ask, so its measured colour is the whole answer.
                color: Some(BUILTIN_CRAFT),
                texture: None,
            }
        },
        |spec: &CustomModelSpec| ResolvedModel {
            key: cache_key(&spec.model_path, spec.color, spec.texture_path.as_deref()),
            source: spec.model_path.clone(),
            offset: spec.offset,
            rotation_deg: spec.rotation_deg,
            scale: spec.scale,
            color: spec.color,
            texture: spec.texture_path.clone(),
        },
    )
}

/// The mesh for a model string, in precedence order: the assets
/// overlay (the operator's own obj, keyed by lower-cased stem), a
/// named primitive, a disk obj path, a built-in key.
///
/// Obj files come back [`mirrored_y`] — one flip through `y = 0`, applied to
/// overlay and catalog files alike because both are obj text read the same way.
/// Primitives and the procedural built-ins do not go through an importer and are
/// drawn as written.
///
/// [`mirrored_y`]: ObjMesh::mirrored_y
fn load_craft_mesh(catalog: &Catalog, source: &str) -> Result<ObjMesh, String> {
    if let Some(bytes) = catalog.mesh_source(source) {
        return parse_obj(&bytes).map(ObjMesh::mirrored_y).map_err(|err| err.to_string());
    }
    if let Some(primitive) = primitive_model(source) {
        return Ok(primitive);
    }
    if looks_like_file(source) {
        let bytes = std::fs::read(source).map_err(|err| format!("read: {err}"))?;
        return parse_obj(&bytes).map(ObjMesh::mirrored_y).map_err(|err| err.to_string());
    }
    builtin(source).ok_or_else(|| format!("unknown model key {source:?}"))
}

/// Whether a model string names a file rather than a primitive or a key.
fn looks_like_file(source: &str) -> bool {
    source.contains('/')
        || std::path::Path::new(source)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
}

/// The obj text behind a model string, with the directory its sibling files
/// live in: the operator's overlay when the catalog has one, else the named
/// path. `None` for a primitive or a built-in, which have no files.
///
/// The mesh loader reads the same file and deliberately throws its decoration
/// away, so this is a second read of a few kilobytes — once per model key,
/// behind the cache in [`SceneGpu::ensure_craft`], never per frame.
fn mesh_file(catalog: &Catalog, source: &str) -> Option<(PathBuf, Vec<u8>)> {
    let path = catalog
        .mesh_path(source)
        .or_else(|| looks_like_file(source).then(|| PathBuf::from(source)))?;
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) => {
            warn!(file = %path.display(), %err, "mesh file unreadable; its paint is skipped");
            return None;
        }
    };
    Some((path.parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf), bytes))
}

/// What a model is painted with, worked out once per model key.
///
/// The order is the protocol's own (`vizMessage.proto`, `CustomModel`), which
/// documents both a texture the world names and a model's `.mtl` being imported
/// with its textures:
///
/// 1. the image the wire named (`customTexturePath`), tinted by the wire's
///    colour if it also named one;
/// 2. the image the model's own `.mtl` names, tinted the same way;
/// 3. a flat colour: the wire's, else the file's `Kd`, else [`CRAFT_GRAY`].
///
/// A named thing that cannot be read is warned about once and stepped past —
/// silently substituting a texture would be worse than drawing a plain craft,
/// and silently dropping one would be invisible. A file's colour never multiplies
/// another colour: the wire's `color` *replaces* the material's albedo setting,
/// while over an image it multiplies, which is what those two words mean to the
/// material model the reference draws with.
fn resolve_paint(catalog: &Catalog, model: &ResolvedModel, mapped: bool) -> Paint {
    let tint = model.color.unwrap_or(WHITE);
    if let Some(named) = &model.texture {
        // Every corner of a mesh with no mapping reads uv (0, 0), so an image
        // could only paint it one texel. Its colour is still owed.
        let unreadable = || warn!(file = %named, model = %model.source, "named texture unreadable; falling back to the model's own paint");
        if let Some(paint) = mapped.then(|| scene_assets::image(Path::new(named))).flatten() {
            return Paint::Mapped { image: paint, tint };
        }
        if mapped {
            unreadable();
        } else {
            warn!(file = %named, model = %model.source, "mesh carries no texture coordinates; its named image is skipped");
        }
    }
    file_paint(catalog, model, mapped, tint)
        .unwrap_or_else(|| Paint::Flat(model.color.unwrap_or(CRAFT_GRAY)))
}

/// The paint a mesh file brings: its `mtllib`, the material its faces name, and
/// what that material says. `None` when the file asks for nothing readable,
/// which leaves the caller's own colour in charge.
fn file_paint(
    catalog: &Catalog,
    model: &ResolvedModel,
    mapped: bool,
    tint: [u8; 4],
) -> Option<Paint> {
    let (directory, bytes) = mesh_file(catalog, &model.source)?;
    let request = material_request(&bytes);
    if request.libraries.is_empty() {
        return None;
    }
    if request.materials > 1 {
        warn!(
            model = %model.source,
            materials = request.materials,
            "mesh switches between materials; one paint is all this renderer draws"
        );
    }
    for name in &request.libraries {
        let path = directory.join(name);
        let text = match std::fs::read(&path) {
            Ok(text) => text,
            Err(err) => {
                warn!(file = %path.display(), %err, "material file unreadable; trying the next");
                continue;
            }
        };
        let library = match parse_mtl(&text) {
            Ok(library) => library,
            Err(err) => {
                warn!(file = %path.display(), %err, "material file malformed; trying the next");
                continue;
            }
        };
        // A mesh that names one material gets that one; a mesh that names none
        // gets the first the file declared, and a mesh that names several has no
        // right answer here, so it takes the first and has already been warned
        // about above.
        let material = request
            .material
            .as_deref()
            .and_then(|wanted| library.get(wanted))
            .or_else(|| library.first())?;
        let imaged = material.diffuse_map.as_deref().filter(|_| mapped).and_then(|name| {
            let here = Path::new(name);
            let map = if here.is_absolute() { here.to_path_buf() } else { path.parent()?.join(here) };
            let image = scene_assets::image(&map);
            if image.is_none() {
                warn!(file = %map.display(), model = %model.source, "material's image unreadable; its colour paints instead");
            }
            image.map(|image| Paint::Mapped { image, tint })
        });
        // What is left when there is no image to draw: a colour. The world's
        // outranks the file's, and the file's outranks the neutral.
        return Some(imaged.unwrap_or_else(|| {
            Paint::Flat(model.color.unwrap_or_else(|| material.diffuse_bytes()))
        }));
    }
    None
}

/// Multiply an RGBA image by a colour, byte for byte, which is what a material's
/// albedo colour does to the texture under it. Alpha is the image's own: nothing
/// here draws translucent geometry, and a map's alpha should survive to be used
/// by whatever eventually does.
fn tinted(pixels: &[u8], tint: [u8; 4]) -> Vec<u8> {
    let scale = |value: u8, factor: u8| u32::from(value) * u32::from(factor) / 255;
    pixels
        .chunks_exact(4)
        .flat_map(|pixel| {
            [
                u8::try_from(scale(pixel[0], tint[0])).unwrap_or(u8::MAX),
                u8::try_from(scale(pixel[1], tint[1])).unwrap_or(u8::MAX),
                u8::try_from(scale(pixel[2], tint[2])).unwrap_or(u8::MAX),
                pixel[3],
            ]
        })
        .collect()
}

/// Interleave an [`ObjMesh`] into the renderer's vertex format:
/// position+`w`, normal+pad, uv+pad — twelve floats a vertex.
fn to_mesh_data(mesh: &ObjMesh) -> MeshData {
    let mut vertices = Vec::with_capacity(mesh.vertices.len() * 12);
    for vertex in &mesh.vertices {
        vertices.extend_from_slice(&vertex.position);
        vertices.push(1.0);
        vertices.extend_from_slice(&vertex.normal);
        vertices.push(0.0);
        vertices.extend_from_slice(&vertex.uv);
        vertices.extend_from_slice(&[0.0, 0.0]);
    }
    MeshData { vertices, indices: mesh.indices.clone() }
}

/// Model-local attitude for `CustomModel.rotation`: intrinsic Z-then-X-
/// then-Y degrees, Unity's `Quaternion.Euler` application order, so a
/// world that steers Vizard steers scryer the same way.
fn euler_zyx(deg: Vec3) -> Mat3 {
    let (sx, cx) = deg.x.to_radians().sin_cos();
    let (sy, cy) = deg.y.to_radians().sin_cos();
    let (sz, cz) = deg.z.to_radians().sin_cos();
    let rot_x = Mat3([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]);
    let rot_y = Mat3([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]);
    let rot_z = Mat3([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]);
    mat_mul(&rot_y, &mat_mul(&rot_x, &rot_z))
}

/// The attitude a craft mesh is drawn at, in the semantics `model_matrix` asks
/// for: `v_B = C_BN v_N`, whose transpose carries mesh coordinates to inertial.
///
/// Two rotations compose here. The body's own attitude arrives as an MRP; and
/// `CustomModel.rotation` steers the CAD *inside* the body frame, which `Basilisk`
/// documents as rotating the model "in spacecraft CS". So the mesh-to-inertial map
/// is `C_NB_craft * R_BM` and this is its transpose — one transpose on the CAD
/// rotation, none on the attitude, which already carries `[BN]` semantics out of
/// [`mrp_to_dcm`].
///
/// An extra transpose on the attitude is invisible at zero attitude, and invisible
/// to any envelope: a body turning the other way about its own axis shows exactly
/// the same width, area and centroid magnitude at every angle. `tests/parity/tools/
/// marker_probe.sh` flies a deliberately chiral stand-in — three unequal bars and a
/// block in one octant — which is what tells the two readings apart, and
/// `a_yawed_craft_is_drawn_where_basilisk_puts_it` is the unit-level fence.
fn craft_attitude(sigma_bn: &Vec3, rotation_deg: Vec3) -> Mat3 {
    mat_mul(&mat_transpose(&euler_zyx(rotation_deg)), &mrp_to_dcm(sigma_bn))
}

/// Grazing glow strength for a body: Vizard's dictionary number, and nothing
/// at all for a body with no air.
///
/// `glow` is the `--no-glow` switch, which clears the term for every body. It
/// exists so the probes can render an A/B pair from one binary: the airless
/// Moon comes out bit-identical in both halves while Earth and Mars gain 29-44
/// levels at the limb, which is the control that ties the glow to air and not
/// to a term shared by all planets.
fn haze_strength(name: &str, glow: bool) -> Option<f64> {
    if glow {
        bodies::lookup(name).and_then(|spec| spec.atmosphere).map(|air| f64::from(air.strength))
    } else {
        None
    }
}

/// Render one registered camera's view at the size the camera asked for.
///
/// This is the image the wire answers with, and the one a recording writes.
///
/// `None` answers an unknown camera, a camera whose parent never
/// appeared in the state, or a render failure; each case is logged.
///
/// `glow` is the operator's `--no-glow` switch. The world gets a switch of
/// its own — `atmospheresOff` — and both have to permit the term for a body
/// to wear it.
pub fn render_view(
    renderer: &mut Renderer,
    gpu: &mut SceneGpu,
    catalog: &Catalog,
    store: &SceneStore,
    camera_id: i64,
    glow: bool,
) -> Option<Frame> {
    render_view_sized(renderer, gpu, catalog, store, camera_id, None, glow)
}

/// Render one registered camera's view, optionally at a size of the caller's.
///
/// `size` replaces the camera's own resolution. A window passes the size it is
/// showing at, which is the difference between a render and a enlargement of
/// somebody else's render: the aspect ratio, the pixel grid the shaders'
/// per-pixel terms work on, and the level of detail all follow the size asked
/// for, so what a person sees in a window is the view at that window's shape
/// rather than a scaled copy of the frame the world was sent. `None` takes the
/// camera's resolution, which is what the wire and a recording want.
///
/// # Errors
///
/// As [`render_view`]: `None` for an unknown camera, a camera whose parent
/// never appeared, an unreasonable size, or a render failure — each logged.
pub fn render_view_sized(
    renderer: &mut Renderer,
    gpu: &mut SceneGpu,
    catalog: &Catalog,
    store: &SceneStore,
    camera_id: i64,
    size: Option<(u32, u32)>,
    glow: bool,
) -> Option<Frame> {
    let config = store.camera(camera_id)?;
    let (width, height) = match size {
        // The same bounds a camera's own resolution is checked against, so a
        // window that reports an absurd size is refused with the same warning
        // rather than an allocation the driver would reject.
        Some((width, height)) => checked_dimensions([i64::from(width), i64::from(height)])?,
        None => checked_dimensions(config.resolution)?,
    };
    let tick = store.tick()?;
    let pose = camera_pose(store, config)?;
    let glow = glow && store.atmospheres_on();

    for body in tick.bodies.iter().filter(|body| drawable(body)) {
        gpu.ensure_albedo(renderer, catalog, &body.name);
    }
    let models: Vec<ResolvedModel> =
        tick.spacecraft.iter().map(|craft| resolve_model(store, craft)).collect();
    for model in &models {
        gpu.ensure_craft(renderer, catalog, model);
    }

    let mut planets = Vec::new();
    for body in tick.bodies.iter().filter(|body| drawable(body)) {
        let Some(albedo) = gpu.albedo(&body.name) else {
            continue;
        };
        planets.push(PlanetInstance {
            mesh: &gpu.sphere,
            albedo,
            normal: None,
            // Only bodies with air glow, and only when the switch is on.
            material: Material::PLANET.with_haze(haze_strength(&body.name, glow)),
            model: model_matrix_rebased(
                &body.dcm_j2000_to_body,
                body.position,
                pose.r_cn,
                Vec3::new(body.radius_m, body.radius_m, body.radius_m),
            ),
        });
    }

    // Spacecraft: true physical size, attitude-composed offset and
    // per-axis scale. A camera mounted inside a craft skips that
    // craft's mesh — Vizard's backface culling renders its interior
    // invisible, and without one the near plane would fill with gray.
    let mut craft_bounds: Vec<(Vec3, f64)> = Vec::new();
    for (craft, model) in tick.spacecraft.iter().zip(&models) {
        let Some(craft_mesh) = gpu.craft(&model.key) else {
            continue;
        };
        let extent = craft_mesh.radius.mul_add(model.scale_max(), model.offset.norm());
        let center_to_camera = Vec3::new(
            pose.r_cn.x - craft.position.x,
            pose.r_cn.y - craft.position.y,
            pose.r_cn.z - craft.position.z,
        );
        if center_to_camera.norm() < extent {
            debug!(
                camera_id,
                craft = %craft.name, model = %model.source, "camera inside craft hull; mesh skipped"
            );
            continue;
        }
        let offset_n = mat_transpose(&mrp_to_dcm(&craft.sigma_bn)).mul_vec(&model.offset);
        let c_bn = craft_attitude(&craft.sigma_bn, model.rotation_deg);
        planets.push(PlanetInstance {
            mesh: &craft_mesh.mesh,
            albedo: &craft_mesh.albedo,
            normal: None,
            material: Material::CRAFT,
            model: model_matrix_rebased(&c_bn, craft.position + offset_n, pose.r_cn, model.scale),
        });
        craft_bounds.push((craft.position, extent));
    }

    let sun_dir = sun_direction(store, tick, pose.r_cn);
    let depth_planes = depth_bounds(&pose, &tick.bodies, &craft_bounds);
    tracing::debug!(
        camera_id,
        bodies = tick.bodies.len(),
        planets = planets.len(),
        r_cn = ?pose.r_cn,
        ?sun_dir,
        ?depth_planes,
        "scene assembled"
    );
    let scene = Scene {
        view: SceneView { pose: &pose, fov_y_rad: config.fov_y_rad, depth_planes },
        sun_dir,
        sky: if config.sky_visible() { gpu.panorama.as_ref() } else { None },
        planets,
    };
    renderer
        .render_scene(&scene, width, height)
        .map_err(|err| error!(camera_id, %err, "render failed"))
        .ok()
}

/// Place a camera in the inertial frame from its parent's state.
/// Spacecraft carry an MRP, celestial bodies a DCM.
fn camera_pose(store: &SceneStore, config: &CameraConfig) -> Option<WorldPose> {
    if let Some(spacecraft) = store.spacecraft(&config.parent_name) {
        return Some(config.world_pose(&spacecraft.sigma_bn, spacecraft.position));
    }
    store.body(&config.parent_name).map_or_else(
        || {
            warn!(
                camera_id = config.camera_id,
                parent = %config.parent_name,
                "camera parent never seen on the wire"
            );
            None
        },
        |body| Some(config.world_pose_dcm(&body.dcm_j2000_to_body, body.position)),
    )
}

/// Unit inertial direction toward the sun for scene-wide parallel
/// lighting. The wire's sun body wins; otherwise Meeus fixes the sun
/// from the run epoch and sim time.
fn sun_direction(store: &SceneStore, tick: &SceneTick, origin: Vec3) -> Vec3 {
    let center = store
        .body("sun")
        .map(|body| body.position)
        .or_else(|| store.epoch().map(|epoch| sun::position_m(&epoch, tick.sim_time_ns)));
    center.map_or_else(
        || {
            warn!("no sun body on the wire and no run epoch; lighting along +z");
            Vec3::new(0.0, 0.0, 1.0)
        },
        |position| {
            let delta =
                Vec3::new(position.x - origin.x, position.y - origin.y, position.z - origin.z);
            // A camera parked exactly on the sun falls back to the raw
            // position, then to a fixed direction.
            delta.normalized().or_else(|| position.normalized()).unwrap_or(Vec3::new(0.0, 0.0, 1.0))
        },
    )
}

/// Depth planes bracketing every drawable body and craft as seen from
/// `pose`.
///
/// The camera's wire `depth_clip_planes` belong to depth-map mode, and
/// their defaults (0.1, 100) m would clip planetary distances away; the
/// visual pass sizes its frustum from the scene instead. `crafts` are
/// `(position, bounding radius)` pairs for the meshes actually drawn.
fn depth_bounds(
    pose: &WorldPose,
    bodies: &[CelestialBodyState],
    crafts: &[(Vec3, f64)],
) -> (f64, f64) {
    let mut near = f64::INFINITY;
    let mut far: f64 = 0.0;
    for body in bodies.iter().filter(|body| drawable(body)) {
        let delta = Vec3::new(
            body.position.x - pose.r_cn.x,
            body.position.y - pose.r_cn.y,
            body.position.z - pose.r_cn.z,
        );
        let distance = delta.norm();
        near = near.min(distance - body.radius_m);
        far = far.max(distance + body.radius_m);
    }
    for (position, radius) in crafts {
        let delta =
            Vec3::new(position.x - pose.r_cn.x, position.y - pose.r_cn.y, position.z - pose.r_cn.z);
        let distance = delta.norm();
        near = near.min(distance - radius);
        far = far.max(distance + radius);
    }
    if far <= 0.0 {
        // Nothing to frame; only the (depth-free) sky can draw anyway.
        (0.1, 1.0)
    } else {
        // A camera inside a body makes `near` non-positive: clamp it
        // so the projection stays sane.
        (near.max(1e-3), far.mul_add(1.001, 1.0))
    }
}

/// Accept a camera resolution only if both sides fit `(0, MAX_DIMENSION]`.
fn checked_dimensions(resolution: [i64; 2]) -> Option<(u32, u32)> {
    let width = u32::try_from(resolution[0]).ok()?;
    let height = u32::try_from(resolution[1]).ok()?;
    if width > 0 && height > 0 && width <= MAX_DIMENSION && height <= MAX_DIMENSION {
        Some((width, height))
    } else {
        warn!(width, height, "rejecting out-of-range camera resolution");
        None
    }
}

#[cfg(test)]
mod tests {
    use viz_wire::pb;

    use super::*;
    use scene_core::math::mrp_to_dcm;

    fn body_msg(name: &str, x: f64) -> pb::viz_message::CelestialBody {
        pb::viz_message::CelestialBody {
            body_name: name.into(),
            position: vec![x, 0.0, 0.0],
            velocity: vec![0.0; 3],
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    fn store_with(bodies: Vec<pb::viz_message::CelestialBody>) -> SceneStore {
        let mut store = SceneStore::new();
        store.apply(&pb::VizMessage {
            current_time: Some(pb::viz_message::TimeStamp {
                frame_number: 1,
                sim_time_elapsed: 0.0,
            }),
            celestial_bodies: bodies,
            ..Default::default()
        });
        store
    }

    #[test]
    fn the_sun_lights_from_its_position_across_the_scene() {
        let store = store_with(vec![body_msg("Sun", -1.0e11), body_msg("Earth", 0.0)]);
        let tick = store.tick().expect("tick stored");
        // Camera at Earth: the sun sits toward -x.
        let dir = sun_direction(&store, tick, Vec3::ZERO);
        assert!((dir.x + 1.0).abs() < 1e-12, "{dir:?}");
    }

    #[test]
    fn glow_strength_follows_the_body_dictionary_exactly() {
        // The glow is the dictionary's number and nothing else: what it is
        // worth on Earth, less on Mars, and zero wherever Vizard lists no air.
        assert_eq!(haze_strength("Earth", true), Some(15.0));
        assert_eq!(haze_strength("Mars", true), Some(10.0));
        assert_eq!(haze_strength("Moon", true), None);
        assert_eq!(
            haze_strength("earth", true),
            Some(15.0),
            "the wire capitalizes bodies however a script likes"
        );
        assert_eq!(haze_strength("Earth", false), None, "--no-glow clears every body");
        for spec in bodies::all() {
            let expected = spec.atmosphere.map(|air| f64::from(air.strength));
            assert_eq!(haze_strength(spec.name, true), expected, "{}", spec.name);
            assert_eq!(haze_strength(spec.name, false), None, "{}", spec.name);
        }
    }

    #[test]
    fn without_a_sun_body_the_epoch_fixes_the_direction() {
        let mut store = store_with(vec![body_msg("Earth", 0.0)]);
        store.apply(&pb::VizMessage {
            current_time: Some(pb::viz_message::TimeStamp {
                frame_number: 1,
                sim_time_elapsed: 0.0,
            }),
            epoch: Some(pb::viz_message::EpochDateTime {
                year: 2000,
                month: 3,
                day: 20,
                hours: 7,
                minutes: 0,
                seconds: 0.0,
            }),
            ..Default::default()
        });
        let tick = store.tick().expect("tick stored");
        // 2000 vernal equinox: the sun sits near J2000 +x.
        let dir = sun_direction(&store, tick, Vec3::ZERO);
        assert!(dir.x > 0.9995, "equinox sun: {dir:?}");
    }

    #[test]
    fn depth_planes_bracket_the_nearest_surface_and_far_limb() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let store = store_with(vec![body_msg("Sun", -1.0e11), body_msg("Earth", 7_000_000.0)]);
        let bodies: Vec<_> = store
            .tick()
            .expect("tick")
            .bodies
            .iter()
            .filter(|body| drawable(body))
            .cloned()
            .collect();
        let (near, far) = depth_bounds(&pose, &bodies, &[]);
        // Earth radius from the table, center at 7000 km: the planes
        // bracket 636 km to 13.4 million km, the sun excluded.
        assert!((near - (7_000_000.0 - 6_378_136.6)).abs() < 1.0, "{near}");
        assert!(far > 13.37e6 && far < 13.38e7, "{far}");
    }

    #[test]
    fn an_empty_scene_keeps_a_sane_frustum() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let (near, far) = depth_bounds(&pose, &[], &[]);
        assert!((near - 0.1).abs() < 1e-12 && (far - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dimensions_outside_the_bounds_are_rejected() {
        assert_eq!(checked_dimensions([640, 480]), Some((640, 480)));
        assert_eq!(checked_dimensions([0, 480]), None);
        assert_eq!(checked_dimensions([8193, 480]), None);
        assert_eq!(checked_dimensions([-1, 480]), None);
    }

    fn craft_msg(name: &str, model_key: &str) -> pb::viz_message::Spacecraft {
        pb::viz_message::Spacecraft {
            spacecraft_name: name.into(),
            position: vec![7.0e6, 0.0, 0.0],
            velocity: vec![0.0; 3],
            rotation: vec![0.0; 3],
            model_dictionary_key: model_key.into(),
            ..Default::default()
        }
    }

    #[test]
    fn models_resolve_from_custom_entries_then_keys_then_the_default() {
        let mut store = SceneStore::new();
        store.apply(&pb::VizMessage {
            current_time: Some(pb::viz_message::TimeStamp {
                frame_number: 1,
                sim_time_elapsed: 0.0,
            }),
            spacecraft: vec![
                craft_msg("plain", ""),
                craft_msg("keyed", "6USat"),
                craft_msg("painted", "6USat"),
                craft_msg("bare", "6USat"),
            ],
            settings: Some(pb::viz_message::VizSettingsPb {
                custom_models: vec![
                    pb::viz_message::CustomModel {
                        model_path: "/m/dragon.obj".into(),
                        sim_bodies_to_modify: vec!["painted".into()],
                        scale: vec![2.0, 2.0, 2.0],
                        color: vec![200, 30, 10, 255],
                        ..Default::default()
                    },
                    pb::viz_message::CustomModel {
                        model_path: "/m/other.obj".into(),
                        sim_bodies_to_modify: vec!["bare".into()],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        });
        let tick = store.tick().expect("tick");
        let by_name =
            |name: &str| tick.spacecraft.iter().find(|sc| sc.name == name).expect("craft present");
        let plain = resolve_model(&store, by_name("plain"));
        assert_eq!(plain.source, "");
        assert_eq!(
            plain.color,
            Some(BUILTIN_CRAFT),
            "a dictionary model takes the reference's own model paint, not the \
             default gray it gives an unpainted custom model"
        );
        assert_eq!(plain.scale, Vec3::new(1.0, 1.0, 1.0));
        let keyed = resolve_model(&store, by_name("keyed"));
        assert_eq!(keyed.source, "6usat", "keys lower-case into the cache");
        let bare = resolve_model(&store, by_name("bare"));
        assert_eq!(bare.source, "/m/other.obj");
        assert_eq!(
            bare.color, None,
            "an unpainted custom model names nothing: the gray it draws with comes \
             from the paint ladder, which is where a model's own files are asked"
        );
        let painted = resolve_model(&store, by_name("painted"));
        assert_eq!(painted.source, "/m/dragon.obj");
        assert_eq!(painted.color, Some([200, 30, 10, 255]));
        assert!((painted.scale_max() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn the_euler_follows_unitys_intrinsic_zyx_order() {
        let x_axis = Vec3::new(1.0, 0.0, 0.0);
        let y_axis = Vec3::new(0.0, 1.0, 0.0);
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |deg: Vec3, v: Vec3| euler_zyx(deg).mul_vec(&v);
        // Pure single axes are the plain rotation matrices.
        let near = |got: Vec3, want: Vec3| {
            assert!((got - want).norm() < 1e-12, "{got:?} vs {want:?}");
        };
        near(at(Vec3::new(0.0, 0.0, 90.0), x_axis), y_axis);
        near(at(Vec3::new(90.0, 0.0, 0.0), y_axis), z_axis);
        near(at(Vec3::new(0.0, 90.0, 0.0), z_axis), x_axis);
        // Intrinsic Z then X then Y at 90 deg each: +y -> Rz: -x,
        // Rx: -x, Ry: -x -> +z.
        near(at(Vec3::new(90.0, 90.0, 90.0), y_axis), z_axis);
    }

    #[test]
    fn model_loading_prefers_the_overlay_then_primitives_then_disk() {
        let dir = std::env::temp_dir().join(format!(
            "scryer-scene-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("scratch");
        std::fs::write(dir.join("6usat.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").expect("obj");
        let catalog = scene_assets::Catalog::load(&dir);

        // Overlay wins over the procedural built-in.
        let overlay = load_craft_mesh(&catalog, "6usat").expect("overlay mesh");
        assert_eq!(overlay.vertices.len(), 3);
        // Named primitives draw without files.
        assert_eq!(load_craft_mesh(&Catalog::default(), "CUBE").expect("cube").vertices.len(), 24);
        assert!(load_craft_mesh(&catalog, "bsksat").expect("built-in").vertices.len() > 3);
        // Unknown keys fail; the caller falls back to the default.
        assert!(load_craft_mesh(&Catalog::default(), "not-a-model").is_err());
        // A disk path loads the operator's obj.
        let path = dir.join("disk.obj");
        std::fs::write(&path, "v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n").expect("disk obj");
        let from_disk =
            load_craft_mesh(&Catalog::default(), path.to_str().expect("utf8")).expect("disk mesh");
        assert_eq!(from_disk.indices.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_close_craft_pulls_the_near_plane_in_front_of_the_planet() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let bodies = vec![{
            let mut state =
                scene_core::bodies::CelestialBodyState::from_pb(&body_msg("Earth", 7_000_000.0))
                    .expect("earth");
            state.radius_m = 6_378_136.6;
            state
        }];
        let (near_planet, far_planet) = depth_bounds(&pose, &bodies, &[]);
        let (near_craft, far_craft) =
            depth_bounds(&pose, &bodies, &[(Vec3::new(0.0, 0.0, 215.0), 2.0)]);
        assert!((near_craft - 213.0).abs() < 0.1, "{near_craft} vs {near_planet}");
        assert!((far_craft - far_planet).abs() < 1.0, "{far_craft} vs {far_planet}");
    }

    /// A mark on a body's `+x` end, on a body yawed +90 deg about its own `+y`,
    /// is drawn toward `-z`.
    ///
    /// That is what an attitude means: `Basilisk`'s `MRP2C` returns the same
    /// `[BN]` matrix as [`mrp_to_dcm`] - pinned by name in `scene-core` - and the
    /// transpose of `[BN]` carries body axes into inertial, so body `+x` goes
    /// where `C_NB * [1,0,0]` says, which for +90 deg about +y is -z.
    ///
    /// This test exists because nothing else measured it. An envelope cannot see
    /// a spun-the-wrong-way body: a shape turning backwards has the same width at
    /// every angle, the same area, and the same centroid magnitude. Only a chiral
    /// one - `tests/parity/tools/marker_model.py`, three unequal bars and a block
    /// in a single octant - says which way it turned, and it was such a model that
    /// showed the extra transpose in the first place.
    #[test]
    fn a_yawed_craft_is_drawn_where_basilisk_puts_it() {
        // The MRP for +90 deg about +y is tan(90/4 deg) along y.
        let yaw_90 = Vec3::new(0.0, (22.5f64).to_radians().tan(), 0.0);
        let to_inertial = mat_transpose(&craft_attitude(&yaw_90, Vec3::ZERO));
        let toward = |axis: Vec3| to_inertial.mul_vec(&axis);
        let want = |got: Vec3, expect: [f64; 3], what: &str| {
            for (k, e) in expect.iter().enumerate() {
                let value = [got.x, got.y, got.z][k];
                assert!((value - e).abs() < 1e-12, "{what}: {got:?} vs {expect:?}");
            }
        };
        want(toward(Vec3::new(1.0, 0.0, 0.0)), [0.0, 0.0, -1.0], "body +x");
        want(toward(Vec3::new(0.0, 0.0, 1.0)), [1.0, 0.0, 0.0], "body +z");
        want(toward(Vec3::new(0.0, 1.0, 0.0)), [0.0, 1.0, 0.0], "body +y");
    }

    /// `CustomModel.rotation` turns the CAD inside the body frame, so with the
    /// body level a mesh rolled +90 deg about the body's `z` lies along inertial
    /// `+y` - and adding a body yaw then moves it again, in that order.
    #[test]
    fn the_cad_rotation_is_applied_before_the_body_turns() {
        let level = Vec3::ZERO;
        let rolled = Vec3::new(0.0, 0.0, 90.0);
        let mesh_x =
            mat_transpose(&craft_attitude(&level, rolled)).mul_vec(&Vec3::new(1.0, 0.0, 0.0));
        assert!((mesh_x.y - 1.0).abs() < 1e-12, "mesh +x after a +90 deg CAD roll: {mesh_x:?}");

        let yaw_90 = Vec3::new(0.0, (22.5f64).to_radians().tan(), 0.0);
        let both =
            mat_transpose(&craft_attitude(&yaw_90, rolled)).mul_vec(&Vec3::new(1.0, 0.0, 0.0));
        // The CAD roll puts mesh +x on body +y; the yaw leaves body +y where it
        // is, so the same direction must still come out at +y.
        assert!((both.y - 1.0).abs() < 1e-12, "mesh +x through both turns: {both:?}");
    }

    // --- what a model is painted with -------------------------------------

    /// A directory holding a mesh plus whichever paint files a case asks for:
    /// `craft.obj`, optionally `craft.mtl`, optionally a solid `paint.png`.
    fn paint_dir(tag: &str, obj: &str, mtl: Option<&str>, paint: Option<[u8; 4]>) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "scryer-paint-{tag}-{}-{}",
            std::process::id(),
            PAINT_DIR_SERIAL.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temporary paint directory");
        std::fs::write(dir.join("craft.obj"), obj).expect("mesh written");
        if let Some(text) = mtl {
            std::fs::write(dir.join("craft.mtl"), text).expect("material written");
        }
        if let Some(color) = paint {
            image::RgbaImage::from_pixel(2, 2, image::Rgba(color))
                .save(dir.join("paint.png"))
                .expect("image written");
        }
        dir
    }

    /// Keeps tests running in parallel out of each other's directories.
    static PAINT_DIR_SERIAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// A mesh with a mapping, since that is the case an image can paint.
    const MAPPED_OBJ: &str = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1
";

    fn model_from(dir: &Path, color: Option<[u8; 4]>, texture: Option<&Path>) -> ResolvedModel {
        let source = dir.join("craft.obj").to_string_lossy().into_owned();
        ResolvedModel {
            key: cache_key(&source, color, texture.map(|path| path.to_str().unwrap_or_default())),
            source,
            offset: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            scale: Vec3::new(1.0, 1.0, 1.0),
            color,
            texture: texture.map(|path| path.to_string_lossy().into_owned()),
        }
    }

    #[test]
    fn a_material_files_the_colour_its_mesh_is_painted_with() {
        let dir = paint_dir(
            "kd",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.2 0.6 0.9\n"),
            None,
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, None, None),
            MAPPED_OBJ.contains("vt"),
        );
        assert!(
            matches!(paint, Paint::Flat([51, 153, 230, 255])),
            "the material's colour should paint the mesh: {paint:?}"
        );
    }

    #[test]
    fn the_colour_the_wire_names_overrules_the_materials_own() {
        let dir = paint_dir(
            "wire-wins",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.2 0.6 0.9\n"),
            None,
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, Some([200, 30, 10, 255]), None),
            true,
        );
        assert!(
            matches!(paint, Paint::Flat([200, 30, 10, 255])),
            "the world named a colour, so it keeps the mesh: {paint:?}"
        );
    }

    #[test]
    fn a_materials_image_paints_with_the_named_colour_over_it() {
        let dir = paint_dir(
            "map",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.2 0.6 0.9\nmap_Kd paint.png\n"),
            Some([10, 20, 30, 255]),
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, Some([255, 128, 0, 255]), None),
            true,
        );
        let Paint::Mapped { image, tint } = paint else {
            panic!("an image the material names should paint it, not {paint:?}");
        };
        assert_eq!((image.width, image.height), (2, 2));
        assert_eq!(image.rgba[..4], [10, 20, 30, 255]);
        assert_eq!(tint, [255, 128, 0, 255]);
    }

    #[test]
    fn a_texture_the_wire_names_beats_the_models_own() {
        let dir = paint_dir(
            "named",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            // The file's own map is a path that leads nowhere: the named image
            // must win before this file is ever opened.
            Some("newmtl hull\nmap_Kd nowhere.png\nKd 0.0 0.0 0.0\n"),
            Some([7, 8, 9, 255]),
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, None, Some(&dir.join("paint.png"))),
            true,
        );
        let Paint::Mapped { image, tint } = paint else {
            panic!("the named image should paint it, not {paint:?}");
        };
        assert_eq!(image.rgba[..4], [7, 8, 9, 255]);
        assert_eq!(tint, WHITE, "no colour was named, so none multiplies the image");
    }

    #[test]
    fn a_texture_that_cannot_be_read_steps_past_to_the_models_own_paint() {
        let dir = paint_dir(
            "unreadable",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.5 0.5 0.25\n"),
            None,
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, None, Some(&dir.join("absent.png"))),
            true,
        );
        assert!(
            matches!(paint, Paint::Flat([128, 128, 64, 255])),
            "an unreadable named image must fall through to the file: {paint:?}"
        );
    }

    #[test]
    fn a_mesh_without_texture_coordinates_is_never_painted_with_an_image() {
        // Every corner reads uv (0, 0): an image could only show one texel.
        let dir = paint_dir("unmapped", MAPPED_OBJ, None, Some([7, 8, 9, 255]));
        let model = model_from(&dir, Some([11, 22, 33, 255]), Some(&dir.join("paint.png")));
        let paint = resolve_paint(&Catalog::default(), &model, false);
        assert!(
            matches!(paint, Paint::Flat([11, 22, 33, 255])),
            "the colour, never one texel: {paint:?}"
        );
        // And with nothing named at all it is the neutral every unpainted craft gets.
        let bare = model_from(&dir, None, Some(&dir.join("paint.png")));
        assert!(
            matches!(resolve_paint(&Catalog::default(), &bare, false), Paint::Flat(c) if c == CRAFT_GRAY)
        );
    }

    #[test]
    fn a_file_that_names_paint_it_cannot_reach_leaves_the_wire_in_charge() {
        let dir = paint_dir(
            "missing-mtl",
            &format!("mtllib absent.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            None,
            None,
        );
        let paint =
            resolve_paint(&Catalog::default(), &model_from(&dir, Some([1, 2, 3, 255]), None), true);
        assert!(matches!(paint, Paint::Flat([1, 2, 3, 255])), "{paint:?}");
        let unpainted = model_from(&dir, None, None);
        assert!(matches!(
            resolve_paint(&Catalog::default(), &unpainted, true),
            Paint::Flat(c) if c == CRAFT_GRAY
        ));
    }

    #[test]
    fn a_mesh_switching_materials_takes_the_first_block_and_is_not_silently_wrong() {
        // One paint is all a mesh gets here; the first block is what is drawn,
        // and the loader has counted three materials for the warning to name.
        let dir = paint_dir(
            "several",
            &format!("mtllib craft.mtl\nusemtl hull\nusemtl engine\nusemtl array\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.8 0.1 0.1\nnewmtl engine\nKd 0.1 0.1 0.8\n"),
            None,
        );
        let bytes = std::fs::read(dir.join("craft.obj")).expect("mesh readable");
        let request = material_request(&bytes);
        assert_eq!(request.materials, 3, "the mesh asked for three");
        assert_eq!(request.material, None, "and so names no single one");
        let paint = resolve_paint(&Catalog::default(), &model_from(&dir, None, None), true);
        assert!(matches!(paint, Paint::Flat([204, 26, 26, 255])), "{paint:?}");
    }

    #[test]
    fn two_craft_sharing_a_mesh_but_not_a_colour_are_not_one_upload() {
        let dir = paint_dir("two-colours", MAPPED_OBJ, None, None);
        let one = model_from(&dir, Some([200, 30, 10, 255]), None);
        let two = model_from(&dir, Some([10, 30, 200, 255]), None);
        let plain = model_from(&dir, None, None);
        assert_eq!(one.source, two.source, "both name the same mesh");
        assert_ne!(one.key, two.key, "and must not share one cache entry");
        assert_ne!(plain.key, one.key, "an unpainted craft is a third entry");
        // The same request asked twice is still one entry: nothing re-uploads.
        assert_eq!(cache_key(&one.source.clone(), one.color, None), one.key);
    }

    #[test]
    fn a_tint_multiplies_each_channel_and_keeps_the_images_alpha() {
        let painted = tinted(&[255, 255, 255, 255, 128, 200, 64, 40], [255, 128, 0, 255]);
        assert_eq!(painted[..4], [255, 128, 0, 255]);
        assert_eq!(painted[4..8], [128, 100, 0, 40]);
    }
}
