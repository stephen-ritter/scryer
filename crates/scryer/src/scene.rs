//! Builds a renderable [`Scene`] from the accumulated [`SceneStore`] state.
//!
//! [`SceneGpu`] caches the GPU objects: a shared unit sphere, an albedo per
//! body, and a mesh and texture per spacecraft model.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use renderer_vk::{
    model_matrix_rebased, uv_sphere, Frame, Material, Mesh, MeshData, PlanetInstance, Renderer,
    RendererError, Scene, SceneView, Surface, Texture,
};
use scene_assets::Catalog;
use scene_core::bodies::{self, CelestialBodyState};
use scene_core::camera::{CameraConfig, WorldPose};
use scene_core::math::{mat_mul, mat_transpose, mrp_to_dcm, Mat3, Vec3};
use scene_core::scene::{CustomModelSpec, SceneStore, SceneTick, ShapeState, SpacecraftState};
use scene_core::sun;

use crate::eclipse;
use scene_io::builtin::{builtin, primitive_model};
use scene_io::mtl::parse_mtl;
use scene_io::obj::{material_request, parse_obj_parts, ObjMesh, ObjPart};
use tracing::{debug, error, warn};

/// Largest accepted image width or height \[px\].
const MAX_DIMENSION: u32 = 8192;

/// Longitudes of the shared planet sphere.
const SPHERE_SEGMENTS: u32 = 48;

/// Latitudes of the shared planet sphere.
const SPHERE_RINGS: u32 = 24;

/// The sun lights the scene and is not drawn as a body.
const fn is_sun(name: &str) -> bool {
    name.eq_ignore_ascii_case("sun")
}

/// Whether a body is drawn: not the sun, and with a positive radius.
fn drawable(body: &CelestialBodyState) -> bool {
    !is_sun(&body.name) && body.radius_m > 0.0
}

/// Flat albedo per body, used when the catalog has no texture.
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

/// GPU objects shared across frames.
pub struct SceneGpu {
    sphere: Mesh,
    albedos: HashMap<String, Texture>,
    /// Uploaded spacecraft, keyed by [`cache_key`].
    crafts: HashMap<String, Craft>,
    /// Equirectangular star panorama, if the catalog has one.
    panorama: Option<Texture>,
}

/// One uploaded spacecraft: a mesh and albedo per material.
struct Craft {
    parts: Vec<CraftPart>,
    /// Local mesh bound radius \[m\], before the model's scale.
    radius: f64,
}

/// The faces one material paints, uploaded.
struct CraftPart {
    mesh: Mesh,
    /// The material's image, or a 1x1 flat colour.
    albedo: Texture,
    /// Metal-roughness, emission and maps, if the material declares any.
    finish: Option<CraftFinish>,
}

/// A part's [`Finish`], uploaded.
struct CraftFinish {
    pbr: bool,
    roughness: f32,
    metallic: f32,
    emission: [f32; 3],
    normal: Option<Texture>,
    roughness_map: Option<Texture>,
    metallic_map: Option<Texture>,
    emissive_map: Option<Texture>,
}

impl CraftFinish {
    /// Upload `finish`'s maps; a map that fails to upload is left out with an error.
    fn upload(renderer: &mut Renderer, finish: Finish, model: &str) -> Self {
        let mut map = |image: Option<scene_assets::DecodedImage>| {
            let image = image?;
            renderer
                .upload_texture(&image.rgba, image.width, image.height, renderer_vk::WrapU::Repeat)
                .map_err(|err| error!(model, %err, "material map upload failed; map left out"))
                .ok()
        };
        Self {
            pbr: finish.pbr,
            roughness: finish.roughness,
            metallic: finish.metallic,
            emission: finish.emission,
            normal: map(finish.normal),
            roughness_map: map(finish.roughness_map),
            metallic_map: map(finish.metallic_map),
            emissive_map: map(finish.emissive_map),
        }
    }

    /// The renderer's view of this finish.
    const fn surface(&self) -> Surface<'_> {
        Surface {
            pbr: self.pbr,
            roughness: self.roughness,
            metallic: self.metallic,
            emission: self.emission,
            normal_map: self.normal.as_ref(),
            roughness_map: self.roughness_map.as_ref(),
            metallic_map: self.metallic_map.as_ref(),
            emissive_map: self.emissive_map.as_ref(),
        }
    }

    /// Free the uploaded maps.
    fn destroy(self, renderer: &mut Renderer) {
        for texture in [self.normal, self.roughness_map, self.metallic_map, self.emissive_map]
            .into_iter()
            .flatten()
        {
            renderer.destroy_texture(texture);
        }
    }
}

/// A mesh's surface colour before upload.
#[derive(Debug)]
enum Paint {
    /// An image multiplied by a tint.
    Mapped { image: scene_assets::DecodedImage, tint: [u8; 4] },
    /// One colour, uploaded as a 1x1 texture.
    Flat([u8; 4]),
}

/// The identity tint.
const WHITE: [u8; 4] = [255, 255, 255, 255];

/// Colour for a custom model that names none.
const CRAFT_GRAY: [u8; 4] = [136, 136, 136, 255];

/// Colour for built-in dictionary models.
const BUILTIN_CRAFT: [u8; 4] = [188, 188, 188, 255];

impl SceneGpu {
    /// Upload the shared sphere and the panorama; albedos and spacecraft upload lazily.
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
            destroy_parts(renderer, craft.parts);
        }
        if let Some(panorama) = self.panorama {
            renderer.destroy_texture(panorama);
        }
        renderer.destroy_mesh(self.sphere);
    }

    /// Upload `name`'s albedo if missing: the catalog texture, else a flat colour.
    /// Failures are logged and the body is skipped.
    fn ensure_albedo(&mut self, renderer: &mut Renderer, catalog: &Catalog, name: &str) {
        let key = name.to_ascii_lowercase();
        if self.albedos.contains_key(&key) {
            return;
        }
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

    /// Upload one spacecraft model's meshes and albedos, one per material, if missing.
    ///
    /// An unknown or unreadable model warns and falls back to the bskSat default.
    fn ensure_craft(&mut self, renderer: &mut Renderer, catalog: &Catalog, model: &ResolvedModel) {
        if self.crafts.contains_key(&model.key) {
            return;
        }
        let parts = match load_craft_parts(catalog, &model.source) {
            Ok(parts) => parts,
            Err(reason) => {
                warn!(model = %model.source, %reason, "craft mesh unavailable; drawing bskSat default");
                whole(builtin("").expect("the default is built in"))
            }
        };
        let radius = parts.iter().map(|part| part.mesh.bound_radius()).fold(0.0, f64::max);
        let mut uploaded = Vec::with_capacity(parts.len());
        for part in &parts {
            let paint =
                resolve_paint(catalog, model, part.material.as_deref(), part.mesh.has_uvs());
            let albedo = match upload_paint(renderer, &paint) {
                Ok(albedo) => albedo,
                Err(err) => {
                    error!(model = %model.source, %err, "craft paint upload failed; craft skipped");
                    destroy_parts(renderer, uploaded);
                    return;
                }
            };
            let finish =
                resolve_finish(catalog, model, part.material.as_deref(), part.mesh.has_uvs())
                    .map(|finish| CraftFinish::upload(renderer, finish, &model.source));
            match renderer.upload_mesh(&to_mesh_data(&part.mesh)) {
                Ok(mesh) => uploaded.push(CraftPart { mesh, albedo, finish }),
                Err(err) => {
                    renderer.destroy_texture(albedo);
                    if let Some(finish) = finish {
                        finish.destroy(renderer);
                    }
                    destroy_parts(renderer, uploaded);
                    error!(model = %model.source, %err, "craft upload failed; craft skipped");
                    return;
                }
            }
        }
        self.crafts.insert(model.key.clone(), Craft { parts: uploaded, radius });
    }

    /// The uploaded spacecraft for `key`, if one exists.
    fn craft(&self, key: &str) -> Option<&Craft> {
        self.crafts.get(key)
    }
}

/// Free each part's mesh, albedo and maps.
fn destroy_parts(renderer: &mut Renderer, parts: Vec<CraftPart>) {
    for part in parts {
        renderer.destroy_mesh(part.mesh);
        renderer.destroy_texture(part.albedo);
        if let Some(finish) = part.finish {
            finish.destroy(renderer);
        }
    }
}

/// Upload [`Paint`]: a tinted image or a 1x1 colour.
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

/// One spacecraft's model, transform and requested colour or texture.
#[derive(Debug, PartialEq)]
struct ResolvedModel {
    /// Cache key: the model string, lower-cased.
    key: String,
    /// Obj path, primitive name, or built-in model key.
    source: String,
    offset: Vec3,
    /// Model frame relative to the body frame, `C_MB`.
    turn: Mat3,
    scale: Vec3,
    /// Colour named in the message, if any; it paints over every material.
    color: Option<[u8; 4]>,
    /// Colour for faces no material or message colour paints.
    fallback: [u8; 4],
    /// Texture path named in the message, if any.
    texture: Option<String>,
}

/// Upload cache key: the lower-cased model string plus colour and texture.
fn cache_key(source: &str, color: Option<[u8; 4]>, texture: Option<&str>) -> String {
    format!("{}|{color:?}|{texture:?}", source.to_ascii_lowercase())
}

impl ResolvedModel {
    /// The largest per-axis scale factor.
    const fn scale_max(&self) -> f64 {
        self.scale.x.max(self.scale.y).max(self.scale.z).max(f64::EPSILON)
    }
}

/// Whether a spacecraft entry is drawn: every vehicle, and a part (an entry with a
/// parent) only when a `CustomModel` or model key names how it looks.
fn drawn(store: &SceneStore, craft: &SpacecraftState) -> bool {
    craft.parent_name.is_none()
        || store.model_override(&craft.name).is_some()
        || craft.model_key.as_deref().is_some_and(|key| !key.is_empty())
}

/// Resolve a spacecraft's model: a `CustomModel` entry overrides
/// `modelDictionaryKey`; an empty key draws the built-in default.
fn resolve_model(store: &SceneStore, craft: &SpacecraftState) -> ResolvedModel {
    store.model_override(&craft.name).map_or_else(
        || {
            let source = craft.model_key.as_deref().unwrap_or_default().to_ascii_lowercase();
            ResolvedModel {
                key: cache_key(&source, Some(BUILTIN_CRAFT), None),
                source,
                offset: Vec3::ZERO,
                turn: Mat3::IDENTITY,
                scale: Vec3::new(1.0, 1.0, 1.0),
                color: None,
                fallback: BUILTIN_CRAFT,
                texture: None,
            }
        },
        |spec: &CustomModelSpec| ResolvedModel {
            key: cache_key(&spec.model_path, spec.color, spec.texture_path.as_deref()),
            source: spec.model_path.clone(),
            offset: spec.offset,
            turn: euler_turn(spec.rotation_deg),
            scale: spec.scale,
            color: spec.color,
            fallback: CRAFT_GRAY,
            texture: spec.texture_path.clone(),
        },
    )
}

/// A multi-shape primitive as a model: the unit primitive scaled by its dimensions.
fn shape_model(shape: &ShapeState) -> ResolvedModel {
    ResolvedModel {
        key: cache_key(&shape.kind, Some(shape.color), None),
        source: shape.kind.clone(),
        offset: shape.position,
        turn: mrp_to_dcm(&shape.sigma_sb),
        scale: shape.dimensions,
        color: Some(shape.color),
        fallback: shape.color,
        texture: None,
    }
}

/// Every model drawn for the tick's spacecraft: each craft's own, then its shapes.
fn placed_models<'a>(
    store: &SceneStore,
    tick: &'a SceneTick,
) -> Vec<(&'a SpacecraftState, ResolvedModel)> {
    let mut placed = Vec::new();
    for craft in &tick.spacecraft {
        if drawn(store, craft) {
            placed.push((craft, resolve_model(store, craft)));
        }
        placed.extend(craft.shapes.iter().map(|shape| (craft, shape_model(shape))));
    }
    placed
}

/// Load the meshes for a model string, one per material, in order: the assets overlay
/// (by lower-cased stem), a named primitive, an obj path on disk, a built-in key.
fn load_craft_parts(catalog: &Catalog, source: &str) -> Result<Vec<ObjPart>, String> {
    if let Some(bytes) = catalog.mesh_source(source) {
        return obj_parts(&bytes);
    }
    if let Some(primitive) = primitive_model(source) {
        return Ok(whole(primitive));
    }
    if looks_like_file(source) {
        let bytes = std::fs::read(source).map_err(|err| format!("read: {err}"))?;
        return obj_parts(&bytes);
    }
    builtin(source).map(whole).ok_or_else(|| format!("unknown model key {source:?}"))
}

/// An obj file's parts, mirrored into body axes.
fn obj_parts(bytes: &[u8]) -> Result<Vec<ObjPart>, String> {
    let parts = parse_obj_parts(bytes).map_err(|err| err.to_string())?;
    Ok(parts.into_iter().map(|part| ObjPart { mesh: part.mesh.mirrored_y(), ..part }).collect())
}

/// A mesh with no material, as the one part of its model.
fn whole(mesh: ObjMesh) -> Vec<ObjPart> {
    vec![ObjPart { material: None, mesh }]
}

/// Whether a model string names an obj file.
fn looks_like_file(source: &str) -> bool {
    source.contains('/')
        || std::path::Path::new(source)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
}

/// The obj bytes and directory for a model string; `None` for primitives and built-ins.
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

/// Choose a part's surface: named texture, then the part's material, then a flat colour.
///
/// `material` is the part's `usemtl` name; `None` takes the file's only material, else
/// the first its library declares.
fn resolve_paint(
    catalog: &Catalog,
    model: &ResolvedModel,
    material: Option<&str>,
    mapped: bool,
) -> Paint {
    let tint = model.color.unwrap_or(WHITE);
    if let Some(named) = &model.texture {
        // A mesh without texture coordinates samples one texel, so its image is skipped.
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
    file_paint(catalog, model, material, mapped, tint)
        .unwrap_or_else(|| Paint::Flat(model.color.unwrap_or(model.fallback)))
}

/// The paint a mesh's `mtllib` material gives, or `None` if it names nothing readable.
fn file_paint(
    catalog: &Catalog,
    model: &ResolvedModel,
    material: Option<&str>,
    mapped: bool,
    tint: [u8; 4],
) -> Option<Paint> {
    let (path, material) = file_material(catalog, model, material)?;
    let imaged = material.diffuse_map.as_deref().filter(|_| mapped).and_then(|name| {
        let map = beside(&path, name)?;
        let image = scene_assets::image(&map);
        if image.is_none() {
            warn!(file = %map.display(), model = %model.source, "material's image unreadable; its colour paints instead");
        }
        image.map(|image| Paint::Mapped { image, tint })
    });
    // Without an image: the message colour, else the material's diffuse colour.
    Some(
        imaged.unwrap_or_else(|| {
            Paint::Flat(model.color.unwrap_or_else(|| material.diffuse_bytes()))
        }),
    )
}

/// The material block a part names in its mesh's `mtllib`, and that library's path.
///
/// `material` is the part's `usemtl` name; `None` takes the file's only material, else
/// the first its library declares.
fn file_material(
    catalog: &Catalog,
    model: &ResolvedModel,
    material: Option<&str>,
) -> Option<(PathBuf, scene_io::mtl::Material)> {
    let (directory, bytes) = mesh_file(catalog, &model.source)?;
    let request = material_request(&bytes);
    let wanted = material.or(request.material.as_deref());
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
        // Use the named material, else the first declared.
        let found = wanted.and_then(|name| library.get(name)).or_else(|| library.first())?;
        return Some((path, found.clone()));
    }
    None
}

/// A map path from a material library, resolved against the library's directory.
fn beside(library: &Path, name: &str) -> Option<PathBuf> {
    let here = Path::new(name);
    Some(if here.is_absolute() { here.to_path_buf() } else { library.parent()?.join(here) })
}

/// What a part's material adds to its paint, before upload.
#[derive(Debug, Default)]
struct Finish {
    pbr: bool,
    roughness: f32,
    metallic: f32,
    emission: [f32; 3],
    normal: Option<scene_assets::DecodedImage>,
    roughness_map: Option<scene_assets::DecodedImage>,
    metallic_map: Option<scene_assets::DecodedImage>,
    emissive_map: Option<scene_assets::DecodedImage>,
}

/// The metal-roughness, emission and maps of a part's material; `None` when it has none.
///
/// Maps need texture coordinates. A `map_Bump` image in grey levels is a height map,
/// which is not drawn; in colour it is a normal map.
fn resolve_finish(
    catalog: &Catalog,
    model: &ResolvedModel,
    material: Option<&str>,
    mapped: bool,
) -> Option<Finish> {
    let (path, material) = file_material(catalog, model, material)?;
    let load = |name: Option<&String>, what: &str| -> Option<scene_assets::DecodedImage> {
        let name = name?;
        if !mapped {
            warn!(file = %name, model = %model.source, what, "mesh carries no texture coordinates; the map is skipped");
            return None;
        }
        let map = beside(&path, name)?;
        let image = scene_assets::image(&map);
        if image.is_none() {
            warn!(file = %map.display(), model = %model.source, what, "map unreadable; skipped");
        }
        image
    };
    let normal = load(material.normal_map.as_ref(), "normal").or_else(|| {
        let bump = load(material.bump_map.as_ref(), "bump")?;
        if is_grey(&bump.rgba) {
            warn!(model = %model.source, "bump map is a height map, which is not drawn");
            return None;
        }
        Some(bump)
    });
    let metallic_map = load(material.metallic_map.as_ref(), "metalness");
    let finish = Finish {
        pbr: material.is_pbr(),
        roughness: material.roughness.unwrap_or(1.0),
        metallic: material.metallic.unwrap_or_else(|| f32::from(u8::from(metallic_map.is_some()))),
        emission: material.emission,
        normal,
        roughness_map: load(material.roughness_map.as_ref(), "roughness"),
        metallic_map,
        emissive_map: load(material.emissive_map.as_ref(), "emissive"),
    };
    let plain = !finish.pbr
        && finish.emission.iter().all(|&c| c <= 0.0)
        && finish.normal.is_none()
        && finish.emissive_map.is_none();
    (!plain).then_some(finish)
}

/// Whether every pixel's red, green and blue are equal.
fn is_grey(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4).all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2])
}

/// Multiply an RGBA image by a colour per channel, keeping the image's alpha.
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

/// Interleave an [`ObjMesh`] into the renderer's vertex layout: position+`w`,
/// normal+pad, uv+pad (twelve floats per vertex).
fn to_mesh_data(mesh: &ObjMesh) -> MeshData {
    let mut vertices = Vec::with_capacity(mesh.vertices.len() * 12);
    for vertex in &mesh.vertices {
        vertices.extend_from_slice(&vertex.position);
        vertices.push(1.0);
        vertices.extend_from_slice(&vertex.normal);
        vertices.push(0.0);
        // An OBJ's v runs up its image; a sampled v runs down it.
        vertices.extend_from_slice(&[vertex.uv[0], 1.0 - vertex.uv[1], 0.0, 0.0]);
    }
    MeshData { vertices, indices: mesh.indices.clone() }
}

/// Model-local rotation for `CustomModel.rotation`: intrinsic Z, X, then Y
/// degrees, matching Unity's `Quaternion.Euler`.
fn euler_zyx(deg: Vec3) -> Mat3 {
    let (sx, cx) = deg.x.to_radians().sin_cos();
    let (sy, cy) = deg.y.to_radians().sin_cos();
    let (sz, cz) = deg.z.to_radians().sin_cos();
    let rot_x = Mat3([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]);
    let rot_y = Mat3([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]);
    let rot_z = Mat3([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]);
    mat_mul(&rot_y, &mat_mul(&rot_x, &rot_z))
}

/// `C_MB` of a model turned by `CustomModel.rotation` degrees.
fn euler_turn(deg: Vec3) -> Mat3 {
    mat_transpose(&euler_zyx(deg))
}

/// A spacecraft mesh's `C_MN` for `model_matrix`: the model's turn on the body attitude.
fn craft_attitude(sigma_bn: &Vec3, turn: &Mat3) -> Mat3 {
    mat_mul(turn, &mrp_to_dcm(sigma_bn))
}

/// Limb glow strength for a body from the body table; `None` without atmosphere or glow.
fn haze_strength(name: &str, glow: bool) -> Option<f64> {
    if glow {
        bodies::lookup(name).and_then(|spec| spec.atmosphere).map(|air| f64::from(air.strength))
    } else {
        None
    }
}

/// Render a camera's view at its configured resolution.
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

/// Render a camera's view, at `size` if given, else at its configured resolution.
///
/// Returns `None`, with a log entry, for an unknown camera, a missing parent, an
/// out-of-range size, or a render failure.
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
        Some((width, height)) => {
            checked_dimensions([i64::from(width), i64::from(height)], "window size")?
        }
        None => checked_dimensions(config.resolution, "camera resolution")?,
    };
    let tick = store.tick()?;
    let pose = camera_pose(store, config)?;
    let glow = glow && store.atmospheres_on();

    for body in tick.bodies.iter().filter(|body| drawable(body)) {
        gpu.ensure_albedo(renderer, catalog, &body.name);
    }
    let placed = placed_models(store, tick);
    for (_, model) in &placed {
        gpu.ensure_craft(renderer, catalog, model);
    }

    let sun = sun_position(store, tick);
    let occluders: Vec<(Vec3, f64)> = tick
        .bodies
        .iter()
        .filter(|body| drawable(body))
        .map(|body| (body.position, body.radius_m))
        .collect();
    let mut planets = body_instances(gpu, &tick.bodies, &pose, glow);
    let lighting = Sunlight { sun, occluders: &occluders };
    let craft_bounds = craft_instances(gpu, &placed, &pose, &lighting, camera_id, &mut planets);

    let sun_dir = sun_direction(sun, pose.r_cn);
    let corner_cos = corner_cos(config.fov_y_rad, width, height);
    let depth_planes = depth_bounds(&pose, corner_cos, &tick.bodies, &craft_bounds);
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

/// Draw instances for the drawable bodies whose albedo is loaded.
fn body_instances<'a>(
    gpu: &'a SceneGpu,
    bodies: &[CelestialBodyState],
    pose: &WorldPose,
    glow: bool,
) -> Vec<PlanetInstance<'a>> {
    bodies
        .iter()
        .filter(|body| drawable(body))
        .filter_map(|body| {
            Some(PlanetInstance {
                mesh: &gpu.sphere,
                albedo: gpu.albedo(&body.name)?,
                normal: None,
                surface: None,
                material: Material::PLANET.with_haze(haze_strength(&body.name, glow)),
                model: model_matrix_rebased(
                    &body.dcm_j2000_to_body,
                    body.position,
                    pose.r_cn,
                    Vec3::new(body.radius_m, body.radius_m, body.radius_m),
                ),
            })
        })
        .collect()
}

/// Where the sun is and which planets can block it.
struct Sunlight<'a> {
    /// Inertial sun center, if known.
    sun: Option<Vec3>,
    /// Drawn planet centers and radii.
    occluders: &'a [(Vec3, f64)],
}

impl Sunlight<'_> {
    /// Share of the sun's disc visible from `point`; full sun when the sun is unknown.
    fn at(&self, point: Vec3) -> f64 {
        self.sun.map_or(1.0, |sun| eclipse::sunlit_fraction(point, sun, self.occluders))
    }
}

/// Append a draw instance per loaded spacecraft mesh to `out`; returns each drawn craft's
/// position and bounding radius.
///
/// A spacecraft whose hull contains the camera is skipped; its interior would fill the view.
fn craft_instances<'a>(
    gpu: &'a SceneGpu,
    placed: &[(&SpacecraftState, ResolvedModel)],
    pose: &WorldPose,
    lighting: &Sunlight<'_>,
    camera_id: i64,
    out: &mut Vec<PlanetInstance<'a>>,
) -> Vec<(Vec3, f64)> {
    let mut bounds = Vec::new();
    for (craft, model) in placed {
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
        let c_bn = craft_attitude(&craft.sigma_bn, &model.turn);
        let material = Material::CRAFT.eclipsed(lighting.at(craft.position));
        let placed = model_matrix_rebased(&c_bn, craft.position + offset_n, pose.r_cn, model.scale);
        for part in &craft_mesh.parts {
            out.push(PlanetInstance {
                mesh: &part.mesh,
                albedo: &part.albedo,
                normal: None,
                surface: part.finish.as_ref().map(CraftFinish::surface),
                material,
                model: placed,
            });
        }
        bounds.push((craft.position, extent));
    }
    bounds
}

/// Place a camera in the inertial frame from its parent spacecraft (MRP) or body (DCM).
fn camera_pose(store: &SceneStore, config: &CameraConfig) -> Option<WorldPose> {
    if let Some(spacecraft) = store.spacecraft(&config.parent_name) {
        return Some(config.world_pose(&spacecraft.sigma_bn, spacecraft.position));
    }
    store.body(&config.parent_name).map_or_else(
        || {
            warn!(
                camera_id = config.camera_id,
                parent = %config.parent_name,
                "camera parent not found in any scene message"
            );
            None
        },
        |body| Some(config.world_pose_dcm(&body.dcm_j2000_to_body, body.position)),
    )
}

/// Inertial sun center: the sun body if present, else computed from the epoch and sim time.
fn sun_position(store: &SceneStore, tick: &SceneTick) -> Option<Vec3> {
    store
        .body("sun")
        .map(|body| body.position)
        .or_else(|| store.epoch().map(|epoch| sun::position_m(&epoch, tick.sim_time_ns)))
}

/// Unit inertial direction to the sun from `origin`, given its center from [`sun_position`].
fn sun_direction(center: Option<Vec3>, origin: Vec3) -> Vec3 {
    center.map_or_else(
        || {
            warn!("no sun body in the scene and no run epoch; lighting along +z");
            Vec3::new(0.0, 0.0, 1.0)
        },
        |position| {
            let delta =
                Vec3::new(position.x - origin.x, position.y - origin.y, position.z - origin.z);
            delta.normalized().or_else(|| position.normalized()).unwrap_or(Vec3::new(0.0, 0.0, 1.0))
        },
    )
}

/// Cosine of the angle between the boresight and a corner of the view.
fn corner_cos(fov_y_rad: f64, width: u32, height: u32) -> f64 {
    let tan_y = (fov_y_rad / 2.0).tan();
    let tan_x = tan_y * f64::from(width) / f64::from(height);
    1.0 / tan_x.mul_add(tan_x, tan_y.mul_add(tan_y, 1.0)).sqrt()
}

/// Near and far depth planes enclosing the visible part of every drawn body and spacecraft.
///
/// Planes bound depth along the boresight. A visible point at range `r` lies at least
/// `r * corner_cos` deep, so a sphere off to the side does not pull the near plane to the camera.
fn depth_bounds(
    pose: &WorldPose,
    corner_cos: f64,
    bodies: &[CelestialBodyState],
    crafts: &[(Vec3, f64)],
) -> (f64, f64) {
    let [_, _, boresight] = pose.c_cn.0;
    let boresight = Vec3::new(boresight[0], boresight[1], boresight[2]);
    let spheres = bodies
        .iter()
        .filter(|body| drawable(body))
        .map(|body| (body.position, body.radius_m))
        .chain(crafts.iter().copied());
    let mut near = f64::INFINITY;
    let mut far: f64 = 0.0;
    for (position, radius) in spheres {
        let delta =
            Vec3::new(position.x - pose.r_cn.x, position.y - pose.r_cn.y, position.z - pose.r_cn.z);
        let depth = delta.dot(&boresight);
        if depth + radius <= 0.0 {
            continue;
        }
        near = near.min((depth - radius).max((delta.norm() - radius) * corner_cos));
        far = far.max(depth + radius);
    }
    if far <= 0.0 {
        (0.1, 1.0)
    } else {
        // A camera inside a sphere gives a non-positive `near`.
        (near.max(1e-3), far.mul_add(1.001, 1.0))
    }
}

/// Accept a frame size only if both sides fit `(0, MAX_DIMENSION]`; `what` names it in the log.
fn checked_dimensions(resolution: [i64; 2], what: &str) -> Option<(u32, u32)> {
    let fits =
        |side: i64| u32::try_from(side).ok().filter(|side| (1..=MAX_DIMENSION).contains(side));
    if let (Some(width), Some(height)) = (fits(resolution[0]), fits(resolution[1])) {
        return Some((width, height));
    }
    let [width, height] = resolution;
    warn!(width, height, "rejecting out-of-range {what}");
    None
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
        let dir = sun_direction(sun_position(&store, tick), Vec3::ZERO);
        assert!((dir.x + 1.0).abs() < 1e-12, "{dir:?}");
    }

    #[test]
    fn glow_strength_follows_the_body_dictionary_exactly() {
        assert_eq!(haze_strength("Earth", true), Some(15.0));
        assert_eq!(haze_strength("Mars", true), Some(10.0));
        assert_eq!(haze_strength("Moon", true), None);
        assert_eq!(haze_strength("earth", true), Some(15.0), "body names match case-insensitively");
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
        let dir = sun_direction(sun_position(&store, tick), Vec3::ZERO);
        assert!(dir.x > 0.9995, "equinox sun: {dir:?}");
    }

    /// [`corner_cos`] for a square 60 degree view.
    const SQUARE_60: f64 = 0.774_596_669_241_483_4;

    /// A camera at the origin looking along inertial `+x`.
    fn looking_along_x() -> WorldPose {
        WorldPose {
            c_cn: Mat3([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            r_cn: Vec3::ZERO,
        }
    }

    #[test]
    fn depth_planes_bracket_the_nearest_surface_and_far_limb() {
        let store = store_with(vec![body_msg("Sun", 1.0e11), body_msg("Earth", 7_000_000.0)]);
        let bodies: Vec<_> = store
            .tick()
            .expect("tick")
            .bodies
            .iter()
            .filter(|body| drawable(body))
            .cloned()
            .collect();
        let (near, far) = depth_bounds(&looking_along_x(), SQUARE_60, &bodies, &[]);
        // Earth center at 7000 km: planes span 636 km to 13.4 million km, sun excluded.
        assert!((near - (7_000_000.0 - 6_378_136.6)).abs() < 1.0, "{near}");
        assert!(far > 13.37e6 && far < 13.38e7, "{far}");
    }

    #[test]
    fn the_near_plane_keeps_an_off_axis_craft_whole() {
        // 20 m away, 30 degrees off the boresight: its nearest point is 12.3 m deep, not 18 m.
        let angle = 30f64.to_radians();
        let craft = (Vec3::new(20.0 * angle.cos(), 20.0 * angle.sin(), 0.0), 5.0);
        let (near, far) = depth_bounds(&looking_along_x(), SQUARE_60, &[], &[craft]);
        let depth = 20.0 * angle.cos();
        assert!(
            near <= depth - 5.0,
            "near plane {near} m cuts a craft whose front is {} m deep",
            depth - 5.0
        );
        assert!(
            far >= depth + 5.0,
            "far plane {far} m cuts a craft whose back is {} m deep",
            depth + 5.0
        );
    }

    #[test]
    fn corner_cos_spans_the_view_diagonal() {
        assert!((corner_cos(60f64.to_radians(), 512, 512) - SQUARE_60).abs() < 1e-12);
        let wide = corner_cos(60f64.to_radians(), 1024, 512);
        assert!(wide < SQUARE_60, "a wider view reaches further off-axis: {wide}");
    }

    #[test]
    fn a_planet_beside_the_view_keeps_the_near_plane_off_the_camera() {
        // Earth's center 90 degrees off the boresight, its surface 622 km away.
        let pose = looking_along_x();
        let earth = {
            let mut state = CelestialBodyState::from_pb(&body_msg("Earth", 0.0)).expect("earth");
            state.position = Vec3::new(0.0, 7_000_000.0, 0.0);
            state.radius_m = 6_378_136.6;
            state
        };
        let (near, _) = depth_bounds(&pose, SQUARE_60, &[earth], &[]);
        let surface = 7_000_000.0 - 6_378_136.6;
        assert!((near - surface * SQUARE_60).abs() < 1.0, "near plane {near} m");
    }

    #[test]
    fn a_craft_behind_the_camera_does_not_pull_the_near_plane_in() {
        let ahead = (Vec3::new(1_000.0, 0.0, 0.0), 5.0);
        let behind = (Vec3::new(-10.0, 0.0, 0.0), 5.0);
        let (near, _) = depth_bounds(&looking_along_x(), SQUARE_60, &[], &[ahead, behind]);
        assert!((near - 995.0).abs() < 1e-9, "near plane {near} m, expected 995 m");
    }

    #[test]
    fn an_empty_scene_keeps_a_sane_frustum() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let (near, far) = depth_bounds(&pose, SQUARE_60, &[], &[]);
        assert!((near - 0.1).abs() < 1e-12 && (far - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dimensions_outside_the_bounds_are_rejected() {
        assert_eq!(checked_dimensions([640, 480], "camera resolution"), Some((640, 480)));
        assert_eq!(checked_dimensions([0, 480], "camera resolution"), None);
        assert_eq!(checked_dimensions([8193, 480], "camera resolution"), None);
        assert_eq!(checked_dimensions([-1, 480], "camera resolution"), None);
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
    fn a_part_is_drawn_only_when_something_names_its_model() {
        let part = |name: &str, key: &str| pb::viz_message::Spacecraft {
            parent_spacecraft_name: "chief".into(),
            ..craft_msg(name, key)
        };
        let mut store = SceneStore::new();
        store.apply(&pb::VizMessage {
            current_time: Some(pb::viz_message::TimeStamp {
                frame_number: 1,
                sim_time_elapsed: 0.0,
            }),
            spacecraft: vec![
                craft_msg("chief", ""),
                part("chief_array", ""),
                part("chief_boom", ""),
                part("chief_dish", "6USat"),
            ],
            settings: Some(pb::viz_message::VizSettingsPb {
                custom_models: vec![pb::viz_message::CustomModel {
                    model_path: "CUBE".into(),
                    sim_bodies_to_modify: vec!["chief_array".into()],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        });
        let tick = store.tick().expect("tick");
        let shown: Vec<&str> = tick
            .spacecraft
            .iter()
            .filter(|craft| drawn(&store, craft))
            .map(|craft| craft.name.as_str())
            .collect();
        assert_eq!(
            shown,
            ["chief", "chief_array", "chief_dish"],
            "a vehicle always draws, a part only with a custom model or a model key"
        );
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
        assert_eq!(plain.color, None, "a dictionary model names no colour over its materials");
        assert_eq!(
            plain.fallback, BUILTIN_CRAFT,
            "without a material it takes the reference's own model paint, not the \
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
        let near = |got: Vec3, want: Vec3| {
            assert!((got - want).norm() < 1e-12, "{got:?} vs {want:?}");
        };
        near(at(Vec3::new(0.0, 0.0, 90.0), x_axis), y_axis);
        near(at(Vec3::new(90.0, 0.0, 0.0), y_axis), z_axis);
        near(at(Vec3::new(0.0, 90.0, 0.0), z_axis), x_axis);
        // Intrinsic Z, X, Y at 90 deg each maps +y to +z.
        near(at(Vec3::new(90.0, 90.0, 90.0), y_axis), z_axis);
    }

    /// The one mesh of a model whose file names no material.
    fn only_mesh(catalog: &Catalog, source: &str) -> Result<ObjMesh, String> {
        let mut parts = load_craft_parts(catalog, source)?;
        assert_eq!(parts.len(), 1, "{source} has one part");
        Ok(parts.remove(0).mesh)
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

        let overlay = only_mesh(&catalog, "6usat").expect("overlay mesh");
        assert_eq!(overlay.vertices.len(), 3);
        assert_eq!(only_mesh(&Catalog::default(), "CUBE").expect("cube").vertices.len(), 24);
        assert!(only_mesh(&catalog, "bsksat").expect("built-in").vertices.len() > 3);
        assert!(only_mesh(&Catalog::default(), "not-a-model").is_err());
        let path = dir.join("disk.obj");
        std::fs::write(&path, "v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n").expect("disk obj");
        let from_disk =
            only_mesh(&Catalog::default(), path.to_str().expect("utf8")).expect("disk mesh");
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
        let (near_planet, far_planet) = depth_bounds(&pose, SQUARE_60, &bodies, &[]);
        let (near_craft, far_craft) =
            depth_bounds(&pose, SQUARE_60, &bodies, &[(Vec3::new(0.0, 0.0, 215.0), 2.0)]);
        assert!((near_craft - 213.0).abs() < 0.1, "{near_craft} vs {near_planet}");
        assert!((far_craft - far_planet).abs() < 1.0, "{far_craft} vs {far_planet}");
    }

    /// The transpose of `[BN]` carries body axes to inertial, as Basilisk's `MRP2C` does.
    #[test]
    fn a_yawed_craft_is_drawn_where_basilisk_puts_it() {
        // The MRP for +90 deg about +y.
        let yaw_90 = Vec3::new(0.0, (22.5f64).to_radians().tan(), 0.0);
        let to_inertial = mat_transpose(&craft_attitude(&yaw_90, &Mat3::IDENTITY));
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

    /// `CustomModel.rotation` applies in the body frame, before the body attitude.
    #[test]
    fn the_cad_rotation_is_applied_before_the_body_turns() {
        let level = Vec3::ZERO;
        let rolled = Vec3::new(0.0, 0.0, 90.0);
        let mesh_x = mat_transpose(&craft_attitude(&level, &euler_turn(rolled)))
            .mul_vec(&Vec3::new(1.0, 0.0, 0.0));
        assert!((mesh_x.y - 1.0).abs() < 1e-12, "mesh +x after a +90 deg CAD roll: {mesh_x:?}");

        let yaw_90 = Vec3::new(0.0, (22.5f64).to_radians().tan(), 0.0);
        let both = mat_transpose(&craft_attitude(&yaw_90, &euler_turn(rolled)))
            .mul_vec(&Vec3::new(1.0, 0.0, 0.0));
        assert!((both.y - 1.0).abs() < 1e-12, "mesh +x through both turns: {both:?}");
    }

    // Paint resolution.

    /// A temporary directory with `craft.obj`, optionally `craft.mtl` and a solid `paint.png`.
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

    /// Gives each parallel test its own directory.
    static PAINT_DIR_SERIAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// A mesh with texture coordinates.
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
            turn: Mat3::IDENTITY,
            scale: Vec3::new(1.0, 1.0, 1.0),
            color,
            fallback: CRAFT_GRAY,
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
            None,
            MAPPED_OBJ.contains("vt"),
        );
        assert!(
            matches!(paint, Paint::Flat([51, 153, 230, 255])),
            "the material's colour should paint the mesh: {paint:?}"
        );
    }

    #[test]
    fn the_message_colour_overrides_the_material_colour() {
        let dir = paint_dir(
            "message-wins",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.2 0.6 0.9\n"),
            None,
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, Some([200, 30, 10, 255]), None),
            None,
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
            None,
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
    fn the_message_texture_overrides_the_material_texture() {
        let dir = paint_dir(
            "named",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            // The file's own map is unreachable, so this passes only if the named image wins.
            Some("newmtl hull\nmap_Kd nowhere.png\nKd 0.0 0.0 0.0\n"),
            Some([7, 8, 9, 255]),
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, None, Some(&dir.join("paint.png"))),
            None,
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
            None,
            true,
        );
        assert!(
            matches!(paint, Paint::Flat([128, 128, 64, 255])),
            "an unreadable named image must fall through to the file: {paint:?}"
        );
    }

    #[test]
    fn a_mesh_without_texture_coordinates_is_never_painted_with_an_image() {
        let dir = paint_dir("unmapped", MAPPED_OBJ, None, Some([7, 8, 9, 255]));
        let model = model_from(&dir, Some([11, 22, 33, 255]), Some(&dir.join("paint.png")));
        let paint = resolve_paint(&Catalog::default(), &model, None, false);
        assert!(
            matches!(paint, Paint::Flat([11, 22, 33, 255])),
            "the colour, never one texel: {paint:?}"
        );
        // With nothing named, the default gray.
        let bare = model_from(&dir, None, Some(&dir.join("paint.png")));
        assert!(
            matches!(resolve_paint(&Catalog::default(), &bare, None, false), Paint::Flat(c) if c == CRAFT_GRAY)
        );
    }

    #[test]
    fn a_missing_material_file_falls_back_to_the_message_colour() {
        let dir = paint_dir(
            "missing-mtl",
            &format!("mtllib absent.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            None,
            None,
        );
        let paint = resolve_paint(
            &Catalog::default(),
            &model_from(&dir, Some([1, 2, 3, 255]), None),
            None,
            true,
        );
        assert!(matches!(paint, Paint::Flat([1, 2, 3, 255])), "{paint:?}");
        let unpainted = model_from(&dir, None, None);
        assert!(matches!(
            resolve_paint(&Catalog::default(), &unpainted, None, true),
            Paint::Flat(c) if c == CRAFT_GRAY
        ));
    }

    #[test]
    fn each_material_paints_its_own_faces() {
        let dir = paint_dir(
            "several",
            "mtllib craft.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl hull\nf 1 2 3\n\
             usemtl engine\nf 1 3 2\n",
            Some("newmtl hull\nKd 0.8 0.1 0.1\nnewmtl engine\nKd 0.1 0.1 0.8\n"),
            None,
        );
        let model = model_from(&dir, None, None);
        let parts = load_craft_parts(&Catalog::default(), &model.source).expect("mesh loads");
        let paints: Vec<Paint> = parts
            .iter()
            .map(|part| resolve_paint(&Catalog::default(), &model, part.material.as_deref(), false))
            .collect();
        assert!(
            matches!(
                paints.as_slice(),
                [Paint::Flat([204, 26, 26, 255]), Paint::Flat([26, 26, 204, 255])]
            ),
            "hull red, engine blue: {paints:?}"
        );
    }

    #[test]
    fn faces_before_any_material_take_the_first_declared() {
        let dir = paint_dir(
            "unnamed",
            "mtllib craft.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
            Some("newmtl hull\nKd 0.8 0.1 0.1\nnewmtl engine\nKd 0.1 0.1 0.8\n"),
            None,
        );
        let paint = resolve_paint(&Catalog::default(), &model_from(&dir, None, None), None, false);
        assert!(matches!(paint, Paint::Flat([204, 26, 26, 255])), "{paint:?}");
    }

    #[test]
    fn a_dictionary_key_paints_with_its_own_material_and_gray_only_without_one() {
        let dir = paint_dir(
            "dictionary",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.8 0.1 0.1\n"),
            None,
        );
        let key = dir.join("craft.obj").to_string_lossy().into_owned();
        let craft = SpacecraftState::from_pb(&craft_msg("sat", &key)).expect("a spacecraft");
        let model = resolve_model(&SceneStore::default(), &craft);
        assert_eq!(model.color, None, "a dictionary key names no colour");
        let paint = resolve_paint(&Catalog::default(), &model, Some("hull"), false);
        assert!(matches!(paint, Paint::Flat([204, 26, 26, 255])), "the file's red: {paint:?}");
        let bare = paint_dir("dictionary-bare", MAPPED_OBJ, None, None);
        let unpainted = ResolvedModel {
            source: bare.join("craft.obj").to_string_lossy().into_owned(),
            ..model
        };
        let paint = resolve_paint(&Catalog::default(), &unpainted, None, false);
        assert!(matches!(paint, Paint::Flat(c) if c == BUILTIN_CRAFT), "{paint:?}");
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
        assert_eq!(cache_key(&one.source.clone(), one.color, None), one.key);
    }

    #[test]
    fn a_tint_multiplies_each_channel_and_keeps_the_images_alpha() {
        let painted = tinted(&[255, 255, 255, 255, 128, 200, 64, 40], [255, 128, 0, 255]);
        assert_eq!(painted[..4], [255, 128, 0, 255]);
        assert_eq!(painted[4..8], [128, 100, 0, 40]);
    }

    /// Write a 2x2 image of `color` beside a paint directory's mesh.
    fn image_beside(dir: &Path, name: &str, color: [u8; 4]) {
        image::RgbaImage::from_pixel(2, 2, image::Rgba(color))
            .save(dir.join(name))
            .expect("image written");
    }

    #[test]
    // Parsed decimals compare exactly.
    #[allow(clippy::float_cmp)]
    fn a_material_finish_carries_metal_roughness_emission_and_its_maps() {
        let dir = paint_dir(
            "finish",
            &format!("mtllib craft.mtl\nusemtl foil\n{MAPPED_OBJ}"),
            Some("newmtl foil\nPr 0.3\nPm 0.9\nKe 0.5 0 0\nmap_Pr orm.png\nmap_Pm orm.png\nnorm n.png\nmap_Ke glow.png\n"),
            None,
        );
        image_beside(&dir, "orm.png", [0, 128, 255, 255]);
        image_beside(&dir, "n.png", [128, 128, 255, 255]);
        image_beside(&dir, "glow.png", [255, 0, 0, 255]);
        let finish =
            resolve_finish(&Catalog::default(), &model_from(&dir, None, None), Some("foil"), true)
                .expect("a PBR material has a finish");
        assert!(finish.pbr);
        assert_eq!(
            (finish.roughness, finish.metallic, finish.emission),
            (0.3, 0.9, [0.5, 0.0, 0.0])
        );
        for (what, map) in [
            ("roughness", &finish.roughness_map),
            ("metalness", &finish.metallic_map),
            ("normal", &finish.normal),
            ("emissive", &finish.emissive_map),
        ] {
            assert!(map.is_some(), "the {what} map loads");
        }
        let unmapped =
            resolve_finish(&Catalog::default(), &model_from(&dir, None, None), Some("foil"), false)
                .expect("the factors stand without texture coordinates");
        assert!(
            unmapped.normal.is_none() && unmapped.roughness_map.is_none(),
            "maps need texture coordinates"
        );
    }

    #[test]
    fn a_plain_material_has_no_finish() {
        let dir = paint_dir(
            "plain",
            &format!("mtllib craft.mtl\nusemtl hull\n{MAPPED_OBJ}"),
            Some("newmtl hull\nKd 0.2 0.6 0.9\n"),
            None,
        );
        assert!(resolve_finish(
            &Catalog::default(),
            &model_from(&dir, None, None),
            Some("hull"),
            true
        )
        .is_none());
    }

    #[test]
    // Parsed decimals compare exactly.
    #[allow(clippy::float_cmp)]
    fn a_metalness_map_alone_makes_the_factor_one() {
        let dir = paint_dir(
            "metalmap",
            &format!("mtllib craft.mtl\nusemtl m\n{MAPPED_OBJ}"),
            Some("newmtl m\nmap_Pm m.png\n"),
            None,
        );
        image_beside(&dir, "m.png", [0, 0, 255, 255]);
        let finish = resolve_finish(&Catalog::default(), &model_from(&dir, None, None), None, true)
            .expect("finish");
        assert_eq!((finish.roughness, finish.metallic), (1.0, 1.0), "glTF's defaults under a map");
    }

    #[test]
    fn a_grey_bump_map_is_a_height_map_and_a_coloured_one_a_normal_map() {
        for (color, normal) in [([128, 128, 128, 255], false), ([128, 128, 255, 255], true)] {
            let dir = paint_dir(
                "bump",
                &format!("mtllib craft.mtl\nusemtl b\n{MAPPED_OBJ}"),
                Some("newmtl b\nmap_Bump -bm 1.0 b.png\n"),
                None,
            );
            image_beside(&dir, "b.png", color);
            let finish =
                resolve_finish(&Catalog::default(), &model_from(&dir, None, None), None, true);
            assert_eq!(finish.is_some_and(|f| f.normal.is_some()), normal, "bump image {color:?}");
        }
    }

    #[test]
    // One minus a parsed decimal compares exactly.
    #[allow(clippy::float_cmp)]
    fn texture_v_is_flipped_for_sampling() {
        let mesh = parse_obj_parts(MAPPED_OBJ.as_bytes()).expect("parses").remove(0).mesh;
        let data = to_mesh_data(&mesh);
        let uvs: Vec<[f32; 2]> = data.vertices.chunks_exact(12).map(|v| [v[8], v[9]]).collect();
        let obj: Vec<[f32; 2]> = mesh.vertices.iter().map(|v| v.uv).collect();
        for (sampled, written) in uvs.iter().zip(&obj) {
            assert_eq!(*sampled, [written[0], 1.0 - written[1]], "OBJ v up is sampled v down");
        }
    }
}
