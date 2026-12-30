//! What a scene's spacecraft look like and where they are, for everything that reads the
//! scene: the renderer draws these models and the scanner casts rays at them.
//!
//! Resolves each spacecraft entry to a model, its placement and its paint, from the
//! message's `CustomModel`s, model keys and multi-shapes and the assets directory.

use std::path::{Path, PathBuf};

use scene_assets::Catalog;
use scene_core::math::{mat_mul, mat_transpose, mrp_to_dcm, Mat3, Vec3};
use scene_core::scene::{CustomModelSpec, SceneStore, SceneTick, ShapeState, SpacecraftState};
use scene_io::builtin::{builtin, primitive_model};
use scene_io::mtl::parse_mtl;
use scene_io::obj::{material_request, parse_obj_parts, ObjMesh, ObjPart};
use tracing::warn;

/// A mesh's surface colour before upload.
#[derive(Debug)]
pub enum Paint {
    /// An image multiplied by a tint.
    Mapped {
        /// The image.
        image: scene_assets::DecodedImage,
        /// Colour multiplied over it.
        tint: [u8; 4],
    },
    /// One colour, uploaded as a 1x1 texture.
    Flat([u8; 4]),
}

/// The identity tint.
pub const WHITE: [u8; 4] = [255, 255, 255, 255];

/// Colour for a custom model that names none.
pub const CRAFT_GRAY: [u8; 4] = [136, 136, 136, 255];

/// Colour for built-in dictionary models.
pub const BUILTIN_CRAFT: [u8; 4] = [188, 188, 188, 255];

/// One spacecraft's model, transform and requested colour or texture.
#[derive(Debug, PartialEq)]
pub struct ResolvedModel {
    /// Cache key: the model string, lower-cased.
    pub key: String,
    /// Obj path, primitive name, or built-in model key.
    pub source: String,
    /// Model origin in the body frame \[m\].
    pub offset: Vec3,
    /// Model frame relative to the body frame, `C_MB`.
    pub turn: Mat3,
    /// Per-axis scale in the model frame.
    pub scale: Vec3,
    /// Colour named in the message, if any; it paints over every material.
    pub color: Option<[u8; 4]>,
    /// Colour for faces no material or message colour paints.
    pub fallback: [u8; 4],
    /// Texture path named in the message, if any.
    pub texture: Option<String>,
}

/// Upload cache key: the lower-cased model string plus colour and texture.
pub fn cache_key(source: &str, color: Option<[u8; 4]>, texture: Option<&str>) -> String {
    format!("{}|{color:?}|{texture:?}", source.to_ascii_lowercase())
}

impl ResolvedModel {
    /// The largest per-axis scale factor.
    #[must_use]
    pub const fn scale_max(&self) -> f64 {
        self.scale.x.max(self.scale.y).max(self.scale.z).max(f64::EPSILON)
    }
}

/// Whether a spacecraft entry is drawn: every vehicle, and a part (an entry with a
/// parent) only when a `CustomModel` or model key names how it looks.
pub fn drawn(store: &SceneStore, craft: &SpacecraftState) -> bool {
    craft.parent_name.is_none()
        || store.model_override(&craft.name).is_some()
        || craft.model_key.as_deref().is_some_and(|key| !key.is_empty())
}

/// Resolve a spacecraft's model: a `CustomModel` entry overrides
/// `modelDictionaryKey`; an empty key draws the built-in default.
pub fn resolve_model(store: &SceneStore, craft: &SpacecraftState) -> ResolvedModel {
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
pub fn shape_model(shape: &ShapeState) -> ResolvedModel {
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
pub fn placed_models<'a>(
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
///
/// # Errors
///
/// Why the model gives no mesh: an unreadable or malformed file, or an unknown key.
pub fn load_craft_parts(catalog: &Catalog, source: &str) -> Result<Vec<ObjPart>, String> {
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
///
/// # Errors
///
/// What is malformed in the file.
pub fn obj_parts(bytes: &[u8]) -> Result<Vec<ObjPart>, String> {
    let parts = parse_obj_parts(bytes).map_err(|err| err.to_string())?;
    Ok(parts.into_iter().map(|part| ObjPart { mesh: part.mesh.mirrored_y(), ..part }).collect())
}

/// A mesh with no material, as the one part of its model.
pub fn whole(mesh: ObjMesh) -> Vec<ObjPart> {
    vec![ObjPart { material: None, mesh }]
}

/// Whether a model string names an obj file.
pub fn looks_like_file(source: &str) -> bool {
    source.contains('/')
        || std::path::Path::new(source)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
}

/// The obj bytes and directory for a model string; `None` for primitives and built-ins.
pub fn mesh_file(catalog: &Catalog, source: &str) -> Option<(PathBuf, Vec<u8>)> {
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
pub fn resolve_paint(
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
pub fn file_paint(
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
pub fn file_material(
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
pub fn beside(library: &Path, name: &str) -> Option<PathBuf> {
    let here = Path::new(name);
    Some(if here.is_absolute() { here.to_path_buf() } else { library.parent()?.join(here) })
}

/// What a part's material adds to its paint, before upload.
#[derive(Debug, Default)]
pub struct Finish {
    /// Whether the material states a metal-roughness.
    pub pbr: bool,
    /// Roughness, 0 to 1.
    pub roughness: f32,
    /// Metalness, 0 to 1.
    pub metallic: f32,
    /// Emitted colour.
    pub emission: [f32; 3],
    /// Tangent-space normal map.
    pub normal: Option<scene_assets::DecodedImage>,
    /// Roughness map.
    pub roughness_map: Option<scene_assets::DecodedImage>,
    /// Metalness map.
    pub metallic_map: Option<scene_assets::DecodedImage>,
    /// Emission map.
    pub emissive_map: Option<scene_assets::DecodedImage>,
}

/// The metal-roughness, emission and maps of a part's material; `None` when it has none.
///
/// Maps need texture coordinates. A `map_Bump` image in grey levels is a height map,
/// which is not drawn; in colour it is a normal map.
pub fn resolve_finish(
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
pub fn is_grey(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4).all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2])
}

/// Multiply an RGBA image by a colour per channel, keeping the image's alpha.
pub fn tinted(pixels: &[u8], tint: [u8; 4]) -> Vec<u8> {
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

/// Model-local rotation for `CustomModel.rotation`: intrinsic Z, X, then Y
/// degrees, matching Unity's `Quaternion.Euler`.
pub fn euler_zyx(deg: Vec3) -> Mat3 {
    let (sx, cx) = deg.x.to_radians().sin_cos();
    let (sy, cy) = deg.y.to_radians().sin_cos();
    let (sz, cz) = deg.z.to_radians().sin_cos();
    let rot_x = Mat3([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]);
    let rot_y = Mat3([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]);
    let rot_z = Mat3([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]);
    mat_mul(&rot_y, &mat_mul(&rot_x, &rot_z))
}

/// `C_MB` of a model turned by `CustomModel.rotation` degrees.
pub fn euler_turn(deg: Vec3) -> Mat3 {
    mat_transpose(&euler_zyx(deg))
}

/// A spacecraft mesh's `C_MN` for `model_matrix`: the model's turn on the body attitude.
pub fn craft_attitude(sigma_bn: &Vec3, turn: &Mat3) -> Mat3 {
    mat_mul(turn, &mrp_to_dcm(sigma_bn))
}
