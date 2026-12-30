//! Casts rays at the scene for ranging sensors, on the processor.
//!
//! The spacecraft are the ones `scene-models` places for the renderer, so a sensor and a
//! camera see the same surfaces. The carrier blocks no ray that starts within its bounding
//! sphere. Where each spacecraft is comes with the rays: a scene
//! message is only as new as the last image. Planets are not cast at.

pub mod bvh;

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::thread;

use bvh::{Bvh, Ray};
use scene_assets::Catalog;
use scene_core::math::{mat_transpose, mrp_to_dcm, Mat3, Vec3};
use scene_core::scene::{SceneStore, SpacecraftState};
use scene_io::builtin::builtin;
use scene_models::{
    craft_attitude, load_craft_parts, placed_models, resolve_paint, whole, Paint, ResolvedModel,
};
use thiserror::Error;
use tracing::{debug, warn};
use viz_wire::scan::{CraftPose, ScanReply, ScanRequest, ScanSlice};

/// Fewest rays worth a thread of their own.
const RAYS_PER_THREAD: usize = 512;

/// Why a scan is refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ScanError {
    /// No scene message has arrived.
    #[error("there is no scene to scan yet")]
    NoScene,
    /// A spacecraft of the scene has no pose, so where it is at the scan is unknown.
    #[error("the scan does not place {0}, which the scene draws")]
    Unplaced(String),
    /// A named spacecraft is not in the scene.
    #[error("the scene has no spacecraft {0}")]
    Unknown(String),
    /// A vector without three finite values.
    #[error("{0} is not a vector of three finite values")]
    BadVector(&'static str),
}

/// One material's faces of a model.
struct Part {
    /// First of its triangles in the model.
    first: u32,
    paint: Paint,
}

/// A model ready to be cast at.
struct Shape {
    tree: Bvh,
    /// Texture coordinates of each triangle's corners.
    uvs: Vec<[[f32; 2]; 3]>,
    normals: Vec<Vec3>,
    parts: Vec<Part>,
    /// Distance of the farthest vertex from the model's origin.
    radius: f64,
}

impl Shape {
    /// Load a model as the renderer does, the bskSat default standing in for an unusable one.
    fn load(catalog: &Catalog, model: &ResolvedModel) -> Self {
        let loaded = load_craft_parts(catalog, &model.source).unwrap_or_else(|reason| {
            warn!(model = %model.source, %reason, "craft mesh unavailable; scanning bskSat default");
            whole(builtin("").expect("the default is built in"))
        });
        let mut triangles = Vec::new();
        let mut uvs = Vec::new();
        let mut parts = Vec::new();
        for part in &loaded {
            parts.push(Part {
                first: triangles.len() as u32,
                paint: resolve_paint(catalog, model, part.material.as_deref(), part.mesh.has_uvs()),
            });
            for corners in part.mesh.indices.chunks_exact(3) {
                let vertex = |k: usize| &part.mesh.vertices[corners[k] as usize];
                let place = |k: usize| {
                    let [x, y, z] = vertex(k).position.map(f64::from);
                    Vec3::new(x, y, z)
                };
                triangles.push([place(0), place(1), place(2)]);
                uvs.push([vertex(0).uv, vertex(1).uv, vertex(2).uv]);
            }
        }
        let normals = triangles.iter().map(|[a, b, c]| (*b - *a).cross(&(*c - *a))).collect();
        let radius = triangles.iter().flatten().map(Vec3::norm).fold(0.0, f64::max);
        Self { tree: Bvh::new(&triangles), uvs, normals, parts, radius }
    }

    /// Diffuse reflectance where a ray met the model.
    fn reflectance(&self, hit: &bvh::Hit) -> f32 {
        let part = self.parts.partition_point(|part| part.first <= hit.triangle).saturating_sub(1);
        let [r, g, b] = match &self.parts[part].paint {
            Paint::Flat([r, g, b, _]) => [*r, *g, *b],
            Paint::Mapped { image, tint } => {
                let [a, b, c] = self.uvs[hit.triangle as usize];
                let mix = |k: usize| {
                    let (a, b, c) = (f64::from(a[k]), f64::from(b[k]), f64::from(c[k]));
                    hit.v.mul_add(c - a, hit.u.mul_add(b - a, a)).rem_euclid(1.0)
                };
                // An OBJ's v runs up its image.
                let column = ((mix(0) * f64::from(image.width)) as u32).min(image.width - 1);
                let row = (((1.0 - mix(1)) * f64::from(image.height)) as u32).min(image.height - 1);
                let at = (row as usize * image.width as usize + column as usize) * 4;
                let texel = |k: usize| {
                    (u32::from(image.rgba[at + k]) * u32::from(tint[k]) / 255).min(255) as u8
                };
                [texel(0), texel(1), texel(2)]
            }
        };
        let linear = |c: u8| {
            let c = f32::from(c) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        (linear(r) + linear(g) + linear(b)) / 3.0
    }
}

/// A model where one spacecraft wears it at one instant.
struct Placed<'a> {
    shape: &'a Shape,
    /// The spacecraft, by its place in the scene.
    craft: usize,
    /// Inertial position of the model's origin \[m\].
    position: Vec3,
    c_mn: Mat3,
    scale: Vec3,
}

impl Placed<'_> {
    /// Where a ray first meets the model, nearer than `limit`.
    ///
    /// The scaled model frame keeps distances along the ray, so `t` is metres.
    fn first(&self, ray: &Ray, limit: f64) -> Option<bvh::Hit> {
        let shrink =
            |v: Vec3| Vec3::new(v.x / self.scale.x, v.y / self.scale.y, v.z / self.scale.z);
        let local = Ray {
            origin: shrink(self.c_mn.mul_vec(&(ray.origin - self.position))),
            along: shrink(self.c_mn.mul_vec(&ray.along)),
        };
        self.shape.tree.first(&local, limit)
    }

    /// Cosine between a ray and the surface it met.
    fn incidence(&self, along: &Vec3, hit: &bvh::Hit) -> f32 {
        let n = self.shape.normals[hit.triangle as usize];
        // A normal scales by the inverse of the model's scale.
        let n = Vec3::new(n.x / self.scale.x, n.y / self.scale.y, n.z / self.scale.z);
        n.normalized().map_or(0.0, |n| self.c_mn.mul_vec(along).dot(&n).abs() as f32)
    }
}

/// What one ray met.
#[derive(Clone, Copy, Debug, Default)]
struct Return {
    range_m: f64,
    incidence: f32,
    reflectance: f32,
    /// One more than the spacecraft's place in the scene; 0 for none.
    craft: u32,
}

/// Casts scans, keeping each model it has loaded.
#[derive(Default)]
pub struct Scanner {
    shapes: HashMap<String, Shape>,
}

impl std::fmt::Debug for Scanner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scanner").field("shapes", &self.shapes.len()).finish()
    }
}

impl Scanner {
    /// A scanner that has loaded nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cast a request's rays and answer it, with the reason when it is refused.
    pub fn answer(
        &mut self,
        catalog: &Catalog,
        store: &SceneStore,
        request: &ScanRequest,
    ) -> ScanReply {
        match self.scan(catalog, store, request) {
            Ok(reply) => {
                let met = reply.range_m.iter().copied().filter(|&range| range > 0.0);
                debug!(
                    carrier = %request.carrier,
                    rays = reply.range_m.len(),
                    met = met.clone().count(),
                    nearest_m = met.fold(f64::INFINITY, f64::min),
                    "scan"
                );
                reply
            }
            Err(why) => {
                warn!(carrier = %request.carrier, %why, "scan refused");
                ScanReply::refused(why.to_string())
            }
        }
    }

    /// Cast a request's rays.
    ///
    /// # Errors
    ///
    /// [`ScanError`] when the request does not place the whole scene, or is malformed.
    pub fn scan(
        &mut self,
        catalog: &Catalog,
        store: &SceneStore,
        request: &ScanRequest,
    ) -> Result<ScanReply, ScanError> {
        let tick = store.tick().ok_or(ScanError::NoScene)?;
        if !tick.spacecraft.iter().any(|craft| craft.name == request.carrier) {
            return Err(ScanError::Unknown(request.carrier.clone()));
        }
        let models = placed_models(store, tick);
        for (_, model) in &models {
            if !self.shapes.contains_key(&model.key) {
                self.shapes.insert(model.key.clone(), Shape::load(catalog, model));
            }
        }
        let place = |craft: &SpacecraftState| {
            tick.spacecraft.iter().position(|c| std::ptr::eq(c, craft)).unwrap_or_default()
        };
        let mut returns = Vec::new();
        for slice in &request.slices {
            let poses = poses(slice, &tick.spacecraft)?;
            let origin = vector(&slice.origin, "a slice's origin")?;
            let mut placed = Vec::with_capacity(models.len());
            for (craft, model) in &models {
                let (position, sigma) = *poses
                    .get(craft.name.as_str())
                    .ok_or_else(|| ScanError::Unplaced(craft.name.clone()))?;
                let shape = &self.shapes[&model.key];
                // The renderer does not draw a craft around its own camera either.
                let extent = shape.radius.mul_add(model.scale_max(), model.offset.norm());
                if craft.name == request.carrier && (origin - position).norm() < extent {
                    continue;
                }
                placed.push(Placed {
                    shape,
                    craft: place(craft),
                    position: position + mat_transpose(&mrp_to_dcm(&sigma)).mul_vec(&model.offset),
                    c_mn: craft_attitude(&sigma, &model.turn),
                    scale: model.scale,
                });
            }
            let mut rays = Vec::with_capacity(slice.directions.len() / 3);
            for direction in slice.directions.chunks(3) {
                rays.push(Ray { origin, along: vector(direction, "a direction")? });
            }
            returns.extend(cast(&placed, &rays, request.max_range_m));
        }
        Ok(ScanReply {
            range_m: returns.iter().map(|r| r.range_m).collect(),
            incidence: returns.iter().map(|r| r.incidence).collect(),
            reflectance: returns.iter().map(|r| r.reflectance).collect(),
            craft: returns.iter().map(|r| r.craft as i32 - 1).collect(),
            names: tick.spacecraft.iter().map(|craft| craft.name.clone()).collect(),
            error: String::new(),
        })
    }
}

/// Each named spacecraft's position and attitude; one the scene lacks is refused.
fn poses<'a>(
    slice: &'a ScanSlice,
    scene: &[SpacecraftState],
) -> Result<HashMap<&'a str, (Vec3, Vec3)>, ScanError> {
    let mut out = HashMap::with_capacity(slice.poses.len());
    for CraftPose { name, position, sigma } in &slice.poses {
        if !scene.iter().any(|craft| craft.name == *name) {
            return Err(ScanError::Unknown(name.clone()));
        }
        let at = vector(position, "a position")?;
        out.insert(name.as_str(), (at, vector(sigma, "an attitude")?));
    }
    Ok(out)
}

fn vector(values: &[f64], what: &'static str) -> Result<Vec3, ScanError> {
    match *values {
        [x, y, z] if x.is_finite() && y.is_finite() && z.is_finite() => Ok(Vec3::new(x, y, z)),
        _ => Err(ScanError::BadVector(what)),
    }
}

/// Cast rays on as many threads as they are worth; the returns are in ray order.
fn cast(placed: &[Placed<'_>], rays: &[Ray], limit: f64) -> Vec<Return> {
    let one = |ray: &Ray| {
        let mut best: Option<(&Placed<'_>, bvh::Hit)> = None;
        for model in placed {
            let reach = best.as_ref().map_or(limit, |(_, hit)| hit.t);
            if let Some(hit) = model.first(ray, reach) {
                best = Some((model, hit));
            }
        }
        best.map_or_else(Return::default, |(model, hit)| Return {
            range_m: hit.t,
            incidence: model.incidence(&ray.along, &hit),
            reflectance: model.shape.reflectance(&hit),
            craft: model.craft as u32 + 1,
        })
    };
    let threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let share = rays.len().div_ceil(threads).max(RAYS_PER_THREAD);
    if rays.len() <= share {
        return rays.iter().map(one).collect();
    }
    thread::scope(|scope| {
        // Collected, so every worker has started before the first is waited for.
        #[expect(clippy::needless_collect)]
        let workers: Vec<_> = rays
            .chunks(share)
            .map(|part| scope.spawn(move || part.iter().map(one).collect::<Vec<_>>()))
            .collect();
        workers.into_iter().flat_map(|w| w.join().expect("a caster does not panic")).collect()
    })
}

#[cfg(test)]
mod tests;
