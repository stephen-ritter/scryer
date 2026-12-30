//! A bounding volume hierarchy over one mesh's triangles, in the mesh's own frame.

use scene_core::math::Vec3;

/// Triangles a leaf holds at most.
const LEAF: usize = 4;

/// A ray that starts at `origin` and meets `origin + t * along`.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    /// Where it starts.
    pub origin: Vec3,
    /// Its direction; `t` counts in multiples of its length.
    pub along: Vec3,
}

/// Where a ray meets a triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Distance along the ray, in lengths of its direction.
    pub t: f64,
    /// Index of the triangle.
    pub triangle: u32,
    /// Weight of the triangle's second corner.
    pub u: f64,
    /// Weight of its third.
    pub v: f64,
}

#[derive(Clone, Copy, Debug)]
struct Bounds {
    low: [f64; 3],
    high: [f64; 3],
}

impl Bounds {
    const EMPTY: Self = Self { low: [f64::INFINITY; 3], high: [f64::NEG_INFINITY; 3] };

    fn include(&mut self, point: Vec3) {
        for (axis, value) in [point.x, point.y, point.z].into_iter().enumerate() {
            self.low[axis] = self.low[axis].min(value);
            self.high[axis] = self.high[axis].max(value);
        }
    }

    /// The longest side's axis.
    fn longest(&self) -> usize {
        let side = |axis: usize| self.high[axis] - self.low[axis];
        (0..3).max_by(|&a, &b| side(a).total_cmp(&side(b))).unwrap_or(0)
    }

    /// Where the ray enters, if it does before `limit`.
    fn enters(&self, origin: [f64; 3], inverse: [f64; 3], limit: f64) -> Option<f64> {
        let (mut near, mut far) = (0.0_f64, limit);
        for axis in 0..3 {
            if inverse[axis].is_infinite() {
                // Parallel to these sides: between them all the way, or never.
                if origin[axis] < self.low[axis] || origin[axis] > self.high[axis] {
                    return None;
                }
                continue;
            }
            let a = (self.low[axis] - origin[axis]) * inverse[axis];
            let b = (self.high[axis] - origin[axis]) * inverse[axis];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        (near <= far).then_some(near)
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    bounds: Bounds,
    /// First triangle of a leaf, or the second child; the first child is the next node.
    start: u32,
    /// Triangles of a leaf; 0 for a branch.
    count: u32,
}

/// The hierarchy: triangles in leaf order and the nodes over them, root first.
#[derive(Clone, Debug, Default)]
pub struct Bvh {
    corners: Vec<[Vec3; 3]>,
    /// The caller's index of each triangle in leaf order.
    order: Vec<u32>,
    nodes: Vec<Node>,
}

impl Bvh {
    /// Build over `triangles`; a hit names a triangle by its place in this slice.
    #[must_use]
    pub fn new(triangles: &[[Vec3; 3]]) -> Self {
        let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut nodes = Vec::new();
        if !order.is_empty() {
            split(triangles, &mut order, 0, &mut nodes);
        }
        let corners = order.iter().map(|&k| triangles[k as usize]).collect();
        Self { corners, order, nodes }
    }

    /// The first triangle `ray` meets with `t` in `(0, limit)`.
    ///
    /// With `fronts_only` a triangle seen from behind, by its winding, is passed through.
    #[must_use]
    pub fn first(&self, ray: &Ray, limit: f64, fronts_only: bool) -> Option<Hit> {
        let origin = [ray.origin.x, ray.origin.y, ray.origin.z];
        let inverse = [ray.along.x.recip(), ray.along.y.recip(), ray.along.z.recip()];
        let mut best: Option<Hit> = None;
        let mut reach = limit;
        let mut stack = Vec::with_capacity(64);
        if let Some(root) = self.nodes.first() {
            if root.bounds.enters(origin, inverse, reach).is_some() {
                stack.push(0_u32);
            }
        }
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index as usize];
            if node.count == 0 {
                for child in [index + 1, node.start] {
                    if self.nodes[child as usize].bounds.enters(origin, inverse, reach).is_some() {
                        stack.push(child);
                    }
                }
                continue;
            }
            for k in node.start..node.start + node.count {
                if let Some((t, u, v)) = meets(&self.corners[k as usize], ray, fronts_only) {
                    if t < reach {
                        reach = t;
                        best = Some(Hit { t, triangle: self.order[k as usize], u, v });
                    }
                }
            }
        }
        best
    }
}

/// Add the node over `order` and everything under it; `first` is `order`'s place in the whole.
fn split(triangles: &[[Vec3; 3]], order: &mut [u32], first: u32, nodes: &mut Vec<Node>) {
    let middle = |k: u32| {
        let [a, b, c] = triangles[k as usize];
        (a + b + c) * (1.0 / 3.0)
    };
    let mut bounds = Bounds::EMPTY;
    let mut middles = Bounds::EMPTY;
    for &k in order.iter() {
        triangles[k as usize].iter().for_each(|&corner| bounds.include(corner));
        middles.include(middle(k));
    }
    let here = nodes.len();
    nodes.push(Node { bounds, start: first, count: order.len() as u32 });
    if order.len() <= LEAF {
        return;
    }
    let axis = middles.longest();
    let along = |k: u32| {
        let m = middle(k);
        [m.x, m.y, m.z][axis]
    };
    let half = order.len() / 2;
    order.select_nth_unstable_by(half, |&a, &b| along(a).total_cmp(&along(b)).then(a.cmp(&b)));
    let (left, right) = order.split_at_mut(half);
    split(triangles, left, first, nodes);
    let second = nodes.len() as u32;
    split(triangles, right, first + half as u32, nodes);
    nodes[here].start = second;
    nodes[here].count = 0;
}

/// Where `ray` meets a triangle, as `(t, u, v)` (Möller and Trumbore).
#[expect(clippy::many_single_char_names, reason = "the published method's names")]
fn meets(corners: &[Vec3; 3], ray: &Ray, fronts_only: bool) -> Option<(f64, f64, f64)> {
    let [a, b, c] = *corners;
    let (ab, ac) = (b - a, c - a);
    let p = ray.along.cross(&ac);
    let facing = ab.dot(&p);
    if facing == 0.0 || (fronts_only && facing < 0.0) {
        return None;
    }
    let from = ray.origin - a;
    let u = from.dot(&p) / facing;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = from.cross(&ab);
    let v = ray.along.dot(&q) / facing;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = ac.dot(&q) / facing;
    (t > 0.0).then_some((t, u, v))
}

#[cfg(test)]
#[expect(clippy::many_single_char_names, reason = "grid corners")]
mod tests {
    use super::*;

    /// A bumpy sheet of `n * n * 2` triangles over the unit square, facing `+z`.
    fn sheet(n: usize) -> Vec<[Vec3; 3]> {
        let at = |i: usize, j: usize| {
            let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
            Vec3::new(x, y, 0.2 * (9.0 * x).sin() * (7.0 * y).cos())
        };
        (0..n * n)
            .flat_map(|k| {
                let (i, j) = (k % n, k / n);
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                [[a, b, c], [a, c, d]]
            })
            .collect()
    }

    fn rays() -> impl Iterator<Item = Ray> {
        (0..400).map(|k| {
            let (a, b) = (f64::from(k % 20) / 20.0, f64::from(k / 20) / 20.0);
            Ray {
                origin: Vec3::new(1.4_f64.mul_add(a, -0.2), 0.5, 2.0),
                along: Vec3::new(0.3 * b, 1.2_f64.mul_add(b, -0.6), -1.0),
            }
        })
    }

    #[test]
    fn the_tree_finds_what_trying_every_triangle_finds() {
        let triangles = sheet(24);
        let tree = Bvh::new(&triangles);
        let mut met = 0;
        for ray in rays() {
            let every = triangles
                .iter()
                .filter_map(|triangle| meets(triangle, &ray, false))
                .map(|(t, ..)| t)
                .min_by(f64::total_cmp);
            let found = tree.first(&ray, f64::INFINITY, false).map(|hit| hit.t);
            assert_eq!(found, every, "{ray:?}");
            met += usize::from(every.is_some());
        }
        assert!((50..400).contains(&met), "{met} rays of 400 meet the sheet");
    }

    #[test]
    fn a_back_face_is_passed_through_only_when_asked() {
        let tree = Bvh::new(&sheet(2));
        let below = Ray { origin: Vec3::new(0.4, 0.3, -2.0), along: Vec3::new(0.0, 0.0, 1.0) };
        assert!(tree.first(&below, f64::INFINITY, false).is_some());
        assert!(tree.first(&below, f64::INFINITY, true).is_none());
    }

    #[test]
    fn a_hit_past_the_limit_is_no_hit_and_an_empty_tree_has_none() {
        let tree = Bvh::new(&sheet(2));
        let ray = Ray { origin: Vec3::new(0.4, 0.3, 2.0), along: Vec3::new(0.0, 0.0, -1.0) };
        let t = tree.first(&ray, 10.0, true).expect("the sheet is below").t;
        assert!(tree.first(&ray, t * 0.99, true).is_none());
        assert!(Bvh::new(&[]).first(&ray, 10.0, true).is_none());
    }
}
