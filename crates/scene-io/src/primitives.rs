//! Primitive solids for `CustomModel.modelPath` (`CUBE`, `CYLINDER`,
//! `CAPSULE`, `SPHERE`, `HI_DEF_SPHERE`) and the building blocks of
//! [`crate::builtin`].
//!
//! Dimensions are full sizes in meters (a `cuboid([2.0, 1.0, 0.5])`
//! spans x from -1 to 1), matching the box the wire's scale multiplies.
//! Uvs are zero: primitives draw with a flat material color.

use crate::obj::{ObjMesh, Vertex};

/// A rectangular solid, full extents per axis, outward normals.
#[must_use]
pub fn cuboid(extents: [f32; 3]) -> ObjMesh {
    let (hx, hy, hz) = (extents[0] / 2.0, extents[1] / 2.0, extents[2] / 2.0);
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, -1.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, 0.0, 1.0], [[hx, -hy, hz], [-hx, -hy, hz], [-hx, hy, hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, hz], [-hx, -hy, -hz], [-hx, hy, -hz], [-hx, hy, hz]]),
        ([1.0, 0.0, 0.0], [[hx, -hy, -hz], [hx, -hy, hz], [hx, hy, hz], [hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, -hy, -hz], [-hx, -hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, -hz], [hx, hy, -hz], [hx, hy, hz], [-hx, hy, hz]]),
    ];
    let mut mesh = ObjMesh::default();
    // Indices come from a running counter rather than a `len()` cast:
    // the per-face vertex count is known, so nothing can overflow.
    let mut base = 0u32;
    for (normal, corners) in faces {
        mesh.vertices.extend(corners.map(|position| Vertex { position, normal, uv: [0.0; 2] }));
        // Corners run clockwise as seen from outside, so the fan starts at
        // corner 0 and steps backwards: `every_solid_winds_...` guards it.
        mesh.indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        base += 4;
    }
    mesh
}

/// An equirect sphere of `radius`, `segments` longitudes by `rings`
/// latitudes.
///
/// Quad corners are never shared, so the poles keep correct outward
/// normals where the analytic gradient degenerates.
#[must_use]
pub fn sphere(radius: f32, segments: u32, rings: u32) -> ObjMesh {
    let mut mesh = ObjMesh::default();
    let vertex = |column: u32, row: u32| -> Vertex {
        let azimuth = (f64::from(column) / f64::from(segments) - 0.5) * std::f64::consts::TAU;
        let phi = f64::from(row) / f64::from(rings) * std::f64::consts::PI;
        let direction = [
            (phi.sin() * azimuth.cos()) as f32,
            phi.cos() as f32,
            (phi.sin() * azimuth.sin()) as f32,
        ];
        Vertex {
            position: [direction[0] * radius, direction[1] * radius, direction[2] * radius],
            normal: direction,
            uv: [0.0; 2],
        }
    };
    let mut base = 0u32;
    for row in 0..rings {
        for column in 0..segments {
            mesh.vertices.extend_from_slice(&[
                vertex(column, row),
                vertex(column, row + 1),
                vertex(column + 1, row + 1),
                vertex(column + 1, row),
            ]);
            // Row 0 and the last row drop two corners on the same pole,
            // leaving one triangle of those quads with no area. Draw the
            // one that exists: degenerate faces only ever cost accuracy.
            let quad = [base, base + 2, base + 1, base, base + 3, base + 2];
            let face = if row == 0 {
                &quad[0..3]
            } else if row + 1 == rings {
                &quad[3..6]
            } else {
                &quad
            };
            mesh.indices.extend_from_slice(face);
            base += 4;
        }
    }
    mesh
}

/// A `z`-axis cylinder of `radius` and `height` (spanning z from
/// `-height/2` to `height/2`), capped.
#[must_use]
pub fn cylinder(radius: f32, height: f32, segments: u32) -> ObjMesh {
    let mut mesh = ObjMesh::default();
    let half = height / 2.0;
    let ring = |column: u32| -> [f32; 2] {
        let azimuth = f64::from(column) / f64::from(segments) * std::f64::consts::TAU;
        [(azimuth.cos() * f64::from(radius)) as f32, (azimuth.sin() * f64::from(radius)) as f32]
    };
    let mut base = 0u32;
    for column in 0..segments {
        let [x0, y0] = ring(column);
        let [x1, y1] = ring(column + 1);
        let wall_normal = |x: f32, y: f32| [x / radius, y / radius, 0.0];
        mesh.vertices.extend_from_slice(&[
            Vertex { position: [x0, y0, -half], normal: wall_normal(x0, y0), uv: [0.0; 2] },
            Vertex { position: [x1, y1, -half], normal: wall_normal(x1, y1), uv: [0.0; 2] },
            Vertex { position: [x1, y1, half], normal: wall_normal(x1, y1), uv: [0.0; 2] },
            Vertex { position: [x0, y0, half], normal: wall_normal(x0, y0), uv: [0.0; 2] },
        ]);
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        base += 4;
        // Caps: one triangle per segment from the apex, wound out.
        for (z, normal) in [(half, [0.0f32, 0.0, 1.0]), (-half, [0.0, 0.0, -1.0])] {
            mesh.vertices.extend_from_slice(&[
                Vertex { position: [0.0, 0.0, z], normal, uv: [0.0; 2] },
                Vertex { position: [x0, y0, z], normal, uv: [0.0; 2] },
                Vertex { position: [x1, y1, z], normal, uv: [0.0; 2] },
            ]);
            if z > 0.0 {
                mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
            } else {
                mesh.indices.extend_from_slice(&[base, base + 2, base + 1]);
            }
            base += 3;
        }
    }
    mesh
}

/// A capsule: `cylinder(radius, height - 2 * radius)` capped by
/// hemispheres, all along z. Degrades to [`sphere`] at `height ==
/// 2 * radius`.
#[must_use]
pub fn capsule(radius: f32, height: f32, segments: u32) -> ObjMesh {
    let straight = 2.0f32.mul_add(-radius, height).max(0.0);
    let mut mesh = cylinder(radius, straight, segments);
    let dome = |top: bool| -> ObjMesh {
        let rings = 8u32;
        let shift = if top { straight / 2.0 } else { -straight / 2.0 };
        let mut shell = ObjMesh::default();
        let vertex = |column: u32, row: u32| -> Vertex {
            let azimuth = f64::from(column) / f64::from(segments) * std::f64::consts::TAU;
            let phi = f64::from(row) / f64::from(rings) * std::f64::consts::FRAC_PI_2;
            let z = if top { phi.cos() } else { -phi.cos() };
            let (x, y) = (phi.sin() * azimuth.cos(), phi.sin() * azimuth.sin());
            Vertex {
                position: [
                    (x * f64::from(radius)) as f32,
                    (y * f64::from(radius)) as f32,
                    z.mul_add(f64::from(radius), f64::from(shift)) as f32,
                ],
                normal: [x as f32, y as f32, z as f32],
                uv: [0.0; 2],
            }
        };
        let mut base = 0u32;
        for row in 0..rings {
            for column in 0..segments {
                shell.vertices.extend_from_slice(&[
                    vertex(column, row),
                    vertex(column, row + 1),
                    vertex(column + 1, row + 1),
                    vertex(column + 1, row),
                ]);
                // The bottom dome winds the other way so its faces
                // still face outward. Row 0 is the apex for every column,
                // so its second triangle has no area and is skipped.
                let quad = if top {
                    [base, base + 1, base + 2, base, base + 2, base + 3]
                } else {
                    [base, base + 2, base + 1, base, base + 3, base + 2]
                };
                let face = if row == 0 { &quad[0..3] } else { &quad };
                shell.indices.extend_from_slice(face);
                base += 4;
            }
        }
        shell
    };
    mesh.append(&dome(true), [0.0; 3]);
    mesh.append(&dome(false), [0.0; 3]);
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{faces_wound_against_their_normals, signed_volume};

    /// Component-wise compare with the tolerance floats deserve.
    fn close<const N: usize>(got: [f32; N], want: [f32; N]) -> bool {
        got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-6)
    }

    fn radius_of(vertex: &Vertex) -> f64 {
        let [x, y, z] = vertex.position;
        let squared = f64::from(x)
            .mul_add(f64::from(x), f64::from(y).mul_add(f64::from(y), f64::from(z) * f64::from(z)));
        squared.sqrt()
    }

    #[test]
    fn cuboid_is_centered_with_axis_normals() {
        let mesh = cuboid([2.0, 4.0, 6.0]);
        assert_eq!(mesh.bounds_min(), Some([-1.0, -2.0, -3.0]));
        assert_eq!(mesh.bounds_max(), Some([1.0, 2.0, 3.0]));
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        for vertex in &mesh.vertices {
            let nonzero = vertex.normal.iter().filter(|&&n| n != 0.0).count();
            assert_eq!(nonzero, 1, "{:?}", vertex.normal);
            assert!((vertex.normal.iter().map(|n| n * n).sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn sphere_vertices_sit_on_the_shell() {
        let mesh = sphere(3.0, 24, 12);
        for vertex in &mesh.vertices {
            assert!((radius_of(vertex) - 3.0).abs() < 1e-4, "{}", radius_of(vertex));
        }
    }

    #[test]
    fn cylinder_spans_height_and_closes_both_caps() {
        let mesh = cylinder(1.0, 4.0, 16);
        let min = mesh.bounds_min().expect("non-empty");
        let max = mesh.bounds_max().expect("non-empty");
        let expected = [1.0f32, 1.0, 2.0];
        for k in 0..3 {
            assert!((min[k] + expected[k]).abs() < 1e-6, "{min:?}");
            assert!((max[k] - expected[k]).abs() < 1e-6, "{max:?}");
        }
        // Wall quads plus two cap triangles per segment.
        assert_eq!(mesh.indices.len(), 16 * (6 + 6));
        assert!(mesh.vertices.iter().any(|vertex| close(vertex.normal, [0.0, 0.0, 1.0])));
    }

    #[test]
    fn capsule_is_a_cylinder_wearing_two_domes() {
        let mesh = capsule(0.5, 2.0, 16);
        let min = mesh.bounds_min().expect("non-empty");
        let max = mesh.bounds_max().expect("non-empty");
        assert!((max[2] - 1.0).abs() < 0.01 && (min[2] + 1.0).abs() < 0.01);
        assert!((max[0] - 0.5).abs() < 0.01);
    }

    #[test]
    fn every_solid_winds_the_way_its_normals_point() {
        // Winding is invisible to a renderer that culls nothing, so it is
        // checked here instead: a solid that encloses negative volume, or
        // whose triangles face away from their own normals, is inside out.
        for (name, mesh) in [
            ("cuboid", cuboid([2.0, 1.0, 0.5])),
            ("sphere", sphere(1.0, 16, 8)),
            ("cylinder", cylinder(0.5, 2.0, 16)),
            ("capsule", capsule(0.5, 2.0, 16)),
        ] {
            assert_eq!(
                faces_wound_against_their_normals(&mesh),
                0,
                "{name} winds triangles against its own normals"
            );
            assert!(signed_volume(&mesh) > 0.0, "{name} encloses negative volume");
        }
    }
}
