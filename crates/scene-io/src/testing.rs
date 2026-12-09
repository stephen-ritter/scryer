//! Mesh invariants shared by this crate's tests.
//!
//! Two independent ways a mesh says which side of a face is outside: the
//! winding of its triangle indices, and its vertex normals. The renderer
//! currently shades with the normals and culls nothing, so a mesh whose
//! winding disagrees with them looks perfect — until a culling pass or a
//! mirror turns it inside out. These checks keep the two in agreement.

use crate::obj::ObjMesh;

/// Corner `which` of a triangle, as an `f64` position.
fn corner(mesh: &ObjMesh, triangle: &[u32], which: usize) -> [f64; 3] {
    let index = usize::try_from(triangle[which]).expect("index within the vertex table");
    let position = mesh.vertices[index].position;
    [f64::from(position[0]), f64::from(position[1]), f64::from(position[2])]
}

/// Cross product of the two edges leaving a triangle's first corner: the
/// direction its winding asserts.
fn winding_normal(mesh: &ObjMesh, triangle: &[u32]) -> [f64; 3] {
    let first = corner(mesh, triangle, 0);
    let second = corner(mesh, triangle, 1);
    let third = corner(mesh, triangle, 2);
    let first_edge = [second[0] - first[0], second[1] - first[1], second[2] - first[2]];
    let second_edge = [third[0] - first[0], third[1] - first[1], third[2] - first[2]];
    [
        first_edge[1].mul_add(second_edge[2], -first_edge[2] * second_edge[1]),
        first_edge[2].mul_add(second_edge[0], -first_edge[0] * second_edge[2]),
        first_edge[0].mul_add(second_edge[1], -first_edge[1] * second_edge[0]),
    ]
}

/// Sum of `edges × facing`, the tetrahedron sum that gives a closed mesh's
/// signed volume once divided by six.
fn dot(from_origin: [f64; 3], facing: [f64; 3]) -> f64 {
    from_origin[0].mul_add(facing[0], from_origin[1].mul_add(facing[1], from_origin[2] * facing[2]))
}

/// Signed volume of a closed mesh: positive when its faces wind outward.
pub fn signed_volume(mesh: &ObjMesh) -> f64 {
    mesh.indices
        .chunks_exact(3)
        .map(|triangle| dot(corner(mesh, triangle, 0), winding_normal(mesh, triangle)) / 6.0)
        .sum()
}

/// Triangles whose winding faces the opposite way to their vertex normal.
pub fn faces_wound_against_their_normals(mesh: &ObjMesh) -> usize {
    mesh.indices
        .chunks_exact(3)
        .filter(|triangle| {
            let asserted = winding_normal(mesh, triangle);
            let index = usize::try_from(triangle[0]).expect("index within the vertex table");
            let shaded = mesh.vertices[index].normal;
            let facing = [f64::from(shaded[0]), f64::from(shaded[1]), f64::from(shaded[2])];
            dot(asserted, facing) <= 0.0
        })
        .count()
}
