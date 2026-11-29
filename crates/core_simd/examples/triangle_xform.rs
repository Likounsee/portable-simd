#![feature(portable_simd)]

//! Transform the three vertices of a triangle with a 4x4 matrix.
//! Run with: cargo test -p core_simd --example triangle_xform

use core_simd::simd::prelude::*;

/// Applies a row-major homogeneous 4x4 transform to a triangle.
///
/// The three vertices occupy three SIMD lanes; the fourth lane is padding.
/// Perspective division is applied after the matrix multiplication. The matrix
/// must produce a nonzero homogeneous `w` for each of the three vertices.
pub fn transform_triangle(
    vertices: [[f32; 3]; 3],
    matrix: [[f32; 4]; 4],
) -> [[f32; 3]; 3] {
    let x = f32x4::from_array([vertices[0][0], vertices[1][0], vertices[2][0], 0.0]);
    let y = f32x4::from_array([vertices[0][1], vertices[1][1], vertices[2][1], 0.0]);
    let z = f32x4::from_array([vertices[0][2], vertices[1][2], vertices[2][2], 0.0]);
    let w = f32x4::from_array([1.0, 1.0, 1.0, 0.0]);

    let tx = x * f32x4::splat(matrix[0][0])
        + y * f32x4::splat(matrix[0][1])
        + z * f32x4::splat(matrix[0][2])
        + w * f32x4::splat(matrix[0][3]);
    let ty = x * f32x4::splat(matrix[1][0])
        + y * f32x4::splat(matrix[1][1])
        + z * f32x4::splat(matrix[1][2])
        + w * f32x4::splat(matrix[1][3]);
    let tz = x * f32x4::splat(matrix[2][0])
        + y * f32x4::splat(matrix[2][1])
        + z * f32x4::splat(matrix[2][2])
        + w * f32x4::splat(matrix[2][3]);
    let mut tw = x * f32x4::splat(matrix[3][0])
        + y * f32x4::splat(matrix[3][1])
        + z * f32x4::splat(matrix[3][2])
        + w * f32x4::splat(matrix[3][3]);
    // The fourth lane is padding, not a vertex. Keep its divisor nonzero so
    // the vector divide never evaluates 0/0 for that unused lane.
    tw.set(3, 1.0);

    let tx = (tx / tw).to_array();
    let ty = (ty / tw).to_array();
    let tz = (tz / tw).to_array();

    core::array::from_fn(|lane| [tx[lane], ty[lane], tz[lane]])
}

#[cfg(test)]
fn transform_triangle_scalar(vertices: [[f32; 3]; 3], matrix: [[f32; 4]; 4]) -> [[f32; 3]; 3] {
    core::array::from_fn(|vertex| {
        let [x, y, z] = vertices[vertex];
        let input = [x, y, z, 1.0];
        let transformed: [f32; 4] = core::array::from_fn(|row| {
            (0..4)
                .map(|column| matrix[row][column] * input[column])
                .sum()
        });
        [
            transformed[0] / transformed[3],
            transformed[1] / transformed[3],
            transformed[2] / transformed[3],
        ]
    })
}

fn main() {
    let triangle = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    let transform = [
        [1.0, 0.0, 0.0, 2.0],
        [0.0, 1.0, 0.0, 3.0],
        [0.0, 0.0, 1.0, 4.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    println!("{:?}", transform_triangle(triangle, transform));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: [[f32; 3]; 3], expected: [[f32; 3]; 3]) {
        for vertex in 0..3 {
            for axis in 0..3 {
                let difference = (actual[vertex][axis] - expected[vertex][axis]).abs();
                assert!(
                    difference <= 1.0e-5,
                    "vertex {vertex}, axis {axis}: {} != {}",
                    actual[vertex][axis],
                    expected[vertex][axis],
                );
            }
        }
    }

    #[test]
    fn identity_preserves_triangle() {
        let triangle = [[-1.0, 2.0, 0.5], [3.0, -4.0, 1.0], [0.25, 0.5, -2.0]];
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(transform_triangle(triangle, identity), triangle);
    }

    #[test]
    fn translation_and_scale_match_scalar_reference() {
        let triangle = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 2.0]];
        let matrix = [
            [2.0, 0.0, 0.0, 3.0],
            [0.0, 3.0, 0.0, -2.0],
            [0.0, 0.0, 0.5, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_close(
            transform_triangle(triangle, matrix),
            transform_triangle_scalar(triangle, matrix),
        );
    }

    #[test]
    fn perspective_division_matches_scalar_reference() {
        let triangle = [[-2.0, 1.0, 0.5], [1.0, 2.0, -1.0], [0.5, -1.0, 2.0]];
        let matrix = [
            [1.0, 0.25, 0.0, 0.5],
            [0.0, 1.0, 0.5, -0.25],
            [0.1, 0.0, 1.0, 1.0],
            [0.05, 0.0, 0.0, 1.0],
        ];
        assert_close(
            transform_triangle(triangle, matrix),
            transform_triangle_scalar(triangle, matrix),
        );
    }
}
