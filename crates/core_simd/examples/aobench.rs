#![feature(portable_simd)]

//! A compact ambient-occlusion renderer with four-ray SIMD batches.
//!
//! Run with: cargo run -p core_simd --example aobench -- [width] [height] [output.pgm]
//! Test with: cargo test -p core_simd --example aobench

use core_simd::simd::prelude::*;
use std::f32::consts::PI;
use std_float::StdFloat;

const LANES: usize = 4;
const AO_SAMPLES: usize = 32;
const EPSILON: f32 = 1.0e-4;

#[derive(Clone, Copy, Debug, Default)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    fn normalized(self) -> Self {
        let length = self.length();
        self * (1.0 / length)
    }

    fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl std::ops::Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

#[derive(Clone, Copy)]
struct Ray {
    origin: Vec3,
    direction: Vec3,
}

#[derive(Clone, Copy)]
struct Sphere {
    center: Vec3,
    radius: f32,
}

const SPHERES: [Sphere; 2] = [
    Sphere {
        center: Vec3::new(0.0, 0.72, 0.0),
        radius: 0.72,
    },
    Sphere {
        center: Vec3::new(-0.88, 0.34, -0.42),
        radius: 0.34,
    },
];

#[derive(Clone, Copy)]
struct Hit {
    point: Vec3,
    normal: Vec3,
}

fn intersect_sphere(ray: Ray, sphere: Sphere) -> Option<f32> {
    let offset = ray.origin - sphere.center;
    let half_b = offset.dot(ray.direction);
    let c = offset.dot(offset) - sphere.radius * sphere.radius;
    let discriminant = half_b * half_b - c;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    let near_distance = -half_b - root;
    let far_distance = -half_b + root;
    let distance = if near_distance > EPSILON {
        near_distance
    } else {
        far_distance
    };
    (distance > EPSILON).then_some(distance)
}

fn intersect_scene(ray: Ray) -> Option<Hit> {
    let mut closest = f32::INFINITY;
    let mut normal = Vec3::default();

    for sphere in SPHERES {
        if let Some(distance) = intersect_sphere(ray, sphere) {
            if distance < closest {
                closest = distance;
                let point = ray.origin + ray.direction * distance;
                normal = (point - sphere.center) * (1.0 / sphere.radius);
            }
        }
    }

    // The ground plane is y = 0 and is visible only from above.
    if ray.direction.y < -EPSILON {
        let distance = -ray.origin.y / ray.direction.y;
        if distance > EPSILON && distance < closest {
            closest = distance;
            normal = Vec3::new(0.0, 1.0, 0.0);
        }
    }

    if closest.is_finite() {
        Some(Hit {
            point: ray.origin + ray.direction * closest,
            normal,
        })
    } else {
        None
    }
}

/// Build a deterministic cosine-weighted hemisphere sample in world space.
fn hemisphere_direction(normal: Vec3, sample: usize) -> Vec3 {
    let u = (sample as f32 + 0.5) / AO_SAMPLES as f32;
    let radius = (1.0 - u).sqrt();
    let height = u.sqrt();
    let angle = sample as f32 * (PI * (3.0 - 5.0_f32.sqrt()));

    let helper = if normal.y.abs() < 0.999 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let tangent = helper.cross(normal).normalized();
    let bitangent = normal.cross(tangent);
    (tangent * (radius * angle.cos()) + bitangent * (radius * angle.sin()) + normal * height)
        .normalized()
}

fn occluded_scalar(origin: Vec3, direction: Vec3) -> bool {
    let ray = Ray { origin, direction };
    if SPHERES
        .iter()
        .copied()
        .any(|sphere| intersect_sphere(ray, sphere).is_some())
    {
        return true;
    }

    direction.y < -EPSILON && -origin.y / direction.y > EPSILON
}

/// Count blocked sample rays four at a time.
///
/// Sphere intersection, discriminants, square roots, and hit masks are all
/// evaluated as SIMD vectors; only the final image traversal is scalar.
fn ambient_occlusion_simd(point: Vec3, normal: Vec3) -> f32 {
    let origin = point + normal * EPSILON;
    let mut blocked = 0.0_f32;

    for start in (0..AO_SAMPLES).step_by(LANES) {
        let directions: [Vec3; LANES] =
            core::array::from_fn(|lane| hemisphere_direction(normal, start + lane));
        let dx = f32x4::from_array(directions.map(|direction| direction.x));
        let dy = f32x4::from_array(directions.map(|direction| direction.y));
        let dz = f32x4::from_array(directions.map(|direction| direction.z));

        let mut hit_count = f32x4::splat(0.0);
        for sphere in SPHERES {
            let ox = f32x4::splat(origin.x - sphere.center.x);
            let oy = f32x4::splat(origin.y - sphere.center.y);
            let oz = f32x4::splat(origin.z - sphere.center.z);
            let half_b = ox * dx + oy * dy + oz * dz;
            let c = ox * ox + oy * oy + oz * oz - f32x4::splat(sphere.radius * sphere.radius);
            let discriminant = half_b * half_b - c;
            // Match the scalar branch: do not feed a negative discriminant to
            // sqrt in inactive lanes. Besides avoiding NaNs in those lanes,
            // this keeps the vector path independent of target NaN handling.
            let nonnegative_discriminant = discriminant
                .simd_lt(f32x4::splat(0.0))
                .select(f32x4::splat(0.0), discriminant);
            let root = nonnegative_discriminant.sqrt();
            let near_distance = -half_b - root;
            let far_distance = -half_b + root;
            // If a ray begins inside a sphere, the near root is behind it;
            // use the positive exit root instead.
            let distance = near_distance
                .simd_gt(f32x4::splat(EPSILON))
                .select(near_distance, far_distance);
            let sphere_hit =
                discriminant.simd_ge(f32x4::splat(0.0)) & distance.simd_gt(f32x4::splat(EPSILON));
            hit_count += sphere_hit.select(f32x4::splat(1.0), f32x4::splat(0.0));
        }

        // The plane contributes one hit for each downward-going ray.
        let downward = dy.simd_lt(f32x4::splat(-EPSILON));
        // The scalar path divides only for downward rays. Substitute 1.0 in
        // all other lanes so horizontal/upward lanes never divide by zero.
        let safe_dy = downward.select(dy, f32x4::splat(1.0));
        let plane_distance = f32x4::splat(-origin.y) / safe_dy;
        let plane_hit = downward & plane_distance.simd_gt(f32x4::splat(EPSILON));
        hit_count += plane_hit.select(f32x4::splat(1.0), f32x4::splat(0.0));

        blocked += hit_count
            .simd_gt(f32x4::splat(0.0))
            .select(f32x4::splat(1.0), f32x4::splat(0.0))
            .reduce_sum();
    }

    1.0 - blocked / AO_SAMPLES as f32
}

fn ambient_occlusion_scalar(point: Vec3, normal: Vec3) -> f32 {
    let origin = point + normal * EPSILON;
    let blocked = (0..AO_SAMPLES)
        .filter(|&sample| occluded_scalar(origin, hemisphere_direction(normal, sample)))
        .count();
    1.0 - blocked as f32 / AO_SAMPLES as f32
}

fn camera_ray(x: usize, y: usize, width: usize, height: usize) -> Ray {
    let aspect = width as f32 / height as f32;
    let screen_x = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0) * aspect;
    let screen_y = 1.0 - 2.0 * (y as f32 + 0.5) / height as f32;
    let origin = Vec3::new(0.0, 1.45, 3.8);
    let target = Vec3::new(0.0, 0.55, 0.0);
    let forward = (target - origin).normalized();
    let right = forward.cross(Vec3::new(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(forward).normalized();
    let direction = (forward + right * screen_x * 0.72 + up * screen_y * 0.72).normalized();
    Ray { origin, direction }
}

fn render_with(width: usize, height: usize, simd: bool) -> Vec<u8> {
    assert!(width > 0 && height > 0, "image dimensions must be non-zero");
    let pixel_count = width
        .checked_mul(height)
        .expect("image dimensions overflow the address space");
    let mut pixels = Vec::with_capacity(pixel_count);

    for y in 0..height {
        for x in 0..width {
            let ray = camera_ray(x, y, width, height);
            let intensity = match intersect_scene(ray) {
                Some(hit) => {
                    let ao = if simd {
                        ambient_occlusion_simd(hit.point, hit.normal)
                    } else {
                        ambient_occlusion_scalar(hit.point, hit.normal)
                    };
                    // A small ambient floor keeps silhouettes readable.
                    (32.0 + 223.0 * ao).round().clamp(0.0, 255.0) as u8
                }
                None => 18,
            };
            pixels.push(intensity);
        }
    }
    pixels
}

/// Render a grayscale PGM image using SIMD ambient-occlusion samples.
pub fn render(width: usize, height: usize) -> Vec<u8> {
    render_with(width, height, true)
}

fn write_pgm(path: &str, width: usize, height: usize, pixels: &[u8]) {
    let mut output = format!("P5\n{width} {height}\n255\n").into_bytes();
    output.extend_from_slice(pixels);
    std::fs::write(path, output).expect("failed to write PGM image");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let width = args.next().map_or(160, |value| {
        value.parse().expect("width must be an integer")
    });
    let height = args.next().map_or(120, |value| {
        value.parse().expect("height must be an integer")
    });
    let output = args.next().unwrap_or_else(|| "aobench.pgm".to_owned());

    let pixels = render(width, height);
    write_pgm(&output, width, height, &pixels);
    println!("Rendered {width}x{height} ambient-occlusion image to {output}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_intersection_uses_exit_root_for_inside_origin() {
        let sphere = SPHERES[0];
        let ray = Ray {
            origin: sphere.center,
            direction: Vec3::new(1.0, 0.0, 0.0),
        };
        let distance = intersect_sphere(ray, sphere).expect("inside ray must hit sphere exit");
        assert!((distance - sphere.radius).abs() <= 1.0e-6);
    }

    #[test]
    fn simd_ao_matches_scalar_for_varied_surface_normals() {
        let points_and_normals = [
            (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            (Vec3::new(0.0, 0.72, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            // Also exercise exit-root selection when the sample origin is inside a sphere.
            (SPHERES[0].center, Vec3::new(1.0, 0.0, 0.0)),
            (
                Vec3::new(-0.5, 0.5, 0.0),
                Vec3::new(-0.7, 0.4, 0.2).normalized(),
            ),
            (
                Vec3::new(0.3, 0.4, 0.2),
                Vec3::new(0.3, -0.7, 0.6).normalized(),
            ),
        ];

        for (point, normal) in points_and_normals {
            let simd = ambient_occlusion_simd(point, normal);
            let scalar = ambient_occlusion_scalar(point, normal);
            assert!(
                (simd - scalar).abs() <= 1.0e-6,
                "SIMD AO {simd} differs from scalar AO {scalar}",
            );
        }

        // Sweep deterministic positions and directions through the scene.
        // This exercises different sphere/plane hit combinations and all
        // four-ray batches without introducing a random-number dependency.
        for sample in 0..32 {
            let angle = sample as f32 * 0.37;
            let point = Vec3::new(
                angle.cos() * 0.65,
                0.08 + (sample % 7) as f32 * 0.11,
                angle.sin() * 0.55,
            );
            let normal = Vec3::new(
                angle.sin() + 0.13,
                0.25 + (sample % 5) as f32 * 0.17,
                angle.cos() - 0.19,
            )
            .normalized();

            let simd = ambient_occlusion_simd(point, normal);
            let scalar = ambient_occlusion_scalar(point, normal);
            assert!(
                (simd - scalar).abs() <= 1.0e-6,
                "SIMD AO {simd} differs from scalar AO {scalar} at sample {sample}",
            );
        }
    }

    #[test]
    fn render_matches_scalar_reference_and_has_expected_dimensions() {
        for (width, height) in [(1, 1), (7, 5), (16, 9), (31, 17)] {
            let simd = render_with(width, height, true);
            let scalar = render_with(width, height, false);
            assert_eq!(simd.len(), width * height);
            assert_eq!(simd, scalar, "render differs for {width}x{height}");
        }
    }

    #[test]
    fn render_is_deterministic_and_contains_geometry() {
        let first = render(64, 48);
        let second = render(64, 48);
        assert_eq!(first, second);
        assert!(first.iter().any(|&pixel| pixel > 18));
        assert!(first.iter().any(|&pixel| pixel < 255));
    }

    #[test]
    #[should_panic(expected = "image dimensions must be non-zero")]
    fn rejects_zero_width() {
        render(0, 10);
    }

    #[test]
    #[should_panic(expected = "image dimensions must be non-zero")]
    fn rejects_zero_height() {
        render(10, 0);
    }

    #[test]
    #[should_panic(expected = "image dimensions overflow the address space")]
    fn rejects_dimension_product_overflow() {
        render(usize::MAX, 2);
    }
}
