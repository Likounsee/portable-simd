### `core_simd` examples

These examples demonstrate uses of the portable SIMD API. Several were originally adapted from the `packed_simd` crate.

Run the example regression tests with:

```sh
cargo test -p core_simd --examples
# Or run an individual example's regression tests:
cargo test -p core_simd --example dot_product
cargo test -p core_simd --example mandelbrot
cargo test -p core_simd --example matrix_inversion
cargo test -p core_simd --example nbody
cargo test -p core_simd --example spectral_norm
cargo test -p core_simd --example stencil
cargo test -p core_simd --example triangle_xform
cargo test -p core_simd --example options_pricing
cargo test -p core_simd --example slice_sum
cargo test -p core_simd --example fannkuch_redux
cargo test -p core_simd --example aobench
```

The `mandelbrot` example renders the escape-time fractal four pixels at a time
with portable SIMD, freezes lanes after they escape, and tests its results
against a scalar reference (including image dimensions that are not multiples
of the SIMD lane count).

The `matrix_inversion` example performs a SIMD-accelerated small-matrix inversion and compares the result with a scalar reference. The `nbody` example advances a gravitational N-body simulation with vectorized particle interactions and checks the SIMD step against a scalar implementation. The `spectral_norm` example estimates the spectral norm of a matrix with SIMD vector operations and validates the expected result.\n\nThe `stencil` example applies a two-dimensional five-point heat stencil.
It updates four adjacent interior cells per SIMD operation, preserves image
boundaries, handles incomplete SIMD chunks, and compares against a scalar
reference over several grid sizes.

The `triangle_xform` example transforms three 3D vertices in parallel using a homogeneous 4x4 matrix, including perspective division and scalar-reference tests.

The `options_pricing` example evaluates European call and put prices with a four-lane Black-Scholes implementation. It handles arbitrary batch lengths, uses safe neutral padding for the final partial vector, and checks its results against a scalar reference and a known at-the-money price.

The `slice_sum` example sums arbitrary-length `u64` slices with eight-lane SIMD vectors and a scalar tail. It checks every short tail length, multiple full vectors, and wrapping overflow against a scalar reference. The companion timing benchmark lives in `benchmarks/slice_sum.rs`.

The `fannkuch_redux` example batches four independent permutations per SIMD vector. It uses per-lane masks to apply different prefix reversals in parallel, then checks the checksum and maximum flip count against a scalar reference for small permutation spaces.
The `aobench` example traces primary rays against a small sphere-and-ground scene, then evaluates 32 cosine-weighted ambient-occlusion rays per hit in four-lane SIMD batches. It compares the vectorized intersection path with a scalar reference and tests odd image dimensions, deterministic output, zero dimensions, and dimension-product overflow.
