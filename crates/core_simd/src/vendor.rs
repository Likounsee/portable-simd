/// Provides bidirectional `From` implementations between portable SIMD vectors
/// and architecture register types with identical bit representations.
///
/// The `unsafe` marker at each invocation is an audit requirement for maintainers:
/// both types must have exactly the same size (checked by `transmute` at compile time),
/// every bit pattern must be valid for both types, and the target cfg must guarantee
/// that the architecture register type has the expected register representation.
/// Do not use this macro for pointer, reference, enum, or other types with invalid
/// or provenance-sensitive bit patterns.
#[allow(unused)]
macro_rules! from_transmute {
    { unsafe $a:ty => $b:ty } => {
        from_transmute!{ @impl $a => $b }
        from_transmute!{ @impl $b => $a }
    };
    { @impl $from:ty => $to:ty } => {
        impl core::convert::From<$from> for $to {
            #[inline]
            fn from(value: $from) -> $to {
                // SAFETY: every invocation is reviewed against the macro-level
                // requirements above; transmute also enforces equal size at compile time.
                unsafe { core::mem::transmute(value) }
            }
        }
    };
}

/// Conversions to x86's SIMD types.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[cfg(target_arch = "wasm32")]
mod wasm32;

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec", target_arch = "arm",))]
mod arm;

#[cfg(any(target_arch = "powerpc", target_arch = "powerpc64"))]
mod powerpc;

#[cfg(target_arch = "loongarch64")]
mod loongarch64;

#[cfg(target_arch = "hexagon")]
mod hexagon;
