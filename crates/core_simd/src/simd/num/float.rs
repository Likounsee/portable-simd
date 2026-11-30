use crate::simd::{
    Mask, Select, Simd, SimdCast, SimdElement,
    cmp::{SimdPartialEq, SimdPartialOrd},
};

/// Operations on SIMD vectors of floats.
pub impl(self) trait SimdFloat: Copy {
    /// Mask type used for manipulating this SIMD vector type.
    type Mask;

    /// Converts each lane to `true` when it is not equal to zero.
    ///
    /// NaN lanes are considered nonzero; both positive and negative zero become `false`.
    #[must_use]
    fn to_mask(self) -> Self::Mask;

    /// Scalar type contained by this SIMD vector type.
    type Scalar;

    /// Bit representation of this SIMD vector type.
    type Bits;

    /// A SIMD vector with a different element type.
    type Cast<T: SimdElement>;

    /// Performs elementwise conversion of this vector's elements to another SIMD-valid type.
    ///
    /// This follows Rust's `as` conversion semantics: casts to integer types truncate toward zero
    /// and saturate at the destination bounds (with NaN converting to zero), while casts to other
    /// float types round to the nearest representable value.
    ///
    /// # Example
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let floats: Simd<f32, 4> = Simd::from_array([1.9, -4.5, f32::INFINITY, f32::NAN]);
    /// let ints = floats.cast::<i32>();
    /// assert_eq!(ints, Simd::from_array([1, -4, i32::MAX, 0]));
    ///
    /// // Formally equivalent, but `Simd::cast` can optimize better.
    /// assert_eq!(ints, Simd::from_array(floats.to_array().map(|x| x as i32)));
    ///
    /// // The float conversion does not round-trip.
    /// let floats_again = ints.cast();
    /// assert_ne!(floats, floats_again);
    /// assert_eq!(floats_again, Simd::from_array([1.0, -4.0, 2147483647.0, 0.0]));
    /// ```
    #[must_use]
    fn cast<T: SimdCast>(self) -> Self::Cast<T>;

    /// Adds corresponding lanes using relaxed algebraic floating-point semantics.
    ///
    /// This permits optimizations that may change rounding, NaN, infinity, and signed-zero
    /// behavior compared with ordinary floating-point addition.
    fn algebraic_add(self, other: Self) -> Self;

    /// Subtracts corresponding lanes using relaxed algebraic floating-point semantics.
    fn algebraic_sub(self, other: Self) -> Self;

    /// Multiplies corresponding lanes using relaxed algebraic floating-point semantics.
    fn algebraic_mul(self, other: Self) -> Self;

    /// Divides corresponding lanes using relaxed algebraic floating-point semantics.
    fn algebraic_div(self, other: Self) -> Self;

    /// Computes the remainder of corresponding lanes using relaxed algebraic semantics.
    fn algebraic_rem(self, other: Self) -> Self;

    /// Computes `self * a + b` for each lane using relaxed fused multiply-add semantics.
    ///
    /// The compiler may use a fused instruction or separate multiplication and addition,
    /// depending on the target and optimization context. The result may therefore differ
    /// from both a strictly fused operation and a strictly unfused sequence.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn mul_add_relaxed(self, a: Self, b: Self) -> Self;

    /// Computes `self * a - b` for each lane using relaxed fused multiply-add semantics.
    ///
    /// The compiler may use a fused instruction or separate multiplication and subtraction,
    /// depending on the target and optimization context. The result may therefore differ
    /// from both a strictly fused and a strictly unfused sequence.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn mul_sub_relaxed(self, a: Self, b: Self) -> Self;

    /// Rounds each lane to the nearest integer-valued float, resolving halfway cases
    /// by choosing the even integer.
    ///
    /// This follows the IEEE 754 roundTiesToEven rule and preserves infinities, NaNs,
    /// and already-integral values.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn round_ties_even(self) -> Self;

    /// Rounds toward zero and converts each lane to the requested integer type.
    ///
    /// Unlike [`cast`](Self::cast), this operation does not saturate out-of-range values.
    ///
    /// # Safety
    /// Every lane must:
    ///
    /// * Not be NaN
    /// * Not be infinite
    /// * Be representable in the requested integer type after truncation toward zero
    ///
    /// If these requirements are infeasible or costly, consider using the safe function [cast],
    /// which saturates on conversion.
    ///
    /// [cast]: Simd::cast
    unsafe fn to_int_unchecked<I: SimdCast>(self) -> Self::Cast<I>
    where
        Self::Scalar: core::convert::FloatToInt<I>;

    /// Raw transmutation to an unsigned integer vector type with the
    /// same size and number of elements.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn to_bits(self) -> Self::Bits;

    /// Raw transmutation from an unsigned integer vector type with the
    /// same size and number of elements.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn from_bits(bits: Self::Bits) -> Self;

    /// Produces a vector where every element has the absolute value of the
    /// equivalently-indexed element in `self`.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn abs(self) -> Self;

    /// Takes the reciprocal (inverse) of each element, `1/x`.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn recip(self) -> Self;

    /// Converts each element from radians to degrees.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn to_degrees(self) -> Self;

    /// Converts each element from degrees to radians.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn to_radians(self) -> Self;

    /// Returns true for each element if it has a positive sign, including
    /// `+0.0`, `NaN`s with positive sign bit and positive infinity.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_sign_positive(self) -> Self::Mask;

    /// Returns true for each element if it has a negative sign, including
    /// `-0.0`, `NaN`s with negative sign bit and negative infinity.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_sign_negative(self) -> Self::Mask;

    /// Returns true for each element if its value is `NaN`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_nan(self) -> Self::Mask;

    /// Returns true for each element if its value is positive infinity or negative infinity.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_infinite(self) -> Self::Mask;

    /// Returns true for each element if its value is neither infinite nor `NaN`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_finite(self) -> Self::Mask;

    /// Returns true for each element if its value is subnormal.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_subnormal(self) -> Self::Mask;

    /// Returns true for each element if its value is neither zero, infinite,
    /// subnormal, nor `NaN`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn is_normal(self) -> Self::Mask;

    /// Replaces each element with a number that represents its sign.
    ///
    /// * `1.0` if the number is positive, `+0.0`, or `INFINITY`
    /// * `-1.0` if the number is negative, `-0.0`, or `NEG_INFINITY`
    /// * `NAN` if the number is `NAN`
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn signum(self) -> Self;

    /// Returns each element with the magnitude of `self` and the sign of `sign`.
    ///
    /// For any element containing a `NAN`, a `NAN` with the sign of `sign` is returned.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn copysign(self, sign: Self) -> Self;

    /// Returns the minimum of each element.
    ///
    /// If one of the values is `NAN`, then the other value is returned. If both values compare
    /// equal, including `+0.0` and `-0.0`, either value may be returned.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn simd_min(self, other: Self) -> Self;

    /// Returns the maximum of each element.
    ///
    /// If one of the values is `NAN`, then the other value is returned. If both values compare
    /// equal, including `+0.0` and `-0.0`, either value may be returned.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn simd_max(self, other: Self) -> Self;

    /// Restrict each element to a certain interval unless it is NaN.
    ///
    /// For each element in `self`, returns the corresponding element in `max` if the element is
    /// greater than `max`, and the corresponding element in `min` if the element is less
    /// than `min`.  Otherwise returns the element in `self`.
    ///
    /// # Panics
    /// Panics if any lane has `min > max`, or if either bound is NaN.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn simd_clamp(self, min: Self, max: Self) -> Self;

    /// Computes the dot product of two SIMD vectors.
    ///
    /// This is equivalent to multiplying corresponding lanes and reducing their sum:
    /// `(self * rhs).reduce_sum()`.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let a = f32x4::from_array([1.0, 2.0, 3.0, 4.0]);
    /// let b = f32x4::from_array([5.0, 6.0, 7.0, 8.0]);
    /// assert_eq!(a.dot(b), 70.0);
    /// ```
    #[inline]
    fn dot(self, rhs: Self) -> Self::Scalar
    where
        Self: core::ops::Mul<Output = Self>,
    {
        (self * rhs).reduce_sum()
    }

    /// Computes the dot product of the first three lanes, ignoring all remaining lanes.
    ///
    /// This is useful for 3D vectors stored in four-lane SIMD values, where the fourth
    /// lane is padding or a homogeneous coordinate. The vector must have at least three lanes.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let a = f32x4::from_array([1.0, 2.0, 3.0, 999.0]);
    /// let b = f32x4::from_array([4.0, 5.0, 6.0, 888.0]);
    /// assert_eq!(a.dot3(b), 32.0);
    /// ```
    #[must_use = "method returns the dot product and does not mutate the original value"]
    fn dot3(self, rhs: Self) -> Self::Scalar;

    /// Computes the dot product of the first four lanes, ignoring all remaining lanes.
    /// The vector must have at least four lanes.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let a = f32x4::from_array([1.0, 2.0, 3.0, 4.0]);
    /// let b = f32x4::from_array([5.0, 6.0, 7.0, 8.0]);
    /// assert_eq!(a.dot4(b), 70.0);
    /// ```
    #[must_use = "method returns the dot product and does not mutate the original value"]
    fn dot4(self, rhs: Self) -> Self::Scalar;

    /// Returns the sum of the elements of the vector.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let v = f32x2::from_array([1., 2.]);
    /// assert_eq!(v.reduce_sum(), 3.);
    /// ```
    fn reduce_sum(self) -> Self::Scalar;

    /// Returns the sum of the elements using a deterministic pairwise reduction tree.
    ///
    /// Adjacent lanes are added in pairs, then each level is reduced in the same way until
    /// one value remains. This avoids the long dependency chain of a sequential reduction,
    /// while keeping the reduction order consistent across targets.
    #[must_use]
    fn pairwise_reduce_sum(self) -> Self::Scalar;

    /// Returns the product of the elements using a deterministic pairwise reduction tree.
    ///
    /// Adjacent lanes are multiplied in pairs, then each level is reduced in the same way
    /// until one value remains. The result can differ from the ordered product because
    /// floating-point multiplication is not associative.
    #[must_use]
    fn pairwise_reduce_product(self) -> Self::Scalar;

    /// Returns the sum of the elements using relaxed algebraic floating-point semantics.
    ///
    /// Unlike the ordered reduction, this operation permits reassociation and other
    /// algebraic optimizations that may change rounding, NaN, infinity, and signed-zero
    /// behavior. Use it only when those differences are acceptable.
    #[must_use]
    fn algebraic_reduce_sum(self) -> Self::Scalar;

    /// Returns the product of the elements using relaxed algebraic floating-point semantics.
    ///
    /// This permits reassociation and other algebraic optimizations that may change rounding,
    /// NaN, infinity, and signed-zero behavior. Use it only when those differences are acceptable.
    #[must_use]
    fn algebraic_reduce_product(self) -> Self::Scalar;

    /// Reducing multiply.  Returns the product of the elements of the vector.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let v = f32x2::from_array([3., 4.]);
    /// assert_eq!(v.reduce_product(), 12.);
    /// ```
    fn reduce_product(self) -> Self::Scalar;

    /// Returns the maximum element in the vector.
    ///
    /// Returns values based on equality, so a vector containing both `0.` and `-0.` may
    /// return either.
    ///
    /// This function will not return `NaN` unless all elements are `NaN`.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let v = f32x2::from_array([1., 2.]);
    /// assert_eq!(v.reduce_max(), 2.);
    ///
    /// // NaN values are skipped...
    /// let v = f32x2::from_array([1., f32::NAN]);
    /// assert_eq!(v.reduce_max(), 1.);
    ///
    /// // ...unless all values are NaN
    /// let v = f32x2::from_array([f32::NAN, f32::NAN]);
    /// assert!(v.reduce_max().is_nan());
    /// ```
    fn reduce_max(self) -> Self::Scalar;

    /// Returns the minimum element in the vector.
    ///
    /// Returns values based on equality, so a vector containing both `0.` and `-0.` may
    /// return either.
    ///
    /// This function will not return `NaN` unless all elements are `NaN`.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::prelude::*;
    /// let v = f32x2::from_array([3., 7.]);
    /// assert_eq!(v.reduce_min(), 3.);
    ///
    /// // NaN values are skipped...
    /// let v = f32x2::from_array([1., f32::NAN]);
    /// assert_eq!(v.reduce_min(), 1.);
    ///
    /// // ...unless all values are NaN
    /// let v = f32x2::from_array([f32::NAN, f32::NAN]);
    /// assert!(v.reduce_min().is_nan());
    /// ```
    fn reduce_min(self) -> Self::Scalar;
}

// Keep floating-point classification and typed mask construction behind a
// codegen boundary. On Windows GNU, returning an intermediate bool array from
// these helpers can corrupt the mask lanes at the call site.
#[cfg(not(target_arch = "arm"))]
#[inline(never)]
fn f16_to_mask_lanes<const N: usize>(value: &[f16; N]) -> Mask<<i16 as SimdElement>::Mask, N> {
    // Read the stored representation directly so subnormal values remain nonzero
    // even on targets that flush floating-point subnormal operations to zero.
    let raw_bytes = value.as_ptr().cast::<u8>();
    let lanes = core::array::from_fn(|i| {
        // SAFETY: each f16 lane occupies two initialized bytes.
        let bytes = unsafe { [raw_bytes.add(2 * i).read(), raw_bytes.add(2 * i + 1).read()] };
        u16::from_ne_bytes(bytes) & 0x7fff != 0
    });
    Mask::from_array(lanes)
}

#[cfg(not(target_arch = "arm"))]
#[inline(never)]
fn f32_to_mask_lanes<const N: usize>(value: &[f32; N]) -> Mask<<i32 as SimdElement>::Mask, N> {
    Mask::from_array(value.map(|lane| lane.to_bits() & 0x7fff_ffff != 0))
}

#[cfg(not(target_arch = "arm"))]
#[inline(never)]
fn f64_to_mask_lanes<const N: usize>(value: &[f64; N]) -> Mask<<i64 as SimdElement>::Mask, N> {
    Mask::from_array(value.map(|lane| lane.to_bits() & 0x7fff_ffff_ffff_ffff != 0))
}

trait AlgebraicReduce: SimdElement {
    fn reduce<const N: usize>(value: Simd<Self, N>) -> Self;
}

trait AlgebraicReduceProduct: SimdElement {
    fn reduce_product<const N: usize>(value: Simd<Self, N>) -> Self;
}

impl AlgebraicReduceProduct for f16 {
    #[inline]
    fn reduce_product<const N: usize>(value: Simd<Self, N>) -> Self {
        value
            .as_array()
            .iter()
            .copied()
            .fold(1.0, |product, lane| product.algebraic_mul(lane))
    }
}

impl AlgebraicReduceProduct for f32 {
    #[inline]
    fn reduce_product<const N: usize>(value: Simd<Self, N>) -> Self {
        #[cfg(miri)]
        {
            return value
                .as_array()
                .iter()
                .copied()
                .fold(1.0, |product, lane| product * lane);
        }
        #[cfg(not(miri))]
        {
            // SAFETY: value is a supported f32 SIMD vector; algebraic reduction permits reassociation.
            unsafe { core::intrinsics::simd::simd_reduce_mul_unordered(value) }
        }
    }
}

impl AlgebraicReduceProduct for f64 {
    #[inline]
    fn reduce_product<const N: usize>(value: Simd<Self, N>) -> Self {
        #[cfg(miri)]
        {
            return value
                .as_array()
                .iter()
                .copied()
                .fold(1.0, |product, lane| product * lane);
        }
        #[cfg(not(miri))]
        {
            // SAFETY: value is a supported f64 SIMD vector; algebraic reduction permits reassociation.
            unsafe { core::intrinsics::simd::simd_reduce_mul_unordered(value) }
        }
    }
}

impl AlgebraicReduce for f16 {
    #[inline]
    fn reduce<const N: usize>(value: Simd<Self, N>) -> Self {
        value
            .as_array()
            .iter()
            .copied()
            .fold(0.0, |sum, lane| sum.algebraic_add(lane))
    }
}

impl AlgebraicReduce for f32 {
    #[inline]
    fn reduce<const N: usize>(value: Simd<Self, N>) -> Self {
        #[cfg(miri)]
        {
            return value
                .as_array()
                .iter()
                .copied()
                .fold(0.0, |sum, lane| sum.algebraic_add(lane));
        }
        #[cfg(not(miri))]
        {
            // SAFETY: value is a supported f32 SIMD vector; algebraic reduction permits reassociation.
            unsafe { core::intrinsics::simd::simd_reduce_add_unordered(value) }
        }
    }
}

impl AlgebraicReduce for f64 {
    #[inline]
    fn reduce<const N: usize>(value: Simd<Self, N>) -> Self {
        #[cfg(miri)]
        {
            return value
                .as_array()
                .iter()
                .copied()
                .fold(0.0, |sum, lane| sum.algebraic_add(lane));
        }
        #[cfg(not(miri))]
        {
            // SAFETY: value is a supported f64 SIMD vector; algebraic reduction permits reassociation.
            unsafe { core::intrinsics::simd::simd_reduce_add_unordered(value) }
        }
    }
}

macro_rules! impl_trait {
    { $($ty:ty { bits: $bits_ty:ty, mask: $mask_ty:ty, to_mask: $to_mask:ident }),* } => {
        $(
        impl<const N: usize> SimdFloat for Simd<$ty, N>
        {
            type Mask = Mask<<$mask_ty as SimdElement>::Mask, N>;
            type Scalar = $ty;
            type Bits = Simd<$bits_ty, N>;
            type Cast<T: SimdElement> = Simd<T, N>;

            #[inline]
            fn to_mask(self) -> Self::Mask {
                // ARMv7 NEON may flush subnormal floating-point values during SIMD
                // bitcasts/comparisons. Inspect the stored bytes as integers instead.
                #[cfg(target_arch = "arm")]
                {
                    let lane_size = core::mem::size_of::<$ty>();
                    let raw_bytes = self.as_array().as_ptr().cast::<u8>();
                    let lanes: [bool; N] = core::array::from_fn(|i| {
                        let mut magnitude = 0_u8;
                        for byte_index in 0..lane_size {
                            // SAFETY: each lane consists of lane_size initialized bytes.
                            let mut byte = unsafe {
                                raw_bytes.add(i * lane_size + byte_index).read()
                            };
                            #[cfg(target_endian = "little")]
                            if byte_index + 1 == lane_size {
                                byte &= 0x7f;
                            }
                            #[cfg(target_endian = "big")]
                            if byte_index == 0 {
                                byte &= 0x7f;
                            }
                            magnitude |= byte;
                        }
                        magnitude != 0
                    });
                    Mask::from_array(lanes)
                }
                #[cfg(not(target_arch = "arm"))]
                {
                    // Compare magnitude bits so subnormals remain nonzero even on targets
                    // that flush floating-point subnormal comparisons to zero.
                    $to_mask(self.as_array())
                }
            }

            #[inline]
            fn cast<T: SimdCast>(self) -> Self::Cast<T> {
                // Safety: supported types are guaranteed by SimdCast
                unsafe { core::intrinsics::simd::simd_as(self) }
            }

            #[inline]
            fn algebraic_add(self, other: Self) -> Self {
                Self::from_array(core::array::from_fn(|lane| {
                    self.as_array()[lane].algebraic_add(other.as_array()[lane])
                }))
            }

            #[inline]
            fn algebraic_sub(self, other: Self) -> Self {
                Self::from_array(core::array::from_fn(|lane| {
                    self.as_array()[lane].algebraic_sub(other.as_array()[lane])
                }))
            }

            #[inline]
            fn algebraic_mul(self, other: Self) -> Self {
                Self::from_array(core::array::from_fn(|lane| {
                    self.as_array()[lane].algebraic_mul(other.as_array()[lane])
                }))
            }

            #[inline]
            fn algebraic_div(self, other: Self) -> Self {
                Self::from_array(core::array::from_fn(|lane| {
                    self.as_array()[lane].algebraic_div(other.as_array()[lane])
                }))
            }

            #[inline]
            fn algebraic_rem(self, other: Self) -> Self {
                Self::from_array(core::array::from_fn(|lane| {
                    self.as_array()[lane].algebraic_rem(other.as_array()[lane])
                }))
            }

            #[inline]
            fn mul_add_relaxed(self, a: Self, b: Self) -> Self {
                // Safety: all three operands are SIMD vectors of supported float lanes.
                unsafe { core::intrinsics::simd::simd_relaxed_fma(self, a, b) }
            }

            #[inline]
            fn mul_sub_relaxed(self, a: Self, b: Self) -> Self {
                // Safety: all three operands are SIMD vectors of supported float lanes.
                unsafe { core::intrinsics::simd::simd_relaxed_fma(self, a, -b) }
            }

            #[inline]
            #[cfg_attr(miri, track_caller)] // even without panics, this helps for Miri backtraces
            unsafe fn to_int_unchecked<I: SimdCast>(self) -> Self::Cast<I>
            where
                Self::Scalar: core::convert::FloatToInt<I>,
            {
                // Safety: supported types are guaranteed by SimdCast, the caller is responsible for the extra invariants
                unsafe { core::intrinsics::simd::simd_cast(self) }
            }

            #[inline]
            fn to_bits(self) -> Simd<$bits_ty, N> {
                assert_eq!(size_of::<Self>(), size_of::<Self::Bits>());
                // Safety: transmuting between vector types is safe
                unsafe { core::mem::transmute_copy(&self) }
            }

            #[inline]
            fn from_bits(bits: Simd<$bits_ty, N>) -> Self {
                assert_eq!(size_of::<Self>(), size_of::<Self::Bits>());
                // Safety: transmuting between vector types is safe
                unsafe { core::mem::transmute_copy(&bits) }
            }

            #[inline]
            fn abs(self) -> Self {
                // Safety: `self` is a float vector
                unsafe { core::intrinsics::simd::simd_fabs(self) }
            }

            #[inline]
            fn round_ties_even(self) -> Self {
                // Safety: `self` is a SIMD vector of supported floating-point lanes.
                unsafe { core::intrinsics::simd::simd_round_ties_even(self) }
            }

            #[inline]
            fn recip(self) -> Self {
                Self::splat(1.0) / self
            }

            #[inline]
            fn to_degrees(self) -> Self {
                // to_degrees uses a special constant for better precision, so extract that constant
                self * Self::splat(Self::Scalar::to_degrees(1.))
            }

            #[inline]
            fn to_radians(self) -> Self {
                self * Self::splat(Self::Scalar::to_radians(1.))
            }

            #[inline]
            fn is_sign_positive(self) -> Self::Mask {
                !self.is_sign_negative()
            }

            #[inline]
            fn is_sign_negative(self) -> Self::Mask {
                let sign_bits = self.to_bits() & Simd::splat((!0 >> 1) + 1);
                sign_bits.simd_gt(Simd::splat(0))
            }

            #[inline]
            fn is_nan(self) -> Self::Mask {
                // A NaN has an all-ones exponent and a nonzero mantissa.
                let bits = self.to_bits();
                let magnitude = bits & Simd::splat(!0 >> 1);
                let exponent = bits & Self::splat(Self::Scalar::INFINITY).to_bits();
                let exponent_mask = Self::splat(Self::Scalar::INFINITY).to_bits();
                exponent.simd_eq(exponent_mask) & magnitude.simd_ne(exponent_mask)
            }

            #[inline]
            fn is_infinite(self) -> Self::Mask {
                // The magnitude bits of either infinity equal the exponent mask.
                let magnitude = self.to_bits() & Simd::splat(!0 >> 1);
                magnitude.simd_eq(Self::splat(Self::Scalar::INFINITY).to_bits())
            }

            #[inline]
            fn is_finite(self) -> Self::Mask {
                // Finite values are exactly those whose exponent is not all ones.
                let exponent = self.to_bits() & Self::splat(Self::Scalar::INFINITY).to_bits();
                exponent.simd_ne(Self::splat(Self::Scalar::INFINITY).to_bits())
            }

            #[inline]
            fn is_subnormal(self) -> Self::Mask {
                // Classify exponent and magnitude bits directly: floating-point
                // comparisons may flush subnormal lanes to zero on some targets.
                let bits = self.to_bits();
                let magnitude = bits & Simd::splat(!0 >> 1);
                let exponent = bits & Self::splat(Self::Scalar::INFINITY).to_bits();
                magnitude.simd_ne(Simd::splat(0)) & exponent.simd_eq(Simd::splat(0))
            }

            #[inline]
            fn is_normal(self) -> Self::Mask {
                // A normal value has a nonzero exponent that is not all ones.
                // This bitwise test also avoids target-dependent denormal handling.
                let exponent = self.to_bits() & Self::splat(Self::Scalar::INFINITY).to_bits();
                let exponent_mask = Self::splat(Self::Scalar::INFINITY).to_bits();
                exponent.simd_ne(Simd::splat(0)) & exponent.simd_ne(exponent_mask)
            }

            #[inline]
            fn signum(self) -> Self {
                // Preserve the original NaN payload and sign, matching scalar signum.
                self.is_nan().select(self, Self::splat(1.0).copysign(self))
            }

            #[inline]
            fn copysign(self, sign: Self) -> Self {
                // Current optimized code generation misplaces the sign bit for
                // 14- and 15-lane vectors on AArch64, LoongArch64 and PowerPC64.
                // Keep the bitwise SIMD implementation for other shapes; use
                // scalar copysign for these two affected widths.
                #[cfg(any(
                    target_arch = "aarch64",
                    target_arch = "loongarch64",
                    target_arch = "powerpc64",
                ))]
                if N == 14 || N == 15 {
                    let values = self.as_array();
                    let signs = sign.as_array();
                    return Self::from_array(core::array::from_fn(|lane| {
                        values[lane].copysign(signs[lane])
                    }));
                }

                let sign_bit = sign.to_bits() & Self::splat(-0.).to_bits();
                let magnitude = self.to_bits() & !Self::splat(-0.).to_bits();
                Self::from_bits(sign_bit | magnitude)
            }

            #[inline]
            fn simd_min(self, other: Self) -> Self {
                // Safety: `self` and `other` are float vectors
                unsafe { core::intrinsics::simd::simd_minimum_number_nsz(self, other) }
            }

            #[inline]
            fn simd_max(self, other: Self) -> Self {
                // Safety: `self` and `other` are floating point vectors
                unsafe { core::intrinsics::simd::simd_maximum_number_nsz(self, other) }
            }

            #[inline]
            fn simd_clamp(self, min: Self, max: Self) -> Self {
                assert!(
                    min.simd_le(max).all(),
                    "each element in `min` must be less than or equal to the corresponding element in `max`",
                );
                let mut x = self;
                x = x.simd_lt(min).select(min, x);
                x = x.simd_gt(max).select(max, x);
                x
            }

            #[inline]
            fn reduce_sum(self) -> Self::Scalar {
                // LLVM sum is inaccurate on i586
                if cfg!(all(target_arch = "x86", not(target_feature = "sse2"))) {
                    self.as_array().iter().sum()
                } else {
                    // Safety: `self` is a float vector
                    unsafe { core::intrinsics::simd::simd_reduce_add_ordered(self, -0.) }
                }
            }

            #[inline]
            fn pairwise_reduce_sum(self) -> Self::Scalar {
                let mut values = *self.as_array();
                let mut len = N;
                while len > 1 {
                    let pairs = len / 2;
                    for index in 0..pairs {
                        values[index] = values[index * 2] + values[index * 2 + 1];
                    }
                    if len % 2 == 1 {
                        values[pairs] = values[len - 1];
                    }
                    len = pairs + len % 2;
                }
                values[0]
            }

            #[inline]
            fn pairwise_reduce_product(self) -> Self::Scalar {
                let mut values = *self.as_array();
                let mut len = N;
                while len > 1 {
                    let pairs = len / 2;
                    for index in 0..pairs {
                        values[index] = values[index * 2] * values[index * 2 + 1];
                    }
                    if len % 2 == 1 {
                        values[pairs] = values[len - 1];
                    }
                    len = pairs + len % 2;
                }
                values[0]
            }

            #[inline]
            fn algebraic_reduce_sum(self) -> Self::Scalar {
                <$ty as AlgebraicReduce>::reduce(self)
            }

            #[inline]
            fn algebraic_reduce_product(self) -> Self::Scalar {
                <$ty as AlgebraicReduceProduct>::reduce_product(self)
            }

            #[inline]
            fn reduce_product(self) -> Self::Scalar {
                // LLVM product is inaccurate on i586
                if cfg!(all(target_arch = "x86", not(target_feature = "sse2"))) {
                    self.as_array().iter().product()
                } else {
                    // Safety: `self` is a float vector
                    unsafe { core::intrinsics::simd::simd_reduce_mul_ordered(self, 1.) }
                }
            }

            #[inline]
            fn reduce_max(self) -> Self::Scalar {
                // LLVM has no intrinsic we can use here
                // (https://github.com/llvm/llvm-project/issues/185827).
                self.as_array().iter().copied().fold(Self::Scalar::NAN, Self::Scalar::max)
            }

            #[inline]
            fn reduce_min(self) -> Self::Scalar {
                self.as_array().iter().copied().fold(Self::Scalar::NAN, Self::Scalar::min)
            }

            #[inline]
            fn dot3(self, rhs: Self) -> Self::Scalar {
                const { assert!(N >= 3, "dot3 requires at least 3 lanes") };
                let lhs = self.as_array();
                let rhs = rhs.as_array();
                lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
            }

            #[inline]
            fn dot4(self, rhs: Self) -> Self::Scalar {
                const { assert!(N >= 4, "dot4 requires at least 4 lanes") };
                let lhs = self.as_array();
                let rhs = rhs.as_array();
                lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2] + lhs[3] * rhs[3]
            }
        }
        )*
    }
}

impl_trait! { f16 { bits: u16, mask: i16, to_mask: f16_to_mask_lanes }, f32 { bits: u32, mask: i32, to_mask: f32_to_mask_lanes }, f64 { bits: u64, mask: i64, to_mask: f64_to_mask_lanes } }
