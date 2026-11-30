//! Types and traits associated with masking elements of vectors.
//! Types representing
#![allow(non_camel_case_types)]

use crate::simd::{Select, Simd, SimdCast, SimdElement};
use core::cmp::Ordering;
use core::{fmt, mem};

pub(crate) trait FixEndianness {
    fn fix_endianness(self) -> Self;
}

macro_rules! impl_fix_endianness {
    { $($int:ty),* } => {
        $(
        impl FixEndianness for $int {
            #[inline(always)]
            fn fix_endianness(self) -> Self {
                if cfg!(target_endian = "big") {
                    <$int>::reverse_bits(self)
                } else {
                    self
                }
            }
        }
        )*
    }
}

impl_fix_endianness! { u8, u16, u32, u64 }

mod private_methods {
    use super::*;

    /// Implementation-only operations for the built-in mask element types.
    ///
    /// Keeping this trait in a private module prevents its associated items from
    /// leaking through the public `MaskElement` supertrait.
    pub impl(super) trait PrivateMethods {
        fn valid<const N: usize>(values: Simd<Self, N>) -> bool
        where
            Self: SimdElement;

        fn eq(self, other: Self) -> bool;

        fn to_usize(self) -> usize;
        fn max_unsigned() -> u64;

        type Unsigned: SimdElement;

        const TRUE: Self;

        const FALSE: Self;
    }
}

use private_methods::PrivateMethods;

/// Marker trait for types that may be used as SIMD mask elements.
///
/// The private supertrait also prevents downstream code from calling
/// implementation-only helpers through this public trait.
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::MaskElement;
/// fn leak<T: MaskElement>() {
///     let _ = <T as MaskElement>::TRUE;
/// }
/// ```
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::MaskElement;
/// fn leak<T: MaskElement>() {
///     let _: <T as MaskElement>::Unsigned;
/// }
/// ```
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::MaskElement;
/// fn leak<T: MaskElement>(value: T) {
///     let _ = <T as MaskElement>::eq(value, value);
/// }
/// ```
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::MaskElement;
/// fn leak<T: MaskElement>() {
///     let _ = <T as MaskElement>::FALSE;
/// }
/// ```
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::{MaskElement, Simd};
/// fn leak<T: MaskElement>() {
///     let _ = <T as MaskElement>::valid::<4>(Simd::<T, 4>::splat(0));
/// }
/// ```
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::MaskElement;
/// fn leak<T: MaskElement>(value: T) {
///     let _ = <T as MaskElement>::to_usize(value);
/// }
/// ```
///
/// ```compile_fail
/// #![feature(portable_simd)]
/// use core_simd::simd::MaskElement;
/// fn leak<T: MaskElement>() {
///     let _ = <T as MaskElement>::max_unsigned();
/// }
/// ```
///
/// # Safety
/// Type must be a signed integer.
#[allow(private_bounds)]
pub impl(self) unsafe trait MaskElement:
    SimdElement<Mask = Self> + SimdCast + PrivateMethods
{
}

macro_rules! impl_element {
    { $ty:ty, $unsigned:ty } => {
        impl PrivateMethods for $ty {
            #[inline]
            fn valid<const N: usize>(value: Simd<Self, N>) -> bool {
                // We can't use `Simd` directly, because `Simd`'s functions call this function and
                // we will end up with an infinite loop.
                // Safety: `value` is an integer vector
                unsafe {
                    use core::intrinsics::simd;
                    let falses: Simd<Self, N> = simd::simd_eq(value, Simd::splat(0 as _));
                    let trues: Simd<Self, N> = simd::simd_eq(value, Simd::splat(-1 as _));
                    let valid: Simd<Self, N> = simd::simd_or(falses, trues);
                    simd::simd_reduce_all(valid)
                }
            }

            #[inline]
            fn eq(self, other: Self) -> bool { self == other }

            #[inline]
            fn to_usize(self) -> usize {
                self as usize
            }

            #[inline]
            fn max_unsigned() -> u64 {
                <$unsigned>::MAX as u64
            }

            type Unsigned = $unsigned;

            const TRUE: Self = -1;
            const FALSE: Self = 0;
        }

        // Safety: this is a valid mask element type
        unsafe impl MaskElement for $ty {}
    }
}

impl_element! { i8, u8 }
impl_element! { i16, u16 }
impl_element! { i32, u32 }
impl_element! { i64, u64 }
impl_element! { isize, usize }

/// A SIMD vector mask for `N` elements of width specified by `Element`.
///
/// Masks represent boolean inclusion/exclusion on a per-element basis.
///
/// The layout of this type is unspecified, and may change between platforms
/// and/or Rust versions, and code should not assume that it is equivalent to
/// `[T; N]`.
///
/// `N` cannot be 0 and may be at most 64. This limit may be increased in
/// the future.
#[repr(transparent)]
pub struct Mask<T, const N: usize>(Simd<T, N>)
where
    T: MaskElement;

impl<T, const N: usize> Copy for Mask<T, N> where T: MaskElement {}

impl<T, const N: usize> Clone for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const N: usize> Mask<T, N>
where
    T: MaskElement,
{
    /// Constructs a mask by setting all elements to the given value.
    #[inline]
    #[rustc_const_unstable(feature = "portable_simd", issue = "86656")]
    pub const fn splat(value: bool) -> Self {
        Self(Simd::splat(if value { T::TRUE } else { T::FALSE }))
    }

    /// Converts an array of bools to a SIMD mask.
    #[inline]
    pub fn from_array(array: [bool; N]) -> Self {
        // Construct the mask directly in its final lane type. Every lane is
        // exactly T::TRUE or T::FALSE, so the representation invariant is
        // established by construction; routing through from_simd_unchecked
        // would redundantly re-check it with SIMD instructions (which are
        // miscompiled for four byte lanes on some LoongArch toolchains).
        let lanes = array.map(|value| if value { T::TRUE } else { T::FALSE });
        Self(Simd::from_array(lanes))
    }

    /// Converts a SIMD mask to an array of bools.
    #[inline]
    pub fn to_array(self) -> [bool; N] {
        // LoongArch LLVM code generation miscompiles byte-wide SIMD operations
        // for four lanes. Avoid vector casts and bitwise operations in that case.
        #[cfg(target_arch = "loongarch64")]
        if mem::size_of::<T>() == 1 && N == 4 {
            return core::array::from_fn(|lane| T::eq(self.0.as_array()[lane], T::TRUE));
        }

        // SAFETY: Rust's bool has a layout of 1 byte (u8) with a value of
        //     true:    0b_0000_0001
        //     false:   0b_0000_0000
        // Thus, an array of bools is also a valid array of bytes: [u8; N]
        // Since our masks are equal to integers where all bits are set,
        // we can simply convert them to i8s, and then bitand them by the
        // bitpattern for Rust's "true" bool.
        // This would be hypothetically valid as an "in-place" transmute,
        // but these are "dependently-sized" types, so copy elision it is!
        unsafe {
            let mut bytes: Simd<i8, N> = core::intrinsics::simd::simd_cast(self.to_simd());
            bytes &= Simd::splat(1i8);
            mem::transmute_copy(&bytes)
        }
    }

    /// Converts a mask to booleans using scalar lane reads.
    ///
    /// This avoids vectorized mask conversion on targets with broken lowering
    /// for narrow SIMD masks. It is intentionally crate-private and is only
    /// used by target-specific scalar fallbacks.
    #[cfg(target_arch = "loongarch64")]
    #[inline(never)]
    pub(crate) fn to_array_scalar(self) -> [bool; N] {
        let lanes = self.0.as_array();
        core::array::from_fn(|lane| T::to_usize(lanes[lane]) != 0)
    }

    /// Converts a vector of integers to a mask, where 0 represents `false` and -1
    /// represents `true`.
    ///
    /// # Safety
    /// All elements must be either 0 or -1.
    #[inline]
    #[must_use = "method returns a new mask and does not mutate the original value"]
    pub unsafe fn from_simd_unchecked(value: Simd<T, N>) -> Self {
        // Safety: the caller must confirm this invariant
        unsafe {
            core::intrinsics::assume(<T as PrivateMethods>::valid(value));
        }
        Self(value)
    }

    /// Converts a vector of integers to a mask, where 0 represents `false` and -1
    /// represents `true`.
    ///
    /// # Panics
    /// Panics if any element is not 0 or -1.
    #[inline]
    #[must_use = "method returns a new mask and does not mutate the original value"]
    #[track_caller]
    pub fn from_simd(value: Simd<T, N>) -> Self {
        assert!(T::valid(value), "all values must be either 0 or -1",);
        // Safety: the validity has been checked
        unsafe { Self::from_simd_unchecked(value) }
    }

    /// Converts the mask to a vector of integers, where 0 represents `false` and -1
    /// represents `true`.
    #[inline]
    #[must_use = "method returns a new vector and does not mutate the original value"]
    pub fn to_simd(self) -> Simd<T, N> {
        self.0
    }

    /// Converts the mask to a mask of any other element size.
    #[inline]
    #[must_use = "method returns a new mask and does not mutate the original value"]
    pub fn cast<U: MaskElement>(self) -> Mask<U, N> {
        // Safety: mask elements are integers
        unsafe { Mask(core::intrinsics::simd::simd_as(self.0)) }
    }

    /// Tests the value of the specified element.
    ///
    /// # Safety
    /// `index` must be less than `self.len()`.
    #[inline]
    #[must_use = "method returns a new bool and does not mutate the original value"]
    pub unsafe fn test_unchecked(&self, index: usize) -> bool {
        // Safety: the caller must confirm this invariant
        unsafe { T::eq(self.0.get_unchecked(index), T::TRUE) }
    }

    /// Tests the value of the specified element.
    ///
    /// # Panics
    /// Panics if `index` is greater than or equal to the number of elements in the vector.
    #[inline]
    #[must_use = "method returns a new bool and does not mutate the original value"]
    #[track_caller]
    pub fn test(&self, index: usize) -> bool {
        T::eq(self.0.get(index), T::TRUE)
    }

    /// Tests the value of the specified element, or returns `None` if the index is out of bounds.
    ///
    /// Unlike [`Self::test`], this method does not panic when `index` is outside the mask.
    #[inline]
    #[must_use = "method returns a new optional bool and does not mutate the original value"]
    pub fn test_checked(&self, index: usize) -> Option<bool> {
        self.0.get_checked(index).map(|value| T::eq(value, T::TRUE))
    }

    /// Sets the value of the specified element.
    ///
    /// # Safety
    /// `index` must be less than `self.len()`.
    #[inline]
    pub unsafe fn set_unchecked(&mut self, index: usize, value: bool) {
        // Safety: the caller must confirm this invariant
        unsafe {
            self.0
                .set_unchecked(index, if value { T::TRUE } else { T::FALSE });
        }
    }

    /// Sets the value of the specified element.
    ///
    /// # Panics
    /// Panics if `index` is greater than or equal to the number of elements in the vector.
    #[inline]
    #[track_caller]
    pub fn set(&mut self, index: usize, value: bool) {
        self.0.set(index, if value { T::TRUE } else { T::FALSE });
    }

    /// Sets the value of the specified element, or returns `None` if the index is out of bounds.
    ///
    /// Unlike [`Self::set`], this method does not panic when `index` is outside the mask.
    #[inline]
    #[must_use = "method returns an optional result and mutates the mask only when the index is valid"]
    pub fn set_checked(&mut self, index: usize, value: bool) -> Option<()> {
        self.0
            .set_checked(index, if value { T::TRUE } else { T::FALSE })
    }

    /// Returns true if any element is set, or false otherwise.
    #[inline]
    #[must_use = "method returns a new bool and does not mutate the original value"]
    pub fn any(self) -> bool {
        // LLVM may scalarize 128-bit NEON mask reductions on 32-bit ARM.
        // Reduce the bytes pairwise in NEON before extracting one scalar.
        #[cfg(all(
            target_arch = "arm",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "v7"
        ))]
        if mem::size_of::<Self>() == 16 {
            // SAFETY: a 128-bit SIMD mask is exactly 16 bytes. Each lane is
            // either all-zero or all-one, so byte-wise max preserves any().
            let bytes: core::arch::arm::uint8x16_t = unsafe { mem::transmute_copy(&self.0) };
            // SAFETY: all values are valid NEON vectors; pairwise max is defined
            // for every byte pattern.
            unsafe {
                let mut reduced = core::arch::arm::vpmax_u8(
                    core::arch::arm::vget_low_u8(bytes),
                    core::arch::arm::vget_high_u8(bytes),
                );
                reduced = core::arch::arm::vpmax_u8(reduced, reduced);
                reduced = core::arch::arm::vpmax_u8(reduced, reduced);
                reduced = core::arch::arm::vpmax_u8(reduced, reduced);
                return core::arch::arm::vget_lane_u8::<0>(reduced) != 0;
            }
        }

        // Safety: `self` is a mask vector
        unsafe { core::intrinsics::simd::simd_reduce_any(self.0) }
    }

    /// Returns true if all elements are set, or false otherwise.
    #[inline]
    #[must_use = "method returns a new bool and does not mutate the original value"]
    pub fn all(self) -> bool {
        // LLVM may scalarize 128-bit NEON mask reductions on 32-bit ARM.
        // Reduce the bytes pairwise in NEON before extracting one scalar.
        #[cfg(all(
            target_arch = "arm",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "v7"
        ))]
        if mem::size_of::<Self>() == 16 {
            // SAFETY: a 128-bit SIMD mask is exactly 16 bytes. Each lane is
            // either all-zero or all-one, so byte-wise min preserves all().
            let bytes: core::arch::arm::uint8x16_t = unsafe { mem::transmute_copy(&self.0) };
            // SAFETY: all values are valid NEON vectors; pairwise min is defined
            // for every byte pattern.
            unsafe {
                let mut reduced = core::arch::arm::vpmin_u8(
                    core::arch::arm::vget_low_u8(bytes),
                    core::arch::arm::vget_high_u8(bytes),
                );
                reduced = core::arch::arm::vpmin_u8(reduced, reduced);
                reduced = core::arch::arm::vpmin_u8(reduced, reduced);
                reduced = core::arch::arm::vpmin_u8(reduced, reduced);
                return core::arch::arm::vget_lane_u8::<0>(reduced) == u8::MAX;
            }
        }

        // Safety: `self` is a mask vector
        unsafe { core::intrinsics::simd::simd_reduce_all(self.0) }
    }

    /// Returns the number of set (true) elements in the mask.
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::mask32x4;
    /// let mask = mask32x4::from_array([true, false, true, true]);
    /// assert_eq!(mask.count(), 3);
    /// ```
    #[inline]
    #[must_use = "method returns the number of set elements and does not mutate the mask"]
    pub fn count(self) -> usize {
        self.to_bitmask().count_ones() as usize
    }
    /// Creates a bitmask from a mask.
    ///
    /// Each bit is set if the corresponding element in the mask is `true`.
    #[inline]
    #[must_use = "method returns a new integer and does not mutate the original value"]
    pub fn to_bitmask(self) -> u64 {
        const {
            assert!(N <= 64, "number of elements can't be greater than 64");
        }

        #[inline]
        unsafe fn to_bitmask_impl<T, U: FixEndianness, const M: usize, const N: usize>(
            mask: Mask<T, N>,
        ) -> U
        where
            T: MaskElement,
        {
            let resized = mask.resize::<M>(false);

            // Safety: `resized` is an integer vector with length M, which must match T
            let bitmask: U = unsafe { core::intrinsics::simd::simd_bitmask(resized.0) };

            // LLVM assumes bit order should match endianness
            bitmask.fix_endianness()
        }

        // TODO modify simd_bitmask to zero-extend output, making this unnecessary
        if N <= 8 {
            // Safety: bitmask matches length
            unsafe { to_bitmask_impl::<T, u8, 8, N>(self) as u64 }
        } else if N <= 16 {
            // Safety: bitmask matches length
            unsafe { to_bitmask_impl::<T, u16, 16, N>(self) as u64 }
        } else if N <= 32 {
            // Safety: bitmask matches length
            unsafe { to_bitmask_impl::<T, u32, 32, N>(self) as u64 }
        } else {
            // Safety: bitmask matches length
            unsafe { to_bitmask_impl::<T, u64, 64, N>(self) }
        }
    }

    /// Creates a mask from a bitmask.
    ///
    /// For each bit, if it is set, the corresponding element in the mask is set to `true`.
    /// Bits beyond the number of elements in the mask are ignored.
    #[inline]
    #[must_use = "method returns a new mask and does not mutate the original value"]
    pub fn from_bitmask(bitmask: u64) -> Self {
        Self(bitmask.select(Simd::splat(T::TRUE), Simd::splat(T::FALSE)))
    }

    /// Finds the index of the first set element.
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::mask32x8;
    /// assert_eq!(mask32x8::splat(false).first_set(), None);
    /// assert_eq!(mask32x8::splat(true).first_set(), Some(0));
    ///
    /// let mask = mask32x8::from_array([false, true, false, false, true, false, false, true]);
    /// assert_eq!(mask.first_set(), Some(1));
    /// ```
    #[inline]
    #[must_use = "method returns the index and does not mutate the original value"]
    pub fn first_set(self) -> Option<usize> {
        // If bitmasks are efficient, using them is better
        if cfg!(target_feature = "sse") && N <= 64 {
            return self.to_bitmask().lowest_one().map(|i| i as usize);
        }

        // To find the first set index:
        // * create a vector 0..N
        // * replace unset mask elements in that vector with -1
        // * perform _unsigned_ reduce-min
        // * check if the result is -1 or an index

        let index: Simd<T, N> = const {
            let mut index = [0; N];
            let mut i = 0;
            while i < N {
                index[i] = i;
                i += 1;
            }
            // Safety: the input and output are integer vectors
            unsafe { core::intrinsics::simd::simd_cast(Simd::from_array(index)) }
        };

        // Safety: the input and output are integer vectors
        let masked_index: Simd<T, N> =
            unsafe { core::intrinsics::simd::simd_or((!self).to_simd(), index) };

        // Safety: the input and output are integer vectors
        let masked_index: Simd<T::Unsigned, N> =
            unsafe { core::intrinsics::simd::simd_cast(masked_index) };

        // Safety: the input is an integer vector
        let min_index: T::Unsigned =
            unsafe { core::intrinsics::simd::simd_reduce_min(masked_index) };

        // Safety: the return value is the unsigned version of T
        let min_index: T = unsafe { core::mem::transmute_copy(&min_index) };

        if min_index.eq(T::TRUE) {
            None
        } else {
            let min_index = min_index.to_usize();

            // Allow eliminating bounds checks when using the index
            // Safety: the index can't exceed the number of elements in the vector
            unsafe {
                core::hint::assert_unchecked(min_index < N);
            }

            Some(min_index)
        }
    }

    /// Finds the index of the last set element.
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")] use core_simd::simd;
    /// # #[cfg(not(feature = "as_crate"))] use core::simd;
    /// # use simd::mask32x8;
    /// assert_eq!(mask32x8::splat(false).last_set(), None);
    /// assert_eq!(mask32x8::splat(true).last_set(), Some(7));
    ///
    /// let mask = mask32x8::from_array([false, true, false, false, true, false, true, false]);
    /// assert_eq!(mask.last_set(), Some(6));
    /// ```
    #[inline]
    #[must_use = "method returns the index and does not mutate the original value"]
    pub fn last_set(self) -> Option<usize> {
        // If bitmasks are efficient, using them is better
        if cfg!(target_feature = "sse") && N <= 64 {
            return self.to_bitmask().highest_one().map(|i| i as usize);
        }

        // To find the last set index:
        // * create a vector 0..N
        // * replace unset mask elements in that vector with -1
        // * perform _signed_ reduce-max
        // * check if the result is -1 or an index

        let index: Simd<T, N> = const {
            let mut index = [0; N];
            let mut i = 0;
            while i < N {
                index[i] = i;
                i += 1;
            }
            // Safety: the input and output are integer vectors
            unsafe { core::intrinsics::simd::simd_cast(Simd::from_array(index)) }
        };

        // Safety: the input and output are integer vectors
        let masked_index: Simd<T, N> =
            unsafe { core::intrinsics::simd::simd_or((!self).to_simd(), index) };

        // Safety: the input is an integer vector
        let max_index: T = unsafe { core::intrinsics::simd::simd_reduce_max(masked_index) };

        if max_index.eq(T::TRUE) {
            None
        } else {
            let max_index = max_index.to_usize();

            // Allow eliminating bounds checks when using the index
            // Safety: the index can't exceed the number of elements in the vector
            unsafe {
                core::hint::assert_unchecked(max_index < N);
            }

            Some(max_index)
        }
    }
}

// vector/array conversion
impl<T, const N: usize> From<[bool; N]> for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn from(array: [bool; N]) -> Self {
        Self::from_array(array)
    }
}

impl<T, const N: usize> From<Mask<T, N>> for [bool; N]
where
    T: MaskElement,
{
    #[inline]
    fn from(vector: Mask<T, N>) -> Self {
        vector.to_array()
    }
}

impl<T, const N: usize> Default for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn default() -> Self {
        Self::splat(false)
    }
}

impl<T, const N: usize> PartialEq for Mask<T, N>
where
    T: MaskElement + PartialEq,
{
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T, const N: usize> PartialOrd for Mask<T, N>
where
    T: MaskElement + PartialOrd,
{
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.to_array().partial_cmp(&other.to_array())
    }
}

impl<T, const N: usize> fmt::Debug for Mask<T, N>
where
    T: MaskElement + fmt::Debug,
{
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries((0..N).map(|i| self.test(i)))
            .finish()
    }
}

impl<T, const N: usize> core::ops::BitAnd for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        // Safety: `self` is an integer vector
        unsafe { Self(core::intrinsics::simd::simd_and(self.0, rhs.0)) }
    }
}

impl<T, const N: usize> core::ops::BitAnd<bool> for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: bool) -> Self {
        self & Self::splat(rhs)
    }
}

impl<T, const N: usize> core::ops::BitAnd<Mask<T, N>> for bool
where
    T: MaskElement,
{
    type Output = Mask<T, N>;
    #[inline]
    fn bitand(self, rhs: Mask<T, N>) -> Mask<T, N> {
        Mask::splat(self) & rhs
    }
}

impl<T, const N: usize> core::ops::BitOr for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        // Safety: `self` is an integer vector
        unsafe { Self(core::intrinsics::simd::simd_or(self.0, rhs.0)) }
    }
}

impl<T, const N: usize> core::ops::BitOr<bool> for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: bool) -> Self {
        self | Self::splat(rhs)
    }
}

impl<T, const N: usize> core::ops::BitOr<Mask<T, N>> for bool
where
    T: MaskElement,
{
    type Output = Mask<T, N>;
    #[inline]
    fn bitor(self, rhs: Mask<T, N>) -> Mask<T, N> {
        Mask::splat(self) | rhs
    }
}

impl<T, const N: usize> core::ops::BitXor for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self::Output {
        // Safety: `self` is an integer vector
        unsafe { Self(core::intrinsics::simd::simd_xor(self.0, rhs.0)) }
    }
}

impl<T, const N: usize> core::ops::BitXor<bool> for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: bool) -> Self::Output {
        self ^ Self::splat(rhs)
    }
}

impl<T, const N: usize> core::ops::BitXor<Mask<T, N>> for bool
where
    T: MaskElement,
{
    type Output = Mask<T, N>;
    #[inline]
    fn bitxor(self, rhs: Mask<T, N>) -> Self::Output {
        Mask::splat(self) ^ rhs
    }
}

impl<T, const N: usize> core::ops::Not for Mask<T, N>
where
    T: MaskElement,
{
    type Output = Mask<T, N>;
    #[inline]
    fn not(self) -> Self::Output {
        Self::splat(true) ^ self
    }
}

impl<T, const N: usize> core::ops::BitAndAssign for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        *self = *self & rhs;
    }
}

impl<T, const N: usize> core::ops::BitAndAssign<bool> for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn bitand_assign(&mut self, rhs: bool) {
        *self &= Self::splat(rhs);
    }
}

impl<T, const N: usize> core::ops::BitOrAssign for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

impl<T, const N: usize> core::ops::BitOrAssign<bool> for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn bitor_assign(&mut self, rhs: bool) {
        *self |= Self::splat(rhs);
    }
}

impl<T, const N: usize> core::ops::BitXorAssign for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = *self ^ rhs;
    }
}

impl<T, const N: usize> core::ops::BitXorAssign<bool> for Mask<T, N>
where
    T: MaskElement,
{
    #[inline]
    fn bitxor_assign(&mut self, rhs: bool) {
        *self ^= Self::splat(rhs);
    }
}

macro_rules! impl_from {
    { $from:ty  => $($to:ty),* } => {
        $(
        impl<const N: usize> From<Mask<$from, N>> for Mask<$to, N>
        {
            #[inline]
            fn from(value: Mask<$from, N>) -> Self {
                value.cast()
            }
        }
        )*
    }
}
impl_from! { i8 => i16, i32, i64, isize }
impl_from! { i16 => i32, i64, isize, i8 }
impl_from! { i32 => i64, isize, i8, i16 }
impl_from! { i64 => isize, i8, i16, i32 }
impl_from! { isize => i8, i16, i32, i64 }
