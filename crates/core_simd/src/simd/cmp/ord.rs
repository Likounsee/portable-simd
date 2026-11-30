use crate::simd::{
    Mask, Select, Simd,
    cmp::SimdPartialEq,
    ptr::{SimdConstPtr, SimdMutPtr},
};

/// Parallel `PartialOrd`.
pub trait SimdPartialOrd: SimdPartialEq {
    /// Test if each element is less than the corresponding element in `other`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn simd_lt(self, other: Self) -> Self::Mask;

    /// Test if each element is less than or equal to the corresponding element in `other`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn simd_le(self, other: Self) -> Self::Mask;

    /// Test if each element is greater than the corresponding element in `other`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn simd_gt(self, other: Self) -> Self::Mask;

    /// Test if each element is greater than or equal to the corresponding element in `other`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    fn simd_ge(self, other: Self) -> Self::Mask;

    /// Returns a mask indicating whether each lane is within the inclusive range
    /// from `min` to `max`.
    ///
    /// A lane is `true` when it is greater than or equal to the corresponding
    /// lane in `min` and less than or equal to the corresponding lane in `max`.
    /// If a lane contains a floating-point NaN, its result is `false`.
    ///
    /// This operation does not check that `min` is less than or equal to `max`;
    /// lanes with an inverted interval simply evaluate to `false`.
    #[must_use = "method returns a new mask and does not mutate the original value"]
    #[inline]
    fn simd_in_range(self, min: Self, max: Self) -> Self::Mask
    where
        Self: Copy + Sized,
        Self::Mask: core::ops::BitAnd<Output = Self::Mask>,
    {
        self.simd_ge(min) & self.simd_le(max)
    }

    /// Tests whether each lane is contained in the corresponding range.
    ///
    /// Included and excluded bounds are handled independently for every lane.
    /// Unbounded ends do not restrict the result. A fully unbounded range
    /// therefore matches every lane, including floating-point NaN values.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(portable_simd)]
    /// # #[cfg(feature = "as_crate")]
    /// # use core_simd::simd::{Mask, Simd, cmp::SimdPartialOrd};
    /// # #[cfg(not(feature = "as_crate"))]
    /// # use core::simd::{Mask, Simd, cmp::SimdPartialOrd};
    /// let values = Simd::from_array([0, 1, 2, 3, 4]);
    /// let min = Simd::splat(1);
    /// let max = Simd::splat(3);
    /// let inside: Mask<i32, 5> = values.simd_range(min..=max);
    /// assert_eq!(inside.to_array(), [false, true, true, true, false]);
    /// ```
    #[must_use = "method returns a new mask and does not mutate the original value"]
    #[inline]
    fn simd_range<R: core::ops::RangeBounds<Self>>(self, range: R) -> Self::Mask
    where
        Self: Copy + Sized,
        Self::Mask: Copy
            + core::ops::BitAnd<Output = Self::Mask>
            + core::ops::BitOr<Output = Self::Mask>
            + core::ops::Not<Output = Self::Mask>,
    {
        use core::ops::Bound;

        let start = match range.start_bound() {
            Bound::Included(start) => Some(self.simd_ge(*start)),
            Bound::Excluded(start) => Some(self.simd_gt(*start)),
            Bound::Unbounded => None,
        };
        let end = match range.end_bound() {
            Bound::Included(end) => Some(self.simd_le(*end)),
            Bound::Excluded(end) => Some(self.simd_lt(*end)),
            Bound::Unbounded => None,
        };

        match (start, end) {
            (Some(start), Some(end)) => start & end,
            (Some(one), None) | (None, Some(one)) => one,
            (None, None) => {
                let equal = self.simd_eq(self);
                equal | !equal
            }
        }
    }
}

/// Parallel `Ord`.
pub trait SimdOrd: SimdPartialOrd {
    /// Returns the element-wise maximum with `other`.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn simd_max(self, other: Self) -> Self;

    /// Returns the element-wise minimum with `other`.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn simd_min(self, other: Self) -> Self;

    /// Restrict each element to a certain interval.
    ///
    /// For each element, returns `max` if `self` is greater than `max`, and `min` if `self` is
    /// less than `min`. Otherwise returns `self`.
    ///
    /// # Panics
    ///
    /// Panics if `min > max` on any element.
    #[must_use = "method returns a new vector and does not mutate the original value"]
    fn simd_clamp(self, min: Self, max: Self) -> Self;
}

macro_rules! impl_integer {
    { $($integer:ty),* } => {
        $(
        impl<const N: usize> SimdPartialOrd for Simd<$integer, N>
        {
            #[inline]
            fn simd_lt(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_lt(self, other)) }
            }

            #[inline]
            fn simd_le(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_le(self, other)) }
            }

            #[inline]
            fn simd_gt(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_gt(self, other)) }
            }

            #[inline]
            fn simd_ge(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_ge(self, other)) }
            }
        }

        impl<const N: usize> SimdOrd for Simd<$integer, N>
        {
            #[inline]
            fn simd_max(self, other: Self) -> Self {
                self.simd_lt(other).select(other, self)
            }

            #[inline]
            fn simd_min(self, other: Self) -> Self {
                self.simd_gt(other).select(other, self)
            }

            #[inline]
            #[track_caller]
            fn simd_clamp(self, min: Self, max: Self) -> Self {
                assert!(
                    min.simd_le(max).all(),
                    "each element in `min` must be less than or equal to the corresponding element in `max`",
                );
                self.simd_max(min).simd_min(max)
            }
        }
        )*
    }
}

impl_integer! { u8, u16, u32, u64, usize, i8, i16, i32, i64, isize }

macro_rules! impl_float {
    { $($float:ty),* } => {
        $(
        impl<const N: usize> SimdPartialOrd for Simd<$float, N>
        {
            #[inline]
            fn simd_lt(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_lt(self, other)) }
            }

            #[inline]
            fn simd_le(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_le(self, other)) }
            }

            #[inline]
            fn simd_gt(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_gt(self, other)) }
            }

            #[inline]
            fn simd_ge(self, other: Self) -> Self::Mask {
                // Safety: `self` is a vector, and the result of the comparison
                // is always a valid mask.
                unsafe { Mask::from_simd_unchecked(core::intrinsics::simd::simd_ge(self, other)) }
            }
        }
        )*
    }
}

impl_float! { f16, f32, f64 }

#[cfg(target_arch = "loongarch64")]
#[inline(never)]
fn loongarch_mask_i8x4_cmp<T, const N: usize, const OP: u8>(
    lhs: Mask<T, N>,
    rhs: Mask<T, N>,
) -> Mask<T, N>
where
    T: crate::simd::MaskElement,
{
    // LoongArch LLVM code generation miscompiles bitwise operations on
    // four-lane byte masks. Rebuild the result from their scalar lane values.
    // Use the mask's array view rather than SIMD lane extraction. The
    // latter is miscompiled by affected LoongArch LLVM toolchains for i8x4.
    // Read the canonical integer mask lanes directly. Avoid converting the
    // four-byte SIMD mask to a bool array: affected LoongArch LLVM versions
    // miscompile that conversion even when it is hidden behind this fallback.
    let lhs = lhs.to_simd();
    let rhs = rhs.to_simd();
    let lhs = lhs.as_array();
    let rhs = rhs.as_array();
    let values = core::array::from_fn(|lane| {
        let lhs = T::to_usize(lhs[lane]) != 0;
        let rhs = T::to_usize(rhs[lane]) != 0;
        match OP {
            0 => !lhs && rhs,
            1 => !lhs || rhs,
            2 => lhs && !rhs,
            3 => lhs || !rhs,
            4 => lhs || rhs,
            5 => lhs && rhs,
            _ => unreachable!(),
        }
    });
    Mask::from_array(values)
}

macro_rules! impl_mask {
    { $($integer:ty),* } => {
        $(
        impl<const N: usize> SimdPartialOrd for Mask<$integer, N>
        {
            #[inline]
            fn simd_lt(self, other: Self) -> Self::Mask {
                // LoongArch miscompiles bitwise mask operations for four i8 lanes.
                // Read the scalar mask elements and rebuild a canonical mask instead.
                #[cfg(target_arch = "loongarch64")]
                if core::mem::size_of::<$integer>() == 1 && N == 4 {
                    return loongarch_mask_i8x4_cmp::<_, N, 0>(self, other);
                }
                !self & other
            }

            #[inline]
            fn simd_le(self, other: Self) -> Self::Mask {
                // LoongArch miscompiles bitwise mask operations for four i8 lanes.
                // Read the scalar mask elements and rebuild a canonical mask instead.
                #[cfg(target_arch = "loongarch64")]
                if core::mem::size_of::<$integer>() == 1 && N == 4 {
                    return loongarch_mask_i8x4_cmp::<_, N, 1>(self, other);
                }
                !self | other
            }

            #[inline]
            fn simd_gt(self, other: Self) -> Self::Mask {
                // LoongArch miscompiles bitwise mask operations for four i8 lanes.
                // Read the scalar mask elements and rebuild a canonical mask instead.
                #[cfg(target_arch = "loongarch64")]
                if core::mem::size_of::<$integer>() == 1 && N == 4 {
                    return loongarch_mask_i8x4_cmp::<_, N, 2>(self, other);
                }
                self & !other
            }

            #[inline]
            fn simd_ge(self, other: Self) -> Self::Mask {
                // LoongArch miscompiles bitwise mask operations for four i8 lanes.
                // Read the scalar mask elements and rebuild a canonical mask instead.
                #[cfg(target_arch = "loongarch64")]
                if core::mem::size_of::<$integer>() == 1 && N == 4 {
                    return loongarch_mask_i8x4_cmp::<_, N, 3>(self, other);
                }
                self | !other
            }
        }

        impl<const N: usize> SimdOrd for Mask<$integer, N>
        {
            #[inline]
            fn simd_max(self, other: Self) -> Self {
                #[cfg(target_arch = "loongarch64")]
                if core::mem::size_of::<$integer>() == 1 && N == 4 {
                    return loongarch_mask_i8x4_cmp::<_, N, 4>(self, other);
                }
                self | other
            }

            #[inline]
            fn simd_min(self, other: Self) -> Self {
                #[cfg(target_arch = "loongarch64")]
                if core::mem::size_of::<$integer>() == 1 && N == 4 {
                    return loongarch_mask_i8x4_cmp::<_, N, 5>(self, other);
                }
                self & other
            }

            #[inline]
            #[track_caller]
            fn simd_clamp(self, min: Self, max: Self) -> Self {
                assert!(
                    min.simd_le(max).all(),
                    "each element in `min` must be less than or equal to the corresponding element in `max`",
                );
                self.simd_max(min).simd_min(max)
            }
        }
        )*
    }
}

impl_mask! { i8, i16, i32, i64, isize }

impl<T, const N: usize> SimdPartialOrd for Simd<*const T, N> {
    #[inline]
    fn simd_lt(self, other: Self) -> Self::Mask {
        self.addr().simd_lt(other.addr())
    }

    #[inline]
    fn simd_le(self, other: Self) -> Self::Mask {
        self.addr().simd_le(other.addr())
    }

    #[inline]
    fn simd_gt(self, other: Self) -> Self::Mask {
        self.addr().simd_gt(other.addr())
    }

    #[inline]
    fn simd_ge(self, other: Self) -> Self::Mask {
        self.addr().simd_ge(other.addr())
    }
}

impl<T, const N: usize> SimdOrd for Simd<*const T, N> {
    #[inline]
    fn simd_max(self, other: Self) -> Self {
        self.simd_lt(other).select(other, self)
    }

    #[inline]
    fn simd_min(self, other: Self) -> Self {
        self.simd_gt(other).select(other, self)
    }

    #[inline]
    #[track_caller]
    fn simd_clamp(self, min: Self, max: Self) -> Self {
        assert!(
            min.simd_le(max).all(),
            "each element in `min` must be less than or equal to the corresponding element in `max`",
        );
        self.simd_max(min).simd_min(max)
    }
}

impl<T, const N: usize> SimdPartialOrd for Simd<*mut T, N> {
    #[inline]
    fn simd_lt(self, other: Self) -> Self::Mask {
        self.addr().simd_lt(other.addr())
    }

    #[inline]
    fn simd_le(self, other: Self) -> Self::Mask {
        self.addr().simd_le(other.addr())
    }

    #[inline]
    fn simd_gt(self, other: Self) -> Self::Mask {
        self.addr().simd_gt(other.addr())
    }

    #[inline]
    fn simd_ge(self, other: Self) -> Self::Mask {
        self.addr().simd_ge(other.addr())
    }
}

impl<T, const N: usize> SimdOrd for Simd<*mut T, N> {
    #[inline]
    fn simd_max(self, other: Self) -> Self {
        self.simd_lt(other).select(other, self)
    }

    #[inline]
    fn simd_min(self, other: Self) -> Self {
        self.simd_gt(other).select(other, self)
    }

    #[inline]
    #[track_caller]
    fn simd_clamp(self, min: Self, max: Self) -> Self {
        assert!(
            min.simd_le(max).all(),
            "each element in `min` must be less than or equal to the corresponding element in `max`",
        );
        self.simd_max(min).simd_min(max)
    }
}
