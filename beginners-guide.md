
# Beginner's Guide To SIMD

Hello and welcome to our SIMD basics guide!

Because SIMD is a subject that many programmers haven't worked with before, we thought that it's best to outline some terms and other basics for you to get started with.

## Quick Background

**SIMD** stands for *Single Instruction, Multiple Data*. In other words, SIMD is when the CPU performs a single action on more than one logical piece of data at the same time. Instead of adding two registers that each contain one `f32` value and getting an `f32` as the result, you might add two registers that each contain `f32x4` (128 bits of data) and then you get an `f32x4` as the output.

This might seem a tiny bit weird at first, but there's a good reason for it. Back in the day, as CPUs got faster and faster, eventually they got so fast that the CPU would just melt itself. The heat management (heat sinks, fans, etc) simply couldn't keep up with how much electricity was going through the metal. Two main strategies were developed to help get around the limits of physics.
* One of them you're probably familiar with: Multi-core processors. By giving a processor more than one core, each core can do its own work, and because they're physically distant (at least on the CPU's scale) the heat can still be managed. Unfortunately, not all tasks can just be split up across cores in an efficient way.
* The second strategy is SIMD. If you can't make the register go any faster, you can still make the register *wider*. This lets you process more data at a time, which is *almost* as good as just having a faster CPU. As with multi-core programming, SIMD doesn't fit every kind of task, so you have to know when it will improve your program.

## Terms

SIMD has a few special vocabulary terms you should know:

* **Vector:** A SIMD value is called a vector. This shouldn't be confused with the `Vec<T>` type. A SIMD vector has a fixed size, known at compile time. All of the elements within the vector are of the same type. This makes vectors *similar to* arrays. The alignment of a vector is a target/compiler detail; do not assume it equals the vector's full size. Sometimes vector data is called "packed" data.

* **Vectorize**: An operation that uses SIMD instructions to operate over a vector is often referred to as "vectorized".

* **Autovectorization**: Also known as _implicit vectorization_. This is when a compiler can automatically recognize a situation where scalar instructions may be replaced with SIMD instructions, and use those instead.

* **Scalar:** "Scalar" in mathematical contexts refers to values that can be represented as a single element, mostly numbers like 6, 3.14, or -2. It can also be used to describe "scalar operations" that use strictly scalar values, like addition. This term is mostly used to differentiate between vectorized operations that use SIMD instructions and scalar operations that don't.

* **Lane:** A single element position within a vector is called a lane. If you have `N` lanes available then they're numbered from `0` to `N-1` when referring to them, again like an array. The biggest difference between an array element and a vector lane is that in general it is *relatively costly* to access an individual lane value. On most architectures, the vector has to be pushed out of the SIMD register onto the stack, then an individual lane is accessed while it's on the stack (and possibly the stack value is read back into a register). For this reason, when working with SIMD you should avoid reading or writing the value of an individual lane during hot loops.

* **Bit Widths:** When talking about SIMD, the bit widths used are the bit size of the vectors involved, *not* the individual elements. So "128-bit SIMD" has 128-bit vectors, and that might be `f32x4`, `i32x4`, `i16x8`, or other variations. While 128-bit SIMD is the most common, there's also 64-bit, 256-bit, and even 512-bit on the newest CPUs.

* **Vector Register:** The extra-wide registers that are used for SIMD operations are commonly called vector registers, though you may also see "SIMD registers", vendor names for specific features, or even "floating-point register" as it is common for the same registers to be used with both scalar and vectorized floating-point operations.

* **Vertical:** When an operation is "vertical", each lane processes individually without regard to the other lanes in the same vector. For example, a "vertical add" between two vectors would add lane 0 in `a` with lane 0 in `b`, with the total in lane 0 of `out`, and then the same thing for lanes 1, 2, etc. Most SIMD operations are vertical operations, so if your problem is a vertical problem then you can probably solve it with SIMD.

* **Reducing/Reduce:** When an operation is "reducing" (functions named `reduce_*`), the lanes within a single vector are merged using some operation such as addition, returning the merged value as a scalar. For instance, a reducing add would return the sum of all the lanes' values.

* **Target Feature:** Rust calls a CPU architecture extension a `target_feature`. Proper SIMD requires various CPU extensions to be enabled (details below). Don't confuse this with `feature`, which is a Cargo crate concept.

### Elements, lanes, and fields

For portable SIMD, **element** is the scalar type stored in each position, and **lane** is the position within the vector. In `Simd<f32, 4>`, for example, `f32` is the element type and there are four lanes. The word **field** is best avoided as a synonym for lane: in other contexts it can mean a struct field, a bit-field, or a component of a more complex value. Prefer *lane* when talking about one position in a SIMD vector and *element* when talking about the scalar value stored there.

A vector register is the hardware storage used by an implementation. The logical lane count of a Rust `Simd<T, N>` does not promise a particular physical register width or one-to-one mapping to a hardware register.

### Operations, instructions, and intrinsics

These terms describe different layers:

* An **operation** is the behavior the program asks for, such as adding two vectors, comparing lanes, or selecting values with a mask.
* An **instruction** is a machine-code operation understood by a processor, such as x86 `addps`, AVX2 `vpmulld`, or Arm `fmla`.
* An **intrinsic** is a compiler-provided function or API that exposes a target-specific operation to source code. An intrinsic may lower to one instruction, several instructions, or a sequence selected by the compiler.

A portable SIMD operation is a semantic contract, not a promise about a particular instruction. The compiler may use one instruction, combine several operations, split a wide vector into chunks, or use scalar instructions when the target has no suitable SIMD support. Conversely, a vendor intrinsic may expose a narrower or faster operation whose edge-case semantics differ from the portable operation.

## Target Features

When using SIMD, you should be familiar with the CPU feature set that you're targeting.

On Arm, the default depends on the target triple and ABI; do not infer NEON availability from `target_arch = "arm"` or `target_arch = "aarch64"` alone.

* Standard hard-float AArch64 targets (for example, `aarch64-unknown-linux-gnu`) use the Armv8-A baseline, which includes Advanced SIMD (NEON). Rust's AArch64 hard-float target requirements assume AdvSIMD.
* 32-bit Arm targets vary. For example, `armv7-unknown-linux-gnueabihf` enables VFP but does not enable NEON by default, while `thumbv7neon-unknown-linux-gnueabihf` explicitly enables NEON.
* Soft-float, bare-metal, custom JSON targets, and other operating-system targets can have different feature sets. Check the exact target specification instead of generalizing from the architecture name.

NEON has 128-bit vector registers (with operations and lane layouts that depend on the element type). Do not assume every Arm target has the same floating-point behavior: ARMv7 NEON, for example, has important subnormal/flush-to-zero differences from AArch64.

Useful references: [Rust platform support](https://doc.rust-lang.org/rustc/platform-support.html), [Arm Linux target details](https://doc.rust-lang.org/stable/rustc/platform-support/arm-linux.html), and the [Rust target-feature documentation](https://doc.rust-lang.org/reference/attributes/codegen.html#the-target_feature-attribute).

On `x86` and `x86_64` it's slightly more complicated. The SIMD support is split into many levels:
* 128-bit: `sse`, `sse2`, `sse3`, `ssse3` (not a typo!), `sse4.1`, `sse4.2`, `sse4a` (AMD only)
* 256-bit (mostly): `avx`, `avx2`, `fma`
* 512-bit (mostly): a *wide* range of `avx512` variations

The list notes the bit widths available at each feature level, though the operations of the more advanced features can generally be used with the smaller register sizes as well. For example, new operations introduced in `avx` generally have a 128-bit form as well as a 256-bit form. This means that even if you only do 128-bit work you can still benefit from the later feature levels.

For the standard Rust targets, `x86_64` has SSE and SSE2 in its baseline, and `i686-unknown-linux-gnu` also uses an SSE2 baseline. This is not true of every 32-bit x86 target: for example, `i586-unknown-linux-gnu` targets an older Pentium baseline and does not provide SSE2. Target triples and custom target specifications matter more than the broad `x86` architecture label.

You can inspect the features rustc associates with a target using:

```sh
rustc --print cfg --target x86_64-unknown-linux-gnu
rustc --print cfg --target i586-unknown-linux-gnu
rustc --print cfg --target armv7-unknown-linux-gnueabihf
rustc --print cfg --target thumbv7neon-unknown-linux-gnueabihf
rustc --print cfg --target aarch64-unknown-linux-gnu
```

The baseline assumptions above are also checked by
`bash scripts/check-target-features.sh`, which CI runs against the standard
x86-64, i586/i686, AArch64, and 32-bit Arm target triples. This makes changes
to rustc's built-in target specifications visible instead of relying only on
documentation review.

### Selecting Additional Target Features

If you want to enable support for a target feature within your build, generally you should use a [target-feature](https://rust-lang.github.io/packed_simd/perf-guide/target-feature/rustflags.html#target-feature) setting within your `RUSTFLAGS` setting.

If you know that you're targeting a specific CPU you can instead use the [target-cpu](https://rust-lang.github.io/packed_simd/perf-guide/target-feature/rustflags.html#target-cpu) flag and the compiler will enable the correct set of features for that CPU.

The [Steam Hardware Survey](https://store.steampowered.com/hwsurvey/Steam-Hardware-Software-Survey-Welcome-to-Steam) is one of the few places with data on how common various CPU features are. The dataset is limited to "the kinds of computers owned by people who play computer games", so the info only covers `x86`/`x86_64`, and it also probably skews to slightly higher quality computers than average. Still, we can see that the `sse` levels have very high support, `avx` and `avx2` are quite common as well, and the `avx-512` family is still so early in adoption you can barely find it in consumer grade stuff.

## Running a program compiled for a CPU feature level that the CPU doesn't support is automatic undefined behavior.

This means that if you build your program with `avx` support enabled and run it on a CPU without `avx` support, it's **instantly** undefined behavior.

Even without an `unsafe` block in sight.

This is no bug in Rust, or soundness hole in the type system. You just plain can't make a CPU do what it doesn't know how to do.

This is why the various Rust targets *don't* enable many CPU feature flags by default: requiring a more advanced CPU makes the final binary *less* portable.

So please select an appropriate CPU feature level when building your programs.

## Runtime feature detection and multiversioning

A binary compiled with an optional CPU feature enabled must only execute on a processor that supports that feature. Enabling `avx2` globally with `-C target-feature=+avx2`, for example, raises the minimum CPU requirement of the resulting program. It is not a portable way to make just one hot function faster.

If you distribute one binary to machines with different CPUs, keep a baseline implementation and dispatch to an optimized implementation only after checking support at runtime. On x86/x86_64, the standard library provides feature-detection macros such as `is_x86_feature_detected!("avx2")`. A function annotated with `#[target_feature]` must only be called when the running CPU supports the requested feature; the call is unsafe for that reason.

A simplified x86 example:

```rust
#[target_feature(enable = "avx2")]
unsafe fn sum_avx2(/* inputs */) {
    // AVX2-specific implementation
}

fn sum(/* inputs */) {
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime feature check established AVX2 support.
        unsafe { sum_avx2(/* inputs */) }
    } else {
        // Portable baseline implementation.
    }
}
```

For real applications, perform feature detection once (rather than in every inner-loop iteration), keep the fallback correct, and benchmark the dispatch overhead as well as the SIMD kernel. Architecture-specific detection APIs differ, so consult the relevant `std::arch` documentation.

### Compile-time feature selection

`#[cfg(target_feature = "avx2")]` selects code based on features enabled for the current compilation. It does **not** check the CPU at runtime. It is useful when the build intentionally targets one known feature set, or when compiling separate variants.

`#[target_feature(enable = "avx2")]` marks a function as requiring AVX2 instructions. Calling such a function is unsafe because the caller must guarantee that the executing CPU supports the feature. On x86/x86_64, `is_x86_feature_detected!("avx2")` performs a runtime check; use that check before calling an AVX2-specialized function in a binary that must run on older CPUs.

For portable binaries, keep a baseline implementation and dispatch to specialized functions only after runtime detection. For a controlled deployment where every machine has the same CPU features, a single build with `-C target-cpu` or `-C target-feature` may be simpler and faster. The trade-off is that the resulting binary requires that CPU feature set: running it on an unsupported processor is undefined behavior.

### When to use `std::arch`

Prefer portable SIMD when the same algorithm should compile across architectures and its cross-target semantics matter more than a specific instruction sequence. Use `std::arch` when you need an instruction that has no portable equivalent, need control over a target-specific instruction sequence, or have measured a meaningful performance difference that justifies an architecture-specific implementation.

A common design is to keep the algorithm and data handling portable, isolate a small architecture-specific kernel behind `#[target_feature]`, and provide a correct portable fallback. Convert between portable SIMD vectors and the architecture-specific vector types at that boundary. Keep feature detection outside hot loops and test both the specialized path and the fallback.

## CPU SIMD, GPU SIMT, and scalable vectors

CPU SIMD normally describes operations over several lanes held in a vector register. GPUs commonly expose a related but different model called **SIMT** (*Single Instruction, Multiple Threads*): groups of threads execute the same instruction stream, while each thread has its own logical state. SIMT and SIMD both exploit data parallelism, but they have different execution, memory, divergence, and programming models. A CPU SIMD vector is not simply a GPU warp.

**SPMD** (*Single Program, Multiple Data*) describes a programming model in which the same program is run for many logical data instances. Those instances may be implemented by separate scalar threads, by GPU SIMT execution, or by vectorized CPU operations. SPMD describes how work is expressed and organized; SIMD describes an execution mechanism that applies one operation across vector lanes.

Some newer CPU architectures also support **scalable** or vector-length-agnostic vector instructions. Arm SVE and RISC-V V are examples: the physical vector length can vary between implementations, and programs are expected to operate in terms of the available vector length rather than assuming one fixed register width. The portable `Simd<T, N>` API uses a compile-time, fixed lane count, so it is not a complete abstraction of every vector-length-agnostic programming model.

## Size, Alignment, and Unsafe Code

Most of the portable SIMD API is designed to allow the user to gloss over the details of different architectures and avoid using unsafe code. However, there are plenty of reasons to want to use unsafe code with these SIMD types, such as using an intrinsic function from `core::arch` to further accelerate particularly specialized SIMD operations on a given platform, while still using the portable API elsewhere. For these cases, there are some rules to keep in mind.

A SIMD vector's bit width is not a promise about its memory alignment. For example, a 128-bit vector does not imply that a value is always 16-byte aligned, and a 512-bit vector does not imply 64-byte alignment. The layout and alignment of `#[repr(simd)]` types are target/compiler details and are not a portable ABI guarantee. Do not infer alignment from the number of lanes or the total bit width.

Computer architectures often prefer aligned memory accesses, especially when moving data between memory and vector registers. Some instructions support unaligned accesses, but their performance and legality depend on the target and operation. If code genuinely needs to inspect the alignment of a SIMD type on the current target, use [`align_of`]; do not hard-code that value as a cross-platform assumption. Prefer safe conversions such as `from_array`, `copy_to_slice`, or slice APIs when possible.

When working with slices, data correctly aligned for SIMD can be acquired using the [`as_simd`] and [`as_simd_mut`] methods of the slice primitive.

[`mem::transmute`]: https://doc.rust-lang.org/core/mem/fn.transmute.html
[`align_of`]: https://doc.rust-lang.org/core/mem/fn.align_of.html
[`as_simd`]: https://doc.rust-lang.org/nightly/std/primitive.slice.html#method.as_simd
[`as_simd_mut`]: https://doc.rust-lang.org/nightly/std/primitive.slice.html#method.as_simd_mut

## Tensors and SIMD vectors

A **tensor** is a logical multi-dimensional collection of values, such as a matrix or a batch of images. A SIMD vector is a fixed-width group of lanes used to express one operation over several values. A matrix can be stored in arrays or tensor-like structures and processed using SIMD vectors, but the concepts are not interchangeable: a tensor describes the data's logical shape, while a SIMD vector describes a unit of execution and storage chosen for the target.

For example, a matrix multiplication kernel may load several adjacent values from a row into a SIMD vector, multiply them by values from another row or column, and reduce the partial products. The matrix remains a two-dimensional object; SIMD is one way to implement parts of the computation efficiently.

## Where to start

* If you already use vendor intrinsics, focus on the vocabulary and the sections on portable operations versus instructions, target features, and `std::arch`. They explain where the portable API intentionally differs from a vendor API.
* If you know ordinary Rust but are new to SIMD, start with the README's `f32x4` example, then learn vectors, lanes, masks, and reductions before looking at architecture-specific features.
* If SIMD is completely new, first identify a loop that applies the same independent operation to many values. Such loops are the most natural candidates; branches, dependencies between iterations, and memory access patterns can limit the benefit.

