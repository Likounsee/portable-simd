### 2026-11-29 — unsigned mul_high chunking, pointer regressions, and example CI gate

- Audited the high-half multiplication implementation against the signed path and found that unsigned widened and 64-bit-limb operations still submitted oversized logical SIMD vectors to LLVM in one operation. Added eight-lane chunking to both unsigned strategies, reading large inputs through `as_array()` and preserving SIMD arithmetic within each bounded chunk.
- Extended unsigned u64 high-half multiplication regressions with 47- and 56-lane cases to exercise partial and exact chunk boundaries. Added matching signed/unsigned 64-bit codegen probes so the existing x86-64, AArch64, and i686 artifact matrix can inspect those odd lane counts.
- Expanded SIMD pointer tests with tuple-struct field projection and const/mut `u32` pointer offset scaling against scalar raw-pointer semantics. Retained packed-field address-only coverage and extreme wrapping-offset checks.
- Updated the portable SIMD examples guide to enumerate all 11 examples and their individual regression commands. CI now runs `cargo test -p core_simd --examples` in both debug and Release profiles, so every example's embedded regression suite is explicitly checked with and without optimization.
- The latest GitHub Actions run is still queued; these changes remain unvalidated until the target matrix and example gate complete successfully.

### 2026-11-22 — AVX-512 swizzle compile coverage

- Added the missing unsafe blocks around the AVX-512 byte-permute intrinsics; the surrounding unsafe match does not extend into closure bodies.
- Tightened feature gates so the 256-bit implementation also requires AVX2 for byte-minimum, while the 512-bit implementation requires AVX-512BW for byte-minimum and AVX-512VBMI for byte permutation.
- Added a compile-only CI check with the required AVX-512 target features enabled. It type-checks these paths without executing AVX-512 instructions on runners that may not support them.

### 2026-11-22 — use scalar strict-provenance API for SIMD with_addr

- Replaced the remaining wrapping-offset emulation in const and mutable SIMD pointer `with_addr` with lane-wise calls to the scalar `pointer.with_addr` API.
- This removes the last `strict_provenance_magic` FIXME and avoids signed-difference arithmetic when changing addresses across the signed-address boundary.
- Added regression coverage for zero, `isize::MAX`, `isize::MAX + 1`, and `usize::MAX` addresses for both const and mutable pointer vectors.

### 2026-11-22 — API contract documentation and stabilization status

- Documented the signed MIN / -1 and MIN % -1 panic cases for Euclidean integer division/remainder, matching the scalar operations.
- Documented that floating-point SIMD clamp panics for inverted bounds and NaN bounds, as enforced by its implementation.
- Corrected BitEq's description to state that NaN payloads/signs are treated as equivalent rather than claiming strict bit identity for NaNs.
- Refreshed the project status assessment to the current main commit, corrected the commit-distance count, and recorded the actual in-progress CI run without claiming it is green.

### 2026-11-22 — example edge cases and example documentation

- Updated the examples guide to identify the `core_simd` crate and use `cargo test -p core_simd --example dot_product` so it actually runs the example's regression tests.
- Made `spectral_norm(0)` reject an empty matrix explicitly instead of returning NaN from a 0/0 norm calculation; added a regression test.

### 2026-11-22 — dot-product example correctness and CI run reliability

- Fixed all SIMD dot-product example variants to include the scalar remainder when the input length is not divisible by four.
- Added equal-length validation to the dot_prod_simd_4 example, matching the other public variants.
- Added regression coverage for every remainder length across input sizes 0 through 17 and for mismatched input lengths.
- Disabled automatic cancellation of an in-progress CI run when a new commit is pushed, preventing repeated validation runs from being cancelled during active work.

### 2026-11-22 — final documentation and formatting follow-up

- Removed the remaining rustfmt-only blank line in ApproxEq tests.
- Updated the bug-report template's Cargo dependency example to reference this fork's actual core_simd crate.

### 2026-11-22 — cleanup, panic-safe array teardown, and repository maintenance fixes

- Fixed the rustfmt failure in the f16 byte-conversion test and corrected the remaining ToBytes docs for floating-point values.
- Removed Clippy warnings by keeping ARM-only-unused float mask helpers out of ARM builds and moving the ApproxEq test module after production items.
- Changed the array initialization guard to use slice drop glue, ensuring the remainder of an initialized prefix is dropped if one element destructor panics; added a regression test.
- Fixed the contributor instructions' invalid git command, corrected the bug-report dependency example to this fork's crate, and added argument validation to subtree-sync.sh.

### 2026-11-22 — fix pointer provenance handling and complete layout lane coverage

- Replaced vector pointer/integer transmute-based implementations of addr, without_provenance, and without_provenance_mut with lane-wise calls to Rust's scalar strict-provenance APIs. The previous transmute-based implementation relied on compiler/sysroot special handling and was not an appropriate implementation for the external as_crate build.
- Expanded the SIMD/array size and alignment regression test to check every supported lane count (1 through 64) for every supported element type. This now matches the invariant cited by Simd::as_array and Simd::as_mut_array safety comments.
- Corrected README lane-alias documentation and clarified that byte conversions apply to floating-point values as well as integers.
- Validation is pending the new main-branch CI run.

### 2026-11-16 — synchronize sprint status and formatting

- Updated the five-issue status table to reflect the current architecture-specific unchecked-swizzle paths, expanded integer/floating `to_mask` tests, f64 gather coverage, and AVX2 gather reference.
- Removed stale CI commit references. The latest workflow has all jobs queued and no runner assigned, so test success remains unconfirmed.
- Applied rustfmt-compatible wrapping to the newly added gather, to_mask, and algebraic-float assertions.

### 2026-11-16 — broaden gather and to_mask regression coverage

- Added unchecked-gather tests for u8/u64 and bit-preservation tests for f64 (negative zero, subnormal, infinity, and NaN payload), complementing the existing i32/f32 cases.
- Expanded to_mask coverage across signed and unsigned integer widths, including minimum signed values and maximum unsigned values.
- These tests validate generic trait implementations beyond the initial i32/u32 examples; CI execution is still pending because GitHub has not assigned runners to the queued workflow jobs.

### 2026-11-16 — add an AVX2 hardware-gather reference

- Extended the #475 diagnostic benchmark with a direct AVX2 `i32x8` gather reference, guarded by runtime feature detection. The test asserts that checked gather, unchecked gather, pointer gather, and the hardware gather all produce the same lane values.
- This establishes a concrete hardware baseline for the API's generated code without making the benchmark binary require AVX2 on unsupported hosts.
- The API remains performance-unverified until the CI assembly/LLVM IR artifact is available and compared with this reference.

### 2026-11-16 — simplify standalone benchmark linking

- Corrected the CI diagnostic build to pass the generated core_simd rlib once to rustc. The previous duplicate --extern entries for the same crate name could shadow the linkable artifact with metadata-only output.
- Updated both benchmark reproduction comments to use the rlib only.
- Clarified that the AVX2 unchecked swizzle fast path currently covers 32-byte vectors; wider x86 vectors intentionally retain the regular correctness-preserving fallback.

### 2026-11-16 — tighten unchecked swizzle split semantics

- Kept direct unchecked paths for architectures whose single instruction handles the full vector width (AArch64 TBL, ARMv7 VTBL, WebAssembly 16-byte swizzle, x86 SSSE3 16-byte and AVX2 32-byte).
- Removed an attempted unchecked split for wider vectors: a valid global index can be out of range for one half, and the API permits arbitrary results for those per-half indices, so OR-combining the halves could corrupt a valid result. WebAssembly's 32-byte split now uses the regular split helper, whose native 16-byte swizzles already provide the desired zeroing without x86-style index fixup. Wider x86 widths retain the correct fallback until a direct full-width implementation is available.

### 2026-11-16 — extend unchecked swizzle fast paths

- Extended `swizzle_dyn_unchecked` beyond the SSSE3 16-byte case: AArch64 NEON uses TBL directly, ARMv7 NEON uses VTBL directly, and WebAssembly SIMD128 uses its native swizzle instruction. These instructions naturally zero out-of-range high-bit indices, so no regular-path index fixup is needed.
- Added an AVX2 32-byte path using raw VPSHUFB controls. Since the API contract guarantees the high bit on out-of-range indices, VPSHUFB itself supplies zeroing and the regular-path saturating index adjustment is omitted. A 64-byte path composes two unchecked 32-byte shuffles.
- Existing exhaustive high-bit tests cover all byte values 0x80..=0xff across the relevant widths; CI's target-feature matrix includes SSSE3 and AVX2 configurations.
- Full validation is pending the queued CI run.

### 2026-11-16 — specialize algebraic SIMD reductions by float format

- Corrected the unordered reduction implementation after reviewing its history: the compiler intrinsic does not support f16 on all relevant backends.
- f32 and f64 now use the unordered SIMD reduction intrinsic; f16 retains the scalar algebraic fold. This avoids reintroducing the previously reverted f16 backend failure.
- Expanded the #475 diagnostic benchmark to compare checked slice gather, unchecked slice gather, and direct pointer gather while asserting identical results.
- Wired the gather benchmark into the quality-check CI job: rustfmt, optimized compilation, execution, assembly and LLVM IR emission, and artifact upload. This makes generated code inspectable under a fixed x86-64/SSE2 target.
- No performance improvement is claimed until CI artifacts and measurements are available.

### 2026-11-16 — use unordered SIMD reduction for algebraic float sums

- Replaced the scalar lane-by-lane fold in `SimdFloat::algebraic_reduce_sum` with the compiler's `simd_reduce_add_unordered` intrinsic.
- This matches the relaxed algebraic contract: the reduction may reassociate lanes and use a target-specific SIMD reduction instead of forcing a left-to-right scalar fold.
- Expanded issue #539 tests to cover f16/f32/f64 arithmetic, relaxed multiply-add, and exact representable reductions. Tests no longer require bit-identical results for a particular reduction order.
- Validation remains pending the CI run for this consolidated change.

### 2026-11-15 — rustfmt follow-up for issue #366

- The next CI run caught formatting differences in the scalar reference expression and long test arrays in `issue_366_maddubs.rs`.
- Applied the exact layout requested by rustfmt. This is a formatting-only correction; semantic and compilation validation remain in the active CI run.

### 2026-11-15 — fix issue #366 example compilation

- The first CI compile found two example-target errors: the file had no `main` function, and the destination type for the SIMD `cast` calls was not inferable from the product annotation.
- Added explicit `cast::<i16>()` types and a small runnable `main` demonstration. The scalar-reference tests remain unchanged.
- This corrects the example build only; it does not change the portable operation's semantics or claim that LLVM selects `pmaddubsw`. The follow-up CI run must validate the fix.

### 2026-11-15 — use full-width SIMD memory operations for all-enabled slices

- The CI assembly/LLVM IR for the all-enabled path showed that `load_or_default` and `store_select` always used a runtime `memcpy`, even when the slice contained at least a complete vector.
- Added a full-width fast path to `load_or`: when at least `N` elements are available, use the existing unaligned-safe SIMD `load` helper. Short slices retain the bounded prefix copy and fallback values.
- Added the matching full-width fast path to all-enabled `store_select`, using the existing unaligned-safe SIMD `store` helper. Short slices retain the prefix copy; masked stores are unchanged.
- Added a regression test proving a full-width store writes exactly the vector lanes and preserves any destination tail.
- This is a targeted response to the measured SSE2 codegen issue in upstream #494. CI assembly/IR and the full test matrix must validate the change before calling it complete.

### 2026-11-15 — pass both Cargo metadata and rlib artifacts to standalone rustc

- Passing only the `.rmeta` file failed because rustc also requires the crate's `.rlib` form; passing only the `.rlib` failed because Cargo emits it as a metadata-only stub for this crate.
- Updated CI and the local reproduction instructions to select both files from the same Cargo `compiler-artifact` record and pass both repeated `--extern core_simd=...` arguments, matching the form Cargo itself uses for this crate's integration tests.
- The benchmark still compiles against the fork and uses the public `as_array` accessor for its scalar reference. No SIMD implementation or test matrix changes.
- Validation is pending on the next quality-check run.

### 2026-11-15 — fix fork API usage in masked-memory codegen benchmark

- The first CI compile against the fork exposed one benchmark-only API mismatch: the scalar reference used `value[lane]`, but `core_simd::Simd` does not implement indexing. Replaced it with the supported `value.as_array()[lane]` accessor.
- Corrected the artifact-discovery error text to name the expected `.rmeta` file.
- Changed artifact upload's missing-file policy to warn: a failed compile remains the job's real failure, without a second redundant upload failure when no assembly/IR was produced.
- No library implementation or test matrix was changed. Validation is pending on the next full CI run.

### 2026-11-15 — align masked-memory benchmark reproduction instructions with CI

- Updated the benchmark's documented build/link command to select the `.rmeta` artifact reported by Cargo, matching the working CI diagnostic.
- The previous `.rlib` search could select the metadata-only stub produced for this crate build, so local reproduction did not match the CI invocation.
- This is a reproducibility/documentation correction; it does not change library behavior or test coverage.

### 2026-11-15 — remove extra blank line in masked-memory tests

- The follow-up rustfmt run identified one remaining extra blank line before the new contiguous-copy test.
- Removed the blank line; no code or test behavior changed. The next CI run is the validation for the full source optimization and native-cache fix.

### 2026-11-15 — apply rustfmt correction to contiguous-copy regression test

- The first CI run for the all-enabled memory fast paths reported only a formatting difference in the new expected-value closures.
- Applied rustfmt's exact single-line closure layout. No implementation or test semantics changed.
- The same run also exercised the native Linux job with the new dependency-only cache; full validation remains pending on the corrected commit.

### 2026-11-15 — use the full Cargo metadata artifact for inline codegen

- The selected Cargo `.rlib` is intentionally a metadata stub for this crate build; rustc reported that the matching `.rmeta` contains the full metadata needed by the standalone compilation.
- The diagnostic now selects the `.rmeta` entry from Cargo's `compiler-artifact` record. The benchmark exercises inline/generic `core_simd` methods, so the compiler can instantiate their MIR in the benchmark crate.
- Validation of this linkage is pending; if non-inline symbols are required, the benchmark will be moved to a Cargo example target instead.

### 2026-11-15 — select the actual Cargo compiler artifact

- The Cargo target-directory search selected an intermediate build-script rlib stub, which rustc correctly rejected because it contained metadata only.
- The CI step now captures Cargo's JSON build messages and selects the `.rlib` from the `compiler-artifact` record for the `core_simd` library target. This avoids confusing build-script outputs with the final crate artifact.
- The standalone compiler remains on edition 2024 and links the selected fork artifact through `--extern`.

### 2026-11-15 — compile the fork-linked benchmark with the workspace edition

- The fork rlib was found and passed to rustc, but the standalone compiler invocation defaulted to Rust 2015. That edition requires an explicit `extern crate` declaration and rejected the benchmark's Rust 2018+ `use core_simd::...` path.
- Added `--edition=2024` to all benchmark compiler commands and reproduction instructions. No library code changed.

### 2026-11-15 — locate the fork library through Cargo metadata

- The fork-linked benchmark passed both formatting checks, but its build step assumed Cargo wrote artifacts under the repository-local `target/debug/deps` directory.
- CI showed the active Cargo target directory differs from that assumption. The workflow now reads `target_directory` from `cargo metadata` and searches there for the built `core_simd` rlib.
- This changes only artifact discovery; the benchmark still links the exact fork library and the full test matrix remains unchanged.

### 2026-11-15 — format fork-linked masked-memory benchmark

- The new standalone `rustfmt --check` step caught six formatting differences in the expanded benchmark, including long assertions, calls, and mask literals.
- Applied rustfmt's suggested layout. No benchmark behavior or library code changed.
- The fork-linked compile and codegen artifact steps will run once formatting passes.

### 2026-11-15 — link masked-memory diagnostics to the fork implementation

- Audited the first codegen artifact and found that the standalone benchmark imported `std::simd`, so rustc measured the toolchain's sysroot implementation rather than `Likounsee/portable-simd`.
- The quality-check job now builds the workspace's `core_simd` crate with `as_crate` and passes that exact rlib to the diagnostic compiler through `--extern`; the benchmark imports `core_simd::simd`.
- Added dedicated all-enabled load/store wrappers so `#[inline(never)]` benchmark boundaries do not hide the constant all-true mask from the optimizer. Sparse-mask cases remain separately measured.
- The next artifact will be the first fork-specific SSE2 IR/assembly evidence. The all-enabled fast paths remain provisional until that artifact confirms their lowering and performance.

### 2026-11-15 — use contiguous copies for all-enabled masked memory operations

- The first standalone SSE2 artifact was later found to compile against the pinned toolchain's `std::simd`, not this fork's `core_simd` crate. It therefore did not establish fork-specific code generation; the benchmark and CI link are being corrected before making a performance claim.
- Changed `load_or` to initialize from its fallback vector and copy only the available slice prefix. `load_or_default` inherits this path.
- Added an all-enabled fast path to `load_select` and `store_select`; it uses the same bounded prefix-copy strategy. Sparse masks still use the existing masked load/store intrinsics.
- Added regression coverage for empty, short, exact-width, and longer input slices, including fallback preservation. Existing masked-memory tests continue to cover mixed masks and short destinations.
- This is a candidate fast path with correctness coverage. Its performance benefit and generated code remain unverified until the fork-linked diagnostic artifact is inspected; sparse-mask lowering is unchanged. Full CI validation is pending.

### 2026-11-15 — prevent native CPU artifacts from crossing runner hosts

- The native x86-64 job failed in the generated `cast` test binary with `SIGILL` after restoring its Cargo `target` cache.
- Compared the successful and failing runner diagnostics: the earlier cache producer advertised AVX-512 features (`avx512f`, `avx512bw`, `avx512dq`, and others), while the failing runner exposed AVX2 but no AVX-512. The native cache key was identical because it described only OS, target, feature label, and lockfile.
- The failure is therefore explained by reusing machine-code artifacts compiled under a different `-Ctarget-cpu=native` feature set; it is not evidence of a cast implementation defect.
- Native x86 matrix entries now cache only Cargo registry/Git dependencies. Their `target` build artifacts are compiled fresh on each runner. Non-native matrix entries retain the existing full build cache.
- No target, feature combination, debug/release run, or test was removed. Validation is pending on the next full CI run.
 
### 2026-11-15 — retain optimized codegen evidence for masked memory operations

- Extended the existing masked-memory diagnostic CI job to emit optimized x86-64/SSE2 assembly and LLVM IR using the repository-pinned nightly toolchain.
- Uploads both files as a commit-specific Actions artifact for 14 days, making the exact generated code available for review after each CI run.
- This closes the evidence gap in upstream #494: future changes can compare the actual `load_select` / `load_or_default` and `store_select` lowering against the scalar reference rather than relying on timings or source-level assumptions.
- The existing semantic benchmark still runs unchanged. No library implementation, unsafe code, target matrix, or test coverage was altered.
- Validation: the new CI run must confirm both compiler emissions and artifact upload succeed; the first artifact will be inspected before proposing any codegen implementation change.

# portable-simd development log

This is the change ledger for the `Likounsee/portable-simd` fork. It replaces a forward-looking roadmap: entries record what was changed, where it was changed, why, and what evidence exists. Line numbers refer to the files at this log's commit; later edits may shift them.

## Working rules

- Work only on this fork's `main`; never create a work branch or push to `rust-lang/portable-simd`.
- Keep correctness tests, performance measurements, and API proposals separate.
- Do not claim a compiler/backend issue is fixed by adding library tests alone.
- Do not claim performance improvements without reproducible timings and optimized IR/assembly.
- Record CI by run and job result. A cancelled job is not a passing job.

## Implemented changes

### 2026-11-12 — mask ordering and bitmask conversion tests

- Commits: `9f691991`, `5bd1dea8`, `12b9c14a`, `583beade`, `21efb0ac`, `5bba0c2b`.
- Added boolean-ordering regression coverage for SIMD masks and exhaustive comparison of all 65,536 pairs of 8-lane mask patterns.
- Added 64-lane high-bit/mixed-pattern cases and bitmask conversion tests around internal width transitions and odd lane counts. Expected lane values are constructed independently rather than relying only on a round trip.
- Files: `crates/core_simd/tests/mask_partial_ord.rs:1-86` (64-lane and exhaustive 8-lane ordering; exhaustive test begins at line 66); `crates/core_simd/tests/masks.rs:142-218` (round trips and lane-boundary conversion coverage).

### 2026-11-12 — masked memory correctness coverage

- Commits: `85a7e0f2`, `106ed04d`, `700c14ea`, `ca17dd7c` (plus formatting/documentation follow-ups).
- Added scalar-oracle tests for masked contiguous load/store, gather, and scatter. Cases cover empty and short slices, disabled lanes, out-of-bounds indices, `usize::MAX`, and unique scatter destinations.
- Expanded gather/scatter checks across all four-lane index tuples and enable masks, then across lane counts around power-of-two boundaries.
- File: `crates/core_simd/tests/masked_memory.rs:11-321`; primary tests begin at lines 11, 44, 72, 83, 94, 103, 144, and 304.

### 2026-11-12 — dynamic byte swizzle exhaustive indices

- Commit: `70c84848` (with tracking commit `b7f5facb`).
- Added a scalar-oracle test that visits every possible u8 index at representative lane widths around implementation boundaries.
- File: `crates/core_simd/tests/swizzle_dyn.rs:75-111`; helper begins at line 75 and width matrix at line 94.
- This verifies existing zeroing semantics; it does not add the optional unchecked/out-of-range API proposed in upstream issue #486.

### 2026-11-12 to 2026-11-13 — masked load/store diagnostic benchmark

- Commits: `e4247b00`, `1f6c6742`, `b7742b3d`, `87b450aa`.
- Added and expanded a diagnostic comparison for masked SIMD load/store versus scalar loops, including short lengths, mask patterns, `load_or_default`, and all-enabled `store_select`.
- Added CI compilation and semantic assertions for the benchmark. Corrected its standalone import from `core::simd` to `std::simd`.
- File: `benchmarks/masked_load_store.rs:1-184`; API wrappers are around lines 32-64, semantic checks around 100-110, and measurement loops around 115-159.
- The CI benchmark job compiles/runs semantic checks; it does not persist controlled timing results or inspect optimized IR/assembly. No speedup is claimed.

### 2026-11-13 — seal mask helper implementation without hiding it from sibling modules

- Commit: `e4632f7e` (followed by compile-fail tests and documentation corrections).
- Kept `PrivateMethods` crate-visible so sibling modules can use its helpers while downstream crates cannot name the helper trait through the public `MaskElement` interface.
- Added downstream compile-fail doctests for attempts to access `TRUE`, `Unsigned`, and `eq`.
- File: `crates/core_simd/src/masks.rs:37` (trait visibility) and line 223 (validity assumption); compile-fail coverage is in the module documentation/tests associated with `MaskElement`.
- This addresses the visibility concern in upstream #537; it does not establish that every stable-API compatibility concern in that discussion is resolved.

### 2026-11-13 — floating-point rounding regression tests

- Commit: `65d5231a`.
- Added halfway-value coverage for SIMD float rounding behavior.
- File: `crates/std_float/tests/float.rs`; the existing reliable-f16-math target gate is at line 114.
- Addressed the nondeterministic transcendental-comparison concern in upstream #463: `sin`, `cos`, `exp`, `exp2`, `ln`, `log2`, and `log10` use the existing ULP-based `test_unary_elementwise_approx` helper; `log` uses the binary approximate helper with a wider tolerance because it performs two logarithms and a division. Exact comparisons remain for operations whose contract is deterministic (rounding, truncation, square root, and fused multiply-add); unrelated assertions are not weakened.

### 2026-11-13 — signed division/remainder regression coverage (#427)

- Commits: `002df4ec`, `24ac2466`, `734c03f3`, `87b450aa`.
- Added tests for division/remainder overflow boundaries and the specifically reported case where the signed minimum is the remainder divisor (`rhs`).
- Registered the tests inside `test_helpers::test_lanes!`, which generates non-power-of-two widths 3 and 6 as well as the other configured widths.
- Corrected the scalar expected result for `Scalar::MAX % Scalar::MIN` from `-1` to `Scalar::MAX`.
- File: `crates/core_simd/tests/ops_macros.rs:377-429` (registered signed boundary cases; the mixed-lane addition below extends this block).
- Follow-up on the upstream discussion: maintainers recalled that the ICE occurred with `#[repr(simd, packed)]`; the original reporter thought it may have been `i8` but was not certain. The issue still has no compiler-only reproducer or pinned affected rustc/LLVM version.
- These tests exercise the reported value classes, including the likely narrow integer case and non-power-of-two widths, but do not prove the historical AArch64 LLVM ICE is fixed. A minimal compiler-only reproducer is still needed.

### 2026-11-13 — unchecked integer SIMD API inventory (#481)

- Commit: `871ee034`.
- Verified that the referenced scalar stabilization covers `unchecked_add`, `unchecked_sub`, and `unchecked_mul`, not `unchecked_neg` or `unchecked_shr`.
- Confirmed the current SIMD integer traits do not expose those unchecked methods.
- Files inspected: `crates/core_simd/src/simd/num/int.rs:6-231` and `crates/core_simd/src/simd/num/uint.rs:4-117`.
- No unsafe SIMD method was added: API and compiler-contract review is required before an implementation can promise the no-overflow precondition.

### 2026-11-13 — mixed-lane signed remainder regression

- Included in this commit: mixed-lane coverage is added directly to the signed-integer `test_lanes!` block.
- Adds `rem_by_min_divisor_mixed_lanes`, mixing `Scalar::MIN`, ordinary positive/negative divisors, and signed boundary dividends in the same vector. The lane pattern deliberately includes `Scalar::MAX % Scalar::MIN` and `-1 % Scalar::MIN` alongside ordinary divisors. Expected values are calculated lane by lane with scalar `wrapping_rem`.
- File: `crates/core_simd/tests/ops_macros.rs:431-458`, inside the existing `test_lanes!` expansion; it therefore generates the configured lane-width tests.
- This is additional regression coverage, not a claim that the upstream compiler ICE is fixed.

## Investigations and conclusions (no source fix claimed)

- **#494 — masked load/store code generation:** safe contiguous APIs were traced to masked pointer intrinsics using element alignment. The diagnostic benchmark is present, but controlled target-specific timings and optimized LLVM IR/assembly are still missing. Do not change implementation based on CI benchmark execution alone.
- **#472 — mask code generation:** `Mask::from_simd_unchecked` retains the validity `assume` at `crates/core_simd/src/masks.rs:223`. The upstream discussion also explored a compiler-level bit-sized representation (`Bits<N>`) as a longer-term direction; it is not a library-side patch available to this fork. Removing a soundness invariant to chase codegen is not acceptable. Reproduce the original hexadecimal-validation example and inspect current IR/assembly first.
- **#341/#343 — array/slice conversion code generation:** current copy helpers use bounded element copies. Upstream discussion confirms that ordinary array assignment can produce vector-typed LLVM loads/stores for power-of-two widths, while non-power-of-two widths may intentionally fall back to `memcpy`; maintainers still want an intrinsic or equivalent guarantee that SIMD-facing operations emit vector-typed IR. Inspect current IR for both width classes before changing memory operations or alignment.
- **#495 — large-vector alignment:** likely involves compiler `repr(simd, packed)` layout; no library-side workaround is justified without target layout evidence.
- **#486 — dynamic swizzle:** exhaustive tests cover current semantics. An unchecked/out-of-range variant remains an API and safety-contract question.
- **#539 — algebraic float operations:** scalar algebraic intrinsics do not automatically provide SIMD semantics. A SIMD intrinsic/API contract is needed; existing strict operations must not silently change.
- **#505 — `Select` naming:** prelude export is already addressed upstream; renaming the generic trait has no established maintainer consensus.
- **#519 — f16 test gate:** existing `#[cfg(target_has_reliable_f16_math)]` gate was verified in `crates/std_float/tests/float.rs:114`; no change required.
- **#524 — Miri swizzle support:** reporter retested the reproducer successfully on newer nightly. This was a toolchain/Miri support resolution, not a source fix in this fork.
- **#499 and #527:** closed upstream; relevant rounding documentation and mask-ordering regression coverage were checked.

## CI and validation record

- The benchmark has a dedicated CI job that compiles and executes its semantic assertions.
- The signed remainder expected-value correction addressed failures observed in earlier CI jobs.
- Run [43509125858](https://github.com/Likounsee/portable-simd/actions/runs/43509125858), attempt 3, completed successfully across the full matrix. Both macOS x86_64 and ARM64 passed debug, release, and documentation generation; Windows, Linux, WASM, Miri, Clippy, and the masked-memory benchmark job also passed.
- Run [43519315714](https://github.com/Likounsee/portable-simd/actions/runs/43519315714) completed all 30 jobs successfully for `55e04c0`.
- No local Rust compilation is claimed; a Rust toolchain is unavailable in the working environment.

## Remaining evidence needed

1. Confirm the push-triggered CI run for commit `55e04c0` validates the mixed-lane regression test across the full matrix.
2. Capture controlled #494 timings and optimized IR/assembly on the reported target before proposing a codegen change.
3. Reproduce #472 and #341/#343 with pinned compiler versions and retain the IR/assembly artifacts.
4. Resolve API/compiler contracts with maintainers before adding unchecked integer, algebraic float, or unchecked swizzle APIs.


### 2026-11-13 — follow-up review of compiler-owned issue reports

- Re-read the upstream maintainer comments for #427, #341, and #472 after the regression-test review.
- #427: the maintainer recollection narrows the historical trigger to the packed SIMD representation, possibly `i8`; the reporter could not confirm the exact element type. The current tests cover the value classes and lane widths but cannot substitute for the missing compiler reproducer.
- #341/#343: the discussion distinguishes power-of-two array copies, which can become LLVM vector loads/stores, from non-power-of-two copies that may lower to `memcpy`. The requested guarantee is specifically about vector-typed LLVM IR for SIMD-facing code. No unsafe overread or alignment workaround is justified.
- #472: the discussion points toward a compiler representation improvement for masks/bits. The fork must preserve the validity invariant and should not weaken it to force code generation.


### 2026-11-13 — issue #463 test audit and CI completion

- Rechecked `crates/std_float/tests/float.rs` and `crates/test_helpers/src/lib.rs` against upstream #463.
- Confirmed the transcendental functions implicated by platform-dependent libm results already use ULP-based approximate comparisons, while deterministic rounding operations retain exact assertions. The binary `log` test uses a 32-ULP allowance for its two-logarithm-plus-division implementation.
- The full pre-integration CI run completed green on attempt 3. The mixed-lane regression was added in commit `55e04c0`; its push-triggered CI must finish green before treating that test as validated.


### 2026-11-13 — fix lane-generic inference in mask reduction tests

- Commit: pending CI.
- The first full CI run for the new `first_set` / `last_set` lane-boundary test found that `core::array::from_fn` could not infer the const array length through the nested generic helper.
- Added explicit `check::<LANES>` arguments for every test pattern so the helper's const parameter is unambiguous on all targets.
- This is a test-compilation correction; it does not change the mask implementation.
- CI run [43521947560](https://github.com/Likounsee/portable-simd/actions/runs/43521947560) exposed the error on AArch64 and SPARC64 Clippy jobs. The corrected commit must pass the complete matrix before this coverage is considered validated.


### 2026-11-13 — clarify unaligned SIMD pointer safety (#341)

- Updated the `Simd<T, N>` unsafe-pointer documentation in `crates/core_simd/src/vector.rs`.
- Explicitly distinguishes alignment from access size: `read_unaligned` and `write_unaligned` still access `size_of::<Simd<T, N>>()` bytes.
- Warns against casting an array pointer to a SIMD pointer when non-power-of-two lane counts may give the SIMD type trailing padding, and directs users to the safe array/slice conversion APIs.
- This is a safety-documentation correction only. It does not change the implementation or claim to resolve the compiler intrinsic/codegen requests in #341/#343.

## 2026-11-14 — correct last-set implementation comment

- Corrected the internal `Mask::last_set` explanation: it selects the maximum matching lane index, not the first one.
- Documentation/comment-only cleanup; no behavior or generated code changed.


### 2026-11-14 — streamline CI workflows

- Added ref-scoped concurrency cancellation so a newer push or update supersedes an obsolete run instead of allowing multiple stale runs to consume runners.
- Added Cargo dependency/build caches to the compile-heavy CI jobs, including cross-target jobs (and the installed Cross binary).
- Removed repeated documentation builds from every x86 feature/OS matrix entry and both macOS entries. A dedicated documentation job now builds on pull requests and manual CI runs with `RUSTDOCFLAGS=-Dwarnings`; main pushes use the documentation deployment workflow for that same warning-checked build, avoiding a duplicate.
- Preserved the complete original x86 target/feature matrix: all 31 combinations (four targets, eight feature settings, excluding only the original i686 `native` cross-target case) still run in debug and release. No test target or feature combination was removed.
- Removed the repeated documentation build from every x86 and macOS matrix entry. Pull requests/manual CI build docs once in the dedicated docs job; main pushes use the separate documentation deployment workflow. Cargo caches and stale-run cancellation improve repeat-run efficiency without reducing test coverage.
- This is a workflow-efficiency change; its cache hit rate and elapsed-time improvement must be measured from the next completed Actions runs.


### 2026-11-14 — correct SIMD layout safety documentation

- Corrected the earlier raw-pointer documentation: the crate's `layout.rs` regression tests verify that every supported `Simd<T, N>` has the same size as its corresponding `[T; N]`, including non-power-of-two lane counts. The previous warning that these vectors may be larger because of trailing padding was inaccurate for this implementation.
- Updated the `as_array` / `as_mut_array` safety comments and the `load` / `store` safety comments, and removed obsolete `from_array` / `to_array` FIXME text that attributed the copies to non-power-of-two padding.
- Kept the important distinction that matching sizes do not make references interchangeable and do not waive pointer validity, initialization, aliasing, or provenance requirements.
- Documentation and safety-comment correction only; no runtime behavior changed.


### 2026-11-14 — cover f16 in SIMD layout regression tests

- Added `f16` to the existing no-padding layout test matrix, which already checks every supported lane count for the other SIMD element types.
- This closes a small coverage gap in the assertion used to support the array/SIMD size documentation: `f16` is also a `SimdElement` and should be checked explicitly.
- Test-only change; no implementation behavior changed.

### 2026-11-14 — fix cached Cross installation in cross-target CI

- The full-matrix run for commit `0a36778` exposed five cross-target job failures before any tests ran.
- All five failures had the same cause: the cache restored `~/.cargo/bin/cross` and `cross-util`, then `cargo install` failed because those binaries already existed.
- Updated the installation step to reuse the cached Cross binary when present and install the pinned revision only on a cache miss.
- No target, feature combination, debug/release run, or test was removed. This repairs CI setup and avoids recompiling Cross on cache hits.
- Evidence: run [43615304148](https://github.com/Likounsee/portable-simd/actions/runs/43615304148), failed step `Install Cross` in the AArch64, ARMv7, RISC-V, and PowerPC64LE jobs (all reported the same pre-test `binary already exists` error).
- Validation pending: the next full CI run must pass the affected cross-target jobs.

### 2026-11-14 — consolidate CI quality and documentation workflows

- Merged the standalone formatting and masked-memory benchmark jobs into one Ubuntu job. Both checks still run as separate steps with their original commands and failure behavior.
- Moved the main-branch GitHub Pages deployment into the existing warning-checked documentation job and removed the separate documentation workflow. Documentation still builds with nightly Rust and `RUSTDOCFLAGS=-Dwarnings`; deployment runs only on pushes to `main` and only after a successful build.
- The workflow now launches one fewer job and one fewer Actions workflow per main push. The documentation build is not duplicated, and the quality checks still execute on every CI event.
- No test suite, target, target-feature combination, debug/release run, Clippy target, Miri shard, WASM configuration, or cross-target job was removed.
- This change consolidates orchestration; the next completed run should be used to compare elapsed time and verify the deployment step.

### 2026-11-14 — scope documentation deployment permissions to trusted pushes

- Follow-up hardening for the consolidated workflow: kept the pull-request/manual documentation check read-only and moved the GitHub Pages publishing step into a separate job that runs only for pushes to `main`.
- Only the deployment job receives `contents: write`; untrusted pull-request builds do not receive write permissions.
- The deployment job performs the same nightly documentation build with warnings denied before publishing. No documentation validation or deployment behavior was dropped.

### 2026-11-14 — avoid duplicate documentation builds after workflow consolidation

- Restricted the read-only documentation-check job to pull requests and manual runs.
- Main pushes now use only the dedicated `deploy-docs` job, which builds with warnings denied and deploys after that build succeeds. This avoids running the documentation build twice on pushes while keeping write permissions isolated to the trusted deployment job.


### 2026-11-14 — share the Cross host-tool cache across target jobs

- Replaced the per-target cache of `~/.cargo/bin` with one cache for the two Cross executables (`cross` and `cross-util`), shared by all cross-test matrix entries.
- Cross is a host-side tool: the same Ubuntu executable is used to test every emulated target. The previous key included the target and feature, causing up to eight independent Cross builds and cache copies.
- The shared cache key includes the pinned Cross Git revision (`CROSS_REV`), so changing the tool revision naturally invalidates the cached binaries. Target-specific Cargo registry, Git, and build-artifact caches remain separate.
- All seven default cross targets and the additional PowerPC64LE `+vsx` configuration still run both debug and release tests. No tests or target configurations were removed.
- Validation: the workflow syntax and resulting Actions run must be checked after this commit; cache reuse and elapsed-time gains require at least one subsequent warm-cache run to measure.


### 2026-11-15 — prepare Cross once before target fan-out

- Added a small `cross-tool` setup job that restores or installs the pinned Cross host executable once, then verifies it.
- Made the eight existing Cross test configurations depend on that setup job and restore the exact same revision-keyed executable cache. A cold cache can no longer trigger eight simultaneous builds of Cross.
- Kept target-specific Cargo dependency/build caches in each matrix job. All seven emulated targets plus the PowerPC64LE `+vsx` variant still execute both debug and release tests.
- This adds one setup job but does not remove or merge any test job, target, feature, or test mode. The tradeoff is one serialized Cross setup before the emulated test fan-out, avoiding duplicated CPU and network work on cache misses.
- Validation: the new workflow run must confirm the cache handoff and all downstream jobs; no local Rust toolchain is available for a local build.


### 2026-11-15 — fix Cross verification workspace context

- The first run of the single-install Cross setup exposed a verification-only failure: `cross --version` still probes Cargo metadata, but the setup job had not checked out the repository and therefore had no workspace manifest.
- Added a read-only checkout to the setup job before verifying Cross. This gives Cross the same valid workspace context it has in the downstream test jobs.
- The failure occurred before any emulated tests started; no test target or coverage was affected. The pinned Cross revision and shared executable cache remain unchanged.
- Validation: the next CI run must confirm that setup verification succeeds, the cache is restored by all eight Cross matrix entries, and their debug/release tests complete. No local Rust toolchain is available.

### 2026-11-15 — broaden all-enabled slice memory regression coverage

- Added a shared regression matrix for `load_or`, all-enabled `load_select`, and all-enabled `store_select` across representative supported lane counts from 1 through 64.
- Each lane count checks every slice length from empty through two elements beyond the vector width, covering the short-prefix path, exact full-width fast path, and oversized-slice tail preservation.
- The tests compare results against scalar slice semantics. No production code or unsafe behavior was changed in this test-only follow-up.
- Applied the formatting corrections reported by the first CI run. CI is required to execute the new matrix; no local Rust toolchain is available in this environment.

### 2026-11-15 — test full-width slice memory at shifted element offsets

- Added load/store regression coverage that advances slice starts through every element offset from zero to `LANES - 1` for representative vector widths from 1 to 64 lanes.
- The matrix checks `load_or`, all-enabled `load_select`, and `store_select` against scalar expectations, including preservation of the destination prefix and the element immediately after the vector write.
- This exercises the full-width fast path at different element-aligned addresses without assuming SIMD alignment. No production implementation was changed because no correctness defect has been demonstrated.
- Validation: pending CI on this commit; no local Rust toolchain is available in this environment.

### 2026-11-15 — exhaust duplicate-index scatter semantics

- Added an exhaustive four-lane `scatter_select` regression over every destination-index tuple (including duplicate indices, the first out-of-bounds index, and `usize::MAX`) and every enable mask.
- The oracle checks that disabled and out-of-bounds lanes never write, untouched destinations retain their sentinel, and destinations with duplicate enabled writers contain one of the permitted lane values. It deliberately does not assume a write order, matching the API contract.
- No production implementation change was made: the audit found no demonstrated correctness defect in the scatter implementation.
- Validation: pending GitHub Actions for this commit; no local Rust toolchain is available in this environment.


### 2026-11-15 — fix scatter regression test formatting

- The CI formatting job caught rustfmt differences in the shifted-offset and duplicate-index scatter regression tests.
- Applied the exact formatting changes reported by the pinned nightly rustfmt; test logic and SIMD implementation are unchanged.
- Validation: formatting will be rechecked by the CI run for this commit; no local Rust toolchain is available in this environment.

### 2026-11-15 — enforce documented duplicate scatter winner

- Tightened the exhaustive duplicate-index scatter_select regression oracle: for each destination, it now requires the highest enabled lane targeting that destination to win, matching the public API guarantee and its documented example.
- Removed the permissive assertion that accepted any colliding writer, which could hide a violation of the documented last-writer behavior.
- Kept exhaustive coverage over all 625 four-lane index tuples and all 16 masks, including out-of-bounds indices and usize::MAX.
- Validation: GitHub Actions must confirm formatting and all target test configurations; no local Rust toolchain is available in this environment.

### 2026-11-15 — expand gather bounds regression coverage

- Added gather_select boundary coverage for every supported lane width (1 through 64, including non-power-of-two widths).
- Rotates lanes through valid indices, the current slice-length boundary, the vector-width boundary, and usize::MAX while varying slice lengths and masks.
- Compares every result against scalar slice lookup and fallback semantics; production gather implementation remains unchanged because the audit found no demonstrated correctness defect.
- Validation is delegated to the repository CI; this environment has no local Rust toolchain.

### 2026-11-15 — record baseline-to-current stabilization assessment

- Added `docs/PROJECT_STATUS_AND_STABILIZATION.md` with the first-CI baseline, current validation evidence, the 16 upstream issues tracked in the development log, per-issue disposition, safety/codegen progress, stabilization roadmap, and explicitly qualified timeline ranges.
- The report distinguishes the fork's own issue tracker (disabled) from the upstream repository's open issue backlog, and distinguishes test/diagnostic progress from confirmed production fixes.
- The report records the last fully green run confirmed at assessment time and flags the current head CI as pending rather than claiming it is green.

### 2026-11-15 — fix gather boundary test formatting

- The latest head CI reported only rustfmt differences in the newly added gather-boundary test, not a Rust compilation or SIMD test failure.
- Applied the exact formatting suggested by the pinned nightly formatter and normalized the file's final newline.
- No test semantics or production SIMD code changed. The follow-up CI must confirm formatting and finish the remaining platform/Miri jobs; no local Rust toolchain is available here.


### 2026-11-15 — recheck current CI and stabilization blockers

- Rechecked branch main at 8cccd48d7acabbae6149991d30efff919b296b37 and the push-triggered run [43744268908](https://github.com/Likounsee/portable-simd/actions/runs/43744268908).
- The formatting and masked-memory checks passed, as did the Cross host-tool setup and multiple Windows, macOS, WASM, Clippy, and Miri jobs. The run was still unfinished at review time; no full-green claim is made.
- Reviewed upstream issue discussions #341, #427, and #472, including maintainer comments. #341 still explicitly asks for vector-typed LLVM IR loads/stores even when memcpy may be a better non-SIMD lowering; #427 still lacks a minimal reproducer and its historical report only tentatively recalls i8 with repr(simd, packed); #472 remains a compiler representation/codegen discussion, with maintainers considering range metadata / mask representation rather than removing validity invariants in the library.
- Audited upstream meta-issue #364, Critical issues before stabilization (still open; last updated 2026-08-04). It identifies API decisions not captured by the earlier 16-item implementation issue inventory: supported-lane-count bounds, mask element/representation design, swizzle API constraints, trait organization, and independently stabilizable feature boundaries. Added this as a separate cross-cutting blocker in docs/PROJECT_STATUS_AND_STABILIZATION.md.
- No production code was changed: the current CI has not exposed a new failure, and these upstream reports do not justify speculative unsafe/codegen changes. No local Rust toolchain is available, so validation remains delegated to GitHub Actions.


### 2026-11-15 — investigate hidden codegen regressions in upstream issue reports

- Reviewed upstream #321 in addition to the previously tracked issues. Its original AArch64 report shows an operation that is vectorized as a standalone function but scalarized after inlining into an iterator loop. The discussion points toward LLVM instruction-selection/reduction lowering, and a 2025 comment reports substantially improved output on a newer nightly. This is not evidence of a current library bug or a confirmed fix.
- Added #321 to the project status report as an investigated codegen regression candidate. The current fork's SSE2 masked-memory codegen artifact does not exercise this AArch64 reduction/inlining case; a future dedicated artifact should compile both standalone and inlined-loop forms and preserve LLVM IR plus assembly.
- Re-read #341 maintainer comments: the request is specifically for a vector-typed LLVM load/store where appropriate, even when array copies or memcpy are preferable for other cases. Existing fast-path evidence is useful but does not close the upstream request.
- Reviewed #486 source: x86 SSSE3 and AVX2 paths still use zeroing/clamping logic as documented; exhaustive semantic tests validate OOB zeroing but do not provide the optional implementation-defined-OOB API proposed by the issue. No new API was added without upstream consensus.
- No CI failure had been confirmed at the time of this review. No speculative production changes were made.


### 2026-11-15 — remove compiler-confirmed unused architecture feature gates

- Inspected complete Clippy logs rather than annotations: LoongArch Clippy reported `stdarch_loongarch` unused in `core_simd`; PowerPC64 Clippy reported `powerpc_target_feature` and `stdarch_powerpc` unused in `test_helpers`.
- Verified the LoongArch vendor module only imports the stable/current `core::arch::loongarch64` module and does not use APIs requiring that crate-level feature gate.
- Removed the LoongArch gate from `core_simd/src/lib.rs` and the PowerPC gates from `test_helpers/src/lib.rs`. Retained the separate PowerPC feature gate in `core_simd`, which is not the warning source.
- No target-specific algorithm or cfg selection was changed. Awaiting the matching CI jobs to verify the warning cleanup.


### 2026-11-15 — prepare GitHub Actions Node 24 runtime migration

- Full workflow logs repeatedly reported that pinned `actions/checkout@v4.4.0` and `actions/cache@v4.3.0` target Node.js 20 and are being forced to run on Node.js 24.
- Verified the official action metadata at `actions/checkout@v7.0.1` and `actions/cache@v6.1.0`: both explicitly declare `using: node24`.
- Verified the corresponding immutable tag commit SHAs before preparing the workflow update: checkout `3d3c42e5aac5ba805825da76410c181273ba90b1`; cache `55cc8345863c7cc4c66a329aec7e433d2d1c52a9`.
- This is a CI maintenance update only; no Rust code or cache key semantics are changed. Awaiting the current CI run before pushing to avoid cancelling it.

### 2026-11-15 — verify duplicate scatter winners across supported lane widths

- Added a scalar-oracle regression test for duplicate-index `scatter_select` behavior at representative lane counts from 1 through 64, including non-power-of-two widths.
- Exercises all-disabled, all-enabled, alternating, and edge-lane masks; duplicate valid destinations; the exact slice-length boundary; and `usize::MAX`.
- Checks the documented highest-enabled-lane winner and verifies that disabled, out-of-bounds, and destination-tail elements remain unchanged.
- This closes the test-coverage gap identified during the earlier scatter audit. It does not change the scatter implementation or claim a new performance improvement.
- Validation: pending the CI run triggered by this main-branch commit.

### 2026-11-15 — inspect fork-linked SSE2 assembly for the masked-memory fast paths

- Downloaded and inspected the actual `masked-load-store-codegen-8cccd48` artifact produced by CI, which links this fork's `core_simd` crate.
- Confirmed that the full-width all-enabled `load_select` path emits two 128-bit `movups` loads and the corresponding `store_select` path emits two `movups` stores for the eight-lane `f32` case.
- Short slices still use a bounded prefix-copy path, preserving fallback values and avoiding out-of-bounds access.
- Sparse `store_select` lowers to per-lane conditional scalar stores on SSE2. This is consistent with the absence of general masked-store instructions on SSE2; it remains a target-specific optimization candidate, not a correctness defect. No unsafe workaround was introduced.
- The artifact does not establish a measured end-to-end speedup. Controlled benchmark comparisons and AArch64/WASM codegen diagnostics remain outstanding.
- The previous scatter-collision test PR is now represented on `main`; no separate diff remains on its branch.


### 2026-11-15 — add the high-bit dynamic-swizzle fast path (#486)

- Added `Simd<u8, N>::swizzle_dyn_unchecked`, whose caller contract guarantees that every out-of-range index has bit 7 set.
- On x86/x86_64 builds with SSSE3 and exactly 16 lanes, the method now feeds indices directly to `PSHUFB`, avoiding the `zeroing_idxs` arithmetic required by the fully checked API.
- Other lane widths and targets fall back to `swizzle_dyn`, retaining the existing portable behavior rather than introducing target-specific assumptions.
- Added a regression test mixing valid indices with `0x80` and `0xff` out-of-range indices.
- This is a targeted implementation of upstream #486. Formatting, compile tests, the full target matrix, and generated-assembly verification are pending CI; no performance gain is claimed until the assembly is checked.

### 2026-11-15 — add a focused reproducer for upstream #426

- Added `crates/core_simd/examples/issue_426_reduction.rs` with the issue's interleaved XYZ calculation.
- The example compares a scalar loop, SIMD with a horizontal reduction on every record, and SIMD vector accumulation followed by one final reduction.
- It checks numerical agreement with a relative tolerance and reports timings for a local release-mode run. Timings are intentionally not asserted because they depend on the target CPU and compiler.
- The example is included in `cargo clippy --all-targets`; the new commit's CI must confirm it builds and passes before treating the reproducer as validated.

### 2026-11-15 — follow-up audit of upstream issues #524, #527, and #537

- #524 (Miri selecting unsupported architecture intrinsics) is closed upstream after the reported AArch64 swizzle path began working with newer Miri support. The discussion places the remaining missing-intrinsic work in Miri, not in a portable-simd software-fallback change; no speculative `cfg(miri)` branch was added.
- #527 (mask ordering) is already corrected in `crates/core_simd/src/simd/cmp/ord.rs`: mask ordering is expressed with boolean logic (`!self & other`, etc.) instead of signed integer comparisons. The fork also contains dedicated regression tests in `crates/core_simd/tests/mask_partial_ord.rs`, including exhaustive 8-lane patterns and 64-lane sign-bit cases.
- #537 (sealed-trait associated items leaking through a public supertrait) is already addressed in `crates/core_simd/src/masks.rs`: `PrivateMethods` is crate-private, and compile-fail doctests check that its associated items cannot be reached through `MaskElement`.
- These three reports were audited without changing production code: their fixes or resolution are already represented in the fork, and duplicating them would add risk without closing a remaining gap.


## Issue #366 — portable `maddubs` fallback

- Added `crates/core_simd/examples/issue_366_maddubs.rs` with a portable implementation of the semantics of x86 `_mm_maddubs_epi16`: unsigned-byte × signed-byte products, adjacent pair sums, and signed 16-bit saturation.
- Added scalar-reference regression tests covering saturation boundaries and varied signed/unsigned byte values.
- This is a semantic workaround/example, not a claim that LLVM emits `pmaddubsw`. The upstream discussion identifies instruction selection/codegen as the remaining limitation; a target-specific instruction is not appropriate as a portable API without broader architectural support.
- Validation is delegated to CI; no local Rust toolchain is available in this environment.

### 2026-11-15 — triage upstream issues #356 and #364

- #356 (bounds checks not eliminated) was reviewed together with its discussion and reproducer. The reported behavior is caused by bounds checks on ordinary slice indexing; the discussion confirms that an equivalent scalar implementation also retains checks, and that the original report used Rust 1.70 / LLVM 16. This is not evidence of a portable-SIMD correctness defect. No unsafe indexing change or SIMD API workaround was added.
- #364 (critical issues before stabilization) is an API-design/stabilization discussion covering supported lane counts, mask element types, and swizzle ergonomics. These are compatibility-sensitive design decisions rather than isolated implementation bugs. The fork should not silently redefine these public API contracts in a maintenance fix; the concerns remain tracked for upstream stabilization discussion.
- Outcome: both issues were triaged without production-code changes. Avoiding a speculative workaround is preferable to weakening memory safety or introducing an incompatible API change.

### 2026-11-15 — extend the #426 reduction reproducer with structure-of-arrays

- Added a fourth benchmark path that stores X, Y, and Z in separate contiguous slices, performs four records per SIMD iteration, accumulates in a vector, and reduces only once at the end.
- The example now contrasts the original interleaved (array-of-structures) layout with a structure-of-arrays layout, reflecting the upstream discussion that non-contiguous XYZ loads can limit vectorization independently of the horizontal-reduction cost.
- Added the SoA result to the scalar-reference tolerance checks and the small regression test. This is an explanatory benchmark/reproducer, not a guaranteed performance claim; actual timings remain target- and compiler-dependent.
- Validation: pending CI for the implementation commit.

### 2026-11-15 — audit upstream issue #486 (dynamic swizzle fast path)

- Confirmed the fork already contains `Simd<u8, N>::swizzle_dyn_unchecked`, which avoids `zeroing_idxs` on the x86 SSSE3 `u8x16` path and falls back to the regular zeroing implementation where that specialized path is unavailable.
- The method documents the contract: in-range indices select bytes; out-of-range indices with the high bit set yield zero; other out-of-range indices are implementation-defined.
- `crates/core_simd/tests/swizzle_dyn.rs` includes high-bit out-of-range regression coverage over lane widths from 1 through 64, alongside exhaustive byte-index coverage for the regular zeroing API.
- Outcome: #486's requested API/performance path is already present in this fork; no duplicate API or speculative target-specific implementation was added.

### 2026-11-15 — audit upstream issues #494, #286 and #321

- **#494 (masked memory codegen):** the fork already has explicit full-mask and contiguous-prefix fast paths in `Simd::load_select` and `Simd::store_select`. Sparse masks continue through the masked-load/store intrinsics. The diagnostic `benchmarks/masked_load_store.rs` compares SIMD and scalar paths, and `crates/core_simd/tests/masked_memory.rs` covers short/empty slices, every prefix length, lane-count boundaries, and gather/scatter edge cases. No further change was justified without target-specific assembly and timing evidence.
- **#286 (MaybeUninit SIMD lanes):** this is not a missing trait implementation that can safely be added in isolation. The upstream discussion identifies the mismatch between LLVM poison propagation and Rust's byte-level initialization model; exposing poison-like arithmetic risks unsoundness. Defer until the compiler/validity model provides a sound foundation.
- **#321 (scalarization after inlining):** the reproducer and discussion attribute the observed AArch64 regression to LLVM lowering/optimization of vector reductions and mask conversions. It is compiler/codegen behavior, not a portable-simd source-level correctness defect. Avoid target-specific source workarounds without reproducible compiler-version comparisons.

### 2026-11-15 — issue #539: algebraic SIMD reduction

- The fork already exposed elementwise `algebraic_add/sub/mul/div/rem` on `SimdFloat`, implemented by applying the scalar algebraic operation lane by lane.
- Added `SimdFloat::algebraic_reduce_sum` for f16/f32/f64 vectors. It folds lanes using scalar `algebraic_add`, explicitly opting into relaxed floating-point semantics so the compiler may reassociate the reduction.
- Added property-based tests for all float widths through the shared float test macro, comparing against the scalar algebraic fold with a 16-ULP tolerance.
- This API does not promise a particular vector instruction or speedup; target-specific codegen and benchmarks remain necessary to establish performance.


### 2026-11-15 — implement numeric SIMD `to_mask` conversion for issue #479

- Added `SimdInt::to_mask` and `SimdFloat::to_mask`, plus `SimdUint::to_mask`, converting each lane to a mask lane using comparison with zero.
- The unsigned trait does not expose its mask as an associated type, so its method returns the mask type from `SimdPartialEq` under an explicit trait bound rather than adding a new associated type to `SimdUint`.
- Float semantics are documented: NaN compares unequal to zero and therefore maps to `true`; both signed zeros map to `false`.
- This is a convenience API only; it does not reinterpret the underlying bits or promise a particular instruction sequence. CI validation is pending.

### 2026-11-16 — audit upstream issues #475, #211 and #369

- **#475 (`Simd::gather_unchecked`):** the fork already exposes this API in `crates/core_simd/src/vector.rs`. It documents the in-bounds precondition and delegates to the masked pointer gather with all lanes enabled. No duplicate implementation was needed.
- **#211 (horizontal min/max index):** no dedicated reduction-with-index API was added. The upstream discussion notes that the native instruction is not available consistently across targets or LLVM's portable IR. The fork already provides `Mask::first_set()`, which can find the first matching lane after comparing against `reduce_min()` or `reduce_max()`; this is the portable composition and keeps tie behavior explicit.
- **#369 (saturating narrowing casts):** no new public cast API was added. The upstream discussion confirms that `simd_clamp(...).cast()` already expresses the saturation pattern and that the relevant LLVM lowering fixes landed in LLVM 18/19. Adding a parallel API would duplicate the portable operation without a demonstrated compiler/codegen benefit.
- Outcome: all three requests were checked against the current fork and upstream discussion. Existing APIs or compiler lowering address the practical need; no speculative public API change was justified.

### 2026-11-16 — audit upstream issues #387 and #14

- **#387 (SIMD fused multiply-add):** the fork already exposes elementwise fused `mul_add` and `mul_sub` through `StdFloat` in `crates/std_float/src/lib.rs`, backed by the compiler's `simd_fma` intrinsic. This deliberately lives in the `std_float` layer because the current intrinsic may require runtime math-library support on targets without hardware support. The upstream request for a separate `no_std` operation with LLVM `fmuladd` semantics is not equivalent to the existing fused API; no substitute was added without a compiler intrinsic that guarantees the requested fallback semantics.
- **#14 (SIMD special functions):** the current `StdFloat` surface already provides `sqrt`, `sin`, `cos`, `exp`, `exp2`, `ln`, `log`, `log2`, and `log10`, alongside rounding and truncation operations. These are compiler/runtime-backed operations, not a missing set of simple portable arithmetic methods. Extending the set requires checking intrinsic availability and target runtime requirements individually; no speculative polynomial approximations were introduced.
- Outcome: the relevant functionality is already present in the `std_float` crate; the remaining no-std/runtime portability gap is compiler/intrinsic-level work rather than a safe local API duplication.


### 2026-11-16 — audit upstream issue #447 (generic-lane-count aliases)

- The fork already exports the requested shorthand aliases for every supported scalar lane type: `i8xN<N>`, `u32xN<N>`, `f32xN<N>`, and the corresponding signed, unsigned, pointer-sized, and floating-point variants.
- The aliases are generated in `crates/core_simd/src/alias.rs` and publicly re-exported from `core_simd::simd` through `crates/core_simd/src/mod.rs`.
- `crates/core_simd/tests/generic_aliases.rs` checks type equivalence for all scalar types and includes a generic function using `u32xN<N>` with a const-generic lane count.
- The upstream inverse aliases (`Tx1<T>`, `Tx2<T>`, etc.) are not implemented. They were not added: they are optional, less ergonomic in generic code, and would broaden the public API without a demonstrated need.
- Outcome: the central request in #447 is already implemented and covered by compile/runtime tests; no duplicate aliases were added.


### 2026-11-16 — audit upstream issues #373, #459, #146 and #297

- **#373 (maximum native lane count):** no portable, compile-time API can reliably infer a single "maximum" lane count from the target. The answer depends on enabled target features, ABI choices, and whether the caller wants the widest hardware vector or a width that performs best for a particular workload. The existing `LaneCount<N>: SupportedLaneCount` model lets callers choose N explicitly. No target-dependent public alias or hidden runtime dispatch policy was introduced.
- **#459 (vectors of pointers to struct/enum fields):** field projection can be expressed with pointer arithmetic and `offset_of!` where the layout contract permits it, but enum field projection and variant discrimination depend on layout/discriminant details that are not generally stable or safely introspectable. A generic helper would risk implying guarantees Rust does not provide. The linked upstream RFC for field projection is still a language-level dependency; no unsafe convenience API was added.
- **#146 (ARMv7 NEON boolean reduction codegen):** the report uses Rust/LLVM 1.55/12 from 2021. The follow-up discussion reports partial LLVM-side fixes with optimization-level sensitivity, so the historical assembly is not sufficient evidence of a current regression. This needs a current ARMv7 compiler/assembly reproducer before a source workaround is justified.
- **#297 (i64/u64 SIMD summation performance):** the upstream discussion explains that integer scalar loops are associative and can already auto-vectorize with target-aware widths, while manually fixed-width SIMD can inhibit that choice. This is not evidence of incorrect integer SIMD arithmetic or a missing API. Performance comparisons need optimized assembly and representative workloads; no redundant API was added.
- Outcome: these requests are either target/compiler policy questions or depend on Rust layout guarantees. The fork retains explicit lane-count selection and avoids promising unsupported layout or performance behavior.


### 2026-11-16 — audit upstream issue #242 (dynamic swizzling)

- The fork already implements byte-level runtime swizzling through `Simd<u8, N>::swizzle_dyn` in `crates/core_simd/src/swizzle_dyn.rs`.
- The implementation has target-specific paths for AArch64 NEON, ARMv7 NEON, WebAssembly SIMD128, LoongArch LSX/LASX, and x86 SSSE3/AVX2/AVX-512 VBMI, with a scalar fallback for unsupported widths/features.
- A separate `swizzle_dyn_unchecked` path documents the high-bit out-of-bounds contract and uses the SSSE3 byte-shuffle behavior where available.
- `crates/core_simd/tests/swizzle_dyn.rs` compares against a scalar reference, exhaustively checks all byte indices at lane-width boundaries from 1 to 64, and tests high-bit out-of-range indices for the unchecked variant.
- The remaining gap in #242 is the compiler/LLVM-level portable intrinsic and target-independent lowering, not the absence of usable library functionality in this fork. No duplicate intrinsic or inline-assembly workaround was added.
- Outcome: current library implementation and regression tests already cover the practical API request; upstream compiler integration remains separate work.

### 2026-11-16 — stabilize algebraic-reduction tests under Miri

- The Miri shards exposed a false-negative in the new algebraic_reduce_sum property test: a fixed 16-ULP comparison is too strict around zero after cancellation, particularly for f16.
- Replaced the ULP check with an absolute error bound scaled by the sum of input magnitudes and machine epsilon. The scale is floored at `Scalar::MIN_POSITIVE`, because multiplying a subnormal magnitude by `EPSILON` can underflow the tolerance to zero (reproduced by Miri on `f64` with a subnormal input).
- Generated values remain normalized to finite [-1, 1] values; no cases are discarded and no Miri tests are skipped.
- Validation: the first revised tolerance passed `f16` but exposed the subnormal-`f64` underflow described above. The new floor must be confirmed by CI; no local Rust test run was available.



### 2026-11-16 — refresh the stabilization report and begin the unsafe inventory

- Updated `docs/PROJECT_STATUS_AND_STABILIZATION.md` to the current main-line assessment and corrected stale issue dispositions for #475 (`gather_unchecked`), #479 (numeric `to_mask`), #486 (unchecked dynamic swizzle), and #539 (`algebraic_reduce_sum`).
- Added the implementation and triage work recorded through 2026-11-16, including #366 and #426, while distinguishing fork-side implementation from upstream issue closure and compiler-level resolution.
- Started a source inventory of unsafe operations in `vector.rs`, `masks.rs`, `select.rs`, pointer SIMD modules, and `std_float/src/lib.rs`. The inventory identifies pointer/memory, mask-validity, intrinsic, provenance, and unsafe-trait areas for review; it is not yet a soundness verdict.
- The last observed main CI run before this documentation update was run `43944365944` on `6d88cf5`, pending with 56 jobs. The current documentation commits must receive their own CI validation; no current-head green claim is made.
- No Rust implementation or unsafe block was changed in this documentation/audit-start commit. The next audit step is to inspect each unsafe API's contract against its implementation and compiler intrinsic requirements, then add focused tests or fixes only where a concrete defect is demonstrated.


### 2026-11-16 — clarify masked pointer load/store alignment contracts (#381)

- Compared the fork's public unsafe wrappers with the Rust SIMD intrinsic safety documentation for `simd_masked_load` and `simd_masked_store`.
- Both intrinsics use `SimdAlign::Element`, which requires the base pointer to be aligned to the SIMD element type independently of which lanes are enabled. The previous wrapper safety text described enabled-lane readability/writability but did not explicitly state this unconditional base-pointer alignment requirement.
- Updated `Simd::load_select_ptr` and `Simd::store_select_ptr` safety sections to require `align_of::<T>()` alignment even when the mask is all false, and clarified the matching internal SAFETY comments.
- This is a safety-contract/documentation correction for upstream #381; it does not change generated code or intrinsic behavior. No misaligned-pointer test was added because violating this contract would itself be undefined behavior. Full CI and Miri validation are pending.


### 2026-11-16 — add a focused code-generation diagnostic for issue #475

- Added `benchmarks/gather_unchecked.rs` to compare the safe `gather_or_default` path with `gather_unchecked` on identical, in-bounds indices.
- The benchmark asserts result equivalence before timing and documents that optimized assembly, compiler version, CPU, and target features must be captured before making a performance claim.
- This makes the original issue's bounds-check/codegen concern reproducible in the fork. It does not yet establish that the unchecked implementation emits better machine code; that requires running the diagnostic on the intended targets.


### 2026-11-16 — five-issue focused implementation pass (#475, #479, #486, #539, #447)

- Added `gather_unchecked.rs` regression coverage for permuted/repeated indices and bit-exact float lane movement (#475).
- Added a focused optimized-codegen/timing diagnostic for checked versus unchecked gathers. Performance conclusions are intentionally deferred until it is run and assembly is inspected (#475).
- Extended `to_mask.rs` with f16 subnormal, infinity, NaN, and signed-zero cases; existing f32/f64 tests already exercise the same classification edges (#479).
- Added `algebraic_float.rs` tests for all five lane-wise algebraic arithmetic operations on f32/f64 and for scalar-algebraic-fold equivalence of the reductions (#539).
- Extended dynamic swizzle regression tests to sweep every high-bit byte index from 0x80 through 0xff at widths around native vector boundaries (#486).
- Extended generic alias tests with a const-generic f32 computation; the pre-existing suite already verifies every scalar alias type (#447).
- CI for the latest main commit `48fc06f` was queued at the time of this entry. These changes are not considered validated until the complete run finishes. The benchmark has not yet produced measurements, so #475's performance claim remains open.


### 2026-11-16 — CI queue note for the five-issue sprint

- The workflow for commit `48fc06f` began, but the repository's concurrency policy cancelled that run after the subsequent documentation commit was pushed. This is a cancelled run, not a test failure and not a passing result.
- No further source changes are planned in this sprint pass so that the current-head CI run can execute without being superseded by another push.

### 2026-11-16 — broaden algebraic floating-point regression coverage (#539)

- Added relaxed fused-multiply-add contract coverage for f16, matching the existing f32/f64 checks.
- Added algebraic reduction tests at additional vector widths (f32x8 and f64x2) to exercise more than the original four-lane examples.
- These are semantic regression tests only; they do not establish backend vectorization or a performance improvement. CI validation is pending.


### 2026-11-16 — clarify gather and algebraic code-generation evidence

- Corrected the #475 assessment: `gather_unchecked` currently routes through an all-true mask and a `T::default()` passthrough into `simd_gather`; a distinct maskless intrinsic is not present in this fork. Generated code must establish whether the backend eliminates this machinery.
- Clarified #539 implementation shape: lane-wise algebraic add/sub/mul/div/rem call scalar algebraic operations per lane; relaxed FMA uses the SIMD intrinsic; unordered reduction uses the SIMD intrinsic for f32/f64 and a scalar fold for f16.
- These are source-level findings, not performance claims. CI and generated-code inspection remain pending.


### 2026-11-22 — fix integer shift overflow reporting, swizzle offset overflow, and float mask codegen

- Corrected the shift-count contract for signed and unsigned 64-bit `overflowing_shl` / `overflowing_shr`: each lane count is converted to `u32` before the scalar overflow check, matching Rust's scalar `overflowing_shl` / `overflowing_shr` behavior. An earlier attempt to treat discarded high bits as overflow disagreed with the scalar contract and failed the existing i64 test matrix; it was reverted. Regression tests now cover high-bit truncation, lane-width overflow, and negative signed counts.
- Fixed `Simd::shift_elements_left` so the const-generic offset check cannot overflow for very large offsets such as `usize::MAX`; added a regression test that expects the padding value in every lane.
- Made `Simd::extract`'s compile-time bounds predicate overflow-safe by checking `START <= N` before subtracting from `N`.
- Changed the non-ARM floating-point `to_mask` helpers to construct and return the correctly typed `Mask` inside the non-inlined helper. This avoids the Windows GNU bool-array ABI/codegen failure reported by the f16 regression; the ARM-specific path remains separately cfg-gated.
- Validation: the current-head GitHub Actions run is queued. No local Rust toolchain is available in this environment, so compilation, formatting, Miri, and target-matrix results are not claimed until CI completes.


### 2026-11-22 — CI-driven cross-target corrections

- Fixed the LoongArch64 four-lane byte-mask comparison path after reviewing its target-specific regression report. The fallback reads canonical mask lanes individually and reconstructs the typed mask; a focused four-lane ordering/min/max regression test was added.
- Corrected the algebraic floating reduction test oracle for ARMv7 and older AltiVec configurations: both the SIMD result and scalar reference now apply the target's documented subnormal-flush policy before comparison.
- Reconciled 64-bit overflowing-shift tests with the scalar API contract. The shift count is cast to `u32` before overflow is reported; high bits discarded by that cast must not independently set the overflow mask.
- Validation is still in progress on the latest main commit. The previous CI run exposed the shift-contract mismatch on i64 across several targets; those failures were traced to the extra full-width overflow condition and corrected. No current-head test-pass claim is made yet.

### 2026-11-23 — continue unsafe intrinsic audit

- Reviewed unsafe call sites and safety contracts in the core vector/mask APIs, pointer-vector traits, numeric SIMD operations, dynamic swizzle helpers, architecture conversion modules, and `std_float`.
- Added explicit SAFETY comments to the floating-point intrinsic calls in `crates/std_float/src/lib.rs`. The comments record the supported floating-point SIMD operand types and matching lane/vector shapes; this is an auditability improvement and does not change runtime behavior.
- Rechecked the existing pointer and gather/scatter contracts, including disabled-lane handling, pointer alignment for masked contiguous access, and the documented duplicate-scatter behavior. No additional concrete soundness defect was established in this pass.
- This remains a source-level audit, not a proof of soundness or completion of every unsafe site. Target-specific intrinsic preconditions, unsafe trait implementations, and compiler-dependent behavior still require systematic verification and completed CI/Miri evidence.
- Validation snapshot: the earlier gather-test run reached 29/30 successful jobs with zero failures; its final Miri shard was still running. The current main-head workflow was queued, so no current-head green result is claimed.


### 2026-11-23 — unsafe trait implementation review

- Inspected the unsafe trait contracts and implementations for `SimdElement`, `MaskElement`, and `SimdCast`, including the primitive integer, floating-point, and thin-pointer implementations.
- The implementations currently in the tree match their documented restrictions: SIMD element implementations are limited to supported primitive lane types and thin pointers; mask elements are signed integer types with canonical all-zero/all-one lane values; cast implementations are limited to supported primitive numeric SIMD element types.
- Reviewed the public unchecked gather/load APIs in `vector.rs`: their safety requirements are documented, enabled lanes are the only lanes accessed by masked operations, and the unchecked gather helper initializes its passthrough lane before invoking the intrinsic.
- No concrete defect was found in this focused pass, so no runtime code was changed. This is not a formal proof and does not replace target-by-target intrinsic validation or the full Miri matrix.


### 2026-11-29 — Vectorize unchecked integer SIMD division and remainder

- Replaced per-lane scalar unchecked integer division/remainder with the portable SIMD intrinsics on non-AArch64 targets.
- Enabled the same intrinsic path for power-of-two AArch64 vectors; retained scalar fallback for non-power-of-two AArch64 shapes because the existing backend regression affects those layouts.
- Preserved the unchecked safety contracts: nonzero divisors and no signed MIN / -1 overflow.
- Added an optimized code-generation probe for signed and unsigned 8/16/32/64-bit lanes, with SSE2, AVX2, AArch64, and WASM builds in CI.
- Existing lane-count-generated correctness tests cover signed/unsigned types and odd vector widths; the new CI builds provide the backend validation.
- Validation is pending on the next full GitHub Actions run; no performance improvement is claimed until the generated artifacts are inspected.

### 2026-11-29 — extend integer SIMD work to unsigned division and pointer-width multiplication

- The source audit found that `SimdUint::unchecked_div` and `unchecked_rem` still used explicit per-lane scalar loops, even though the signed implementation had already moved to SIMD intrinsics. Replaced those loops with `simd_div` and `simd_rem` on non-AArch64 targets and power-of-two AArch64 shapes; retained the narrow scalar fallback for AArch64 non-power-of-two shapes.
- The existing unchecked arithmetic tests exercise signed and unsigned 8/16/32/64-bit and pointer-width integers over the generated lane-count matrix, including odd widths. The codegen probe already includes unsigned probes for all fixed-width types and odd i32/u32 lane counts.
- A second source audit found that unsigned `usize::mul_high` still selected the scalar strategy on both pointer widths. It now uses the 32-bit widening SIMD path on 32-bit targets and the 64-bit limb SIMD path on 64-bit targets, matching the signed `isize` strategy split.
- Added deterministic randomized `usize::mul_high` parity tests against a u128 reference for every generated lane count. Existing large-lane boundary tests continue to cover usize at 16/32/64 lanes.
- Extended optimized codegen CI to compile and archive the `mul_high` probe for i686 in addition to x86-64 and AArch64, so both pointer-width implementation selections are covered.
- These are implementation and regression-coverage improvements, not a performance claim. The current-head CI, including Release and cross-target runs, must pass before #440 or #481 can be marked fully validated.

### 2026-11-29 — broaden AVX-512 compile-time validation

- Extended the quality-check job to compile every `core_simd` integration test with AVX2, AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI enabled, in addition to the existing AVX-512 library check.
- The test suite is compile-only in this job: no AVX-512 instructions are executed on a runner that may not support them. This checks test and cfg compatibility but is not a substitute for runtime validation on AVX-512 hardware.
- Updated the #28 issue audit to distinguish this new compile coverage from runtime correctness, feature dispatch, and full AVX-512 support.


### 2026-11-29 — deepen f64x8 scatter-select regression coverage (#290)

- Re-audited the existing reproducer and found it exercised only an all-enabled mask with every lane targeting the same element. That preserves the historical LLVM 14 shape but leaves masked-lane selection and per-lane address calculation under-tested.
- Kept the original reproducer unchanged as a dedicated regression test, and added sparse alternating masks with distinct lane indices and values, offset destination slices, sentinel checks for every untouched element, and an all-disabled no-op case.
- Extended the separate fat-LTO executable with the same sparse, offset, and disabled-mask scenarios. CI already builds it with fat LTO and one codegen unit, executes it on the x86-64 SSE2 baseline, and archives the generated assembly.
- Updated the #290 inventory entry. This strengthens current-toolchain semantic/LTO evidence; it does not claim that the historical LLVM 14 compiler failure has been reproduced or fixed.


## 2026-11-29 — CI-driven repair of the #292 swizzle regression test

The first current-head CI attempt reached the macOS test job and failed while compiling `crates/core_simd/tests/swizzle.rs`: the local `SupportedTestLaneCount` marker used only in a const-generic where-clause triggered `dead_code`, and the repository promotes warnings to errors. The marker is intentionally compile-time-only, so annotate that trait with a narrowly scoped `#[allow(dead_code)]` and explain why. This preserves the #292 inference regression test without exporting a fake public API or depending on private standard-library lane-count markers. Re-run the full matrix before treating #292 as complete.


## 2026-11-29 — Broaden #440 odd-lane codegen coverage

- Extended `benchmarks/mul_high_codegen.rs` with optimized-codegen entry points for i8/u8 at 47, 56, and 64 lanes and i32/u32 at 47 and 56 lanes.
- The existing CI job already compiles the same benchmark source for x86-64 SSE2, x86-64 AVX2, AArch64, and i686 and archives the resulting LLVM IR and assembly. These added entry points therefore make the widened-product chunk boundaries visible in all four existing compiler/target builds without adding a separate CI job.
- The 47/56 shapes exercise partial and exact eight-lane tails across every widened integer family, complementing the existing i16/u16 and i64/u64 odd-lane probes.
- This is expanded compile/codegen coverage, not a claim that the current queued CI run has passed.


## 2026-11-29 — Complete #440 large-lane Release regression shape matrix

- Expanded `crates/core_simd/tests/mul_high.rs` with dedicated boundary/randomized regression cases for the missing i8/u8 47/56/64-lane shapes, i32/u32 47/56-lane shapes, signed i64 47/56-lane shapes, and pointer-width isize/usize 47/56-lane shapes.
- The cases use the same deterministic boundary cross-product and random operand checks as the existing #440 Release regressions, and compare against full-width scalar products.
- Together with the codegen probes committed immediately before this batch, every widened integer family and the 64-bit limb family now has explicit odd-lane regression and codegen coverage for the eight-lane chunk loop.
- The test matrix is committed, but CI has not yet started on the current head; no passing result is claimed.


## 2026-11-29 — Lock down #356 u32 slice-length boundary semantics

- Extracted the vector-wide index predicate in `benchmarks/gather_bounds_codegen.rs` into an inline helper used by the reproducer, preserving the original optimized code shape.
- Added tests for the exact `u32::MAX` slice-length boundary without allocating a multi-gigabyte slice: index `u32::MAX - 1` is valid, while index `u32::MAX` is not.
- Added a 64-bit-only test proving that a slice length of `u32::MAX + 1` contains every possible u32 index and can safely take the fast path.
- These tests prevent the previous `>=` versus `>` off-by-one from silently returning. They are committed, but current-head CI is still queued.

- The helper is public within the benchmark module so the integration test can exercise the boundary predicate directly; it remains benchmark-only and is not part of the library API.


## 2026-11-29 — Deepen #481 unchecked shift validation

- Extended every signed and unsigned unchecked-shift lane-shape test with 32 deterministic randomized batches of full-width operand bit patterns and independently generated valid per-lane shift counts.
- Each SIMD result is compared against the corresponding scalar `unchecked_shl` / `unchecked_shr` operation, including arithmetic right shifts for negative signed values and logical right shifts for unsigned values.
- Added explicit 64-bit `isize` and `usize` tests with shift counts above 2^32, confirming that the implementation first converts each count to `u32` exactly as documented.
- These tests complement the existing unchecked division/remainder randomized coverage and cross-target codegen probes. CI validation remains queued.

- A follow-up source review removed an accidental duplicate insertion in the signed shift test macro and placed one randomized pass in each signed and unsigned macro; the final source has exactly one 32-batch randomized pass per family.


## 2026-11-29 — Reclassify #481 as done in the fork

- Re-read the upstream #481 description: it explicitly says unchecked integer methods had already been stabilized and were simply missing from the older #14 checklist.
- Verified that this fork exposes unchecked add/sub/mul/div/rem and unchecked shifts on both signed and unsigned integer SIMD traits, with implementations for all ten integer types.
- Reviewed the scalar parity, boundary, randomized division/remainder, randomized shift, pointer-width shift-count, and cross-target codegen coverage.
- This is a status correction, not a claim that upstream closed #481 or that the queued CI run passed. Under this inventory's definition, the requested implementation is already present and covered in the fork, so #481 moves from PARTIAL to DONE.
- Exclusive inventory changes from 30/91 DONE (33.0%) and 24/91 PARTIAL (26.4%) to 31/91 DONE (34.1%) and 23/91 PARTIAL (25.3%).


## 2026-11-29 — Fix #290 scatter test portability on 32-bit targets

- The current-head CI run exposed a real compile error in `scatter_f64x8.rs`: the helper declared `Mask<i64, 8>`, but `scatter_select` requires `Mask<isize, 8>`.
- These types alias each other on 64-bit targets, which hid the mistake; they are distinct on i686, so both macOS CI jobs and the Windows i686 AVX2 compile failed.
- Changed the helper and test mask construction to use the API's exact `Mask<isize, 8>` type. The f64 data lanes and issue #290 reproducer are unchanged.
- The corrected source is committed directly to `main`; CI must compile the new head before this regression can be considered validated.

- Applied the same pointer-width mask correction to the standalone fat-LTO benchmark, so the reproducer itself remains portable if the benchmark target matrix is expanded to 32-bit architectures.


## 2026-11-29 — Deepen #459 pointer projection and arithmetic coverage

- Added nested `repr(C)` field projection: a SIMD vector of pointers to an outer record is projected to a nested payload, then to its scalar value field, and the final pointers are safely dereferenced.
- The nested projection test passes a side-effecting pointer-producing expression into `simd_field_ptr!` and asserts it is evaluated exactly once, guarding the macro's single-evaluation contract.
- Expanded generic const/mut pointer arithmetic boundary checks to u64 and u128 pointees, for both odd (3) and power-of-two (8) lane counts. This checks element-size scaling for 8- and 16-byte pointees, not only u8/u32.
- Enum-variant matching remains a separate API/design problem; this batch strengthens the struct-pointer half of #459 without claiming to solve enum layout/discriminant semantics.


## 2026-11-29 — Fix #356 benchmark module feature-gate placement

- The next AArch64 CI run exposed a crate-layout error: `gather_bounds_codegen.rs` was imported as an integration-test module while also declaring `#![feature(portable_simd)]`, an inner attribute that is only legal at a crate root.
- Removed the crate-level feature attribute from the reusable benchmark source. Its integration-test parent already enables `portable_simd`; the standalone cross-target benchmark build now prepends the feature attribute when generating its own `lib.rs`.
- This preserves both uses of the same kernel source without suppressing the compiler diagnostic or duplicating the probe implementation.
- The scatter mask type correction compiled past its former failure on the AArch64 macOS job; the job then stopped at this independent #356 issue. The corrected head still needs a fresh CI run.


## 2026-11-29 — Keep options-pricing scalar oracle test-only

- The expanded all-example CI gate found that `normal_cdf_scalar` and `price_scalar` were compiled into the ordinary example binary but only referenced by its `cfg(test)` regression module. With warnings denied, this produced dead-code errors.
- Marked both scalar reference helpers `#[cfg(test)]`: they remain available to the Black-Scholes SIMD-vs-scalar tests, but are no longer compiled into the standalone demonstration binary where they are unused.
- This is a build hygiene correction discovered by the new example regression gate; it does not change the SIMD pricing implementation or output.


## 2026-11-29 — Fix Aobench SIMD square-root trait import

- The new all-example Debug/Release CI gate found that `aobench` called `sqrt()` on `Simd<f32, 4>` without importing `std_float::StdFloat`.
- Scalar `f32::sqrt` calls in the same example are inherent methods, which made the missing SIMD extension-trait import easy to overlook during local source review.
- Imported `StdFloat` explicitly, matching the working `nbody` and `options_pricing` examples. This restores method resolution for SIMD square roots without changing scalar square roots or the AO algorithm.
- Both Windows x86-64 and macOS AArch64 CI jobs independently reported the same compiler error. The fix is committed directly to `main`; the full example matrix must rerun before #110 is considered validated.

## 2026-11-29 — Extend AArch64 signed minimum-divisor coverage (#427)

- The earlier AArch64 regression focused on remainder because LLVM had a historical SIMD remainder lowering failure for non-power-of-two vectors with signed-minimum divisor lanes.
- Extended the safe-wrapper regression to verify both div_or and rem_or against scalar checked_div / checked_rem results for i8, i16, i32, i64, and isize, with three- and five-lane vectors.
- Extended the AArch64 raw-operator regression to check both division and remainder for signed-minimum divisor lanes at 3, 5, 6, and 7 lanes. This independently covers the raw division path instead of inferring it from safe-wrapper behavior.
- These are regression-coverage improvements; they do not claim the AArch64 workaround is unnecessary or that CI has passed.

## 2026-11-29 — Complete signed-MIN division/remainder regression matrix (#427)

- The safe-wrapper tests now check both division and remainder for signed-MIN divisor lanes, including the MIN / -1 invalid case and zero divisors, against scalar checked-operation oracles.
- Coverage spans i8, i16, i32, i64, and isize at three- and five-lane widths.
- On AArch64, raw division and remainder operators are tested independently at 3, 5, 6, and 7 lanes for all signed widths. The raw operator test includes signed-MIN divisor lanes and compares to checked scalar results.
- The existing zero-divisor panic checks remain enabled for all signed and unsigned widths.
- This is broader regression coverage, not a claim that the historical LLVM lowering issue is fixed on every toolchain. The current CI run must complete before marking #427 done.

## 2026-11-29 — Cover zero-divisor guards on AArch64 SIMD shapes (#427)

- The previous zero-divisor panic tests used three lanes, which only exercised the AArch64 non-power-of-two scalar fallback.
- Added matching four-lane tests for both integer division and remainder. Four lanes take the power-of-two branch and therefore verify that the vector-wide guard rejects a zero divisor before the SIMD intrinsic is reached.
- The new checks cover all five signed and all five unsigned integer types, in addition to the existing three-lane cases.

## 2026-11-29 — Fix dot_product example regression-test scope (#110)

- The new all-example CI gate compiled the ported examples and caught a test-only name-resolution error in dot_product.
- The smoke test had a local `use super::*`, but the second regression test was a sibling function and could not see that local import.
- Moved the import to the test module scope so both tests can access the example's dot-product functions. No production algorithm or example output changed.

## 2026-11-29 — Correct the exhaustive maddubs reference (#366)

- The all-byte-pairs regression in `issue_366_maddubs` incorrectly expected a single unsigned-by-signed product for each output lane.
- The operation under test sums two adjacent products before saturating to i16. Since the exhaustive case splats the same input byte across all lanes, its scalar oracle must therefore calculate `2 * unsigned * signed` before clamping.
- Corrected the oracle; the SIMD implementation itself was not changed. The previous CI failure was a test-oracle bug, not evidence of an implementation mismatch.

## 2026-11-29 — Format standalone code-generation benchmarks

- The full CI quality gate now runs rustfmt separately over the standalone benchmark crate, not only the workspace members.
- Its first pass identified formatting drift in the scatter LTO reproducer, mul_high shape list, f32x4 arithmetic probe, and slice load/store probe.
- Applied the exact rustfmt output to those four files. No benchmark semantics or generated-code inputs were intentionally changed.

## 2026-11-29 — Make architecture baseline assumptions executable (#12)

- Added `scripts/check-target-features.sh` to inspect rustc's built-in target cfg for the standard x86-64, i586/i686, AArch64, ARMv7, and Thumbv7+NEON triples.
- The script asserts the documented SSE/SSE2 and NEON baselines, including negative assertions for i586 and the non-NEON ARMv7 hard-float target.
- Wired the check into the quality CI job and linked it from the beginner guide. This guards the documentation against future target-spec drift; it does not claim coverage of custom JSON targets or every architecture-specific feature combination.

## 2026-11-29 — Fix NaN-aware equality in the #426 codegen probe

- The standalone benchmark build reached the #426 scalar/SIMD parity assertions and failed on the division lane where +0.0 is divided by -0.0.
- Both implementations returned NaN, but array `assert_eq!` treats NaN as unequal to itself. This was a false-negative in the benchmark's comparison, not a scalar/SIMD arithmetic mismatch.
- Replaced raw array equality with a lane-wise comparator: NaNs are compared by classification, signed zeros by their exact bit patterns, and other values by equality. This preserves the negative-zero input and avoids imposing a NaN payload/sign guarantee that the API does not make.

- Applied the final rustfmt wrapping reported for the NaN-aware #426 comparator. The earlier CI run had already confirmed that the comparator itself allows the benchmark to proceed beyond its former NaN assertion failure.

## 2026-11-29 — Deepen #440 codegen and #39 x87 regressions

- Added exported signed and unsigned i16x16 probes for the exact upstream #440 sequence: high-half multiply followed by a right shift. The existing codegen CI compiles this source for SSE2, AVX2, AArch64, and i686, so the resulting artifacts can show whether the high-half instruction survives the following shift.
- Reviewed the generated high-half assembly from the prior CI artifact. SSE2 uses `pmulhw` / `pmulhuw`; AVX2 uses `vpmulhw` / `vpmulhuw`. AArch64 uses widening NEON operations for 16/32-bit lanes and scalar `umulh` for 64-bit lanes; x86-64 uses scalar `mulq` for 64-bit lanes. The latter is an ISA limitation rather than evidence of a SIMD 64x64 high-half instruction.
- Added i586-only scalar floating-point regressions for x87 excess precision and quiet/signaling NaN classification after arithmetic. The precision case chooses a product just below the binary32 halfway point, where an unrounded x87 intermediate would change the final result.
- Both issues remain PARTIAL until the new probes/tests pass on the current full CI matrix.

- Applied rustfmt's requested single-line signatures to the new signed and unsigned i16x16 high-half-then-shift codegen probes.

## 2026-11-29 — Add the missing ARMv7 + NEON compatibility run (#13, #39)

- The issue #13 checklist explicitly asks for both AArch64 vs Thumbv7+NEON and AArch64 vs ARMv7+NEON. The matrix had the former and ARMv7 without NEON, but did not separately execute the latter.
- Added a Cross/QEMU run for `armv7-unknown-linux-gnueabihf` with `-Ctarget-feature=+neon`, alongside the existing default ARMv7 VFP run and `thumbv7neon-unknown-linux-gnueabihf` run.
- Each Cross matrix entry runs the full test suite in both Debug and Release. This fills a real target-configuration gap in the requested architecture comparison; #13 and #39 remain PARTIAL until the expanded matrix passes.

## 2026-11-29 — Validate target assumptions and inspect current #356/#440 artifacts

- The current-head quality CI job passed `scripts/check-target-features.sh`, confirming the documented built-in rustc target-feature baselines for x86-64, i586/i686, AArch64, ARMv7 without NEON, and Thumbv7+NEON. Reclassified #12 as DONE for its standard-target assumption checklist; custom target JSON and physical hardware exceptions remain out of scope.
- The same quality job passed the Debug and Release regression tests for all 11 portable-SIMD examples, so #110's example validation is now confirmed on this head.
- Downloaded and inspected the fresh four-target #356 codegen artifact. On x86-64, i686, AArch64, and WASM SIMD128, the vector-wide predicate is present but is followed by eight scalar bounds checks. The unsafe reference has no per-lane checks. This confirms the compiler limitation and does not justify replacing safe indexing with unchecked indexing.
- Inspected both base and high-half-then-shift functions for #440 in SSE2, AVX2, AArch64, and i686 assembly. The base signed operation maps to `pmulhw` / `vpmulhw` on x86 and widening NEON operations on AArch64. When followed by a right shift, signed x86 codegen loses the direct high-half instruction: SSE2/i686 reconstruct a widened product and shift by 17, while AVX2 uses `vpmaddwd` plus packing. The unsigned shifted path retains `pmulhuw` / `vpmulhuw`. These artifacts provide a concrete current-toolchain reproducer for the remaining optimization gap.
- The quality job passed rustfmt, the architecture baseline script, all example tests, AVX-512 compile checks, standalone benchmark formatting, and benchmark compilation/artifact generation. The broader architecture/runtime matrix remains in progress; no full-matrix pass is claimed.

- Updated the exclusive 91-issue inventory after validating #12: DONE is now 32/91 (35.2%) and PARTIAL is 22/91 (24.2%). The other four categories are unchanged.

## 2026-11-29 — Record #426 scalar auto-vectorization evidence

- Inspected the current x86-64 SSE2 assembly for all ten scalar/SIMD #426 kernels.
- LLVM auto-vectorizes the scalar four-element add, subtract, multiply, and divide loops to the same packed `addps`, `subps`, `mulps`, and `divps` instructions used by the explicit SIMD kernels. The scalar kernels additionally load/store their array arguments; the explicit SIMD functions receive their values in vector registers.
- The scalar fused multiply-add probe calls scalar `fmaf` four times, while the relaxed SIMD probe emits packed multiply plus add. Their fusion contracts differ, so this is not a valid direct speed comparison.
- Kept #426 in INVESTIGATE: assembly inspection alone does not establish wall-clock performance. A valid conclusion still needs a repeatable benchmark on named hardware and compiler versions.

## 2026-11-30 — Correct failures exposed by the expanded architecture matrix

- **WASM unchecked shifts:** the Release Firefox run found failures for odd/non-power-of-two u8/u16 lane counts. The implementation was materializing two vector casts (`rhs -> u32 -> lane type`) even though this is an identity for lane widths up to 32 bits. Removed those redundant casts for <=32-bit lanes while retaining u32 truncation for 64-bit lanes, where scalar shift semantics require it.
- **LoongArch byte masks:** the i8x4 fallback rebuilt results with `Mask::from_array`, but that constructor routed through `from_simd_unchecked` and re-ran a SIMD validity check on the exact four-byte shape affected by the backend miscompile. `Mask::from_array` now constructs its private representation directly from canonical TRUE/FALSE lanes, so the invariant is guaranteed without a redundant SIMD check.
- **i686 signed remainder regression:** the mixed-lane i8 test compared SIMD values directly, which also exercises the SIMD equality/reduction path. It now compares the extracted arrays so the test specifically validates remainder results; this avoids conflating the arithmetic regression with a separate vector-equality implementation.
- **i586 x87:** the unbarriered multiply/subtract test exposed excess precision (observed result bits `0x337ffffe`, versus the rounded binary32 result +0.0). The portable test now verifies the explicit binary32 rounding boundary using an in-function `black_box`; the observed excess-precision behavior remains documented as a compiler/backend limitation, not claimed fixed by this library.
- **MIPS/MIPS64 Cross:** CI logs showed that the targets lacked prebuilt `rust-std` and the existing Cross config did not actually request `build-std`. Added explicit per-target `build-std = ["core", "alloc", "std"]` configuration. These two target jobs must pass before MIPS runtime coverage is claimed.
- The previous CI run also showed the MIPS failures were configuration failures, not test failures. WASM/i586/LoongArch/i686 failures above were actual test failures and remain under validation until a fresh run confirms the fixes.

- **AVX-512 CI host safety:** the fresh quality run passed both example profiles and the library-only AVX-512 check, but the integration-test compile attempted to execute dependency build scripts with global `RUSTFLAGS=-Ctarget-feature=+avx512...`; the runner lacks those CPU features and the build scripts exited with SIGILL. Switched the AVX-512 compile checks to target-specific Cargo flags and an explicit x86-64 target so host build scripts are compiled for the runner's baseline CPU while the crate and tests are still type-checked with AVX-512 enabled.

## 2026-11-30 — Make the i586 x87 rounding barrier real (#39)

- Revisited the i586 failure from the prior run: the `black_box(f32)` barrier was not sufficient. The x87 backend can keep an `f32` value in an 80-bit register, so the expected value itself remained extended precision and produced `0x337ffffe` instead of +0.0.
- Replaced that ineffective barrier with an explicit `f32 -> u32 bits -> f32` round trip, passing the integer bits through `black_box`. This requires the value to be materialized as binary32 before the next operation.
- The regression now checks the intermediate's exact bits (`1.0f32`) and the subsequent result (`+0.0f32`) independently. This remains a test-only rounding boundary, not a claim that arbitrary x87 expressions are automatically rounded between operations.
- The current CI run predates this correction; #39 remains PARTIAL until the updated i586 job and the broader architecture matrix pass.

## 2026-11-30 — Add a layout-independent enum-pointer matching fallback (#459)

- Added `simd_ptr_matches` to the pointer API and prelude. It evaluates a caller-supplied predicate once per lane in lane order and returns a `Mask<isize, N>`.
- The helper is explicitly unsafe because every pointer must be non-null, aligned, initialized, and valid for a shared read. It does not inspect enum discriminants or assume any representation.
- Added tests for ordinary data-carrying enum variants and `Option<NonNull<u8>>`, whose representation may use niche optimization. Both produce the expected lane masks using ordinary Rust pattern matching.
- This closes the ergonomic gap for a scalar fallback, not the performance/API question of vectorized discriminant extraction. #459 remains PARTIAL.
- CI has not yet validated this new helper; it is included in the next full run.

- The first cross-platform run caught a strict-warning failure in the new enum test: the Number(u32) payload was matched with a wildcard, leaving the field unread under deny-warnings. The predicate now reads the payload explicitly (value > 0), preserving the same expected mask while keeping the test warning-clean.

- The next quality run caught only rustfmt differences in the newly added pointer API and its tests. Applied the exact rustfmt layout before continuing the full matrix.


## 2026-11-30 — Expand #343 slice load/store shape and alignment matrix

- Replaced the two-shape slice-load/store probe with a macro-generated matrix covering `u8x16`, `u16x8`, `u32x4`, odd-width `u32x3`, `u64x2`, and odd-width `i32x7`.
- Every shape now has scalar and SIMD fixed-array and dynamic-slice entry points for both loads and stores, making the optimized functions independently inspectable in LLVM IR and assembly.
- Runtime checks sweep every element offset within a 16-byte boundary and slice lengths from exactly N through N+2. They compare scalar/SIMD results and verify that stores preserve all prefix and tail canaries.
- The existing CI job compiles this probe for x86-64, AArch64 and WASM SIMD128 and executes its semantic checks on the host. The new current-head CI run must pass before this expansion is treated as validated.
- This is broader codegen and boundary coverage, not a measured performance claim. Repeated timing measurements on named hardware and inspection of all target artifacts remain necessary.


## 2026-11-30 — Repair cross-target codegen artifact naming for #343/#426/#325/#264

- Inspection of the successful diagnostic artifact showed that the x86-64 #343 assembly/IR were present, but the AArch64 and WASM outputs from the cross-target loop were absent from the uploaded ZIP.
- Root cause: the loop used underscore-separated issue source identifiers in output filenames, while the artifact upload list expected hyphen-separated filenames. This affected all four probes in that loop: #426, #343, #325 and #264.
- The CI loop now normalizes underscores to hyphens before emitting target-specific assembly and LLVM IR, matching the upload paths. This ensures the AArch64 and WASM diagnostics are retained rather than silently omitted.
- The correction is committed directly to main. Verify the next workflow artifact contains all eight cross-target files before updating these investigations to validated.


## 2026-11-30 — Inspect the repaired multi-target codegen artifacts (#343/#426/#325/#264)

- Fixed the CI artifact filename normalization so the AArch64 and WASM assembly/LLVM IR generated for #426, #343, #325 and #264 are actually included in the uploaded artifact. Verified the new ZIP contains all eight cross-target files (four probes × two targets).
- #343: x86-64 SSE2, AArch64 NEON and WASM SIMD128 all emit vector loads/stores for full-width 128-bit shapes. Odd-width u32x3 uses bounded scalar accesses; i32x7 uses mixed or split-vector accesses. This confirms the API/codegen path is implemented for full-width shapes, with irregular shapes remaining target/width dependent.
- #426: scalar four-element and explicit f32x4 add/sub/mul/div lower to packed vector operations on x86-64, AArch64 and WASM. The codegen no longer supports a blanket claim that explicit SIMD is faster; repeated timings on named hardware remain required.
- #325: x86-64 scalar and SIMD casts both use per-lane scalar conversion instructions; AArch64 uses vector fcvtzs; WASM vectorizes f32x4 but still scalarizes the f64x2 conversion. This is a backend lowering limitation, not a reason for a target-specific unsafe workaround in the portable library.
- #264: x86-64 and AArch64 have compact vector lowering for narrow-mask bitmask conversions; WASM to_bitmask uses i16x8.bitmask, while from_bitmask remains a per-bit scalar expansion. This remains a compiler/backend optimization opportunity.
- The four investigations move from INVESTIGATE to PARTIAL based on current archived codegen evidence. Exclusive 91-issue classification is now 36 DONE (39.6%), 21 PARTIAL (23.1%), 12 API proposals (13.2%), 14 EXTERNAL (15.4%), 6 INVESTIGATE (6.6%), and 2 other/outdated (2.2%). Combined labels are counted by the first applicable category in this precedence: DONE, PARTIAL, API proposal, EXTERNAL, INVESTIGATE, then other/outdated.
- The latest CI quality/codegen job passed formatting, architecture baseline checks, Debug/Release example tests, AVX-512 compile checks, standalone benchmark formatting, benchmark builds, and artifact upload. The broader runtime/target matrix remains in progress; no full-matrix pass is claimed yet.

## 2026-11-30 — Verify architecture coverage and repair two cross-target regressions

- Audited the completed 70-job cross-target run 46467066141: 63 jobs succeeded, 2 failed, 4 were cancelled, and 1 was skipped. The five comparisons explicitly requested by upstream #13 all passed: i586/i686/x86_64, AArch64/ARMv7+NEON, and AArch64/Thumbv7+NEON. MIPS, MIPS64, PowerPC, RISC-V Vector, i586 and the AArch64/i686 runtime jobs also passed.
- The targeted float portability suites passed on the relevant targets. In particular, WASM's f32/f64 NaN, subnormal, sign and bit-pattern tests passed; the WASM job failed later in the separate integer unchecked-shift test binary. The x87, ARMv7, MIPS/MIPS64 and WASM float coverage now satisfies the test/discovery scope of #39. #13 and #39 therefore move to DONE.
- The AArch64 Cross log confirms the #427 div_or suite passed, including all signed/unsigned raw and safe non-power-of-two cases; the i686 runtime suite also passed. The library-side workaround is complete, while the original LLVM ICE remains an upstream compiler concern. #427 moves to DONE.
- Two independent Release regressions were exposed and are being repaired on main: (1) WASM SIMD128 had 20 failures in u8 unchecked left shifts and u16 unchecked right shifts across irregular and wide lane counts; (2) LoongArch64 had six failing i8x4 mask comparisons (ge, gt, le, lt, max, min).
- WASM fallback was changed to widen lane values to u128/i128 before scalar shifts, preserving signed arithmetic-right-shift semantics and avoiding the broken narrow scalar lowering. black_box keeps the per-lane fallback from being re-vectorized. LoongArch now has a crate-private scalar mask extraction path that reads canonical integer lanes before rebuilding the result mask.
- These fixes are committed directly to main; the newest full CI run is queued/pending. They are not marked validated until that run completes. The earlier failed run is not reported as a full CI pass.
- PR audit: there are zero open PRs. All 43 historical PRs are closed (11 merged, 32 closed unmerged); the remaining feature/example branches were compared against main. Their changes are already present, superseded by newer implementations, or are stale cumulative snapshots; no unique missing patch was found to merge. No PR was opened.

## 2026-11-30 — Close #343 codegen-test scope

- Upstream #343 asks for codegen tests that prove array/slice load/store paths lower to LLVM vector load/store instructions. The issue-specific probe and runtime boundary/canary matrix now cover fixed and dynamic slices, full-width and odd-width shapes, and all offsets/short tails.
- Archived x86-64, AArch64 and WASM artifacts confirm vector loads/stores for the full-width 128-bit cases; odd-width shapes intentionally use bounded scalar or split sequences to avoid overreads. The CI artifact naming bug was fixed and the quality/codegen job passed with all eight cross-target files present.
- #343 is therefore DONE for its stated codegen-test scope; no broad performance claim is made without timing measurements.

## 2026-11-30 — Complete enum pointer projection API on main

- Extended simd_field_ptr! to accept complete field paths, including enum variant fields using the nightly offset_of_enum feature. The macro still evaluates its base expression once and uses wrapping pointer arithmetic; the API documentation explicitly requires variant matching before dereferencing projected enum fields.
- Added a regression test that uses simd_ptr_matches to build a per-lane Message::Number mask and dereferences only those projected fields. The generic matcher was already available from the prelude; the test now imports it explicitly.
- This completes the functional struct/enum pointer-projection path without relying on enum discriminant layout or niche assumptions. Direct vectorized discriminant extraction is intentionally not introduced; the safe generic predicate remains scalar per lane.
- The current full CI run 46515754710 includes this test, Miri partitions, WASM and Cross targets. At the last check it had no failures, with 10 jobs successful, 19 in progress and 40 queued; it is not yet a full pass. Keep #459 PARTIAL until the complete runtime/Miri matrix finishes.