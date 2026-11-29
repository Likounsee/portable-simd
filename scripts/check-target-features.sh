#!/usr/bin/env bash
set -euo pipefail

# Keep the architecture baseline claims in beginners-guide.md executable.
# rustc --print cfg reads the built-in target specification without requiring
# the target's standard library to be installed.

cfg_for() {
    rustc --print cfg --target "$1"
}

expect_feature() {
    local target="$1"
    local feature="$2"
    local cfg
    cfg="$(cfg_for "$target")"
    if ! grep -Fqx "target_feature=\"$feature\"" <<<"$cfg"; then
        printf 'expected %s to enable target_feature=%s\n' "$target" "$feature" >&2
        printf '%s\n' "$cfg" >&2
        exit 1
    fi
}

reject_feature() {
    local target="$1"
    local feature="$2"
    local cfg
    cfg="$(cfg_for "$target")"
    if grep -Fqx "target_feature=\"$feature\"" <<<"$cfg"; then
        printf 'expected %s not to enable target_feature=%s\n' "$target" "$feature" >&2
        printf '%s\n' "$cfg" >&2
        exit 1
    fi
}

# Standard x86-64 and i686 Linux targets have SSE/SSE2 baselines. i586 does not.
expect_feature x86_64-unknown-linux-gnu sse
expect_feature x86_64-unknown-linux-gnu sse2
expect_feature i686-unknown-linux-gnu sse
expect_feature i686-unknown-linux-gnu sse2
reject_feature i586-unknown-linux-gnu sse
reject_feature i586-unknown-linux-gnu sse2

# Standard AArch64 enables AdvSIMD/NEON. 32-bit Arm depends on the target triple.
expect_feature aarch64-unknown-linux-gnu neon
reject_feature armv7-unknown-linux-gnueabihf neon
expect_feature thumbv7neon-unknown-linux-gnueabihf neon

printf 'documented target-feature baselines match rustc target specifications\n'
