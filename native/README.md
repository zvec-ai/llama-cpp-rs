# Native SDK integration on upstream 0.1.162

This upgrade starts at `utilityai/llama-cpp-rs@955aa2f72463c2535cc5ab894d5d52f27a38cde2`
(upstream `main`, inspected 2026-11-13). It uses upstream's llama.cpp v0.9.0
revision `cd959bae99ff4bed22bef2604f45241c09bbb8c8` and checked-in, portable
Rust bindings. The safe Rust API and ABI remain unchanged. Windows source builds
apply one pinned fix to decode single-file backend paths as UTF-8.

The necessary build/distribution changes are ported from
`zvec-ai/llama-cpp-rs@79305567e63ee551eb1798c0537eab87d9595a23` as separate
commits: external SDK consumption, lazy source acquisition, automatic SDK/cache
selection, and platform SDK tooling. The separate context-thread-budget branch
is not part of that production baseline and is not included.

## Upgrade state

[zvec-0.1.162-r4](https://github.com/zvec-ai/llama-cpp-rs/releases/tag/zvec-0.1.162-r4)
was published on 2026-12-01 with all eight SDK configurations and 19 assets.
[The release workflow](https://github.com/zvec-ai/llama-cpp-rs/actions/runs/46561304526)
passed all 20 jobs, including every SDK/GPU gate, anonymous asset verification
and all eight cold-cache/offline public consumer checks. The checked-in
`runtime-lock.json` is byte-identical to the public asset (SHA256
`7d7bdce5c921cff97105cbc9fc7aea259e00eb687dd32ef6ac201310f722a2b6`).
`auto` downloads a matching SDK; `prebuilt` requires one.

The rebuilt Intel SDK restores CPU + Metal with the same explicit `metal` Cargo
feature used on ARM64. Its deployment target remains macOS 14.0. Both pinned
embedding models passed CPU and Metal inference on `macos-15-intel` (macOS
15.7.9, Apple Paravirtual Common2 GPU), with cosine similarities 0.9996959922
and 0.9999325566 and 266/317 encoded Metal compute nodes. Unsupported operators
run on CPU; these checks do not claim full GPU execution. All 175 native archive
objects and the independently linked consumer were audited at macOS 14.0.
Execution on macOS 14.0 itself has not been tested.

The other seven SDKs retain byte-identical native payloads from
[zvec-0.1.162-r3](https://github.com/zvec-ai/llama-cpp-rs/releases/tag/zvec-0.1.162-r3),
including their original build provenance, CUDA architectures, platform baselines
and Windows UTF-8 backend path fix. The repackaged archives passed new CPU,
Metal and Linux/Windows CUDA 12/13 acceptance checks. Windows CUDA also passed
single-file CPU-plugin loading from an `安装 with spaces` directory.
Previously published release assets remain unchanged.

Both macOS SDKs retain r2's explicit Rust, C/C++, Objective-C and assembly
deployment targets: ARM64 14.5 and Intel 14.0. Every Mach-O archive member and
separately linked consumer passed the deployment audit. The standard `macos-15`
runner passed both models on CPU and Metal; execution on macOS 14.5 itself has
not been tested. Metal source remains embedded and is compiled on the consumer's
OS. Old 0.1.154 archives are not ABI-compatible and must not be reused.
Test fixtures remain synthetic metadata, not downloadable production artifacts.

No crates.io package is published by this SDK release.
Dispatch `native-release.yml` to validate all eight SDKs. Publishing requires
explicit `publish=true` on `codex/upstream-main-sdk-refresh` and all platform/GPU
gates to pass. Partial Linux-only runs cannot publish.

## Consumer modes

- `LLAMA_CPP_BUILD_MODE=auto` (default): select a matching checksum-pinned SDK;
  otherwise compile the exact pinned source. SDK download/checksum failures
  are errors, never implicit source fallbacks.
- `prebuilt`: require an exact target/features/native-options match.
- `source`: verify the source in `build_support/source-lock.json`; Windows
  targets additionally compile the separately pinned UTF-8 path correction.
- `external`: use `LLAMA_CPP_RUNTIME_DIR` and the explicitly pinned
  `LLAMA_CPP_RUNTIME_MANIFEST_SHA256`, without downloads or C++ compilation.

SDK manifest schema 2 checks the crate version, native revision, target,
features, linkage, payload hashes, and a fingerprint of upstream's checked-in
bindings plus the C++ wrappers. It does not copy generated Rust code into
OUT_DIR. A change to those ABI inputs requires a matching SDK rebuild.

SDK cache: `$CARGO_HOME/llama-cpp-runtimes`, overridden by
`LLAMA_CPP_RUNTIME_CACHE`. `LLAMA_CPP_RUNTIME_ARCHIVE` supplies a pinned local
archive. Source cache: `$CARGO_HOME/llama-cpp-sources`, overridden by
`LLAMA_CPP_SOURCE_CACHE`. `LLAMA_CPP_SOURCE_DIR` and
`LLAMA_CPP_SOURCE_ARCHIVE` supply a byte-identical source tree/archive.
`LLAMA_CPP_OFFLINE=1` or `CARGO_NET_OFFLINE=true` prohibits downloads.
Cache entries are verified and populated atomically under a file lock.

Windows source builds copy the verified upstream tree into their own `OUT_DIR`,
then apply `ggml-backend-load-utf8-v1` from `windows-source-patch.json`. Both file
hashes and the complete resulting tree hash are checked before compilation.
SDK manifests record the patch metadata hash and effective source tree hash;
neither the upstream revision nor the bindings fingerprint is relabeled.

The fork removes the source submodule to avoid Cargo fetching it before SDK
selection. `generate-bindings` accepts `LLAMA_CPP_SOURCE_DIR` for maintainer
regeneration. Consumer builds use upstream's already generated bindings.

## Platforms and compatibility

One matrix builds eight explicit target/variant combinations: CPU on
Linux x64/ARM64 and Windows x64/ARM64; CPU+Metal on macOS x64/ARM64; CPU+CUDA on
Linux x64 and Windows x64. Vulkan/custom features retain source-build support.
Each archive is named `llama-cpp-runtime-<release>-<target>-<cpu|metal|cuda>.tar.gz`,
with a matching `.manifest.json`. Both macOS SDKs support CPU execution and
explicit Metal offload; r4 restores Intel Metal support removed in r1–r3.
The published r4 macOS SDK deployment targets are 14.5 for ARM64 and 14.0 for
x64; r1 targeted 15.5 on ARM64. Actual macOS 14.5 execution remains unverified.
An explicit different `MACOSX_DEPLOYMENT_TARGET` selects a source build in
`auto` mode and is rejected in `prebuilt` mode.

Linux builds and runtime acceptance use glibc 2.28 environments. The ABI ceiling
is GLIBC 2.28, GLIBCXX 3.4.25 and CXXABI 1.3.11. `LLAMA_SUBPROCESS=OFF` avoids
newer glibc subprocess interfaces while keeping common inference APIs enabled.
Windows ARM64 uses clang-cl with the MSVC SDK/CRT and C++ exceptions enabled.
CUDA 13.1 is primary, with a CUDA 12.4 fallback plugin sharing the same core.
NVIDIA runtime/driver libraries are supplied by the deployment environment.

## Validation and release

The completed checks for this refresh are recorded in [VALIDATION.md](VALIDATION.md).

```sh
cargo fmt --all --check
cargo test --locked -p native-contract-tests
python3 native/runtime.py primary --target aarch64-apple-darwin --variant metal
python3 native/runtime.py package
python3 native/unpack.py --artifacts target/dist --output target/relocated/bundle
python3 native/runtime.py external --bundle target/relocated/bundle --target-dir target/external-consumer
python3 native/e2e.py --bundle target/relocated/bundle --mode metal
python3 native/e2e.py --bundle target/relocated/bundle --mode metal --model-kind embeddinggemma2 --logs target/evidence/gemma2
python3 native/audit.py --bundle target/relocated/bundle --logs target/evidence
python3 -m unittest discover -s native -p 'test_*.py' -v
```

Use Python 3.12+ and the pinned Rust toolchain. Native compilation requires
CMake, a C++ toolchain, and the selected backend tools. SDK consumers do not
need bindgen, CMake or a CUDA toolkit. SDK builds use Release native libraries
regardless of the Rust consumer's debug/release profile.

Tests cover checksum-pinned EmbeddingGemma and EmbeddingGemma 2 weights, valid
768-dimensional embeddings, actual GPU offload and CPU/GPU cosine similarity
of at least 0.999. CUDA tests check which plugin was loaded. Linux additionally
checks CPU inference without NVIDIA libraries and audits every shared library
plus a separately linked consumer on glibc 2.28.

After all platform gates pass, prepare metadata with
`python3 native/publish.py --assets <merged-artifacts> --evidence <evidence-artifacts> --prepare-only`.
The single `runtime-lock.json` uses schema 2: `targets[target][variant]` contains
features, native configuration, and archive/manifest hashes. Selection uses
Cargo's resolved features, never GPU probing or a changing remote index.

The release contains 19 assets: eight archives, eight manifests, `runtime-lock.json`,
`SHA256SUMS` (hashing the other 18 assets), and `validation-report.md`.
The publisher requires evidence for the final manifests, creates a draft,
downloads and verifies every uploaded asset, then publishes a pre-release.
It refuses to modify an existing release. After publication, CI downloads all
19 assets anonymously and validates all eight prebuilt consumers from a cold
SDK cache, then offline, with both models and platform audits. Import the exact
published index into the fork after those checks pass.

Optional `reuse_runs` accepts successful native workflow run IDs. Repackaging
verifies the GitHub artifact digest, ABI, configuration and every payload hash;
`source_commit` remains the original native build, while `packaging_commit` and
`provenance` record the repack. Final archives still undergo all validation gates.
For r3, all three Windows SDKs were rebuilt; old binaries cannot acquire the path
fix through repackaging. Non-Windows SDKs retain unchanged r2 payloads, including
its verified macOS deployment targets. Successive repacks preserve the complete
provenance chain. Windows CUDA release evidence additionally requires real CPU
inference through the single-file loader from an `安装 with spaces` directory.
For r4, Intel macOS always rebuilds with Metal enabled. The other seven SDKs may
reuse the successful r3 run; Windows reuse still verifies the UTF-8 source patch.

Metal acceptance requires actual GPU offload on both architectures, synchronized
embeddings matching the CPU reference, and logged Metal compute operators.
Unsupported operators may still run on CPU; this does not claim full GPU execution. Intel uses
`macos-15-intel`; the ARM64-only `metal_runner` override defaults to the
standard hosted `macos-15` label, which passed both models on CPU and Metal.
A repository-scoped ephemeral Apple GPU runner label may also be used.
Such runners need Python 3.12,
Git, Rust, Node and the macOS linker preinstalled, and execute the same checks.
Native build/Cargo registry caches are saved only on GitHub-hosted runners,
so a local runner never uploads its user-wide Cargo registry or host paths.

For later upstream refreshes, start at an explicitly recorded upstream SHA,
retain its bindings and safe API, replay the small build integrations, update
source/archive/tree hashes, clear incompatible SDK pins, and repeat native
validation. Avoid carrying old release evidence forward as evidence for a new ABI.
