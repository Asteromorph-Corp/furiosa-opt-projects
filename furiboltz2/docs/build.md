# Building

The build produces one binary, `furiboltz`. We build on x86_64 Ubuntu 24.04, which matches the RNGD servers.

## Toolchain

- **Rust** `nightly-2026-05-01`, pinned by `rust-toolchain.toml`: `rustup toolchain install nightly-2026-05-01`.
- **furiosa-opt 0.10.0.** Every manifest pins `furiosa-opt-std = "=0.10.0"`. It can live next to other versions:
  ```sh
  cargo binstall --root "$HOME/toolchains/furiosa-opt-0.10.0" cargo-furiosa-opt@0.10.0
  export PATH="$HOME/toolchains/furiosa-opt-0.10.0/bin:$HOME/.cargo/bin:$PATH"
  ```
  Keep the 0.10.0 `bin` first on `PATH`, because `~/.cargo/bin` may hold another `cargo-furiosa-opt`.
- **System packages.** furiosa-opt 0.10.0 compiles the PE C code with `aarch64-linux-gnu-gcc`:
  ```sh
  sudo apt-get install build-essential libclang-dev gcc-aarch64-linux-gnu libc6-dev-arm64-cross
  ```

## Build

From this directory:

```sh
export RUSTFLAGS="$(cat scripts/rustflags.txt)"
cargo +nightly-2026-05-01 furiosa-opt build --release -j4 --bin furiboltz
```

The binary is `$CARGO_TARGET_DIR/release/furiboltz` (`target/release/furiboltz` by default).

- **Time and memory.** Most of a cold build is the kernel stage, where the driver compiles every kernel one after
  another. On a 16-core, 64 GiB host, an earlier revision of this tree took about 30 minutes with a 17 GiB peak.
- **Kernel crates build at `opt-level = 0`** (`Cargo.toml`). The driver compiles each `#[device]` function from MIR,
  so their x86 copy never runs, and a higher level only slows the host stage.
- **A fresh target directory downloads `libfuriosa_mapping_impl.a` (15.5 MB) from GitHub.** If the download times
  out, set `FURIOSA_MAPPING_IMPL_LOCAL_PREBUILT` to a copy from an earlier target directory.

## Checks

- `scripts/lint.sh`: clippy without and with `backend="npu"`, then `cargo furiosa-opt check`.
- `scripts/gather-hazards.sh KERNEL_DIR`: fails on a kernel whose gather reads a table its own launch wrote.
- `scripts/kernel-images.py A_DIR B_DIR`: compares the kernel images of two builds.
