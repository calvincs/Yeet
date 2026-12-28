#!/usr/bin/env bash
# Environment helper for building Yeet's Rust body (`body/`).
# Uses system packages when installed, and optionally prepends a local sysroot
# from YEET_SYSROOT (or <repo>/.sysroot) if that directory exists.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

SYSROOT="${YEET_SYSROOT:-$REPO_ROOT/.sysroot}"
if [[ -d "$SYSROOT" ]] && { [[ -n "${YEET_SYSROOT:-}" ]] || ! pkg-config --exists libpipewire-0.3 2>/dev/null; }; then
  export YEET_SYSROOT="$SYSROOT"
  export PKG_CONFIG_SYSROOT_DIR="$SYSROOT"

  for _pc_dir in \
    "$SYSROOT/usr/lib/x86_64-linux-gnu/pkgconfig" \
    "$SYSROOT/usr/lib/aarch64-linux-gnu/pkgconfig" \
    "$SYSROOT/usr/lib/pkgconfig" \
    "$SYSROOT/usr/share/pkgconfig"; do
    if [[ -d "$_pc_dir" ]]; then
      export PKG_CONFIG_PATH="$_pc_dir${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    fi
  done

  for _lib_dir in \
    "$SYSROOT/usr/lib/x86_64-linux-gnu" \
    "$SYSROOT/usr/lib/aarch64-linux-gnu" \
    "$SYSROOT/usr/lib"; do
    if [[ -d "$_lib_dir" ]]; then
      export LIBRARY_PATH="$_lib_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
      export LD_LIBRARY_PATH="$_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export RUSTFLAGS="-L native=$_lib_dir${RUSTFLAGS:+ $RUSTFLAGS}"
    fi
  done

  # Auto-discover libclang (preferring host LLVM libs where libclang.so actually exists) and clang headers
  if [[ -z "${LIBCLANG_PATH:-}" ]]; then
    for _llvm_lib in /usr/lib/llvm-*/lib "$SYSROOT"/usr/lib/llvm-*/lib; do
      if [[ -d "$_llvm_lib" ]] && compgen -G "$_llvm_lib/libclang*.so*" >/dev/null 2>&1; then
        for _so in "$_llvm_lib"/libclang*.so*; do
          if [[ -e "$_so" ]]; then
            export LIBCLANG_PATH="$_llvm_lib"
            break 2
          fi
        done
      fi
    done
    unset _so
  fi
  for _clang_inc in "$SYSROOT"/usr/lib/llvm-*/lib/clang/*/include; do
    if [[ -d "$_clang_inc" ]]; then
      export BINDGEN_EXTRA_CLANG_ARGS="-I$_clang_inc${BINDGEN_EXTRA_CLANG_ARGS:+ $BINDGEN_EXTRA_CLANG_ARGS}"
      break
    fi
  done
  for _rust_bin in "$SYSROOT"/usr/lib/rust-*/bin; do
    if [[ -d "$_rust_bin" ]]; then
      export PATH="$_rust_bin:$PATH"
      break
    fi
  done
  unset _pc_dir _lib_dir _llvm_lib _clang_inc _rust_bin
fi
