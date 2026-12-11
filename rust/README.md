# tachyon Rust workspace

The engine: a Rust host over the MLX C++/Metal core, no Python at runtime.
Build, run and test instructions are in the top-level `README.md`,
`docs/RUN.md` and `CONTRIBUTING.md`; the crate map is in
`docs/ARCHITECTURE.md`.

```bash
python3 -m venv ../.venv && ../.venv/bin/pip install mlx==0.32.5
cargo build --workspace
cargo test --workspace
```

`build.rs` links `$MLX_ROOT/lib/libmlx.dylib`, adds an rpath and compiles the
`cxx` bridge against `$MLX_ROOT/include`. Unset, `MLX_ROOT` resolves to
`.venv/lib/python3.*/site-packages/mlx` at the repo root.
