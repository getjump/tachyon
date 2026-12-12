## What and why

<!-- What this changes and the reason. Link the issue it closes, if any. -->

## How it was checked

<!-- Commands you ran and their result. -->

## Checklist

- [ ] `cargo fmt` and no new compiler or clippy warnings.
- [ ] `cargo test --workspace` passes (or the portable subset from CONTRIBUTING.md on a machine without MLX).
- [ ] A change to the model graph, a kernel or the decode loop keeps greedy output identical (same token hash), or is opt-in and says so.
- [ ] Speed or memory numbers follow "Performance claims" in CONTRIBUTING.md.
- [ ] A new flag, environment variable, endpoint or default is documented in docs/CONFIG.md, docs/API.md, docs/RUN.md or README.md.
