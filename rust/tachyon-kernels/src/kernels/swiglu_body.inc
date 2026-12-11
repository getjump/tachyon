    // Body of `swiglu_gate_up`, shared by both compile paths:
    //   * `swiglu_gate_up.metal` wraps it in a fixed-signature kernel compiled
    //     into `tachyon.metallib`;
    //   * `tachyon_mlx::metal_kernel` JITs it as `source` and generates the
    //     signature from the input names and dtypes.
    //
    // The shape parameters arrive as one-element `uint` arrays, so the same text
    // reads `rows[0]` in both paths (MLX passes any input with fewer than eight
    // elements in the `constant` address space).
    const uint total = rows[0] * hidden[0];
    if (thread_position_in_grid.x >= total) {
        return;
    }
    const uint row = thread_position_in_grid.x / hidden[0];
    const uint col = thread_position_in_grid.x - row * hidden[0];
    const uint base = row * (hidden[0] << 1);

    const float gate = gate_up[base + col];
    const float up = gate_up[base + hidden[0] + col];
    out[thread_position_in_grid.x] = (gate / (1.0f + exp(-gate))) * up;
