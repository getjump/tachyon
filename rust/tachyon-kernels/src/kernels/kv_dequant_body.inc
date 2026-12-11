    // Body of `kv_dequant_8bit`, shared by both compile paths: see
    // `swiglu_body.inc` for the one-source contract.
    const uint total = rows[0] * dim[0];
    if (thread_position_in_grid.x >= total) {
        return;
    }

    const uint row = thread_position_in_grid.x / dim[0];
    const uint col = thread_position_in_grid.x - row * dim[0];
    const uint words = dim[0] >> 2;
    const uint groups = dim[0] / group_size[0];

    const uint word = packed[row * words + (col >> 2)];
    const uint code = (word >> ((col & 3u) << 3)) & 0xffu;

    const uint group = col / group_size[0];
    const float scale = scales[row * groups + group];
    const float bias = biases[row * groups + group];
    out[thread_position_in_grid.x] = float(code) * scale + bias;
