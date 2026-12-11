    // Body of the small-M tile matmul, shared by both compile paths: see
    // `swiglu_body.inc` for the one-source contract.
    //
    // `TM` is the only name this body does not declare: the metallib wrapper
    // sets it to a `constexpr` (8 or 16), while MLX injects it as the `TM`
    // integer template argument, so one source serves both M variants.
    constexpr uint TN = 32;
    constexpr uint TK = 16;
    constexpr uint TMU = static_cast<uint>(TM);

    threadgroup float xs[TMU][TK];
    const uint row0 = threadgroup_position_in_grid.y * TMU;
    const uint col = threadgroup_position_in_grid.x * TN + thread_position_in_threadgroup.x;
    float acc[TMU];
    for (uint r = 0; r < TMU; ++r) {
        acc[r] = 0.0f;
    }

    for (uint k0 = 0; k0 < kdim[0]; k0 += TK) {
        for (uint i = thread_position_in_threadgroup.x; i < TMU * TK; i += TN) {
            const uint r = i / TK;
            const uint k = i - r * TK;
            const uint gr = row0 + r;
            xs[r][k] = (gr < rows[0] && k0 + k < kdim[0])
                           ? x[gr * kdim[0] + k0 + k]
                           : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col < cols[0]) {
            for (uint k = 0; k < TK; ++k) {
                if (k0 + k >= kdim[0]) {
                    break;
                }
                const float wv = w[col * kdim[0] + k0 + k];
                for (uint r = 0; r < TMU; ++r) {
                    acc[r] += xs[r][k] * wv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (col < cols[0]) {
        for (uint r = 0; r < TMU; ++r) {
            const uint gr = row0 + r;
            if (gr < rows[0]) {
                y[gr * cols[0] + col] = acc[r];
            }
        }
    }
