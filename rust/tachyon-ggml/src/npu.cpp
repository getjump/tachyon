#include "ggml-backend.h"
#include "ggml-hexagon.h"
#include "htp-drv.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

static void put(char * buf, size_t cap, const std::string & s) {
    if (buf == nullptr || cap == 0) {
        return;
    }
    size_t n = s.size() < cap - 1 ? s.size() : cap - 1;
    std::memcpy(buf, s.data(), n);
    buf[n] = 0;
}

extern "C" {

int32_t tg_npu_arch(void) {
    if (htpdrv_init() != AEE_SUCCESS) {
        return 0;
    }
    int arch = 0;
    return htpdrv_get_arch(CDSP_DOMAIN_ID, &arch) == 0 ? arch : 0;
}

int32_t tg_npu_register(char * err, size_t err_cap) {
    try {
        ggml_backend_reg_t reg = ggml_backend_hexagon_reg();
        if (reg == nullptr) {
            put(err, err_cap, "the Hexagon driver (libcdsprpc.so) did not load");
            return 0;
        }
        if (ggml_backend_reg_dev_count(reg) == 0) {
            put(err, err_cap, "the Hexagon NPU opened no session");
            return 0;
        }
        ggml_backend_register(reg);
        return 1;
    } catch (const std::exception & ex) {
        put(err, err_cap, ex.what());
        return 0;
    }
}

}
