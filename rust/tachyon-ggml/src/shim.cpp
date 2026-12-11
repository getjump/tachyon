#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct tg_engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_sampler * sampler = nullptr;
    llama_batch_ext * batch = nullptr;
    const std::atomic<int32_t> * abort_flag = nullptr;
    std::string device;
    std::vector<uint8_t> state;
};

static void put(char * buf, size_t cap, const std::string & s) {
    if (buf == nullptr || cap == 0) {
        return;
    }
    size_t n = s.size() < cap - 1 ? s.size() : cap - 1;
    std::memcpy(buf, s.data(), n);
    buf[n] = 0;
}

static int32_t put_all(char * buf, int32_t cap, const std::string & s) {
    if ((int32_t) s.size() + 1 > cap) {
        return -((int32_t) s.size() + 1);
    }
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = 0;
    return (int32_t) s.size();
}

static bool should_abort(void * data) {
    auto * flag = static_cast<const std::atomic<int32_t> *>(data);
    return flag != nullptr && flag->load(std::memory_order_relaxed) != 0;
}

static std::atomic<int32_t> g_log_level{GGML_LOG_LEVEL_WARN};

static void log_sink(enum ggml_log_level level, const char * text, void *) {
    if (level >= g_log_level.load() && level != GGML_LOG_LEVEL_CONT) {
        std::fputs(text, stderr);
    }
}

extern "C" {

void tg_init(int32_t verbose) {
    static std::atomic<bool> done{false};
    g_log_level = verbose ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_WARN;
    llama_log_set(log_sink, nullptr);
    if (!done.exchange(true)) {
        llama_backend_init();
    }
}

int32_t tg_devices(char * buf, int32_t cap) {
    std::string out;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * kind = "other";
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU: kind = "cpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_GPU: kind = "gpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU: kind = "igpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: kind = "accel"; break;
            default: break;
        }
        out += ggml_backend_dev_name(dev);
        out += '\t';
        out += kind;
        out += '\t';
        out += ggml_backend_dev_description(dev);
        out += '\n';
    }
    return put_all(buf, cap, out);
}

const char * tg_system_info(void) {
    return llama_print_system_info();
}

int32_t tg_probe(const char * path, char * buf, int32_t cap) {
    gguf_init_params params = {true, nullptr};
    gguf_context * g = gguf_init_from_file(path, params);
    if (g == nullptr) {
        return INT32_MIN;
    }
    auto text = [g](const char * key) {
        int64_t k = gguf_find_key(g, key);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_STRING) {
            return std::string();
        }
        return std::string(gguf_get_val_str(g, k));
    };
    std::string out = text("general.architecture") + '\t' + text("general.name") + '\t' +
                      std::to_string(gguf_get_n_tensors(g)) + '\t' + text("tokenizer.chat_template");
    gguf_free(g);
    return put_all(buf, cap, out);
}

tg_engine * tg_load(const char * path, const char * device, int32_t n_ctx, int32_t n_batch, int32_t n_threads,
                    int32_t flash_attn, char * err, size_t err_cap) {
    auto * e = new tg_engine();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = {nullptr, nullptr};
    if (device != nullptr && device[0] != 0) {
        devs[0] = ggml_backend_dev_by_name(device);
        if (devs[0] == nullptr) {
            put(err, err_cap, std::string("no compute device named ") + device);
            delete e;
            return nullptr;
        }
        e->device = device;
    }
    bool on_cpu = devs[0] == nullptr || ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_CPU;
    if (on_cpu) {
        devs[0] = nullptr;
        mp.n_gpu_layers = 0;
        mp.devices = devs;
        e->device = "CPU";
    } else {
        mp.n_gpu_layers = 999;
        mp.devices = devs;
    }
    e->model = llama_model_load_from_file(path, mp);
    if (e->model == nullptr) {
        put(err, err_cap, std::string("cannot load the model from ") + path);
        delete e;
        return nullptr;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = (uint32_t) n_batch;
    cp.n_ubatch = (uint32_t) n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = flash_attn < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO
                         : flash_attn == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                           : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    e->ctx = llama_init_from_model(e->model, cp);
    if (e->ctx == nullptr) {
        put(err, err_cap, "cannot create a context for the model");
        llama_model_free(e->model);
        delete e;
        return nullptr;
    }
    e->vocab = llama_model_get_vocab(e->model);
    e->batch = llama_batch_ext_init(e->ctx);
    llama_set_abort_callback(e->ctx, should_abort, nullptr);
    return e;
}

void tg_free(tg_engine * e) {
    if (e == nullptr) {
        return;
    }
    if (e->sampler != nullptr) {
        llama_sampler_free(e->sampler);
    }
    if (e->batch != nullptr) {
        llama_batch_ext_free(e->batch);
    }
    if (e->ctx != nullptr) {
        llama_free(e->ctx);
    }
    if (e->model != nullptr) {
        llama_model_free(e->model);
    }
    delete e;
}

void tg_set_abort(tg_engine * e, const int32_t * flag) {
    e->abort_flag = reinterpret_cast<const std::atomic<int32_t> *>(flag);
    llama_set_abort_callback(e->ctx, should_abort, (void *) e->abort_flag);
}

int32_t tg_n_ctx(const tg_engine * e) {
    return (int32_t) llama_n_ctx(e->ctx);
}

int32_t tg_n_batch(const tg_engine * e) {
    return (int32_t) llama_n_batch(e->ctx);
}

int32_t tg_info(const tg_engine * e, char * buf, int32_t cap) {
    char desc[256];
    llama_model_desc(e->model, desc, sizeof(desc));
    std::string out = std::string(desc) + '\t' + std::to_string(llama_model_size(e->model)) + '\t' +
                      std::to_string(llama_model_n_params(e->model)) + '\t' + e->device;
    return put_all(buf, cap, out);
}

int32_t tg_tokenize(const tg_engine * e, const char * text, int32_t len, int32_t add_special, int32_t parse_special,
                    int32_t * out, int32_t cap) {
    return llama_tokenize(e->vocab, text, len, out, cap, add_special != 0, parse_special != 0);
}

int32_t tg_piece(const tg_engine * e, int32_t token, char * buf, int32_t cap) {
    return llama_token_to_piece(e->vocab, token, buf, cap, 0, false);
}

int32_t tg_is_eog(const tg_engine * e, int32_t token) {
    return llama_vocab_is_eog(e->vocab, token) ? 1 : 0;
}

int32_t tg_eval(tg_engine * e, const int32_t * tokens, int32_t n, int32_t pos) {
    if (n <= 0) {
        return 0;
    }
    int32_t step = tg_n_batch(e);
    for (int32_t done = 0; done < n; done += step) {
        int32_t count = n - done < step ? n - done : step;
        llama_batch_ext_clear(e->batch);
        for (int32_t i = 0; i < count; ++i) {
            int32_t idx = llama_batch_ext_add_token(e->batch, 0, tokens[done + i]);
            llama_pos p = pos + done + i;
            llama_batch_ext_set_pos(e->batch, idx, &p);
        }
        if (done + count == n) {
            llama_batch_ext_set_output_logits(e->batch, count - 1, true);
        }
        int32_t rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

int32_t tg_copy_state(tg_engine * src, tg_engine * dst) {
    size_t n = llama_state_seq_get_size(src->ctx, 0);
    if (n == 0) {
        return -1;
    }
    std::vector<uint8_t> & buf = src->state;
    buf.resize(n);
    size_t got = llama_state_seq_get_data(src->ctx, buf.data(), n, 0);
    if (got == 0) {
        return -1;
    }
    llama_memory_clear(llama_get_memory(dst->ctx), true);
    return llama_state_seq_set_data(dst->ctx, buf.data(), got, 0) == 0 ? -2 : 0;
}

int32_t tg_warmup(tg_engine * e) {
    llama_token t = llama_vocab_bos(e->vocab);
    std::vector<llama_token> toks(8, t == LLAMA_TOKEN_NULL ? 0 : t);
    int32_t rc = tg_eval(e, toks.data(), (int32_t) toks.size(), 0);
    if (rc == 0) {
        rc = tg_eval(e, toks.data(), 1, (int32_t) toks.size());
    }
    llama_memory_clear(llama_get_memory(e->ctx), true);
    return rc;
}

int32_t tg_trim(tg_engine * e, int32_t pos) {
    llama_memory_t mem = llama_get_memory(e->ctx);
    if (pos <= 0) {
        llama_memory_clear(mem, true);
        return 1;
    }
    return llama_memory_seq_rm(mem, 0, pos, -1) ? 1 : 0;
}

void tg_sampler(tg_engine * e, float temp, float top_p, int32_t top_k, float min_p, uint32_t seed) {
    if (e->sampler != nullptr) {
        llama_sampler_free(e->sampler);
    }
    e->sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp <= 0.0f) {
        llama_sampler_chain_add(e->sampler, llama_sampler_init_greedy());
        return;
    }
    if (top_k > 0) {
        llama_sampler_chain_add(e->sampler, llama_sampler_init_top_k(top_k));
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        llama_sampler_chain_add(e->sampler, llama_sampler_init_top_p(top_p, 1));
    }
    if (min_p > 0.0f) {
        llama_sampler_chain_add(e->sampler, llama_sampler_init_min_p(min_p, 1));
    }
    llama_sampler_chain_add(e->sampler, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(e->sampler, llama_sampler_init_dist(seed));
}

int32_t tg_sample(tg_engine * e) {
    if (e->sampler == nullptr) {
        tg_sampler(e, 0.0f, 1.0f, 0, 0.0f, 0);
    }
    return llama_sampler_sample(e->sampler, e->ctx, -1);
}

int32_t tg_template(const tg_engine * e, const char * const * roles, const char * const * contents, int32_t n,
                    int32_t add_assistant, char * buf, int32_t cap) {
    const char * tmpl = llama_model_chat_template(e->model, nullptr);
    std::vector<llama_chat_message> chat;
    chat.reserve(n);
    for (int32_t i = 0; i < n; ++i) {
        chat.push_back({roles[i], contents[i]});
    }
    return llama_chat_apply_template(tmpl, chat.data(), chat.size(), add_assistant != 0, buf, cap);
}

}
