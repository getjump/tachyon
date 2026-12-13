#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

namespace {
void message(char *out, size_t cap, const char *text) {
    if (out && cap)
        std::snprintf(out, cap, "%s", text);
}
// Vulkan guarantees at least 128 push-constant bytes.
struct Params {
    uint32_t cols, rows, indexed_rows;
    uint32_t offsets[28];
};
static_assert(sizeof(Params) <= 128);

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize allocated = 0;
};
struct Slot {
    uint32_t bank, index;
};
struct Product {
    const unsigned char *weights;
    const float *x;
    float *y;
    Slot slot;
};
struct ExpertBank {
    Buffer buffer;
    uint32_t count = 0;
    size_t stride = 0;
};
struct Runtime {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipelines[95]{};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet sets[4]{};
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    Buffer buffers[5];
    std::unordered_map<uint64_t, Buffer> cache;
    VkDeviceSize cache_bytes = 0;
    std::unordered_map<uint32_t, ExpertBank> experts;
    VkDeviceSize expert_bytes = 0;
    bool poisoned = false;
    void release(Buffer &b) {
        if (b.mapped)
            vkUnmapMemory(device, b.memory);
        if (b.buffer)
            vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory)
            vkFreeMemory(device, b.memory, nullptr);
    }
    ~Runtime() {
        if (device) {
            vkDeviceWaitIdle(device);
            for (auto &entry : cache)
                release(entry.second);
            for (auto &entry : experts)
                release(entry.second.buffer);
            for (auto &b : buffers)
                release(b);
            if (fence)
                vkDestroyFence(device, fence, nullptr);
            if (command_pool)
                vkDestroyCommandPool(device, command_pool, nullptr);
            if (pool)
                vkDestroyDescriptorPool(device, pool, nullptr);
            for (auto pipeline : pipelines)
                if (pipeline)
                    vkDestroyPipeline(device, pipeline, nullptr);
            if (pipeline_layout)
                vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (layout)
                vkDestroyDescriptorSetLayout(device, layout, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
    bool grow(Buffer &b, VkDeviceSize size, VkDeviceSize budget = UINT64_MAX, bool expert = false) {
        if (b.size >= size)
            return true;
        Buffer next;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bi, nullptr, &next.buffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, next.buffer, &req);
        if (req.size > budget) {
            vkDestroyBuffer(device, next.buffer, nullptr);
            return false;
        }
        uint32_t index = memory_properties.memoryTypeCount;
        for (uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
            const auto flags = memory_properties.memoryTypes[i].propertyFlags;
            if (expert && !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                continue;
            if ((req.memoryTypeBits & (1u << i)) &&
                (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                if (index == memory_properties.memoryTypeCount)
                    index = i;
                if ((&b != &buffers[2] && &b != &buffers[3] && &b != &buffers[4]) || (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                    index = i;
                    break;
                }
            }
        }
        if (expert && index < memory_properties.memoryTypeCount) {
            const auto heap = memory_properties.memoryTypes[index].heapIndex;
            const VkDeviceSize limit = std::min<VkDeviceSize>(
                VkDeviceSize(17) << 30, memory_properties.memoryHeaps[heap].size / 4 * 3);
            if (expert_bytes + req.size > limit) {
                vkDestroyBuffer(device, next.buffer, nullptr);
                return false;
            }
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = index;
        if (index == memory_properties.memoryTypeCount ||
            vkAllocateMemory(device, &ai, nullptr, &next.memory) != VK_SUCCESS ||
            vkBindBufferMemory(device, next.buffer, next.memory, 0) != VK_SUCCESS ||
            vkMapMemory(device, next.memory, 0, VK_WHOLE_SIZE, 0, &next.mapped) != VK_SUCCESS) {
            if (next.buffer)
                vkDestroyBuffer(device, next.buffer, nullptr);
            if (next.memory)
                vkFreeMemory(device, next.memory, nullptr);
            return false;
        }
        next.size = size;
        next.allocated = req.size;
        release(b);
        b = next;
        return true;
    }
    Buffer *cached(uint64_t key, const unsigned char *data, size_t bytes) {
        const size_t size = (bytes + 3) & ~size_t(3);
        auto found = cache.find(key);
        if (found != cache.end())
            return found->second.size == size ? &found->second : nullptr;
        const auto left = (VkDeviceSize(3) << 30) - cache_bytes;
        if (cache.size() >= 1024 || size > left)
            return nullptr;
        try {
            auto it = cache.try_emplace(key).first;
            auto &buffer = it->second;
            if (!grow(buffer, size, left)) {
                cache.erase(it);
                return nullptr;
            }
            std::memcpy(buffer.mapped, data, bytes);
            if (size > bytes)
                std::memset(static_cast<char *>(buffer.mapped) + bytes, 0, size - bytes);
            cache_bytes += buffer.allocated;
            return &buffer;
        } catch (const std::bad_alloc &) {
            return nullptr;
        }
    }
    Buffer *resident_experts(const Product *jobs, size_t bytes, uint32_t count, Params &params) {
        const uint32_t id = jobs[0].slot.bank;
        auto it = experts.find(id);
        if (it == experts.end() || it->second.stride != bytes)
            return nullptr;
        auto &bank = it->second;
        for (uint32_t i = 0; i < count; ++i) {
            if (jobs[i].slot.bank != id || jobs[i].slot.index >= bank.count)
                return nullptr;
        }
        for (uint32_t i = 0; i < count; ++i)
            params.offsets[i] = uint32_t(jobs[i].slot.index * bytes);
        return &bank.buffer;
    }
};

bool init(Runtime &r, const unsigned char *spirv, size_t len, const unsigned char *shuffle, size_t shuffle_len,
          char *name, size_t name_cap) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ii.pApplicationInfo = &app;
    if (vkCreateInstance(&ii, nullptr, &r.instance) != VK_SUCCESS)
        return false;
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(r.instance, &count, nullptr) != VK_SUCCESS || !count)
        return false;
    std::vector<VkPhysicalDevice> devices(count);
    if (vkEnumeratePhysicalDevices(r.instance, &count, devices.data()) != VK_SUCCESS)
        return false;
    uint32_t family = 0;
    int best = -1;
    for (auto dev : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(dev, &p);
        if (p.apiVersion < VK_API_VERSION_1_2 || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)
            continue;
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &n, families.data());
        for (uint32_t i = 0; i < n; ++i) {
            if (!families[i].queueCount || !(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
                continue;
            int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
            if (score > best) {
                best = score;
                r.physical = dev;
                r.properties = p;
                family = i;
            }
            break;
        }
    }
    if (!r.physical)
        return false;
    vkGetPhysicalDeviceMemoryProperties(r.physical, &r.memory_properties);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    const char *control = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(r.physical, nullptr, &n, nullptr) != VK_SUCCESS)
        return false;
    std::vector<VkExtensionProperties> extensions(n);
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT full{};
    full.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
    if (vkEnumerateDeviceExtensionProperties(r.physical, nullptr, &n, extensions.data()) == VK_SUCCESS &&
        std::any_of(extensions.begin(), extensions.end(),
                    [&](const auto &e) { return !std::strcmp(e.extensionName, control); })) {
        VkPhysicalDeviceSubgroupProperties sub{};
        sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &sub;
        vkGetPhysicalDeviceProperties2(r.physical, &props);
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &full;
        vkGetPhysicalDeviceFeatures2(r.physical, &features);
        constexpr auto ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (full.computeFullSubgroups && (sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            (sub.supportedOperations & ops) == ops && (sub.subgroupSize == 32 || sub.subgroupSize == 64)) {
            full.subgroupSizeControl = VK_FALSE;
            di.enabledExtensionCount = 1;
            di.ppEnabledExtensionNames = &control;
            di.pNext = &full;
            spirv = shuffle;
            len = shuffle_len;
        }
    }
    if (vkCreateDevice(r.physical, &di, nullptr, &r.device) != VK_SUCCESS)
        return false;
    vkGetDeviceQueue(r.device, family, 0, &r.queue);
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = 3;
    li.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(r.device, &li, nullptr, &r.layout) != VK_SUCCESS)
        return false;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &r.layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(r.device, &pli, nullptr, &r.pipeline_layout) != VK_SUCCESS)
        return false;
    std::vector<uint32_t> code(len / 4);
    std::memcpy(code.data(), spirv, len);
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = len;
    si.pCode = code.data();
    VkShaderModule shader = VK_NULL_HANDLE;
    if (vkCreateShaderModule(r.device, &si, nullptr, &shader) != VK_SUCCESS)
        return false;
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    if (spirv == shuffle)
        stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
    stage.module = shader;
    stage.pName = "main";
    VkComputePipelineCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pi.stage = stage;
    pi.layout = r.pipeline_layout;
    VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
    VkResult result = VK_SUCCESS;
    for (uint32_t type : {0u, 1u, 8u, 12u, 13u, 14u, 20u, 23u, 30u, 31u, 32u, 33u, 34u,
                          64u, 65u, 72u, 76u, 77u, 78u, 84u, 87u, 94u}) {
        VkSpecializationInfo info{1, &entry, sizeof(type), &type};
        pi.stage.pSpecializationInfo = &info;
        result = vkCreateComputePipelines(r.device, VK_NULL_HANDLE, 1, &pi, nullptr, &r.pipelines[type]);
        if (result != VK_SUCCESS)
            break;
    }
    vkDestroyShaderModule(r.device, shader, nullptr);
    if (result != VK_SUCCESS)
        return false;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 4;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(r.device, &dpi, nullptr, &r.pool) != VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = r.pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &r.layout;
    for (auto &set : r.sets)
        if (vkAllocateDescriptorSets(r.device, &dai, &set) != VK_SUCCESS)
            return false;
    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    if (vkCreateCommandPool(r.device, &cpi, nullptr, &r.command_pool) != VK_SUCCESS)
        return false;
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = r.command_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(r.device, &cai, &r.command) != VK_SUCCESS)
        return false;
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(r.device, &fi, nullptr, &r.fence) != VK_SUCCESS)
        return false;
    message(name, name_cap, r.properties.deviceName);
    return true;
}
bool begin_commands(Runtime *r, char *error, size_t cap) {
    if (vkResetCommandBuffer(r->command, 0) != VK_SUCCESS) {
        message(error, cap, "Vulkan command reset failed");
        return false;
    }
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(r->command, &begin) != VK_SUCCESS) {
        message(error, cap, "Vulkan command begin failed");
        return false;
    }
    return true;
}

void record(Runtime *r, VkDescriptorSet set, Buffer &w, Buffer &x, Buffer &y, uint32_t ty,
            const Params &constants, uint32_t groups, uint32_t batch) {
    Buffer *buffers[] = {&w, &x, &y};
    VkDescriptorBufferInfo infos[3]{};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        infos[i].buffer = buffers[i]->buffer;
        infos[i].range = buffers[i]->size;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(r->device, 3, writes, 0, nullptr);
    vkCmdBindPipeline(r->command, VK_PIPELINE_BIND_POINT_COMPUTE, r->pipelines[ty]);
    vkCmdBindDescriptorSets(r->command, VK_PIPELINE_BIND_POINT_COMPUTE, r->pipeline_layout, 0, 1,
                            &set, 0, nullptr);
    vkCmdPushConstants(r->command, r->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants),
                       &constants);
    vkCmdDispatch(r->command, groups, batch, 1);
}

void compute_barrier(Runtime *r) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(r->command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

bool submit_commands(Runtime *r, char *error, size_t cap) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(r->command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &barrier, 0, nullptr, 0, nullptr);
    if (vkEndCommandBuffer(r->command) != VK_SUCCESS ||
        vkResetFences(r->device, 1, &r->fence) != VK_SUCCESS) {
        message(error, cap, "Vulkan command preparation failed");
        return false;
    }
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &r->command;
    if (vkQueueSubmit(r->queue, 1, &submit, r->fence) != VK_SUCCESS ||
        vkWaitForFences(r->device, 1, &r->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        r->poisoned = true;
        message(error, cap, "Vulkan dispatch failed");
        return false;
    }
    return true;
}

} // namespace

extern "C" void *tv_create(const unsigned char *spirv, size_t len, const unsigned char *shuffle, size_t shuffle_len,
          char *name, size_t name_cap, char *error,
                           size_t cap) {
    if (!spirv || !len || len % 4 || !shuffle || !shuffle_len || shuffle_len % 4) {
        message(error, cap, "Invalid SPIR-V");
        return nullptr;
    }
    Runtime *r = nullptr;
    try {
        r = new Runtime;
        if (init(*r, spirv, len, shuffle, shuffle_len, name, name_cap))
            return r;
    } catch (...) {
    }
    delete r;
    message(error, cap, "Vulkan initialization failed or no hardware compute GPU available");
    return nullptr;
}
extern "C" void tv_destroy(void *ctx) { delete static_cast<Runtime *>(ctx); }
extern "C" bool tv_upload_experts(void *ctx, uint32_t id, const unsigned char *const *weights, size_t bytes,
                                  uint32_t count) {
    auto &r = *static_cast<Runtime *>(ctx);
    if (!id || !count || !bytes || r.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
        bytes > (r.properties.limits.maxStorageBufferRange - 3) / count)
        return false;
    try {
        auto [it, inserted] = r.experts.try_emplace(id);
        if (!inserted)
            return false;
        auto &bank = it->second;
        const VkDeviceSize size = (bytes * count + 3) & ~size_t(3);
        if (!r.grow(bank.buffer, size, UINT64_MAX, true)) {
            r.experts.erase(it);
            return false;
        }
        r.expert_bytes += bank.buffer.allocated;
        bank.count = count;
        bank.stride = bytes;
        auto *dst = static_cast<unsigned char *>(bank.buffer.mapped);
        for (uint32_t i = 0; i < count; ++i)
            std::memcpy(dst + bytes * i, weights[i], bytes);
        if (size > bytes * count)
            std::memset(dst + bytes * count, 0, size - bytes * count);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" int tv_linear(void *ctx, const Product *jobs, size_t bytes, uint32_t count, uint32_t cols,
                         uint32_t rows, uint32_t batch, uint32_t ty, uint64_t cache_id, char *error,
                         size_t cap) {
    try {
        auto *r = static_cast<Runtime *>(ctx);
        if (!r || r->poisoned || ty > 30 || !r->pipelines[ty] || !jobs || !count ||
            count > 28 || !bytes || !cols || !rows || !batch ||
            bytes > (std::numeric_limits<uint32_t>::max() - 3) / count ||
            (count > 1 && (cache_id || count != batch)) ||
            uint64_t(cols) * batch > std::numeric_limits<size_t>::max() / sizeof(float) ||
            uint64_t(rows) * batch > std::numeric_limits<size_t>::max() / sizeof(float)) {
            message(error, cap, "Invalid linear arguments");
            return 1;
        }
        const VkDeviceSize sizes[3] = {(bytes * count + 3) & ~size_t(3), VkDeviceSize(cols) * batch * 4,
                                       VkDeviceSize(rows) * batch * 4};
        if (rows > r->properties.limits.maxComputeWorkGroupCount[0] ||
            batch > r->properties.limits.maxComputeWorkGroupCount[1]) {
            message(error, cap, "Dispatch exceeds Vulkan limits");
            return 1;
        }
        for (int i = 0; i < 3; ++i) {
            if (sizes[i] > r->properties.limits.maxStorageBufferRange) {
                message(error, cap, "Vulkan buffer exceeds limits");
                return 1;
            }
        }
        Params constants{cols, rows, count > 1, {}};
        for (uint32_t i = 0; i < count; ++i)
            constants.offsets[i] = uint32_t(bytes * i);
        Buffer *weight_buffer = nullptr;
        if (jobs[0].slot.bank)
            weight_buffer = r->resident_experts(jobs, bytes, count, constants);
        if (!weight_buffer && cache_id)
            weight_buffer = r->cached(cache_id, jobs->weights, bytes);
        if (!weight_buffer) {
            if (!r->grow(r->buffers[0], sizes[0])) {
                message(error, cap, "Vulkan weight buffer allocation failed");
                return 1;
            }
            weight_buffer = &r->buffers[0];
            auto *dst = static_cast<unsigned char *>(weight_buffer->mapped);
            for (uint32_t i = 0; i < count; ++i)
                std::memcpy(dst + bytes * i, jobs[i].weights, bytes);
            if (sizes[0] > bytes * count)
                std::memset(dst + bytes * count, 0, sizes[0] - bytes * count);
        }
        for (int i = 1; i < 3; ++i) {
            if (!r->grow(r->buffers[i], sizes[i])) {
                message(error, cap, "Vulkan buffer allocation failed");
                return 1;
            }
        }
        const size_t input_bytes = sizes[1] / count;
        for (uint32_t i = 0; i < count; ++i)
            std::memcpy(static_cast<char *>(r->buffers[1].mapped) + i * input_bytes, jobs[i].x, input_bytes);
        if (!begin_commands(r, error, cap))
            return 1;
        const bool tile = count == 1 && batch > 1;
        if (tile)
            constants.offsets[1] = batch;
        record(r, r->sets[0], *weight_buffer, r->buffers[1], r->buffers[2], tile ? ty + 64 : ty,
               constants, rows, tile ? (batch + 3) / 4 : batch);
        if (!submit_commands(r, error, cap))
            return 1;
        const size_t output_bytes = sizes[2] / count;
        for (uint32_t i = 0; i < count; ++i)
            std::memcpy(jobs[i].y, static_cast<char *>(r->buffers[2].mapped) + i * output_bytes,
                        output_bytes);
        return 0;
    } catch (...) {
        message(error, cap, "Vulkan runtime allocation failed");
        return 1;
    }
}

// Indexed by expert in routing order. Never retain pointers into host memory.
struct Route {
    Slot gate, up, down;
    float scale;
};

extern "C" int tv_moe(void *ctx, const Route *routes, uint32_t count, const float *x, float *y,
                      uint32_t width, uint32_t hidden, uint32_t gate_type, uint32_t down_type,
                      char *error, size_t cap) {
    auto *r = static_cast<Runtime *>(ctx);
    if (r->poisoned || !count || count > 14 || !hidden || hidden > 65535 || !width || width > 65535 ||
        gate_type > 30 || down_type > 30 || !r->pipelines[gate_type] || !r->pipelines[down_type])
        return -1;
    auto a = r->experts.find(routes[0].gate.bank);
    auto b = r->experts.find(routes[0].down.bank);
    if (a == r->experts.end() || b == r->experts.end())
        return -1;
    Params gate{width, hidden, 2, {}}, down{hidden, width, 1, {}}, mix{width, count, 0, {}};
    for (uint32_t i = 0; i < count; ++i) {
        const auto &e = routes[i];
        if (e.gate.bank != a->first || e.up.bank != a->first || e.down.bank != b->first ||
            e.gate.index >= a->second.count || e.up.index >= a->second.count || e.down.index >= b->second.count)
            return -1;
        gate.offsets[2*i] = uint32_t(e.gate.index * a->second.stride);
        gate.offsets[2*i+1] = uint32_t(e.up.index * a->second.stride);
        down.offsets[i] = uint32_t(e.down.index * b->second.stride);
        std::memcpy(&mix.offsets[i], &e.scale, sizeof(float));
    }
    auto &input = r->buffers[1], &out = r->buffers[2], &tmp = r->buffers[3], &mid = r->buffers[4];
    if (!r->grow(input, width * 4) || !r->grow(out, width * 4) ||
        !r->grow(tmp, count * std::max(2 * hidden, width) * 4) || !r->grow(mid, count * hidden * 4))
        return -1;
    std::memcpy(input.mapped, x, width * 4);
    if (!begin_commands(r, error, cap))
        return 1;
    record(r, r->sets[0], a->second.buffer, input, tmp, gate_type, gate, hidden, count * 2);
    compute_barrier(r);
    record(r, r->sets[1], input, tmp, mid, 31, Params{hidden, 0, 0, {}}, (hidden + 63) / 64, count);
    compute_barrier(r);
    record(r, r->sets[2], b->second.buffer, mid, tmp, down_type, down, width, count);
    compute_barrier(r);
    record(r, r->sets[3], input, tmp, out, 32, mix, (width + 63) / 64, 1);
    if (!submit_commands(r, error, cap))
        return 1;
    std::memcpy(y, out.mapped, width * 4);
    return 0;
}

struct Projection {
    const unsigned char *data;
    size_t bytes;
    uint64_t key;
    uint32_t type, rows, cols;
};

// UINT32_MAX selects independent projections sharing one input.
// A zero stream count selects the packed shared expert. Otherwise mix the
// hyper-connection streams and return the injection logits alongside the mix.
extern "C" int tv_pair(void *ctx, const Projection *a, const Projection *b, uint32_t streams,
                       const float *x, float *y, float *inject, char *error, size_t cap) {
    auto *r = static_cast<Runtime *>(ctx);
    if (r->poisoned || a->type > 30 || b->type > 30 ||
        !r->pipelines[a->type] || !r->pipelines[b->type])
        return -1;
    auto *first = r->cached(a->key, a->data, a->bytes);
    auto *second = r->cached(b->key, b->data, b->bytes);
    if (!first || !second)
        return -1;
    auto &input = r->buffers[1], &out = r->buffers[2], &tmp = r->buffers[3], &mid = r->buffers[4];
    if (!r->grow(input, a->cols * 4) || !r->grow(out, b->rows * 4) ||
        !r->grow(tmp, std::max(a->rows, b->rows) * 4) || !r->grow(mid, std::max(b->cols, b->rows) * 4))
        return -1;
    std::memcpy(input.mapped, x, a->cols * 4);
    if (!begin_commands(r, error, cap))
        return 1;
    record(r, r->sets[0], *first, input, tmp, a->type, Params{a->cols, a->rows, 0, {}}, a->rows, 1);
    if (streams == UINT32_MAX) {
        record(r, r->sets[1], *second, input, out, b->type, Params{b->cols, b->rows, 0, {}}, b->rows, 1);
        if (!submit_commands(r, error, cap))
            return 1;
        std::memcpy(y, tmp.mapped, a->rows * 4);
        std::memcpy(inject, out.mapped, b->rows * 4);
        return 0;
    }
    compute_barrier(r);
    record(r, r->sets[1], input, tmp, mid, streams ? 33 : 31,
           Params{b->cols, streams, 0, {}}, (b->cols + 63) / 64, 1);
    compute_barrier(r);
    record(r, r->sets[2], *second, mid, out, b->type, Params{b->cols, b->rows, 0, {}}, b->rows, 1);
    if (streams) {
        compute_barrier(r);
        uint32_t width = b->rows / streams;
        // Reuse the low-rank scratch buffer after the up projection has consumed it.
        record(r, r->sets[3], input, out, mid, 34, Params{width, streams, 0, {}}, (width + 63) / 64, 1);
    }
    if (!submit_commands(r, error, cap))
        return 1;
    if (streams) {
        std::memcpy(inject, static_cast<float *>(tmp.mapped) + b->cols, streams * 4);
        std::memcpy(y, mid.mapped, b->rows / streams * 4);
    } else {
        std::memcpy(y, out.mapped, b->rows * 4);
    }
    return 0;
}
