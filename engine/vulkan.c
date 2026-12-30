#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#ifndef VK_VALVE_shader_mixed_float_dot_product
#define VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME "VK_VALVE_shader_mixed_float_dot_product"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE ((VkStructureType)1000673000)
typedef struct {
    VkStructureType sType;
    void *pNext;
    VkBool32 shaderMixedFloatDotProductFloat16AccFloat32;
    VkBool32 shaderMixedFloatDotProductFloat16AccFloat16;
    VkBool32 shaderMixedFloatDotProductBFloat16Acc;
    VkBool32 shaderMixedFloatDotProductFloat8AccFloat32;
} VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE;
#endif

enum { MAX_SLOTS = 9, MAX_ARGS = 16, PAGE = 16384, MOST_DEVICES = 16, MOST_QUEUE_FAMILIES = 16, PUSH_BYTES = 128, COPIERS = 4, JOBS = 32 };
enum { FILE_BYTES_IN_MEMORY_PER_COPIER = 8 << 20 };
static const uint64_t READBACK_BYTES = 1 << 22;
static const size_t DISPATCHES_PER_JOB_SO_NO_DRIVER_TIMES_OUT = 16;

typedef struct {
    uint32_t pipeline;
    uint32_t needs_barrier;
    uint32_t counts_threads;
    uint32_t slot_count;
    uint32_t grid[2];
    uint32_t group[2];
    uint32_t scratch_bytes;
    uint32_t args_bytes;
    uint32_t in_arena[MAX_SLOTS];
    uint32_t args[MAX_ARGS];
    uint32_t reserved;
    uint64_t offset[MAX_SLOTS];
} Dispatch;

#define KERNELS(K) \
    K(matmul_wide) K(matmul_wide_64) K(matmul_half) K(matmul_half_64) K(measure_wide) K(measure_half) K(activate_wide) K(activate_half) \
    K(place_wide) K(place_half) K(depthwise_wide) K(depthwise_half) K(merge_moments) K(halve_rate) K(layer_norm) K(attention) \
    K(lstm) K(embed) K(curve) K(phase_turns) K(harmonic_source) K(spectrum) K(inverse_spectrum) K(mean_of_three) K(leaky) K(reflect_join)

static const uint32_t CODE_matmul_wide[] = {
#include "spirv/matmul_wide.inc"
};
static const uint32_t CODE_matmul_wide_64[] = {
#include "spirv/matmul_wide_64.inc"
};
static const uint32_t CODE_matmul_half[] = {
#include "spirv/matmul_half.inc"
};
static const uint32_t CODE_matmul_half_64[] = {
#include "spirv/matmul_half_64.inc"
};
static const uint32_t CODE_measure_wide[] = {
#include "spirv/measure_wide.inc"
};
static const uint32_t CODE_measure_half[] = {
#include "spirv/measure_half.inc"
};
static const uint32_t CODE_activate_wide[] = {
#include "spirv/activate_wide.inc"
};
static const uint32_t CODE_activate_half[] = {
#include "spirv/activate_half.inc"
};
static const uint32_t CODE_place_wide[] = {
#include "spirv/place_wide.inc"
};
static const uint32_t CODE_place_half[] = {
#include "spirv/place_half.inc"
};
static const uint32_t CODE_depthwise_wide[] = {
#include "spirv/depthwise_wide.inc"
};
static const uint32_t CODE_depthwise_half[] = {
#include "spirv/depthwise_half.inc"
};
static const uint32_t CODE_merge_moments[] = {
#include "spirv/merge_moments.inc"
};
static const uint32_t CODE_halve_rate[] = {
#include "spirv/halve_rate.inc"
};
static const uint32_t CODE_layer_norm[] = {
#include "spirv/layer_norm.inc"
};
static const uint32_t CODE_attention[] = {
#include "spirv/attention.inc"
};
static const uint32_t CODE_lstm[] = {
#include "spirv/lstm.inc"
};
static const uint32_t CODE_embed[] = {
#include "spirv/embed.inc"
};
static const uint32_t CODE_curve[] = {
#include "spirv/curve.inc"
};
static const uint32_t CODE_phase_turns[] = {
#include "spirv/phase_turns.inc"
};
static const uint32_t CODE_harmonic_source[] = {
#include "spirv/harmonic_source.inc"
};
static const uint32_t CODE_spectrum[] = {
#include "spirv/spectrum.inc"
};
static const uint32_t CODE_inverse_spectrum[] = {
#include "spirv/inverse_spectrum.inc"
};
static const uint32_t CODE_mean_of_three[] = {
#include "spirv/mean_of_three.inc"
};
static const uint32_t CODE_leaky[] = {
#include "spirv/leaky.inc"
};
static const uint32_t CODE_reflect_join[] = {
#include "spirv/reflect_join.inc"
};

static const uint32_t CODE_matmul_half_dot[] = {
#include "spirv/matmul_half_dot.inc"
};
static const uint32_t CODE_matmul_half_64_dot[] = {
#include "spirv/matmul_half_64_dot.inc"
};

typedef struct {
    const char *name;
    const uint32_t *code;
    size_t bytes;
} Kernel;

#define ENTRY(name) { #name, CODE_##name, sizeof CODE_##name },
static const Kernel EMBEDDED[] = { KERNELS(ENTRY) };
enum { KERNEL_COUNT = sizeof EMBEDDED / sizeof *EMBEDDED };
static const Kernel WITH_MIXED_DOT[] = {
    { "matmul_half", CODE_matmul_half_dot, sizeof CODE_matmul_half_dot },
    { "matmul_half_64", CODE_matmul_half_64_dot, sizeof CODE_matmul_half_64_dot },
};

#define FUNCTIONS(F) \
    F(vkDestroyInstance) F(vkEnumeratePhysicalDevices) F(vkEnumerateDeviceExtensionProperties) F(vkGetPhysicalDeviceProperties) F(vkGetPhysicalDeviceFeatures2) \
    F(vkGetPhysicalDeviceMemoryProperties) F(vkGetPhysicalDeviceQueueFamilyProperties) F(vkCreateDevice) F(vkDestroyDevice) \
    F(vkDeviceWaitIdle) F(vkGetDeviceQueue) F(vkCreateBuffer) F(vkDestroyBuffer) F(vkGetBufferMemoryRequirements) F(vkAllocateMemory) \
    F(vkFreeMemory) F(vkBindBufferMemory) F(vkMapMemory) F(vkGetBufferDeviceAddress) F(vkCreatePipelineLayout) F(vkDestroyPipelineLayout) \
    F(vkCreateShaderModule) F(vkDestroyShaderModule) F(vkCreateComputePipelines) F(vkDestroyPipeline) F(vkCreateCommandPool) \
    F(vkDestroyCommandPool) F(vkAllocateCommandBuffers) F(vkBeginCommandBuffer) F(vkEndCommandBuffer) F(vkCmdBindPipeline) \
    F(vkCmdPushConstants) F(vkCmdDispatch) F(vkCmdPipelineBarrier) F(vkCmdCopyBuffer) F(vkCreateFence) F(vkDestroyFence) F(vkResetFences) \
    F(vkWaitForFences) F(vkQueueSubmit)

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t *mapped;
    VkDeviceAddress address;
    uint64_t bytes;
} Block;

typedef struct {
    void *library;
#define FIELD(name) PFN_##name name;
    FUNCTIONS(FIELD)
    VkInstance instance;
    VkPhysicalDevice physical;
    VkPhysicalDeviceMemoryProperties memories;
    VkDevice device;
    uint32_t family;
    bool has_mixed_dot;
    VkQueue queue;
    VkPipelineLayout layout;
    VkPipeline pipelines[KERNEL_COUNT];
    VkCommandPool pool;
    VkCommandBuffer jobs[JOBS];
    VkFence done[JOBS];
    Block weights;
    Block arena;
    Block readback;
} Engine;

static Engine *engine_of(uint64_t handle) {
    return (Engine *)(uintptr_t)handle;
}

static int32_t report(uint8_t *message, size_t capacity, const char *format, ...) {
    va_list values;
    va_start(values, format);
    int length = vsnprintf((char *)message, capacity, format, values);
    va_end(values);
    return length < 1 ? -1 : -(int32_t)((size_t)length < capacity ? (size_t)length : capacity - 1);
}

static bool is_usable(Engine *e, VkPhysicalDevice device) {
    VkPhysicalDeviceVulkan12Features v12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan11Features v11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12 };
    VkPhysicalDeviceFeatures2 all = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11 };
    VkPhysicalDeviceProperties properties;
    e->vkGetPhysicalDeviceProperties(device, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_2 || properties.limits.maxComputeWorkGroupInvocations < 256) return false;
    e->vkGetPhysicalDeviceFeatures2(device, &all);
    return v11.storageBuffer16BitAccess && v12.shaderFloat16 && v12.bufferDeviceAddress && v12.scalarBlockLayout && all.features.shaderInt64;
}

static bool has_mixed_dot(Engine *e) {
    uint32_t count = 0;
    e->vkEnumerateDeviceExtensionProperties(e->physical, NULL, &count, NULL);
    VkExtensionProperties *offered = calloc(count ? count : 1, sizeof *offered);
    bool is_offered = false;
    if (offered && e->vkEnumerateDeviceExtensionProperties(e->physical, NULL, &count, offered) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; i++) is_offered = is_offered || !strcmp(offered[i].extensionName, VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
    }
    free(offered);
    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE };
    VkPhysicalDeviceFeatures2 all = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &dot };
    if (is_offered) e->vkGetPhysicalDeviceFeatures2(e->physical, &all);
    return dot.shaderMixedFloatDotProductFloat16AccFloat32;
}

static int preference(Engine *e, VkPhysicalDevice device) {
    VkPhysicalDeviceProperties properties;
    e->vkGetPhysicalDeviceProperties(device, &properties);
    switch (properties.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        default: return 1;
    }
}

static bool choose_device(Engine *e) {
    VkPhysicalDevice found[MOST_DEVICES];
    uint32_t count = MOST_DEVICES;
    VkResult listed = e->vkEnumeratePhysicalDevices(e->instance, &count, found);
    if (listed != VK_SUCCESS && listed != VK_INCOMPLETE) return false;
    int best = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (is_usable(e, found[i]) && preference(e, found[i]) > best) {
            best = preference(e, found[i]);
            e->physical = found[i];
        }
    }
    return best > 0;
}

static bool choose_queue(Engine *e) {
    VkQueueFamilyProperties families[MOST_QUEUE_FAMILIES];
    uint32_t count = MOST_QUEUE_FAMILIES;
    e->vkGetPhysicalDeviceQueueFamilyProperties(e->physical, &count, families);
    bool is_found = false;
    for (uint32_t i = 0; i < count; i++) {
        if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
        bool leaves_the_desktop_alone = !(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT);
        if (is_found && !leaves_the_desktop_alone) continue;
        e->family = i;
        is_found = true;
        if (leaves_the_desktop_alone) break;
    }
    return is_found;
}

static bool allocate(Engine *e, Block *b, uint32_t allowed, uint64_t bytes, VkMemoryPropertyFlags wanted) {
    for (uint32_t i = 0; i < e->memories.memoryTypeCount; i++) {
        if (!(allowed >> i & 1) || (e->memories.memoryTypes[i].propertyFlags & wanted) != wanted) continue;
        VkMemoryAllocateFlagsInfo flags = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
        VkMemoryAllocateInfo info = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags, .allocationSize = bytes, .memoryTypeIndex = i };
        if (e->vkAllocateMemory(e->device, &info, NULL, &b->memory) == VK_SUCCESS) return true;
    }
    return false;
}

static void free_block(Engine *e, Block *b) {
    if (b->buffer) e->vkDestroyBuffer(e->device, b->buffer, NULL);
    if (b->memory) e->vkFreeMemory(e->device, b->memory, NULL);
    *b = (Block){ 0 };
}

static bool make_block(Engine *e, Block *b, uint64_t bytes, VkMemoryPropertyFlags preferred) {
    const VkMemoryPropertyFlags reachable = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    *b = (Block){ .bytes = bytes };
    if (e->vkCreateBuffer(e->device, &info, NULL, &b->buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements needs;
    e->vkGetBufferMemoryRequirements(e->device, b->buffer, &needs);
    void *mapped = NULL;
    bool is_made = (allocate(e, b, needs.memoryTypeBits, needs.size, reachable | preferred) || allocate(e, b, needs.memoryTypeBits, needs.size, reachable))
        && e->vkBindBufferMemory(e->device, b->buffer, b->memory, 0) == VK_SUCCESS
        && e->vkMapMemory(e->device, b->memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
    if (!is_made) {
        free_block(e, b);
        return false;
    }
    b->mapped = mapped;
    VkBufferDeviceAddressInfo where = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b->buffer };
    b->address = e->vkGetBufferDeviceAddress(e->device, &where);
    return true;
}

typedef struct {
    uint8_t *to;
    const uint8_t *from;
    size_t bytes;
} Copy;

static void *copy_part(void *part) {
    Copy *c = part;
    for (size_t at = 0; at < c->bytes; at += FILE_BYTES_IN_MEMORY_PER_COPIER) {
        size_t n = c->bytes - at < FILE_BYTES_IN_MEMORY_PER_COPIER ? c->bytes - at : FILE_BYTES_IN_MEMORY_PER_COPIER;
        memcpy(c->to + at, c->from + at, n);
        madvise((void *)(c->from + at), n, MADV_DONTNEED);
    }
    return NULL;
}

static void copy_with_threads(uint8_t *to, const uint8_t *from, size_t bytes) {
    Copy parts[COPIERS];
    pthread_t threads[COPIERS];
    bool is_running[COPIERS];
    size_t each = (bytes / COPIERS + PAGE - 1) / PAGE * PAGE;
    for (int i = 0; i < COPIERS; i++) {
        size_t at = i * each < bytes ? i * each : bytes;
        parts[i] = (Copy){ to + at, from + at, bytes - at < each ? bytes - at : each };
        is_running[i] = pthread_create(&threads[i], NULL, copy_part, &parts[i]) == 0;
        if (!is_running[i]) copy_part(&parts[i]);
    }
    for (int i = 0; i < COPIERS; i++) {
        if (is_running[i]) pthread_join(threads[i], NULL);
    }
}

static bool wait_for(Engine *e, int job) {
    return e->vkWaitForFences(e->device, 1, &e->done[job], VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

static VkCommandBuffer begin(Engine *e, int job) {
    VkCommandBufferBeginInfo once = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    return wait_for(e, job) && e->vkBeginCommandBuffer(e->jobs[job], &once) == VK_SUCCESS ? e->jobs[job] : VK_NULL_HANDLE;
}

static bool submit(Engine *e, int job) {
    VkSubmitInfo work = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &e->jobs[job] };
    return e->vkEndCommandBuffer(e->jobs[job]) == VK_SUCCESS
        && e->vkResetFences(e->device, 1, &e->done[job]) == VK_SUCCESS
        && e->vkQueueSubmit(e->queue, 1, &work, e->done[job]) == VK_SUCCESS;
}

static bool copy_on_the_gpu(Engine *e, const Block *from, uint64_t offset, const Block *to, uint64_t bytes) {
    VkCommandBuffer commands = begin(e, 0);
    if (!commands) return false;
    VkBufferCopy part = { .srcOffset = offset, .size = bytes };
    e->vkCmdCopyBuffer(commands, from->buffer, to->buffer, 1, &part);
    VkMemoryBarrier seen_by_the_host = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    e->vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &seen_by_the_host, 0, NULL, 0, NULL);
    return submit(e, 0) && wait_for(e, 0);
}

void kb_close(uint64_t handle) {
    Engine *e = engine_of(handle);
    if (e->device) {
        e->vkDeviceWaitIdle(e->device);
        free_block(e, &e->weights);
        free_block(e, &e->arena);
        free_block(e, &e->readback);
        for (int i = 0; i < KERNEL_COUNT; i++) e->vkDestroyPipeline(e->device, e->pipelines[i], NULL);
        e->vkDestroyPipelineLayout(e->device, e->layout, NULL);
        for (int i = 0; i < JOBS; i++) e->vkDestroyFence(e->device, e->done[i], NULL);
        e->vkDestroyCommandPool(e->device, e->pool, NULL);
        e->vkDestroyDevice(e->device, NULL);
    }
    if (e->instance && e->vkDestroyInstance) e->vkDestroyInstance(e->instance, NULL);
    if (e->library) dlclose(e->library);
    free(e);
}

static int32_t start(Engine *e, uint8_t *message, size_t capacity) {
    e->library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!e->library) return report(message, capacity, "libvulkan.so.1 is not installed: install your distribution's Vulkan loader and the driver for your GPU");
    PFN_vkGetInstanceProcAddr find = (PFN_vkGetInstanceProcAddr)dlsym(e->library, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance create = find ? (PFN_vkCreateInstance)find(NULL, "vkCreateInstance") : NULL;
    if (!create) return report(message, capacity, "libvulkan.so.1 is not a Vulkan loader");
    VkApplicationInfo about = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "kokoro.blood", .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo instance = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &about };
    VkResult made = create(&instance, NULL, &e->instance);
    if (made != VK_SUCCESS) return report(message, capacity, "Vulkan did not start (error %d): is the driver for your GPU installed?", made);
#define LOAD(name) if (!(e->name = (PFN_##name)find(e->instance, #name))) return report(message, capacity, "this Vulkan has no " #name);
    FUNCTIONS(LOAD)
    if (!choose_device(e)) return report(message, capacity, "no GPU here offers Vulkan 1.2 with 16-bit numbers");
    if (!choose_queue(e)) return report(message, capacity, "the GPU has no compute queue");
    e->vkGetPhysicalDeviceMemoryProperties(e->physical, &e->memories);

    e->has_mixed_dot = has_mixed_dot(e);

    float priority = 1;
    VkDeviceQueueCreateInfo queue = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = e->family, .queueCount = 1, .pQueuePriorities = &priority };
    const char *extension = VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME;
    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE, .shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE };
    VkPhysicalDeviceVulkan12Features v12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = e->has_mixed_dot ? &dot : NULL, .shaderFloat16 = VK_TRUE, .bufferDeviceAddress = VK_TRUE, .scalarBlockLayout = VK_TRUE };
    VkPhysicalDeviceVulkan11Features v11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 features = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11, .features = { .shaderInt64 = VK_TRUE } };
    VkDeviceCreateInfo device = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue, .enabledExtensionCount = e->has_mixed_dot, .ppEnabledExtensionNames = &extension };
    made = e->vkCreateDevice(e->physical, &device, NULL, &e->device);
    if (made != VK_SUCCESS) return report(message, capacity, "the GPU could not be opened (error %d)", made);
    e->vkGetDeviceQueue(e->device, e->family, 0, &e->queue);

    VkPushConstantRange push = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = PUSH_BYTES };
    VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
    VkCommandPoolCreateInfo pool = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = e->family };
    VkFenceCreateInfo fence = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT };
    VkCommandBufferAllocateInfo jobs = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = JOBS };
    bool is_ready = e->vkCreatePipelineLayout(e->device, &layout, NULL, &e->layout) == VK_SUCCESS && e->vkCreateCommandPool(e->device, &pool, NULL, &e->pool) == VK_SUCCESS;
    jobs.commandPool = e->pool;
    is_ready = is_ready && e->vkAllocateCommandBuffers(e->device, &jobs, e->jobs) == VK_SUCCESS;
    for (int i = 0; i < JOBS && is_ready; i++) is_ready = e->vkCreateFence(e->device, &fence, NULL, &e->done[i]) == VK_SUCCESS;
    return is_ready ? 0 : report(message, capacity, "the GPU ran out of memory while starting");
}

int32_t kb_open(const uint8_t *mapped, size_t bytes, uint64_t *handle, uint8_t *message, size_t capacity) {
    Engine *e = calloc(1, sizeof *e);
    if (!e) return report(message, capacity, "out of memory");
    int32_t status = start(e, message, capacity);
    if (status == 0 && !(make_block(e, &e->weights, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && make_block(e, &e->readback, READBACK_BYTES, VK_MEMORY_PROPERTY_HOST_CACHED_BIT))) {
        status = report(message, capacity, "the GPU has no room for the %zu MB of weights", bytes / 1000000);
    }
    if (status) {
        kb_close((uint64_t)(uintptr_t)e);
        return status;
    }
    copy_with_threads(e->weights.mapped, mapped, bytes);
    *handle = (uint64_t)(uintptr_t)e;
    return 0;
}

static const Kernel *named(const Kernel *list, int count, const char *name, size_t length) {
    for (int i = 0; i < count; i++) {
        if (strlen(list[i].name) == length && !memcmp(list[i].name, name, length)) return &list[i];
    }
    return NULL;
}

static const Kernel *kernel_for(Engine *e, const char *name, size_t length) {
    const Kernel *faster = e->has_mixed_dot ? named(WITH_MIXED_DOT, sizeof WITH_MIXED_DOT / sizeof *WITH_MIXED_DOT, name, length) : NULL;
    return faster ? faster : named(EMBEDDED, KERNEL_COUNT, name, length);
}

typedef struct {
    Engine *engine;
    const Kernel *kernel;
    VkPipeline *to;
    VkResult result;
} Build;

static void *build_pipeline(void *job) {
    Build *b = job;
    Engine *e = b->engine;
    VkShaderModuleCreateInfo code = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = b->kernel->bytes, .pCode = b->kernel->code };
    VkShaderModule module;
    b->result = e->vkCreateShaderModule(e->device, &code, NULL, &module);
    if (b->result != VK_SUCCESS) return NULL;
    VkComputePipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" },
        .layout = e->layout,
    };
    b->result = e->vkCreateComputePipelines(e->device, VK_NULL_HANDLE, 1, &info, NULL, b->to);
    e->vkDestroyShaderModule(e->device, module, NULL);
    return NULL;
}

int32_t kb_pipelines(uint64_t handle, const uint8_t *names, size_t names_bytes, uint8_t *message, size_t capacity) {
    Engine *e = engine_of(handle);
    Build builds[KERNEL_COUNT];
    pthread_t threads[KERNEL_COUNT];
    bool is_running[KERNEL_COUNT];
    int count = 0;
    for (size_t at = 0; at < names_bytes && count < KERNEL_COUNT;) {
        const char *name = (const char *)names + at;
        const char *space = memchr(name, ' ', names_bytes - at);
        size_t length = space ? (size_t)(space - name) : names_bytes - at;
        const Kernel *kernel = kernel_for(e, name, length);
        if (!kernel) return report(message, capacity, "there is no kernel %.*s", (int)length, name);
        builds[count] = (Build){ e, kernel, &e->pipelines[count], VK_SUCCESS };
        count++;
        at += length + 1;
    }
    for (int i = 0; i < count; i++) {
        is_running[i] = pthread_create(&threads[i], NULL, build_pipeline, &builds[i]) == 0;
        if (!is_running[i]) build_pipeline(&builds[i]);
    }
    const Build *failed = NULL;
    for (int i = 0; i < count; i++) {
        if (is_running[i]) pthread_join(threads[i], NULL);
        if (builds[i].result != VK_SUCCESS) failed = &builds[i];
    }
    return failed ? report(message, capacity, "the driver could not build the kernel %s (error %d)", failed->kernel->name, failed->result) : 0;
}

int32_t kb_reserve(uint64_t handle, uint64_t bytes, uint8_t *message, size_t capacity) {
    Engine *e = engine_of(handle);
    if (e->arena.bytes >= bytes) return 0;
    Block larger;
    if (!make_block(e, &larger, (bytes + PAGE - 1) / PAGE * PAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        return report(message, capacity, "the GPU could not allocate %llu bytes", (unsigned long long)bytes);
    }
    bool is_kept = !e->arena.bytes || copy_on_the_gpu(e, &e->arena, 0, &larger, e->arena.bytes);
    free_block(e, &e->arena);
    e->arena = larger;
    return is_kept ? 0 : report(message, capacity, "the GPU did not finish moving its working memory");
}

uint64_t kb_arena_bytes(uint64_t handle) {
    return engine_of(handle)->arena.bytes + engine_of(handle)->weights.bytes;
}

void kb_write(uint64_t handle, uint64_t offset, const uint32_t *from, size_t words) {
    memcpy(engine_of(handle)->arena.mapped + offset, from, words * sizeof *from);
}

int32_t kb_read(uint64_t handle, uint64_t offset, float *to, size_t count, uint8_t *message, size_t capacity) {
    Engine *e = engine_of(handle);
    for (size_t bytes = count * sizeof *to, at = 0; at < bytes;) {
        size_t n = bytes - at < READBACK_BYTES ? bytes - at : READBACK_BYTES;
        if (!copy_on_the_gpu(e, &e->arena, offset + at, &e->readback, n)) return report(message, capacity, "the GPU did not hand over its results");
        memcpy((uint8_t *)to + at, e->readback.mapped, n);
        at += n;
    }
    return 0;
}

static bool record(Engine *e, VkCommandBuffer commands, const Dispatch *d) {
    uint8_t push[PUSH_BYTES] = { 0 };
    size_t pointers = d->slot_count * sizeof(uint64_t);
    size_t used = pointers + sizeof d->grid + d->args_bytes;
    if (used > sizeof push) return false;
    for (uint32_t s = 0; s < d->slot_count; s++) {
        uint64_t address = (d->in_arena[s] ? e->arena.address : e->weights.address) + d->offset[s];
        memcpy(push + s * sizeof address, &address, sizeof address);
    }
    memcpy(push + pointers, d->grid, sizeof d->grid);
    memcpy(push + pointers + sizeof d->grid, d->args, d->args_bytes);
    e->vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, e->pipelines[d->pipeline]);
    e->vkCmdPushConstants(commands, e->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)used, push);
    uint32_t across = d->counts_threads ? (d->grid[0] + d->group[0] - 1) / d->group[0] : d->grid[0];
    uint32_t down = d->counts_threads ? (d->grid[1] + d->group[1] - 1) / d->group[1] : d->grid[1];
    e->vkCmdDispatch(commands, across, down, 1);
    return true;
}

int32_t kb_run(uint64_t handle, const Dispatch *list, size_t count, uint8_t *message, size_t capacity) {
    Engine *e = engine_of(handle);
    const VkPipelineStageFlags work = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkMemoryBarrier to_kernels = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    const VkMemoryBarrier to_copies = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT };
    int job = 0;
    for (size_t at = 0; at < count; job = (job + 1) % JOBS) {
        VkCommandBuffer commands = begin(e, job);
        if (!commands) return report(message, capacity, "the GPU did not finish");
        size_t end = at + DISPATCHES_PER_JOB_SO_NO_DRIVER_TIMES_OUT < count ? at + DISPATCHES_PER_JOB_SO_NO_DRIVER_TIMES_OUT : count;
        for (; at < end; at++) {
            if (list[at].needs_barrier) e->vkCmdPipelineBarrier(commands, work, work, 0, 1, &to_kernels, 0, NULL, 0, NULL);
            if (!record(e, commands, &list[at])) return report(message, capacity, "kernel %u takes too many arguments", list[at].pipeline);
        }
        if (end == count) e->vkCmdPipelineBarrier(commands, work, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &to_copies, 0, NULL, 0, NULL);
        if (!submit(e, job)) return report(message, capacity, "the GPU did not accept its work");
    }
    for (int i = 0; i < JOBS; i++) {
        if (!wait_for(e, i)) return report(message, capacity, "the GPU did not finish");
    }
    return 0;
}
