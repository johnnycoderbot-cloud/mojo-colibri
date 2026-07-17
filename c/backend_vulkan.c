#include "backend_vulkan.h"

#include <vulkan/vulkan.h>

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDeviceSize size;
} HostBuffer;

struct ColiVulkanTensor {
    HostBuffer weights;
    HostBuffer scales;
    int fmt, I, O;
};

typedef struct {
    uint32_t S, I, O, fmt, row_bytes, groups_x;
} PushParameters;

static VkInstance g_instance;
static VkPhysicalDevice g_physical;
static VkDevice g_device;
static VkQueue g_queue;
static uint32_t g_queue_family;
static VkDescriptorSetLayout g_set_layout;
static VkPipelineLayout g_pipeline_layout;
static VkPipeline g_pipeline;
static VkDescriptorPool g_descriptor_pool;
static VkDescriptorSet g_descriptor_set;
static VkCommandPool g_command_pool;
static VkCommandBuffer g_command_buffer;
static HostBuffer g_input, g_output;
static char g_device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
static VkPhysicalDeviceType g_device_type;
static int g_available;
/* The queue, descriptor set, command buffer, and staging buffers are shared.
 * Vulkan requires externally synchronized host access to these objects. */
static pthread_mutex_t g_backend_lock = PTHREAD_MUTEX_INITIALIZER;

static int vk_success(VkResult result, const char *operation) {
    if (result == VK_SUCCESS) return 1;
    fprintf(stderr, "[Vulkan] %s failed (%d)\n", operation, (int)result);
    return 0;
}

static uint32_t memory_type(uint32_t allowed, VkMemoryPropertyFlags required) {
    VkPhysicalDeviceMemoryProperties properties;
    vkGetPhysicalDeviceMemoryProperties(g_physical, &properties);
    for (uint32_t index = 0; index < properties.memoryTypeCount; ++index) {
        if ((allowed & (1u << index)) &&
            (properties.memoryTypes[index].propertyFlags & required) == required) return index;
    }
    return UINT32_MAX;
}

static void buffer_destroy(HostBuffer *buffer) {
    if (!buffer) return;
    if (buffer->mapped) vkUnmapMemory(g_device, buffer->memory);
    if (buffer->buffer) vkDestroyBuffer(g_device, buffer->buffer, NULL);
    if (buffer->memory) vkFreeMemory(g_device, buffer->memory, NULL);
    memset(buffer, 0, sizeof(*buffer));
}

static int buffer_create_flags(HostBuffer *buffer, VkDeviceSize size,
                               VkBufferUsageFlags usage,
                               VkMemoryPropertyFlags properties) {
    memset(buffer, 0, sizeof(*buffer));
    if (size < 4) size = 4;
    size = (size + 3) & ~(VkDeviceSize)3;
    VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!vk_success(vkCreateBuffer(g_device, &info, NULL, &buffer->buffer), "create buffer")) return 0;
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(g_device, buffer->buffer, &requirements);
    uint32_t type = memory_type(requirements.memoryTypeBits, properties);
    if (type == UINT32_MAX) {
        fprintf(stderr, "[Vulkan] no compatible memory type (flags=0x%x)\n", (unsigned)properties);
        buffer_destroy(buffer);
        return 0;
    }
    VkMemoryAllocateInfo allocation = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = type;
    if (!vk_success(vkAllocateMemory(g_device, &allocation, NULL, &buffer->memory), "allocate buffer")) {
        buffer_destroy(buffer);
        return 0;
    }
    if (!vk_success(vkBindBufferMemory(g_device, buffer->buffer, buffer->memory, 0), "bind buffer")) {
        buffer_destroy(buffer);
        return 0;
    }
    if ((properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
        !vk_success(vkMapMemory(g_device, buffer->memory, 0, size, 0, &buffer->mapped), "map buffer")) {
        buffer_destroy(buffer);
        return 0;
    }
    buffer->size = size;
    return 1;
}

static int buffer_create(HostBuffer *buffer, VkDeviceSize size) {
    return buffer_create_flags(buffer, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

static int buffer_upload(HostBuffer *buffer, const void *source, VkDeviceSize size) {
    if (buffer->mapped) {
        memcpy(buffer->mapped, source, (size_t)size);
        return 1;
    }
    HostBuffer staging;
    if (!buffer_create_flags(&staging, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) return 0;
    memcpy(staging.mapped, source, (size_t)size);
    vkResetCommandBuffer(g_command_buffer, 0);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    int ok = vk_success(vkBeginCommandBuffer(g_command_buffer, &begin), "begin upload");
    if (ok) {
        VkBufferCopy copy = {0, 0, size};
        vkCmdCopyBuffer(g_command_buffer, staging.buffer, buffer->buffer, 1, &copy);
        ok = vk_success(vkEndCommandBuffer(g_command_buffer), "end upload");
    }
    if (ok) {
        VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &g_command_buffer;
        ok = vk_success(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE), "submit upload") &&
             vk_success(vkQueueWaitIdle(g_queue), "wait upload");
    }
    buffer_destroy(&staging);
    return ok;
}

static int buffer_ensure(HostBuffer *buffer, VkDeviceSize size) {
    if (buffer->buffer && buffer->size >= size) return 1;
    if (g_device) vkDeviceWaitIdle(g_device);
    buffer_destroy(buffer);
    return buffer_create(buffer, size);
}

static uint32_t *read_shader(size_t *size_out) {
    const char *automatic = g_device_type == VK_PHYSICAL_DEVICE_TYPE_CPU ?
                            "backend_vulkan.spv" : "backend_vulkan_fast.spv";
    char rooted[96];
    snprintf(rooted, sizeof(rooted), "c/%s", automatic);
    const char *paths[3] = {getenv("COLI_VULKAN_SHADER"), rooted, automatic};
    for (int index = 0; index < 3; ++index) {
        if (!paths[index] || !*paths[index]) continue;
        FILE *file = fopen(paths[index], "rb");
        if (!file) continue;
        if (fseek(file, 0, SEEK_END) || ftell(file) < 4) { fclose(file); continue; }
        long length = ftell(file);
        rewind(file);
        if ((length & 3) != 0) { fclose(file); continue; }
        uint32_t *bytes = (uint32_t *)malloc((size_t)length);
        if (!bytes || fread(bytes, 1, (size_t)length, file) != (size_t)length) {
            free(bytes); fclose(file); continue;
        }
        fclose(file);
        *size_out = (size_t)length;
        return bytes;
    }
    fprintf(stderr, "[Vulkan] shader not found; set COLI_VULKAN_SHADER\n");
    return NULL;
}

static int create_pipeline(void) {
    VkDescriptorSetLayoutBinding bindings[4];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t index = 0; index < 4; ++index) {
        bindings[index].binding = index;
        bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[index].descriptorCount = 1;
        bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_info.bindingCount = 4;
    set_info.pBindings = bindings;
    if (!vk_success(vkCreateDescriptorSetLayout(g_device, &set_info, NULL, &g_set_layout), "create descriptor layout")) return 0;

    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParameters)};
    VkPipelineLayoutCreateInfo layout_info = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &g_set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (!vk_success(vkCreatePipelineLayout(g_device, &layout_info, NULL, &g_pipeline_layout), "create pipeline layout")) return 0;

    size_t shader_size = 0;
    uint32_t *shader = read_shader(&shader_size);
    if (!shader) return 0;
    VkShaderModuleCreateInfo shader_info = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_info.codeSize = shader_size;
    shader_info.pCode = shader;
    VkShaderModule module;
    VkResult shader_result = vkCreateShaderModule(g_device, &shader_info, NULL, &module);
    free(shader);
    if (!vk_success(shader_result, "create shader module")) return 0;
    VkPipelineShaderStageCreateInfo stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";
    VkComputePipelineCreateInfo pipeline_info = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = stage;
    pipeline_info.layout = g_pipeline_layout;
    VkResult pipeline_result = vkCreateComputePipelines(g_device, VK_NULL_HANDLE, 1,
                                                         &pipeline_info, NULL, &g_pipeline);
    vkDestroyShaderModule(g_device, module, NULL);
    if (!vk_success(pipeline_result, "create compute pipeline")) return 0;

    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo pool_info = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    if (!vk_success(vkCreateDescriptorPool(g_device, &pool_info, NULL, &g_descriptor_pool), "create descriptor pool")) return 0;
    VkDescriptorSetAllocateInfo set_allocate = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_allocate.descriptorPool = g_descriptor_pool;
    set_allocate.descriptorSetCount = 1;
    set_allocate.pSetLayouts = &g_set_layout;
    if (!vk_success(vkAllocateDescriptorSets(g_device, &set_allocate, &g_descriptor_set), "allocate descriptor set")) return 0;

    VkCommandPoolCreateInfo command_pool = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    command_pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    command_pool.queueFamilyIndex = g_queue_family;
    if (!vk_success(vkCreateCommandPool(g_device, &command_pool, NULL, &g_command_pool), "create command pool")) return 0;
    VkCommandBufferAllocateInfo command_allocate = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command_allocate.commandPool = g_command_pool;
    command_allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate.commandBufferCount = 1;
    return vk_success(vkAllocateCommandBuffers(g_device, &command_allocate, &g_command_buffer), "allocate command buffer");
}

extern int coli_vulkan_init(void) {
    if (g_available) return 1;
    VkApplicationInfo application = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.pApplicationName = "Colibri";
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance_info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    if (!vk_success(vkCreateInstance(&instance_info, NULL, &g_instance), "create instance")) return 0;

    uint32_t physical_count = 0;
    if (!vk_success(vkEnumeratePhysicalDevices(g_instance, &physical_count, NULL), "enumerate devices") || !physical_count) {
        fprintf(stderr, "[Vulkan] no physical compute device\n");
        coli_vulkan_shutdown();
        return 0;
    }
    VkPhysicalDevice *devices = (VkPhysicalDevice *)calloc(physical_count, sizeof(*devices));
    if (!devices || !vk_success(vkEnumeratePhysicalDevices(g_instance, &physical_count, devices), "read devices")) {
        free(devices); coli_vulkan_shutdown(); return 0;
    }
    int requested = getenv("COLI_VULKAN_DEVICE") ? atoi(getenv("COLI_VULKAN_DEVICE")) : -1;
    int allow_software = getenv("COLI_VULKAN_ALLOW_SOFTWARE") ?
                         atoi(getenv("COLI_VULKAN_ALLOW_SOFTWARE")) != 0 : 1;
    int best_score = -1;
    for (uint32_t device_index = 0; device_index < physical_count; ++device_index) {
        if (requested >= 0 && requested != (int)device_index) continue;
        VkPhysicalDeviceProperties candidate_properties;
        vkGetPhysicalDeviceProperties(devices[device_index], &candidate_properties);
        if (!allow_software && candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[device_index], &family_count, NULL);
        VkQueueFamilyProperties *families = (VkQueueFamilyProperties *)calloc(family_count, sizeof(*families));
        vkGetPhysicalDeviceQueueFamilyProperties(devices[device_index], &family_count, families);
        for (uint32_t family = 0; family < family_count; ++family) {
            if (families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                int score = candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 400 :
                            candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 300 :
                            candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 200 :
                            candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER ? 100 : 10;
                if (requested >= 0 || score > best_score) {
                    g_physical = devices[device_index];
                    g_queue_family = family;
                    best_score = score;
                }
                break;
            }
        }
        free(families);
        if (requested >= 0 && g_physical) break;
    }
    free(devices);
    if (!g_physical) {
        fprintf(stderr, "[Vulkan] requested hardware compute device is unavailable"
                        " (COLI_VULKAN_ALLOW_SOFTWARE=1 enables test devices)\n");
        coli_vulkan_shutdown();
        return 0;
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = g_queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (!vk_success(vkCreateDevice(g_physical, &device_info, NULL, &g_device), "create logical device")) {
        coli_vulkan_shutdown(); return 0;
    }
    vkGetDeviceQueue(g_device, g_queue_family, 0, &g_queue);
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(g_physical, &properties);
    snprintf(g_device_name, sizeof(g_device_name), "%s", properties.deviceName);
    g_device_type = properties.deviceType;
    if (!create_pipeline()) { coli_vulkan_shutdown(); return 0; }
    g_available = 1;
    fprintf(stderr, "[Vulkan] device %s\n", g_device_name);
    return 1;
}

extern void coli_vulkan_shutdown(void) {
    pthread_mutex_lock(&g_backend_lock);
    if (g_device) vkDeviceWaitIdle(g_device);
    buffer_destroy(&g_input);
    buffer_destroy(&g_output);
    if (g_command_pool) vkDestroyCommandPool(g_device, g_command_pool, NULL);
    if (g_descriptor_pool) vkDestroyDescriptorPool(g_device, g_descriptor_pool, NULL);
    if (g_pipeline) vkDestroyPipeline(g_device, g_pipeline, NULL);
    if (g_pipeline_layout) vkDestroyPipelineLayout(g_device, g_pipeline_layout, NULL);
    if (g_set_layout) vkDestroyDescriptorSetLayout(g_device, g_set_layout, NULL);
    if (g_device) vkDestroyDevice(g_device, NULL);
    if (g_instance) vkDestroyInstance(g_instance, NULL);
    memset(&g_instance, 0, sizeof(g_instance));
    g_physical = VK_NULL_HANDLE; g_device = VK_NULL_HANDLE; g_queue = VK_NULL_HANDLE;
    g_set_layout = VK_NULL_HANDLE; g_pipeline_layout = VK_NULL_HANDLE; g_pipeline = VK_NULL_HANDLE;
    g_descriptor_pool = VK_NULL_HANDLE; g_command_pool = VK_NULL_HANDLE; g_command_buffer = VK_NULL_HANDLE;
    g_available = 0; g_device_name[0] = 0; g_device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    pthread_mutex_unlock(&g_backend_lock);
}

extern int coli_vulkan_available(void) { return g_available; }
extern const char *coli_vulkan_device(void) { return g_device_name; }

static size_t weight_bytes(int fmt, int I, int O) {
    if (fmt == 0) return (size_t)O * I * sizeof(float);
    if (fmt == 1) return (size_t)O * I;
    if (fmt == 2) return (size_t)O * ((I + 1) / 2);
    if (fmt == 3) return (size_t)O * ((I + 3) / 4);
    return 0;
}

static void tensor_destroy(ColiVulkanTensor *tensor) {
    if (!tensor) return;
    buffer_destroy(&tensor->weights);
    buffer_destroy(&tensor->scales);
    free(tensor);
}

static ColiVulkanTensor *tensor_create(const void *weights, const float *scales,
                                       int fmt, int I, int O) {
    size_t bytes = weight_bytes(fmt, I, O);
    if (!bytes || !weights || (fmt != 0 && !scales)) return NULL;
    ColiVulkanTensor *tensor = (ColiVulkanTensor *)calloc(1, sizeof(*tensor));
    const VkMemoryPropertyFlags memory = g_device_type == VK_PHYSICAL_DEVICE_TYPE_CPU ?
        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) :
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     (g_device_type == VK_PHYSICAL_DEVICE_TYPE_CPU ? 0 :
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!tensor || !buffer_create_flags(&tensor->weights, bytes, usage, memory) ||
        !buffer_create_flags(&tensor->scales, (size_t)O * sizeof(float), usage, memory)) {
        tensor_destroy(tensor);
        return NULL;
    }
    if (!buffer_upload(&tensor->weights, weights, bytes)) {
        tensor_destroy(tensor);
        return NULL;
    }
    float *zero_scales = NULL;
    const void *scale_source = scales;
    if (fmt == 0) {
        zero_scales = (float *)calloc((size_t)O, sizeof(float));
        scale_source = zero_scales;
    }
    int uploaded = scale_source && buffer_upload(&tensor->scales, scale_source,
                                                  (VkDeviceSize)O * sizeof(float));
    free(zero_scales);
    if (!uploaded) {
        tensor_destroy(tensor);
        return NULL;
    }
    tensor->fmt = fmt; tensor->I = I; tensor->O = O;
    return tensor;
}

static int vulkan_matmul_locked(ColiVulkanTensor **tensor,
                                float *y, const float *x,
                                const void *weights, const float *scales,
                                int fmt, int S, int I, int O) {
    if (!g_available || !tensor || !x || !y || S < 1 || I < 1 || O < 1) return 0;
    if (!*tensor) *tensor = tensor_create(weights, scales, fmt, I, O);
    ColiVulkanTensor *state = *tensor;
    if (!state || state->fmt != fmt || state->I != I || state->O != O) return 0;
    const VkDeviceSize input_size = (VkDeviceSize)S * I * sizeof(float);
    const VkDeviceSize output_size = (VkDeviceSize)S * O * sizeof(float);
    if (!buffer_ensure(&g_input, input_size) || !buffer_ensure(&g_output, output_size)) return 0;
    memcpy(g_input.mapped, x, (size_t)input_size);

    VkDescriptorBufferInfo infos[4] = {
        {g_input.buffer, 0, input_size},
        {state->weights.buffer, 0, state->weights.size},
        {state->scales.buffer, 0, state->scales.size},
        {g_output.buffer, 0, output_size}
    };
    VkWriteDescriptorSet writes[4];
    memset(writes, 0, sizeof(writes));
    for (uint32_t index = 0; index < 4; ++index) {
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = g_descriptor_set;
        writes[index].dstBinding = index;
        writes[index].descriptorCount = 1;
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[index].pBufferInfo = &infos[index];
    }
    vkUpdateDescriptorSets(g_device, 4, writes, 0, NULL);

    const uint64_t groups = (uint64_t)S * O;
    const uint32_t groups_x = groups > 65535 ? 65535u : (uint32_t)groups;
    const uint32_t groups_y = (uint32_t)((groups + groups_x - 1) / groups_x);
    if (groups_y > 65535) return 0;
    PushParameters parameters = {(uint32_t)S, (uint32_t)I, (uint32_t)O, (uint32_t)fmt,
                                 (uint32_t)(fmt == 0 ? I * 4 : fmt == 1 ? I : fmt == 2 ? (I + 1) / 2 : (I + 3) / 4),
                                 groups_x};
    vkResetCommandBuffer(g_command_buffer, 0);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!vk_success(vkBeginCommandBuffer(g_command_buffer, &begin), "begin command buffer")) return 0;
    vkCmdBindPipeline(g_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    vkCmdBindDescriptorSets(g_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_pipeline_layout, 0, 1, &g_descriptor_set, 0, NULL);
    vkCmdPushConstants(g_command_buffer, g_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(parameters), &parameters);
    vkCmdDispatch(g_command_buffer, groups_x, groups_y, 1);
    if (!vk_success(vkEndCommandBuffer(g_command_buffer), "end command buffer")) return 0;
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &g_command_buffer;
    if (!vk_success(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE), "submit") ||
        !vk_success(vkQueueWaitIdle(g_queue), "wait")) return 0;
    memcpy(y, g_output.mapped, (size_t)output_size);
    return 1;
}

extern int coli_vulkan_matmul(ColiVulkanTensor **tensor,
                              float *y, const float *x,
                              const void *weights, const float *scales,
                              int fmt, int S, int I, int O) {
    int ok;
    pthread_mutex_lock(&g_backend_lock);
    ok = vulkan_matmul_locked(tensor, y, x, weights, scales, fmt, S, I, O);
    pthread_mutex_unlock(&g_backend_lock);
    return ok;
}

extern void coli_vulkan_tensor_free(ColiVulkanTensor *tensor) {
    pthread_mutex_lock(&g_backend_lock);
    tensor_destroy(tensor);
    pthread_mutex_unlock(&g_backend_lock);
}
