#ifndef COLIBRI_BACKEND_VULKAN_H
#define COLIBRI_BACKEND_VULKAN_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiVulkanTensor ColiVulkanTensor;

int coli_vulkan_init(void);
void coli_vulkan_shutdown(void);
int coli_vulkan_available(void);
const char *coli_vulkan_device(void);

/* y[S,O] = x[S,I] @ W[O,I]^T for Colibri formats 0=f32, 1=int8,
 * 2=int4, and 3=int2. Grouped int4 returns 0 for native CPU fallback. */
int coli_vulkan_matmul(ColiVulkanTensor **tensor,
                       float *y, const float *x,
                       const void *weights, const float *scales,
                       int fmt, int S, int I, int O);

void coli_vulkan_tensor_free(ColiVulkanTensor *tensor);

#ifdef __cplusplus
}
#endif

#endif
