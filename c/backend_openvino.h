#ifndef COLIBRI_BACKEND_OPENVINO_H
#define COLIBRI_BACKEND_OPENVINO_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiOpenVinoTensor ColiOpenVinoTensor;

int coli_openvino_init(void);
void coli_openvino_shutdown(void);
int coli_openvino_available(void);
const char *coli_openvino_device(void);

/*
 * Run y[S,O] = x[S,I] @ W[O,I]^T through OpenVINO.
 * fmt matches Colibri's native container: 0=f32, 1=int8, 2=int4, 3=int2.
 * Grouped int4 (fmt=4) deliberately returns 0 so the caller uses the exact
 * native CPU path until an equivalent grouped-scale graph is available.
 */
int coli_openvino_matmul(ColiOpenVinoTensor **tensor,
                         float *y, const float *x,
                         const void *weights, const float *scales,
                         int fmt, int S, int I, int O);

void coli_openvino_tensor_free(ColiOpenVinoTensor *tensor);

#ifdef __cplusplus
}
#endif

#endif
