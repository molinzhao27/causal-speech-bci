#pragma once
#include "bci/c_api.h"

#define BCI_C_API_EXTENSIONS_VERSION 3

#ifdef __cplusplus
extern "C" {
#endif

// One owner must stop/join all calls (including cancel) before closing a
// handle. Cancel is the only operation intended to interrupt an active call.
typedef enum bci_error_code {
    BCI_OK = 0,
    BCI_ERROR_INVALID_ARGUMENT = 1,
    BCI_ERROR_IO = 2,
    BCI_ERROR_OUT_OF_MEMORY = 3,
    BCI_ERROR_DEVICE_LOST = 4,
    BCI_ERROR_CANCELLED = 5,
    BCI_ERROR_RESET_REQUIRED = 6,
    BCI_ERROR_RUNTIME = 7
} bci_error_code_t;

// Read on the calling thread immediately after a failed operation.
bci_error_code_t bci_last_error_code(void);
int bci_studio_reset_ex(bci_studio_handle_t *handle, int32_t day, char *err_buf, size_t err_buf_len);
int bci_fettuccine_set_pre_adapter_ex(bci_fettuccine_handle_t *handle, uint32_t kind, const float *weights,
                                      size_t weight_count, const float *bias, size_t bias_count,
                                      const float *gain_or_null, size_t gain_count, char *err_buf,
                                      size_t err_buf_len);
// Thread-safe. A request when no benchmark is running has no effect.
int bci_studio_cancel_benchmark(bci_studio_handle_t *handle);

// Copies the path for the next LM load. NULL or empty disables its disk cache.
int bci_studio_set_qwen_cache_path(bci_studio_handle_t *handle, const char *path, char *err_buf,
                                   size_t err_buf_len);
// Opt in to approximate W4/W8 GEMV for this session. Unsupported CPUs use FP32.
int bci_studio_set_fast_int8(bci_studio_handle_t *handle, int enabled, char *err_buf, size_t err_buf_len);
// Re-probe the foreground caller's allowed CPUs after Android resumes the app.
int bci_cpu_refresh_affinity(char *err_buf, size_t err_buf_len);

// The mixed-day variant consumes the original, unmasked recording. day_id is
// the final recording day and day_start the offset of its contiguous suffix.
// Only the idle gate and replay history mask the outgoing day. An open turn
// continues to use the outgoing affine until the first full new-day quantum.
char *bci_studio_step_mixed_json(bci_studio_handle_t *handle, const float *spikes, uint32_t num_bins,
                                 uint32_t in_channels, int32_t day_id, uint32_t day_start, int is_eof,
                                 char *err_buf, size_t err_buf_len);

// Enable/disable incremental KV+DeltaNet prefix caching for turn-end Qwen3.5 rescoring
// (including speculative prefill at hold == hold_goal - 1). Off by default until enabled.
int bci_studio_set_incremental_qwen(bci_studio_handle_t *handle, int enabled, char *err_buf,
                                    size_t err_buf_len);

// Enable/disable opt-in live incremental Qwen3.5 Beam-3 rescoring. Requires beam == 3
// and an active Qwen3.5 model when enabled != 0. Off by default.
int bci_studio_set_live_qwen_rescore(bci_studio_handle_t *handle, int enabled, double lambda,
                                     double hysteresis_delta, int word_boundary_only, char *err_buf,
                                     size_t err_buf_len);

#ifdef __cplusplus
}
#endif
