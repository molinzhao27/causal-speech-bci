#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bci_studio_handle bci_studio_handle_t;
typedef struct bci_fettuccine_handle bci_fettuccine_handle_t;

typedef struct bci_fd_entry {
    const char* name;
    int fd;
} bci_fd_entry_t;

typedef struct bci_studio_options {
    uint32_t backend;              // 0 = CPU, 1 = Vulkan
    uint32_t closed_gate_backend;  // 0 = CPU, 1 = Vulkan
    uint32_t beam;                 // 1 = Greedy, 3 = Beam-3, 8 = Beam-8
    uint32_t decode_policy;        // 0 = Unconstrained, 1 = LA-3, 2 = ConfLA-3
    uint32_t max_tokens;           // default 48
    float ctc_threshold;           // default 0.35
    uint32_t long_pause_hold;      // 1 = Long (12/24/48), 0 = Short (5/8)
    uint32_t enable_turn_rescore;  // 0 = off (default), 1 = on
    uint32_t enable_coopmat;       // 1 = auto-detect & self-test
    const char* pipeline_cache_path;
} bci_studio_options_t;

// Returns a newly allocated JSON string (caller must free via bci_free_string).
void bci_free_string(char* str);

// Query runtime hardware capabilities (CPU features, Vulkan device/subgroup/coopmat) as JSON.
char* bci_probe_capabilities_json(void);

// Open Speech BCI Studio session from a POSIX directory OR Android SAF fd array.
// Returns NULL on failure and writes a human-readable error message into err_buf.
bci_studio_handle_t* bci_studio_open(const char* sirloin_dir,
                                     const bci_fd_entry_t* sirloin_fds,
                                     size_t sirloin_fd_count,
                                     const char* qwen35_dir_or_null,
                                     const bci_fd_entry_t* qwen35_fds,
                                     size_t qwen35_fd_count,
                                     const bci_studio_options_t* options,
                                     char* err_buf,
                                     size_t err_buf_len);

void bci_studio_close(bci_studio_handle_t* handle);

// Toggle optional Turn-End LM Rescore at runtime (off releases Qwen35 buffers).
int bci_studio_set_turn_rescore(bci_studio_handle_t* handle,
                                const char* qwen35_dir_or_null,
                                const bci_fd_entry_t* qwen35_fds,
                                size_t qwen35_fd_count,
                                int enabled,
                                char* err_buf,
                                size_t err_buf_len);

// Start a new take or reset for a recording day (-1 = unseen identity day).
int bci_studio_reset(bci_studio_handle_t* handle, int32_t day);

// Step one live 16-bin (or partial) arrival. Returns JSON prediction payload
// (words, stable, awake, score, endpoint, rescore, timing, thermal) or NULL on error.
char* bci_studio_step_json(bci_studio_handle_t* handle,
                           const float* spikes,
                           uint32_t num_bins,
                           uint32_t in_channels,
                           int32_t day_id,
                           int is_eof,
                           char* err_buf,
                           size_t err_buf_len);

// Run a full validation/benchmark corpus JSON (strictly --val-only) and return JSON report.
char* bci_studio_run_benchmark_json(bci_studio_handle_t* handle,
                                    const char* corpus_json_path,
                                    int paced_320ms,
                                    const char* modes_csv,
                                    char* err_buf,
                                    size_t err_buf_len);

// Offline FETTUCCINE session lifecycle.
bci_fettuccine_handle_t* bci_fettuccine_open(const char* pack_dir,
                                             const bci_fd_entry_t* pack_fds,
                                             size_t pack_fd_count,
                                             uint32_t backend,
                                             const char* pipeline_cache_path,
                                             char* err_buf,
                                             size_t err_buf_len);

void bci_fettuccine_close(bci_fettuccine_handle_t* handle);

// Hot-swap daily recalibration pre-adapter (kind: 0=none, 1=block4x128, 2=dense).
int bci_fettuccine_set_pre_adapter(bci_fettuccine_handle_t* handle,
                                   uint32_t kind,
                                   const float* weights,
                                   size_t weight_count,
                                   const float* bias,
                                   size_t bias_count,
                                   const float* gain_or_null,
                                   size_t gain_count);

// Decode one offline trial [num_bins, in_channels] and return JSON DecodeOutput.
char* bci_fettuccine_decode_json(bci_fettuccine_handle_t* handle,
                                 const float* spikes,
                                 uint32_t num_bins,
                                 uint32_t in_channels,
                                 int32_t day_id,
                                 uint32_t max_tokens,
                                 uint32_t beam,
                                 char* err_buf,
                                 size_t err_buf_len);

#ifdef __cplusplus
}
#endif
