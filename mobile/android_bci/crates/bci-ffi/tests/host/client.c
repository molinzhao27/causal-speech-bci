// A real C11 consumer of the unchanged public headers.
#include "bci/c_api_extensions.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(BCI_C_API_EXTENSIONS_VERSION == 3, "expected v3");
_Static_assert(sizeof(bci_error_code_t) == 4, "expected a C int");
_Static_assert(offsetof(bci_fd_entry_t, fd) == sizeof(void *), "fd layout");
_Static_assert(offsetof(bci_studio_options_t, ctc_threshold) == 20, "threshold layout");
_Static_assert(offsetof(bci_studio_options_t, pipeline_cache_path) ==
                   (sizeof(void *) == 8 ? 40 : 36), "cache layout");
_Static_assert(sizeof(bci_studio_options_t) == (sizeof(void *) == 8 ? 48 : 40), "options size");

static char error[1024];

static void expect_json(char *data, const char *key) {
    if (!data) fprintf(stderr, "%s\n", error);
    assert(data && strstr(data, key));
    assert(bci_last_error_code() == BCI_OK);
    bci_free_string(data);
}

int main(int argc, char **argv) {
    assert(argc == 4);
    char corpus[4096];
    int size = snprintf(corpus, sizeof(corpus), "%s/corpus.json", argv[1]);
    assert(size > 0 && (size_t)size < sizeof(corpus));
    expect_json(bci_probe_capabilities_json(), "\"cpu\"");
    assert(!bci_cpu_refresh_affinity(error, sizeof(error)));
    bci_studio_options_t opts = {0};
    opts.beam = 3;
    bci_studio_handle_t *studio = bci_studio_open(argv[1], NULL, 0, NULL, NULL, 0, &opts,
                                                  error, sizeof(error));
    assert(studio);
    assert(!bci_studio_reset(studio, 8));
    assert(!bci_studio_set_fast_int8(studio, 1, error, sizeof(error)));
    assert(!bci_studio_set_qwen_cache_path(studio, NULL, error, sizeof(error)));
    assert(bci_studio_set_incremental_qwen(studio, 1, error, sizeof(error)) < 0);
    assert(bci_last_error_code() == BCI_ERROR_INVALID_ARGUMENT);
    assert(!bci_studio_set_turn_rescore(studio, argv[2], NULL, 0, 1, error, sizeof(error)));
    assert(!bci_studio_set_incremental_qwen(studio, 1, error, sizeof(error)));
    assert(!bci_studio_set_live_qwen_rescore(studio, 1, .6, .15, 1, error, sizeof(error)));
    assert(bci_studio_set_live_qwen_rescore(studio, 1, .6, NAN, 0, error, sizeof(error)) < 0);
    assert(bci_last_error_code() == BCI_ERROR_INVALID_ARGUMENT);
    expect_json(bci_studio_run_benchmark_json(studio, corpus, 0, "turn_rescore", error, sizeof(error)),
                "\"incremental_qwen\":true");
    assert(!bci_studio_set_live_qwen_rescore(studio, 0, 0., 0., 0, error, sizeof(error)));
    assert(!bci_studio_set_incremental_qwen(studio, 0, error, sizeof(error)));
    assert(!bci_studio_set_turn_rescore(studio, NULL, NULL, 0, 0, error, sizeof(error)));

    float x[16 * 128] = {0};
    x[0] = INFINITY;
    assert(!bci_studio_step_json(studio, x, 16, 128, 8, 0, error, sizeof(error)));
    assert(bci_last_error_code() == BCI_ERROR_INVALID_ARGUMENT && error[0]);
    x[0] = 0;
    expect_json(bci_studio_step_json(studio, x, 16, 128, 8, 0, error, sizeof(error)), "\"is_eof\":false");
    assert(!bci_studio_reset_ex(studio, 3, error, sizeof(error)));
    expect_json(bci_studio_step_mixed_json(studio, x, 16, 128, 8, 15, 1, error, sizeof(error)),
                "\"awake\":false");
    assert(!bci_studio_cancel_benchmark(studio));
    expect_json(bci_studio_run_benchmark_json(studio, corpus, 0, "greedy", error, sizeof(error)),
                "\"split\":\"val\"");
    bci_studio_close(studio);

    bci_fettuccine_handle_t *offline = bci_fettuccine_open(argv[3], NULL, 0, 0, NULL, error, sizeof(error));
    assert(offline);
    assert(bci_fettuccine_set_pre_adapter_ex(offline, 1, x, 1, NULL, 0, NULL, 0, error, sizeof(error)) < 0);
    assert(!bci_fettuccine_set_pre_adapter(offline, 0, NULL, 0, NULL, 0, NULL, 0));
    expect_json(bci_fettuccine_decode_json(offline, x, 16, 128, 8, 4, 1, error, sizeof(error)), "\"token_ids\"");
    bci_fettuccine_close(offline);
    puts("C11 client passed all 22 exports");
    return 0;
}
