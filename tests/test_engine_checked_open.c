/* Regression coverage for the non-terminating engine API used by embedded
 * hosts. Fatal model-loading failures must return through the checked API. */

#define DS4_TEST_HOOKS
#include "../ds4.c"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (line %d)\n", msg, __LINE__); \
        failures++; \
    } \
} while (0)

static void test_invalid_model_does_not_terminate_host(void) {
    fprintf(stderr, "RUN: invalid model does not terminate host\n");
    char directory[] = "/tmp/ds4-checked-open-XXXXXX";
    CHECK(mkdtemp(directory) != NULL, "create temporary directory");
    if (failures != 0) return;

    char model_path[512];
    char lock_path[512];
    snprintf(model_path, sizeof(model_path), "%s/partial.gguf", directory);
    snprintf(lock_path, sizeof(lock_path), "%s/ds4.lock", directory);

    FILE *model = fopen(model_path, "wb");
    CHECK(model != NULL, "create partial model");
    if (!model) return;
    const unsigned char invalid_gguf[64] = {0};
    CHECK(fwrite(invalid_gguf, sizeof(invalid_gguf), 1, model) == 1,
          "write partial model");
    CHECK(fclose(model) == 0, "close partial model");

    const pid_t child = fork();
    CHECK(child >= 0, "fork checked-open child");
    if (child == 0) {
        setenv("DS4_LOCK_FILE", lock_path, 1);
        ds4_engine_options options = {
            .model_path = model_path,
            .backend = DS4_BACKEND_CPU,
            .n_threads = 1,
        };
        ds4_engine *engine = NULL;
        char error[256] = {0};
        const int result = ds4_engine_open_checked(
                &engine, &options, error, sizeof(error));
        ds4_engine_close(engine);
        _exit(result != 0 && engine == NULL && error[0] != '\0' ? 0 : 2);
    }

    if (child > 0) {
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child, "wait for checked-open child");
        CHECK(WIFEXITED(status), "checked-open child exits normally");
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "checked open returns an error instead of terminating its host");
    }

    unlink(model_path);
    unlink(lock_path);
    rmdir(directory);
}

static void test_failed_open_preserves_existing_lock(void) {
    fprintf(stderr, "RUN: failed open preserves existing lock\n");
    char directory[] = "/tmp/ds4-checked-lock-XXXXXX";
    CHECK(mkdtemp(directory) != NULL, "create lock test directory");
    if (failures != 0) return;

    char model_path[512];
    char lock_path[512];
    snprintf(model_path, sizeof(model_path), "%s/missing.gguf", directory);
    snprintf(lock_path, sizeof(lock_path), "%s/ds4.lock", directory);

    const pid_t child = fork();
    CHECK(child >= 0, "fork lock-ownership child");
    if (child == 0) {
        setenv("DS4_LOCK_FILE", lock_path, 1);
        const bool claimed = ds4_test_instance_lock_claim();
        ds4_engine_options options = {
            .model_path = model_path,
            .backend = DS4_BACKEND_CPU,
            .n_threads = 1,
        };
        ds4_engine *engine = NULL;
        char error[256] = {0};
        const int result = ds4_engine_open_checked(
                &engine, &options, error, sizeof(error));
        const bool original_lock_survived =
            ds4_test_instance_lock_is_held();
        ds4_engine_close(engine);
        ds4_test_instance_lock_release();
        _exit(claimed && result != 0 && engine == NULL &&
              original_lock_survived ? 0 : 3);
    }

    if (child > 0) {
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child, "wait for lock-ownership child");
        CHECK(WIFEXITED(status), "lock-ownership child exits normally");
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "failed checked open preserves the existing engine lock");
    }

    unlink(lock_path);
    rmdir(directory);
}

/* New upstream model validators must honor the same failure boundary used
 * by checked open, including validators that print their own diagnostics. */
static void test_model_validation_does_not_terminate_host(void) {
    fprintf(stderr, "RUN: model validation does not terminate host\n");
    const pid_t child = fork();
    if (child == 0) {
        char error[256] = {0};
        ds4_failure_scope scope = {
            .error = error,
            .error_length = sizeof(error),
        };
        g_ds4_failure_scope = &scope;
        const int result = setjmp(scope.jump);
        if (result == 0) {
            config_expect_epsilon("rms_norm_eps", 0.0f, 1.0e-6f);
            _exit(2);
        }
        g_ds4_failure_scope = NULL;
        _exit(result == 1 && error[0] != '\0' ? 0 : 3);
    }
    int status = 0;
    const pid_t waited = child > 0 ? waitpid(child, &status, 0) : -1;
    CHECK(child > 0, "fork model-validation child");
    CHECK(waited == child, "wait for model-validation child");
    CHECK(WIFEXITED(status), "model-validation child exits normally");
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "model validation returns through the checked-open failure boundary");
}

/* V4.1 array metadata is validated during checked engine loading. */
static void test_array_validation_does_not_terminate_host(void) {
    fprintf(stderr, "RUN: V4.1 array validation does not terminate host\n");
    const pid_t child = fork();
    if (child == 0) {
        char error[256] = {0};
        ds4_failure_scope scope = {.error = error, .error_length = sizeof(error)};
        g_ds4_failure_scope = &scope;
        const int result = setjmp(scope.jump);
        if (result == 0) {
            ds4_model model = {0};
            const uint32_t expected[] = {1};
            config_expect_u32_array(&model, "deepseek41.engram.layers", expected, 1);
            _exit(2);
        }
        g_ds4_failure_scope = NULL;
        _exit(result == 1 && error[0] != '\0' ? 0 : 3);
    }
    int status = 0;
    const pid_t waited = child > 0 ? waitpid(child, &status, 0) : -1;
    CHECK(child > 0, "fork array-validation child");
    CHECK(waited == child, "wait for array-validation child");
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "V4.1 validation returns through the checked-open failure boundary");
}

/* Runs one validation in a child and reports whether it failed through the
 * checked-open boundary. Exit status 2 means validation accepted the input. */
static int failure_boundary_status(void (*validate)(void)) {
    const pid_t child = fork();
    if (child == 0) {
        char error[256] = {0};
        ds4_failure_scope scope = {.error = error, .error_length = sizeof(error)};
        g_ds4_failure_scope = &scope;
        const int result = setjmp(scope.jump);
        if (result == 0) {
            validate();
            _exit(2);
        }
        g_ds4_failure_scope = NULL;
        _exit(result == 1 && error[0] != '\0' ? 0 : 3);
    }
    int status = 0;
    if (child <= 0 || waitpid(child, &status, 0) != child) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/* GGUF metadata held in memory, laid out as the model cursor reads it. */
typedef struct {
    uint8_t bytes[256];
    uint64_t used;
    ds4_kv kv[4];
    uint64_t n_kv;
} m5_metadata;

static void m5_put_u32(m5_metadata *md, const char *key, uint32_t value) {
    md->kv[md->n_kv++] = (ds4_kv){
        .key = {key, strlen(key)}, .type = GGUF_VALUE_UINT32, .value_pos = md->used,
    };
    memcpy(md->bytes + md->used, &value, sizeof(value));
    md->used += sizeof(value);
}

static void m5_put_string(m5_metadata *md, const char *key, const char *value) {
    const uint64_t len = strlen(value);
    md->kv[md->n_kv++] = (ds4_kv){
        .key = {key, strlen(key)}, .type = GGUF_VALUE_STRING, .value_pos = md->used,
    };
    memcpy(md->bytes + md->used, &len, sizeof(len));
    memcpy(md->bytes + md->used + sizeof(len), value, len);
    md->used += sizeof(len) + len;
}

static void m5_validate_config(m5_metadata *md) {
    const ds4_model model = {.map = md->bytes, .size = md->used, .kv = md->kv, .n_kv = md->n_kv};
    config_validate_mistral5_model(&model);
}

static void m5_unsupported_embedding(void) {
    m5_metadata md = {0};
    m5_put_u32(&md, "mistral5.embedding_length", DS4_SHAPE_MISTRAL5_NANO.n_embd + 1);
    m5_validate_config(&md);
}

static void m5_invalid_pattern_char(void) {
    m5_metadata md = {0};
    m5_put_u32(&md, "mistral5.embedding_length", DS4_SHAPE_MISTRAL5_NANO.n_embd);
    m5_put_string(&md, "mistral5.hybrid_layer_pattern", "MEx");
    m5_validate_config(&md);
}

static void m5_pattern_block_count_mismatch(void) {
    m5_metadata md = {0};
    m5_put_u32(&md, "mistral5.embedding_length", DS4_SHAPE_MISTRAL5_FLASH.n_embd);
    m5_put_string(&md, "mistral5.hybrid_layer_pattern", "*E");
    m5_put_u32(&md, "mistral5.block_count", DS4_SHAPE_MISTRAL5_FLASH.n_layer);
    m5_validate_config(&md);
}

static void m5_untyped_matrix(void) {
    tensor_expect_m5_matrix(NULL, 2, 1, 1, 0);
}

static void m5_layer_missing_tensors(void) {
    static ds4_weights weights;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_NANO;
    g_ds4_m5.n_blocks = 1;
    g_ds4_m5.block[0].mixer = 'M';
    weights_validate_mistral5_layout(&weights, 0, 0, false, false);
}

/* Mistral 5 metadata, tensor types and block layouts are validated during
 * checked engine loading. */
static void test_mistral5_validation_does_not_terminate_host(void) {
    fprintf(stderr, "RUN: Mistral 5 validation does not terminate host\n");
    CHECK(failure_boundary_status(m5_unsupported_embedding) == 0,
          "unsupported Mistral 5 embedding returns through the checked-open boundary");
    CHECK(failure_boundary_status(m5_invalid_pattern_char) == 0,
          "invalid Mistral 5 layer pattern returns through the checked-open boundary");
    CHECK(failure_boundary_status(m5_pattern_block_count_mismatch) == 0,
          "Mistral 5 pattern/block mismatch returns through the checked-open boundary");
    CHECK(failure_boundary_status(m5_untyped_matrix) == 0,
          "missing Mistral 5 matrix returns through the checked-open boundary");
    CHECK(failure_boundary_status(m5_layer_missing_tensors) == 0,
          "incomplete Mistral 5 block returns through the checked-open boundary");
}

static void shard_string(FILE *f, const char *s) {
    uint64_t len = strlen(s);
    fwrite(&len, sizeof(len), 1, f);
    fwrite(s, 1, len, f);
}

/* Three tiny GGUFs reach the split loader without needing trained weights. */
static void write_shard(const char *path, uint16_t index, int total) {
    FILE *f = fopen(path, "wb");
    CHECK(f, "create Qwen shard");
    if (!f) return;
    const uint32_t header[] = {DS4_GGUF_MAGIC, 3, 1, 0, 4, 0};
    fwrite(header, sizeof(header), 1, f);
    shard_string(f, "general.architecture");
    fwrite(&(uint32_t){GGUF_VALUE_STRING}, 4, 1, f);
    shard_string(f, "qwen4exp");
    shard_string(f, "split.count");
    fwrite(&(uint32_t){GGUF_VALUE_UINT16}, 4, 1, f);
    fwrite(&(uint16_t){3}, 2, 1, f);
    shard_string(f, "split.no");
    fwrite(&(uint32_t){GGUF_VALUE_UINT16}, 4, 1, f);
    fwrite(&index, 2, 1, f);
    shard_string(f, "split.tensors.count");
    fwrite(&(uint32_t){GGUF_VALUE_UINT32}, 4, 1, f);
    fwrite(&total, 4, 1, f);
    shard_string(f, index == 2 ? "per_layer_token_embd.weight" : index ? "b" : "a");
    const uint32_t tensor[] = {2, 128, 0, 1, 0, DS4_TENSOR_BF16, 0, 0};
    fwrite(tensor, sizeof(tensor), 1, f);
    CHECK(ftruncate(fileno(f), 1024) == 0, "size Qwen shard");
    CHECK(fclose(f) == 0, "close Qwen shard");
}

static void test_checked_split_failures(void) {
    char dir[] = "/tmp/ds4-shards-XXXXXX", paths[3][128], lock[128];
    CHECK(mkdtemp(dir), "create shard directory");
    snprintf(lock, sizeof(lock), "%s/lock", dir);
    for (int i = 0; i < 3; i++)
        snprintf(paths[i], sizeof(paths[i]), "%s/test-0000%d-of-00003.gguf", dir, i + 1);
    for (int bad = 0; bad <= 3; bad++) {
        for (int i = 0; i < 3; i++)
            write_shard(paths[i], i, bad == i ? 0 : 3);
        pid_t child = fork();
        if (child == 0) {
            setenv("DS4_LOCK_FILE", lock, 1);
            ds4_engine_options options = {.model_path = paths[0], .backend = DS4_BACKEND_CPU,
                                          .ssd_streaming = true, .n_threads = 1};
            ds4_engine *engine = NULL;
            char error[256];
            int before[4], after[4];
            for (int i = 0; i < 4; i++) before[i] = open("/dev/null", O_RDONLY);
            for (int i = 0; i < 4; i++) close(before[i]);
            int result = ds4_engine_open_checked(&engine, &options, error, sizeof(error));
            if (!result || engine) _exit(2);
            if (bad < 3 && !strstr(error, "inconsistent Qwen shard headers")) _exit(3);
            for (int i = 0; i < 4; i++) after[i] = open("/dev/null", O_RDONLY);
            _exit(before[3] >= 0 && !memcmp(before, after, sizeof(before)) ? 0 : 4);
        }
        int status = 0;
        CHECK(child > 0 && waitpid(child, &status, 0) == child, "wait for shard child");
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "checked split rejection clears output and releases shard descriptors");
    }
    for (int i = 0; i < 3; i++) unlink(paths[i]);
    unlink(lock);
    rmdir(dir);
}

/* Inject EOF after binding, without loading a multi-gigabyte network. */
static void test_ngram_short_read(void) {
    ds4_engine *engine = calloc(1, sizeof(*engine));
    ds4_tensor table = {.bytes = 256};
    ds4_engine_options options = {.ngrams_in_ram = true};
    engine->instance_lock_fd = open("/dev/null", O_RDONLY);
    engine->model.fd = engine->mtp_model.fd = engine->vision_model.fd = -1;
    engine->model.ngram_fd = open("/dev/null", O_RDONLY);
    engine->model.ngram_tensor = &table;
    CHECK(engine->instance_lock_fd >= 0 && engine->model.ngram_fd >= 0, "open EOF fixture");
    CHECK(engine_preload_ngrams(&engine, &options) == 1, "reject short n-gram read");
    CHECK(!engine, "clear failed engine after short n-gram read");
}

/* Preloading changes the host working set, not the mapped checkpoint. */
static void test_ngram_memory_plan(void) {
    ds4_engine *engine = calloc(1, sizeof(*engine));
    ds4_tensor table = {.bytes = 512};
    FILE *f = tmpfile();
    CHECK(f && !ftruncate(fileno(f), table.bytes), "create n-gram table");
    if (!f) return;
    engine->model.ngram_fd = fileno(f);
    engine->model.ngram_tensor = &table;
    engine->model.size = 8192;
    engine->backend = DS4_BACKEND_CPU;
    const uint64_t disk = ds4_engine_planned_memory_bytes(engine, 2048);
    CHECK(model_preload_ngrams(&engine->model), "preload n-gram table");
    CHECK(ds4_engine_planned_memory_bytes(engine, 2048) == disk + 512,
          "resident plan includes exactly one host copy of the n-grams");
    CHECK(ds4_engine_model_bytes(engine) == 8192, "mapped bytes exclude heap storage");
    free(engine->model.ngram_memory);
    fclose(f);
    free(engine);
}

int main(void) {
    test_ngram_memory_plan();
    test_ngram_short_read();
    test_checked_split_failures();
    test_mistral5_validation_does_not_terminate_host();
    test_array_validation_does_not_terminate_host();
    test_invalid_model_does_not_terminate_host();
    test_failed_open_preserves_existing_lock();
    test_model_validation_does_not_terminate_host();
    if (failures != 0) {
        fprintf(stderr, "test_engine_checked_open: %d failure(s)\n", failures);
        return 1;
    }
    fprintf(stderr, "test_engine_checked_open: PASS\n");
    return 0;
}
