// Minimal activity collector: concurrent kernels, copies and only attribution/
// synchronization APIs. No API polling/event-management trace, stacks or NVTX.
#include <cupti.h>
#include <cupti_runtime_cbid.h>
#include <cupti_driver_cbid.h>
#include <cxxabi.h>
#include <unistd.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct Record {
    uint64_t start, end;
    uint32_t kind, tid, correlation, device, name, copy;
};
static_assert(sizeof(Record) == 40, "binary schema");
static std::mutex mutex_;
static std::vector<Record> records;
static std::vector<std::string> names;
static std::unordered_map<std::string, uint32_t> name_ids;
static std::vector<uint32_t> runtime_ids, driver_ids;
static uint64_t dropped = 0, invalid = 0;
static int error_code = 0;
static bool started = false;

static uint64_t CUPTIAPI timestamp() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ULL + t.tv_nsec;
}
static bool check(CUptiResult status) {
    if (status == CUPTI_SUCCESS) return true;
    const char *message = nullptr;
    cuptiGetResultString(status, &message);
    std::fprintf(stderr, "minimal CUPTI error %d: %s\n", int(status), message ? message : "unknown");
    error_code = int(status);
    return false;
}
static uint32_t intern(const char *name) {
    std::string key(name ? name : "unknown");
    auto found = name_ids.find(key);
    if (found != name_ids.end()) return found->second;
    uint32_t id = names.size();
    name_ids.emplace(key, id);
    names.push_back(std::move(key));
    return id;
}
static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *maximum) {
    *size = 4 * 1024 * 1024;
    *maximum = 0;
    if (posix_memalign(reinterpret_cast<void **>(buffer), 8, *size)) {
        *buffer = nullptr; *size = 0; error_code = -1;
    }
}
static void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *buffer,
                              size_t, size_t valid_size) {
    std::lock_guard<std::mutex> guard(mutex_);
    CUpti_Activity *activity = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, valid_size, &activity)) == CUPTI_SUCCESS) {
        Record row{};
        switch (activity->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            const auto *k = reinterpret_cast<const CUpti_ActivityKernel10 *>(activity);
            row = {k->start, k->end, 2, 0, k->correlationId, k->deviceId, intern(k->name), 0};
            break;
        }
        case CUPTI_ACTIVITY_KIND_RUNTIME:
        case CUPTI_ACTIVITY_KIND_DRIVER: {
            const auto *api = reinterpret_cast<const CUpti_ActivityAPI *>(activity);
            const char *name = nullptr;
            auto domain = activity->kind == CUPTI_ACTIVITY_KIND_RUNTIME
                ? CUPTI_CB_DOMAIN_RUNTIME_API : CUPTI_CB_DOMAIN_DRIVER_API;
            if (!check(cuptiGetCallbackName(domain, api->cbid, &name))) continue;
            row = {api->start, api->end, 1, api->threadId, api->correlationId, 0, intern(name), 0};
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            const auto *copy = reinterpret_cast<const CUpti_ActivityMemcpy6 *>(activity);
            row = {copy->start, copy->end, 3, 0, copy->correlationId, copy->deviceId, 0, copy->copyKind};
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY2: {
            const auto *copy = reinterpret_cast<const CUpti_ActivityMemcpyPtoP4 *>(activity);
            row = {copy->start, copy->end, 3, 0, copy->correlationId, copy->deviceId, 0, copy->copyKind};
            break;
        }
        default: continue;
        }
        if (!row.start || row.end < row.start) { ++invalid; continue; }
        records.push_back(row);
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) check(status);
    size_t lost = 0;
    if (check(cuptiActivityGetNumDroppedRecords(context, stream, &lost))) dropped += lost;
    std::free(buffer);
}
static bool required(const char *name) {
    return name && (std::strstr(name, "Launch") || std::strstr(name, "Memcpy")
                     || std::strstr(name, "Synchronize"));
}

extern "C" int minimal_start() {
    if (started) return -2;
    records.reserve(1200000);
    if (!check(cuptiActivityRegisterTimestampCallback(timestamp)) ||
        !check(cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM)) ||
        !check(cuptiActivityRegisterCallbacks(request, complete))) return error_code;
    // Configure GPU activity before the final API selection. Applying the same
    // API filter after GPU kinds are enabled worked in the isolated CUDA probe.
    if (!check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)) ||
        !check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY)) ||
        !check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY2))) return error_code;
    // Start from enabled kinds, then ONLY disable unwanted cbids. On the
    // deployed CUPTI13.0.1, mixing per-cbid enable calls into this loop produced
    // no API records; global enable + denylist was verified on real CUDA ops.
    // Do not globally re-enable a kind after filtering (it resets the filter).
    if (!check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME)) ||
        !check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER))) return error_code;
    for (uint32_t id = 0; id < CUPTI_RUNTIME_TRACE_CBID_SIZE; ++id) {
        const char *name = nullptr;
        if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, id, &name) == CUPTI_SUCCESS) {
            if (required(name)) runtime_ids.push_back(id);
            else if (!check(cuptiActivityEnableRuntimeApi(id, 0))) return error_code;
        }
    }
    for (uint32_t id = 0; id < CUPTI_DRIVER_TRACE_CBID_SIZE; ++id) {
        const char *name = nullptr;
        if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, id, &name) == CUPTI_SUCCESS) {
            if (required(name)) driver_ids.push_back(id);
            else if (!check(cuptiActivityEnableDriverApi(id, 0))) return error_code;
        }
    }
    started = true;
    return 0;
}

extern "C" int minimal_finish(const char *prefix) {
    if (!started) return -3;
    // The unchanged runner has already synchronized its GPU outside the window.
    check(cuptiActivityFlushAll(0));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_DRIVER));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY2));
    check(cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> guard(mutex_);
    std::string base(prefix);
    FILE *file = std::fopen((base + ".bin").c_str(), "wbx");
    if (!file) return -4;
    bool good = std::fwrite(records.data(), sizeof(Record), records.size(), file) == records.size();
    good = std::fclose(file) == 0 && good;
    file = std::fopen((base + ".names").c_str(), "wbx");
    if (!file) return -5;
    for (const auto &name : names) {
        int status = 0;
        char *demangled = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
        const char *value = status == 0 ? demangled : name.c_str();
        uint32_t length = std::strlen(value);
        good = std::fwrite(&length, 4, 1, file) == 1 && good;
        good = std::fwrite(value, 1, length, file) == length && good;
        std::free(demangled);
    }
    good = std::fclose(file) == 0 && good;
    file = std::fopen((base + ".status.json").c_str(), "wx");
    if (!file) return -6;
    std::fprintf(file, "{\"pid\":%d,\"records\":%zu,\"dropped\":%llu,\"invalid\":%llu,"
        "\"error_code\":%d,\"runtime_apis_enabled\":%zu,\"driver_apis_enabled\":%zu,"
        "\"clock\":\"CLOCK_MONOTONIC\",\"concurrent_kernel\":true,\"API_allowlist\":\"Launch|Memcpy|Synchronize\"}\n",
        getpid(), records.size(), (unsigned long long)dropped, (unsigned long long)invalid,
        error_code, runtime_ids.size(), driver_ids.size());
    good = std::fclose(file) == 0 && good;
    started = false;
    return !good ? -7 : error_code ? error_code : dropped || invalid ? -8 : 0;
}
