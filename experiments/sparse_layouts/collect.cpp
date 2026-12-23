// Count live bytes requested by this Mojo executable, excluding prebuilt
// inputs and the profiler itself. Use only with a single APN worker.
// The two linker symbols and signatures are specific to Mojo 1.3 on Linux.
#include <algorithm>
#include <cstddef>
#include <unordered_map>

static size_t live, peak;
#ifdef PROFILE
static thread_local bool active;
static std::unordered_map<void *, size_t> sizes;

extern "C" void *__real_KGEN_CompilerRT_AlignedAlloc(size_t, size_t);
extern "C" void __real_KGEN_CompilerRT_AlignedFree(void *);

static void *record_allocation(void *p, size_t bytes) {
    if (active && p && bytes) {
        sizes[p] = bytes;
        live += bytes;
        peak = std::max(peak, live);
    }
    return p;
}

static void record_release(void *p) {
    if (active) {
        auto it = sizes.find(p);
        if (it != sizes.end()) {
            live -= it->second;
            sizes.erase(it);
        }
    }
}

extern "C" void *__wrap_KGEN_CompilerRT_AlignedAlloc(size_t alignment, size_t bytes) {
    return record_allocation(__real_KGEN_CompilerRT_AlignedAlloc(alignment, bytes), bytes);
}

extern "C" void __wrap_KGEN_CompilerRT_AlignedFree(void *p) {
    record_release(p);
    __real_KGEN_CompilerRT_AlignedFree(p);
}

#ifdef PROFILE_MALLOC
// APN's shared integer magnitudes also allocate directly through libc.
extern "C" void *__real_malloc(size_t);
extern "C" void __real_free(void *);

extern "C" void *__wrap_malloc(size_t bytes) {
    return record_allocation(__real_malloc(bytes), bytes);
}

extern "C" void __wrap_free(void *p) {
    record_release(p);
    __real_free(p);
}
#endif
#endif

extern "C" void profile_begin() {
#ifdef PROFILE
    sizes.clear();
    peak = live = 0;
    active = true;
#endif
}

extern "C" size_t profile_end() {
#ifdef PROFILE
    active = false;
#endif
    return live;
}

extern "C" size_t profile_peak() { return peak; }
extern "C" size_t profile_live() { return live; }
