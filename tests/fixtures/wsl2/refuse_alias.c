#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

enum { cuda_success = 0, cuda_error_not_supported = 801, cuda_host_register_mapped = 2 };
static _Atomic(void*) registered_range;
static _Atomic int alias_refused;
static _Atomic int unregister_succeeded;

int cudaHostRegister(void* ptr, size_t bytes, unsigned flags) {
    int (*real_register)(void*, size_t, unsigned) = dlsym(RTLD_NEXT, "cudaHostRegister");
    if (!real_register) abort();
    const int result = real_register(ptr, bytes, flags);
    if (result == cuda_success && (flags & cuda_host_register_mapped) && bytes >= (8ull << 30)) {
        void* expected = NULL;
        if (atomic_compare_exchange_strong(&registered_range, &expected, ptr))
            fprintf(stderr, "test fixture: registered %zu bytes before alias refusal\n", bytes);
    }
    return result;
}

int cudaHostGetDevicePointer(void** device, void* host, unsigned flags) {
    if (host == atomic_load(&registered_range)) {
        *device = NULL;
        atomic_store(&alias_refused, 1);
        fprintf(stderr, "test fixture: refusing large registered RAM alias\n");
        return cuda_error_not_supported;
    }
    int (*real_alias)(void**, void*, unsigned) = dlsym(RTLD_NEXT, "cudaHostGetDevicePointer");
    if (!real_alias) abort();
    return real_alias(device, host, flags);
}

int cudaHostUnregister(void* host) {
    int (*real_unregister)(void*) = dlsym(RTLD_NEXT, "cudaHostUnregister");
    if (!real_unregister) abort();
    const int tracked = host == atomic_load(&registered_range);
    const int result = real_unregister(host);
    if (tracked) {
        fprintf(stderr, "test fixture: registered range cleanup returned %d\n", result);
        if (result == cuda_success) {
            atomic_store(&unregister_succeeded, 1);
            atomic_store(&registered_range, NULL);
        }
    }
    return result;
}

__attribute__((destructor)) static void verify_alias_refusal_cleanup(void) {
    const int passed = atomic_load(&alias_refused) && atomic_load(&unregister_succeeded) &&
                       atomic_load(&registered_range) == NULL;
    if (!passed) {
        fprintf(stderr, "test fixture: FAIL: no complete alias-refusal cleanup was observed\n");
        abort();
    }
    fprintf(stderr, "test fixture: PASS: alias refusal cleaned up the registered range\n");
}