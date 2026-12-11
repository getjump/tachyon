//! Objective-C shim that runs one kernel from `tachyon.metallib` on the default
//! Metal device.
//!
//! Keeping this out of Rust avoids a dependency on an Objective-C crate for a
//! handful of calls; the exported C surface is two functions and one struct
//! layout. Every buffer is shared-storage: bytes are uploaded before the
//! dispatch and copied back after it, so a test can read its results directly.
//!
//! A missing device is not an error: `tachyon_metal_available` returns 0 and the
//! parity test skips.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    void *data;
    size_t len;
} tachyon_buffer;

typedef struct {
    uint32_t x;
    uint32_t y;
    uint32_t z;
} tachyon_dim3;

static void set_error(char *err, size_t err_len, NSString *message) {
    if (err == NULL || err_len == 0) {
        return;
    }
    const char *utf8 = message.UTF8String;
    snprintf(err, err_len, "%s", utf8 != NULL ? utf8 : "unknown Metal error");
}

int tachyon_metal_available(void) {
    @autoreleasepool {
        static id<MTLDevice> device = nil;
        if (device == nil) {
            device = MTLCreateSystemDefaultDevice();
        }
        return device != nil ? 1 : 0;
    }
}

/// Dispatches `kernel_name` from the metallib in `lib` over `grid` threadgroups
/// of `threadgroup` threads. Buffer `i` is bound to `[[buffer(i)]]`; its contents
/// are uploaded before the dispatch and copied back after it.
///
/// Returns 0 on success, 1 on a device or compile error, 2 on an execution error.
int tachyon_metal_run(const uint8_t *lib,
                      size_t lib_len,
                      const char *kernel_name,
                      tachyon_buffer *buffers,
                      size_t buffer_count,
                      tachyon_dim3 grid,
                      tachyon_dim3 threadgroup,
                      char *err,
                      size_t err_len) {
    @autoreleasepool {
        static id<MTLDevice> device = nil;
        static id<MTLCommandQueue> queue = nil;
        if (device == nil) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueue];
        }
        if (device == nil) {
            set_error(err, err_len, @"no Metal device");
            return 1;
        }
        if (buffer_count > 32) {
            set_error(err, err_len, @"too many buffers");
            return 1;
        }

        dispatch_data_t data =
            dispatch_data_create(lib, lib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
        if (library == nil) {
            set_error(err, err_len, error != nil ? error.localizedDescription
                                                 : @"newLibraryWithData failed");
            return 1;
        }

        id<MTLFunction> function =
            [library newFunctionWithName:[NSString stringWithUTF8String:kernel_name]];
        if (function == nil) {
            set_error(err, err_len, @"kernel not found in library");
            return 1;
        }

        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            set_error(err, err_len, error != nil ? error.localizedDescription
                                                 : @"pipeline creation failed");
            return 1;
        }

        id<MTLBuffer> mtl_buffers[32];
        for (size_t i = 0; i < buffer_count; ++i) {
            mtl_buffers[i] = [device newBufferWithBytes:buffers[i].data
                                                 length:buffers[i].len
                                                options:MTLResourceStorageModeShared];
            if (mtl_buffers[i] == nil) {
                set_error(err, err_len, @"buffer allocation failed");
                return 1;
            }
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < buffer_count; ++i) {
            [encoder setBuffer:mtl_buffers[i] offset:0 atIndex:i];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
                threadsPerThreadgroup:MTLSizeMake(threadgroup.x, threadgroup.y, threadgroup.z)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];

        if (command.error != nil) {
            set_error(err, err_len, command.error.localizedDescription);
            return 2;
        }

        for (size_t i = 0; i < buffer_count; ++i) {
            memcpy(buffers[i].data, mtl_buffers[i].contents, buffers[i].len);
        }
        return 0;
    }
}
