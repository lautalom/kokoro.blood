#import <Metal/Metal.h>
#include <stdint.h>
#include <sys/mman.h>

enum { MAX_SLOTS = 9, MAX_ARGS = 16, HOST_PAGE = 16384 };
static const uint64_t ARENA_ADDRESS_SPACE = 1ull << 36;

typedef struct {
    uint32_t pipeline;
    uint32_t needs_barrier;
    uint32_t counts_threads;
    uint32_t slot_count;
    uint32_t grid[2];
    uint32_t group[2];
    uint32_t scratch_bytes;
    uint32_t args_bytes;
    uint32_t in_arena[MAX_SLOTS];
    uint32_t args[MAX_ARGS];
    uint32_t reserved;
    uint64_t offset[MAX_SLOTS];
} Dispatch;

static const unsigned char SHADER_SOURCE[] = {
#embed "kernels.metal"
};

@interface KBEngine : NSObject {
  @public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLBuffer> weights;
    uint8_t *memory;
    id<MTLBuffer> arena;
    NSArray<id<MTLComputePipelineState>> *pipelines;
}
@end
@implementation KBEngine
- (void)dealloc {
    arena = nil;
    if (memory) munmap(memory, ARENA_ADDRESS_SPACE);
}
@end

static KBEngine *engine_of(uint64_t handle) {
    return (__bridge KBEngine *)(void *)handle;
}

static int32_t report(NSString *what, NSError *cause, uint8_t *message, size_t capacity) {
    NSString *text = cause ? [NSString stringWithFormat:@"%@: %@", what, cause.localizedDescription] : what;
    NSData *utf8 = [text dataUsingEncoding:NSUTF8StringEncoding];
    size_t n = MIN(utf8.length, capacity);
    memcpy(message, utf8.bytes, n);
    return -(int32_t)MAX(n, 1);
}

int32_t kb_open(const uint8_t *mapped, size_t bytes, uint64_t *handle, uint8_t *message, size_t capacity) {
    @autoreleasepool {
        KBEngine *e = [KBEngine new];
        e->device = MTLCreateSystemDefaultDevice();
        if (!e->device) return report(@"this Mac has no Metal device", nil, message, capacity);
        if (![e->device supportsFamily:MTLGPUFamilyMetal4]) return report(@"this needs Metal 4, which came with macOS 26, and this Mac does not offer it", nil, message, capacity);
        if ((uintptr_t)mapped % HOST_PAGE || bytes % HOST_PAGE) return report(@"the weights are not page-aligned mapped memory", nil, message, capacity);
        e->weights = [e->device newBufferWithBytesNoCopy:(void *)mapped length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!e->weights) return report(@"Metal could not wrap the mapped weights", nil, message, capacity);
        void *memory = mmap(NULL, ARENA_ADDRESS_SPACE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
        if (memory == MAP_FAILED) return report(@"macOS did not grant address space for the working memory", nil, message, capacity);
        e->memory = memory;
        e->queue = [e->device newCommandQueue];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        NSString *source = [[NSString alloc] initWithBytes:SHADER_SOURCE length:sizeof SHADER_SOURCE encoding:NSUTF8StringEncoding];
        NSError *cause = nil;
        e->library = [e->device newLibraryWithSource:source options:options error:&cause];
        if (!e->library) return report(@"the Metal shaders did not compile", cause, message, capacity);
        *handle = (uint64_t)CFBridgingRetain(e);
        return 0;
    }
}

int32_t kb_pipelines(uint64_t handle, const uint8_t *names, size_t names_bytes, uint8_t *message, size_t capacity) {
    @autoreleasepool {
        KBEngine *e = engine_of(handle);
        NSString *joined = [[NSString alloc] initWithBytes:names length:names_bytes encoding:NSUTF8StringEncoding];
        NSArray<NSString *> *wanted = [joined componentsSeparatedByString:@" "];
        NSMutableArray *built = [NSMutableArray new];
        for (NSUInteger i = 0; i < wanted.count; i++) [built addObject:NSNull.null];
        __block NSString *failed = nil;
        __block NSError *cause = nil;
        dispatch_apply(wanted.count, DISPATCH_APPLY_AUTO, ^(size_t i) {
            NSError *why = nil;
            id<MTLFunction> function = [e->library newFunctionWithName:wanted[i]];
            id state = function ? [e->device newComputePipelineStateWithFunction:function error:&why] : nil;
            @synchronized(built) {
                if (state) {
                    built[i] = state;
                } else {
                    failed = wanted[i];
                    cause = why;
                }
            }
        });
        if (failed) return report([@"Metal could not build the kernel " stringByAppendingString:failed], cause, message, capacity);
        e->pipelines = built;
        return 0;
    }
}

int32_t kb_reserve(uint64_t handle, uint64_t bytes, uint8_t *message, size_t capacity) {
    @autoreleasepool {
        KBEngine *e = engine_of(handle);
        if (e->arena.length >= bytes) return 0;
        uint64_t pages = (bytes + HOST_PAGE - 1) / HOST_PAGE * HOST_PAGE;
        e->arena = pages > ARENA_ADDRESS_SPACE ? nil : [e->device newBufferWithBytesNoCopy:e->memory length:pages options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil];
        if (!e->arena) return report([NSString stringWithFormat:@"Metal could not allocate %llu bytes", bytes], nil, message, capacity);
        return 0;
    }
}

uint64_t kb_arena_bytes(uint64_t handle) {
    return engine_of(handle)->arena.length;
}

void kb_write(uint64_t handle, uint64_t offset, const uint32_t *from, size_t words) {
    memcpy((uint8_t *)engine_of(handle)->arena.contents + offset, from, words * sizeof *from);
}

int32_t kb_read(uint64_t handle, uint64_t offset, float *to, size_t count, uint8_t *message, size_t capacity) {
    memcpy(to, (uint8_t *)engine_of(handle)->arena.contents + offset, count * sizeof *to);
    return 0;
}

int32_t kb_run(uint64_t handle, const Dispatch *list, size_t count, uint8_t *message, size_t capacity) {
    @autoreleasepool {
        KBEngine *e = engine_of(handle);
        for (size_t i = 0; i < count; i++) {
            NSUInteger limit = e->pipelines[list[i].pipeline].maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)list[i].group[0] * list[i].group[1] > limit) return report([NSString stringWithFormat:@"this GPU runs at most %lu threads in a group, too few for kernel %u", (unsigned long)limit, list[i].pipeline], nil, message, capacity);
        }
        id<MTLCommandBuffer> commands = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return report(@"Metal could not create a command encoder", nil, message, capacity);
        for (size_t i = 0; i < count; i++) {
            const Dispatch *d = &list[i];
            if (d->needs_barrier) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:e->pipelines[d->pipeline]];
            for (uint32_t s = 0; s < d->slot_count; s++) {
                [encoder setBuffer:d->in_arena[s] ? e->arena : e->weights offset:d->offset[s] atIndex:s];
            }
            if (d->args_bytes) [encoder setBytes:d->args length:d->args_bytes atIndex:d->slot_count];
            if (d->scratch_bytes) [encoder setThreadgroupMemoryLength:d->scratch_bytes atIndex:0];
            MTLSize grid = MTLSizeMake(d->grid[0], d->grid[1], 1);
            MTLSize group = MTLSizeMake(d->group[0], d->group[1], 1);
            if (d->counts_threads) {
                [encoder dispatchThreads:grid threadsPerThreadgroup:group];
            } else {
                [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
            }
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return report(@"the GPU did not finish", commands.error, message, capacity);
        return 0;
    }
}

void kb_close(uint64_t handle) {
    @autoreleasepool {
        CFRelease((void *)handle);
    }
}
