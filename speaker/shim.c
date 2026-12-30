#include <AudioToolbox/AudioToolbox.h>
#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <string.h>

enum { SAMPLE_RATE = 24000, BYTES_PER_SAMPLE = 2, BLOCKS_PER_SECOND = 8, SECONDS_AHEAD = 4 };
enum { BLOCK_BYTES = SAMPLE_RATE * BYTES_PER_SAMPLE / BLOCKS_PER_SECOND, BLOCKS = BLOCKS_PER_SECOND * SECONDS_AHEAD };
static const int64_t LONGEST_WAIT_NS = 3 * SECONDS_AHEAD * (int64_t)NSEC_PER_SEC;

typedef struct {
    AudioQueueRef queue;
    AudioQueueBufferRef blocks[BLOCKS];
    size_t next;
    bool is_started;
    dispatch_semaphore_t free_blocks;
    dispatch_semaphore_t stopped;
} Speaker;

static Speaker *speaker_of(uint64_t handle) {
    return (Speaker *)(uintptr_t)handle;
}

static void block_was_played(void *speaker, AudioQueueRef queue, AudioQueueBufferRef block) {
    dispatch_semaphore_signal(((Speaker *)speaker)->free_blocks);
}

static void running_changed(void *speaker, AudioQueueRef queue, AudioQueuePropertyID property) {
    UInt32 is_running = 0, bytes = sizeof is_running;
    AudioQueueGetProperty(queue, property, &is_running, &bytes);
    if (!is_running) dispatch_semaphore_signal(((Speaker *)speaker)->stopped);
}

static int32_t wait_for(dispatch_semaphore_t event) {
    return dispatch_semaphore_wait(event, dispatch_time(DISPATCH_TIME_NOW, LONGEST_WAIT_NS)) ? kAudioQueueErr_CannotStart : 0;
}

void ks_close(uint64_t handle) {
    Speaker *s = speaker_of(handle);
    if (s->queue) AudioQueueDispose(s->queue, true);
    dispatch_release(s->free_blocks);
    dispatch_release(s->stopped);
    free(s);
}

int32_t ks_open(uint64_t *handle) {
    Speaker *s = calloc(1, sizeof *s);
    s->free_blocks = dispatch_semaphore_create(0);
    s->stopped = dispatch_semaphore_create(0);
    AudioStreamBasicDescription format = {
        .mSampleRate = SAMPLE_RATE,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
        .mBytesPerPacket = BYTES_PER_SAMPLE,
        .mFramesPerPacket = 1,
        .mBytesPerFrame = BYTES_PER_SAMPLE,
        .mChannelsPerFrame = 1,
        .mBitsPerChannel = 8 * BYTES_PER_SAMPLE,
    };
    int32_t status = AudioQueueNewOutput(&format, block_was_played, s, NULL, NULL, 0, &s->queue);
    if (!status) status = AudioQueueAddPropertyListener(s->queue, kAudioQueueProperty_IsRunning, running_changed, s);
    for (int i = 0; i < BLOCKS && !status; i++) {
        status = AudioQueueAllocateBuffer(s->queue, BLOCK_BYTES, &s->blocks[i]);
        dispatch_semaphore_signal(s->free_blocks);
    }
    if (status) {
        ks_close((uint64_t)(uintptr_t)s);
        return status;
    }
    *handle = (uint64_t)(uintptr_t)s;
    return 0;
}

int32_t ks_play(uint64_t handle, const uint8_t *pcm, size_t bytes) {
    Speaker *s = speaker_of(handle);
    for (size_t at = 0; at < bytes;) {
        size_t n = bytes - at < BLOCK_BYTES ? bytes - at : BLOCK_BYTES;
        int32_t status = wait_for(s->free_blocks);
        if (status) return status;
        AudioQueueBufferRef block = s->blocks[s->next];
        memcpy(block->mAudioData, pcm + at, n);
        block->mAudioDataByteSize = (UInt32)n;
        status = AudioQueueEnqueueBuffer(s->queue, block, 0, NULL);
        if (status) return status;
        s->next = (s->next + 1) % BLOCKS;
        at += n;
        if (!s->is_started) {
            status = AudioQueueStart(s->queue, NULL);
            if (status) return status;
            s->is_started = true;
        }
    }
    return 0;
}

int32_t ks_finish(uint64_t handle) {
    Speaker *s = speaker_of(handle);
    if (!s->is_started) return 0;
    int32_t status = AudioQueueStop(s->queue, false);
    return status ? status : wait_for(s->stopped);
}
