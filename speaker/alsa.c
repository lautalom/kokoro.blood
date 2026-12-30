#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum { SAMPLE_RATE = 24000, BYTES_PER_SAMPLE = 2, SECONDS_AHEAD = 4 };
enum { PLAYBACK = 0, NONBLOCKING = 1, BLOCKING = 0, S16_LE = 2, INTERLEAVED = 3, MONO = 1, MAY_RESAMPLE = 1, QUIETLY = 1, PREPARED = 2 };
enum { ALSA_IS_MISSING = 1 };
static const unsigned BUFFER_US = SECONDS_AHEAD * 1000000;
static const int LONGEST_WAIT_MS = 3 * SECONDS_AHEAD * 1000;

typedef struct {
    void *library;
    void *pcm;
    int (*open)(void **, const char *, int, int);
    int (*set_params)(void *, int, int, unsigned, unsigned, int, unsigned);
    long (*writei)(void *, const void *, unsigned long);
    int (*wait)(void *, int);
    int (*recover)(void *, int, int);
    int (*state)(void *);
    int (*start)(void *);
    int (*nonblock)(void *, int);
    int (*drain)(void *);
    int (*close)(void *);
} Speaker;

static const struct { const char *name; size_t at; } FUNCTIONS[] = {
    {"snd_pcm_open", offsetof(Speaker, open)},
    {"snd_pcm_set_params", offsetof(Speaker, set_params)},
    {"snd_pcm_writei", offsetof(Speaker, writei)},
    {"snd_pcm_wait", offsetof(Speaker, wait)},
    {"snd_pcm_recover", offsetof(Speaker, recover)},
    {"snd_pcm_state", offsetof(Speaker, state)},
    {"snd_pcm_start", offsetof(Speaker, start)},
    {"snd_pcm_nonblock", offsetof(Speaker, nonblock)},
    {"snd_pcm_drain", offsetof(Speaker, drain)},
    {"snd_pcm_close", offsetof(Speaker, close)},
};

static Speaker *speaker_of(uint64_t handle) {
    return (Speaker *)(uintptr_t)handle;
}

void ks_close(uint64_t handle) {
    Speaker *s = speaker_of(handle);
    if (s->pcm) s->close(s->pcm);
    if (s->library) dlclose(s->library);
    free(s);
}

static int32_t load(Speaker *s) {
    s->library = dlopen("libasound.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!s->library) return ALSA_IS_MISSING;
    for (size_t i = 0; i < sizeof FUNCTIONS / sizeof *FUNCTIONS; i++) {
        void *function = dlsym(s->library, FUNCTIONS[i].name);
        if (!function) return ALSA_IS_MISSING;
        *(void **)((char *)s + FUNCTIONS[i].at) = function;
    }
    return 0;
}

int32_t ks_open(uint64_t *handle) {
    Speaker *s = calloc(1, sizeof *s);
    if (!s) return -ENOMEM;
    int32_t status = load(s);
    if (!status) status = s->open(&s->pcm, "default", PLAYBACK, NONBLOCKING);
    if (!status) status = s->set_params(s->pcm, S16_LE, INTERLEAVED, MONO, SAMPLE_RATE, MAY_RESAMPLE, BUFFER_US);
    if (status) {
        ks_close((uint64_t)(uintptr_t)s);
        return status;
    }
    *handle = (uint64_t)(uintptr_t)s;
    return 0;
}

int32_t ks_play(uint64_t handle, const uint8_t *pcm, size_t bytes) {
    Speaker *s = speaker_of(handle);
    for (size_t left = bytes / BYTES_PER_SAMPLE; left;) {
        long written = s->writei(s->pcm, pcm, left);
        int status = written < 0 ? (int)written : 0;
        if (status == -EAGAIN) {
            status = s->wait(s->pcm, LONGEST_WAIT_MS);
            if (!status) return -ETIMEDOUT;
        }
        if (status < 0) {
            status = s->recover(s->pcm, status, QUIETLY);
            if (status < 0) return status;
        }
        if (written <= 0) continue;
        pcm += written * BYTES_PER_SAMPLE;
        left -= (size_t)written;
        if (s->state(s->pcm) == PREPARED) {
            status = s->start(s->pcm);
            if (status < 0) return status;
        }
    }
    return 0;
}

int32_t ks_finish(uint64_t handle) {
    Speaker *s = speaker_of(handle);
    int32_t status = s->nonblock(s->pcm, BLOCKING);
    return status ? status : s->drain(s->pcm);
}
