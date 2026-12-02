/*
 * Bodies for load_input.h and output.h — the graph's two structural actors.
 *
 * One .c for both, because they share the seed reset and the run state, and
 * splitting them would put pisdf_io_reset() in two translation units.
 */
#include "load_input.h"
#include "output.h"

#include <stdio.h>

#ifndef PISDF_IO_SEED
#define PISDF_IO_SEED 0x1234567u
#endif

/* ------------------------------------------------------------------ input */

static uint32_t rng_state = PISDF_IO_SEED;

/* Unused under PISDF_IO_ZEROS, where no buffer is ever generated. */
#ifdef __GNUC__
__attribute__((unused))
#endif
static uint32_t next_random(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

/*
 * Fill one buffer.  VALUE is evaluated per element; under PISDF_IO_ZEROS it is
 * not evaluated at all, so the generator is not even stepped and the buffer is
 * exactly zero for every dtype.
 *
 * Non-zero data by default: it keeps any kernel that might short-circuit on an
 * empty tensor honest.
 */
#ifdef PISDF_IO_ZEROS
#define LOAD_IMPL(T, VALUE)                                                   \
    int i;                                                                    \
    if (!output || InputSize <= 0) return;                                    \
    for (i = 0; i < InputSize; ++i) output[i] = (T)0;
#else
#define LOAD_IMPL(T, VALUE)                                                   \
    int i;                                                                    \
    if (!output || InputSize <= 0) return;                                    \
    for (i = 0; i < InputSize; ++i) output[i] = (T)(VALUE);
#endif

void load_cifar_image(int InputSize, float* output)
{
    /* [-1, 1).  Random *bits* as float32 are mostly NaNs and denormals, which
       are slow on some paths and would make a timing run lie. */
    LOAD_IMPL(float, (float)(next_random() >> 8) / 8388608.0f - 1.0f)
}

void load_cifar_image_int8(int InputSize, int8_t* output)
{
    /* Small amplitude on purpose. The folded int8 conv2d_bias has no output
       requantisation (s32 accumulator saturated straight to s8), so a full-range
       input drives every activation to +-127 and the whole tensor goes constant -
       which makes a split-vs-unsplit comparison pass no matter what the split did.
       -4..3 keeps the activations off the rails so the comparison has teeth.
       Deterministic either way: rng_state starts from a fixed compile-time seed,
       so every run sees identical bytes. */
    LOAD_IMPL(int8_t,  (next_random() & 0x7u) - 4)
    fprintf(stderr, "[in] filled %d B, first 8: %d %d %d %d %d %d %d %d\n", InputSize,
            output[0], output[1], output[2], output[3],
            output[4], output[5], output[6], output[7]);
    fflush(stderr);
}

void load_cifar_image_uint8(int InputSize, uint8_t* output)
{
    LOAD_IMPL(uint8_t, next_random() & 0xFFu)
}

/* ----------------------------------------------------------------- output */

static int    classes    = 0;    /* elements per inference; 0 until known */
static int    seen       = 0;    /* accumulated so far for this inference */
static int    best_index = 0;
static double best_value = 0.0;
static int    have_best  = 0;
static double checksum   = 0.0;
static int    inferences = 0;
static int    last_argmax   = -1;
static double last_checksum = 0.0;

static void consume(double value)
{
    if (!have_best || value > best_value) {
        best_value = value;
        best_index = seen;          /* seen is this element's index */
        have_best  = 1;
    }
    checksum += value;
    ++seen;

    if (classes > 0 && seen >= classes) {
        ++inferences;
        last_argmax   = best_index;
        last_checksum = checksum;
#ifndef PISDF_IO_QUIET
        printf("[pisdf] inference %d: argmax %d (value %g), checksum %g\n",
               inferences, best_index, best_value, checksum);
        fflush(stdout);
#endif
        seen       = 0;
        best_index = 0;
        best_value = 0.0;
        have_best  = 0;
        checksum   = 0.0;
    }
}

/*
 * The first call fixes the inference length, unless PISDF_NUM_CLASSES said so
 * at compile time.  Every graph with resolved shapes hands over the whole
 * tensor in one firing, so the first OutputSize *is* the tensor size.
 */
static void note_size(int OutputSize)
{
#ifdef PISDF_NUM_CLASSES
    classes = PISDF_NUM_CLASSES;
    (void)OutputSize;
#else
    if (classes <= 0 && OutputSize > 0) classes = OutputSize;
#endif
}

#define PRINT_IMPL(T)                                                         \
    int i;                                                                    \
    if (!input || OutputSize <= 0) return;                                     \
    note_size(OutputSize);                                                     \
    printf("[pisdf] out(%d):", OutputSize);                                   \
    for (i = 0; i < OutputSize && i < 16; ++i) printf(" %g", (double)input[i]); \
    if (OutputSize > 16) printf(" ...");                                      \
    printf("\n");                                                             \
    fflush(stdout);                                                           \
    for (i = 0; i < OutputSize; ++i) consume((double)input[i]);

void print_result(int OutputSize, const float* input)
{
    PRINT_IMPL(float)
}

void print_result_int8(int OutputSize, const int8_t* input)
{
    PRINT_IMPL(int8_t)
}

void print_result_uint8(int OutputSize, const uint8_t* input)
{
    PRINT_IMPL(uint8_t)
}

int    pisdf_io_inference_count(void) { return inferences; }
double pisdf_io_last_checksum(void)   { return last_checksum; }
int    pisdf_io_last_argmax(void)     { return last_argmax; }

void pisdf_io_reset(void)
{
    rng_state     = PISDF_IO_SEED;
    classes       = 0;
    seen          = 0;
    best_index    = 0;
    best_value    = 0.0;
    have_best     = 0;
    checksum      = 0.0;
    inferences    = 0;
    last_argmax   = -1;
    last_checksum = 0.0;
}
