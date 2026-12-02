#ifndef OUTPUT_H
#define OUTPUT_H

#include <stdint.h>

/*
 * The graph's output actor, for every model.
 *
 * Counterpart to load_input.h: the converter emits OUTPUT_0 with no body, so
 * the .pi declares it and it is supplied here.
 *
 * Reports two things per inference:
 *
 *     argmax     index of the largest element.  The top-1 class for a
 *                classifier; for a detection head it is just the strongest
 *                activation, which is still a usable fingerprint.
 *     checksum   sum of all elements.  This is the useful one for the
 *                pipeline work: run a whole graph and its split stages and
 *                compare — a cut that dropped or reordered a FIFO shows up
 *                here, where a timing number would not.
 *
 * Accumulates across firings rather than assuming it gets the whole tensor at
 * once, because a graph whose final Reshape has an unresolved shape rates that
 * FIFO at 1 and delivers the values one at a time.  That was a shape inference
 * bug (fixed in parser.py by propagating data through the dynamic Reshape),
 * but accumulating costs nothing and keeps this honest if a future graph does
 * it again.
 *
 * How many elements make one inference: PISDF_NUM_CLASSES if you define it,
 * otherwise the OutputSize of the first call, which is the real tensor size
 * for any graph with resolved shapes.  A graph that delivers one element per
 * firing needs the define.
 *
 * Build options
 *     -DPISDF_NUM_CLASSES=n   elements per inference (default: first OutputSize)
 *     -DPISDF_IO_QUIET        count inferences without printing each one
 *
 * One function per element type — PREESM emits C99, so no overloading.
 */

#ifdef __cplusplus
extern "C" {
#endif

void print_result      (int OutputSize, const float*   input);
void print_result_int8 (int OutputSize, const int8_t*  input);
void print_result_uint8(int OutputSize, const uint8_t* input);

/* Inferences completed — a sanity check after a timed run. */
int    pisdf_io_inference_count(void);

/* Checksum and argmax of the last completed inference. */
double pisdf_io_last_checksum(void);
int    pisdf_io_last_argmax(void);

/* Forget the partial accumulation; call between independent runs. */
void   pisdf_io_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* OUTPUT_H */
