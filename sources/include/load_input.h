#ifndef LOAD_INPUT_H
#define LOAD_INPUT_H

#include <stdint.h>

/*
 * The graph's input actor, for every model.
 *
 * The converter emits LOAD_INPUT_0 as a structural actor with no body, so the
 * .pi declares it and it has to be supplied here.  This is placeholder data,
 * not a real image: the point is to get the pipeline running and timed.  The
 * *size* is real, which is what the schedule and the memory traffic depend on.
 *
 * InputSize is in elements, and comes from the .pi — 110592 for yolodv2tiny at
 * 192, 150528 for a 224x224x3 classifier.  Nothing here is model-specific.
 *
 * Values: a fixed-seed xorshift32, not rand().  rand() carries global state
 * and is not required to be thread safe, and PREESM calls this from whichever
 * worker holds the firing.  The fixed seed means two timed runs see the same
 * bytes, so a difference in the numbers means something really changed.
 *
 * The integer variants fill the whole code range.  The float variant produces
 * [-1, 1] rather than random bits, because random bits as float32 are mostly
 * NaNs and denormals — which are slow on some paths and would make a timing
 * run lie.
 *
 * Build options
 *     -DPISDF_IO_ZEROS   fill with zeros instead (any dtype, exactly 0)
 *
 * One function per element type — PREESM emits C99, so no overloading.
 * structure.py picks the name: `load_cifar_image` for a float graph,
 * `load_cifar_image_int8` for a folded int8 one.
 *
 * The name is historical — it loads no CIFAR and no file.  It is what the .pi
 * has always called this actor, so it stays.
 */

#ifdef __cplusplus
extern "C" {
#endif

void load_cifar_image      (int InputSize, float*   output);
void load_cifar_image_int8 (int InputSize, int8_t*  output);
void load_cifar_image_uint8(int InputSize, uint8_t* output);

/* Re-seed, so two runs in one process are comparable. */
void pisdf_io_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* LOAD_INPUT_H */
