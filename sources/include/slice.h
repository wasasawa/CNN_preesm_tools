#ifndef SLICE_H
#define SLICE_H

#include <stdint.h>

/*
 * ONNX Slice, one axis, rank <= 4.
 *
 * Operands follow Slice-10 and later, where the spec is data rather than
 * attributes:
 *
 *     input_0   data
 *     input_1   starts
 *     input_2   ends
 *     input_3   axes
 *     input_4   steps
 *
 * They arrive as live FIFOs, so the kernel reads them at each firing instead
 * of baking the geometry in — which is why only the input dims are config
 * params.
 *
 * ONE AXIS.  starts/ends/axes/steps are read as single values, because the
 * signature carries no count and there is nowhere to get one from.  That
 * covers every Slice in the model set: all 60 SLICE actors across the 49
 * graphs have rate 1 on those four operands (they slice a 4-element int64
 * shape tensor down to 2, in the yolodv2 detection heads).  A multi-axis Slice
 * would need an `nAxes` config param added in converter.py; without it this
 * would read one axis and quietly ignore the rest, so it reports on stderr
 * instead if the operands do not describe what it can do.
 *
 * Negative indices, negative steps, and out-of-range bounds all follow the
 * ONNX clamping rules.
 *
 * One function per element type — PREESM emits C99, so no overloading.  Every
 * Slice in the set is int64 (shape plumbing), and `slice_int64` is the name
 * structure.py picks for it.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define SLICE_ARGS(T)                                                         \
    int rank,                                                                 \
    int in_dim_0, int in_dim_1, int in_dim_2, int in_dim_3,                   \
    const T* input_0, const int64_t* input_1, const int64_t* input_2,         \
    const int64_t* input_3, const int64_t* input_4, T* output_0

void slice      (SLICE_ARGS(float));
void slice_int8 (SLICE_ARGS(int8_t));
void slice_int64(SLICE_ARGS(int64_t));

#ifdef __cplusplus
}
#endif

#endif /* SLICE_H */
