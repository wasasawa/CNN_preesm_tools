#ifndef UTILITIES_H
#define UTILITIES_H

#include <stdint.h>

/*
 * The two constant producers a folded graph needs.
 *
 * ONNX Constant and Range nodes have no data operands — the converter turns
 * them into source actors whose whole content is config params, so these
 * kernels write a buffer and read nothing.  They appear in the yolodv2
 * detection heads, feeding the Reshape/Slice shape plumbing.
 *
 *     constant_fill   output[i] = value            (i < size)
 *     range_fill      output[i] = start + i * step (i < size)
 *
 * `value`, `start` and `step` come in as ints because the .pi declares config
 * params as int; a float Constant therefore has an int-valued payload, which
 * is what every one in the set is (shape and axis literals).
 *
 * One function per element type — PREESM emits C99, so no overloading.
 */

#ifdef __cplusplus
extern "C" {
#endif

void constant_fill      (int size_CONSTANT, int value_CONSTANT, float*   output);
void constant_fill_int8 (int size_CONSTANT, int value_CONSTANT, int8_t*  output);
void constant_fill_int32(int size_CONSTANT, int value_CONSTANT, int32_t* output);
void constant_fill_int64(int size_CONSTANT, int value_CONSTANT, int64_t* output);

void range_fill      (int size_RANGE, int start_RANGE, int step_RANGE, float*   output);
void range_fill_int32(int size_RANGE, int start_RANGE, int step_RANGE, int32_t* output);
void range_fill_int64(int size_RANGE, int start_RANGE, int step_RANGE, int64_t* output);

#ifdef __cplusplus
}
#endif

#endif /* UTILITIES_H */
