#ifndef PAD_H
#define PAD_H

#include <stdint.h>

/*
 * ONNX Pad, rank <= 4.
 *
 *     input_0   data
 *     input_1   pads, int64, [begin_0..begin_k, end_0..end_k]
 *     input_2   constant_value (mode 0 only)
 *     input_3   axes, int64 — which axes the pads pairs apply to.  OPTIONAL,
 *               which is why there are two functions; see below.
 *
 * Output dims are NOT config params: they follow from the pads operand, which
 * is a live FIFO, so they are computed here at each firing.  Negative pads
 * crop, which ONNX allows and this handles.
 *
 * mode, matching scripts/converter.py:
 *     0 constant   1 edge   2 reflect   3 wrap
 *
 * TWO ARITIES, TWO NAMES.  The axes operand is optional in ONNX and both
 * forms occur in the model set — blazeface_123_int8 has 11 Pads without it,
 * mobilenetv2_a035_{128,224}_fft has 4 with it.  A C prototype fixes the
 * argument count, so one name cannot serve both:
 *
 *     pad_*        data, pads, constant_value            (no axes)
 *     pad_axes_*   data, pads, constant_value, axes
 *
 * structure.py picks the name from the actor's operand count, so the .pi and
 * the header cannot disagree.
 *
 * Element type is in the name as well, since PREESM emits C99 and there is no
 * overloading — plain name is float, `_int8` for a folded graph.
 *
 * constant_value arrives as float even for an int8 graph, because that is the
 * dtype the ONNX operand has.  It is rounded to the element type, which is the
 * right quantised code when the tensor's zero-point is 0 — symmetric
 * quantisation, which is what every model here uses.  A graph with a nonzero
 * zero-point would need the zero-point passed in, and nothing in the set does.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define PAD_ARGS(T)                                                           \
    int mode, int rank,                                                       \
    int in_dim_0, int in_dim_1, int in_dim_2, int in_dim_3,                   \
    const T* input_0, const int64_t* input_1, const float* input_2,           \
    T* output_0

#define PAD_AXES_ARGS(T)                                                      \
    int mode, int rank,                                                       \
    int in_dim_0, int in_dim_1, int in_dim_2, int in_dim_3,                   \
    const T* input_0, const int64_t* input_1, const float* input_2,           \
    const int64_t* input_3, T* output_0

void pad       (PAD_ARGS(float));
void pad_int8  (PAD_ARGS(int8_t));
void pad_uint8 (PAD_ARGS(uint8_t));

void pad_axes      (PAD_AXES_ARGS(float));
void pad_axes_int8 (PAD_AXES_ARGS(int8_t));
void pad_axes_uint8(PAD_AXES_ARGS(uint8_t));

#ifdef __cplusplus
}
#endif

#endif /* PAD_H */
