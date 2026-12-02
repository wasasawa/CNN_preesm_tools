#ifndef RESIZE_H
#define RESIZE_H

#include <stdint.h>

/*
 * ONNX Resize, NCHW, rank <= 4.
 *
 * NOT a memcpy.  Every Resize in the model set is a spatial UPSAMPLE, so the
 * output is strictly larger than the input and each output element has to be
 * mapped back to a source coordinate:
 *
 *     yolodv2tiny / yolodv2milli / yunetn   nearest, asymmetric, floor, 2x
 *                                           e.g. [1,192,6,6] -> [1,192,12,12]
 *     deeplabv3                             LINEAR, half_pixel
 *                                           [1,256,1,1] -> [1,256,20,20]  and
 *                                           [1,2,20,20] -> [1,2,320,320]
 *
 * Nearest is an index-mapped copy (each input pixel replicated into a scale x
 * scale block).  Linear is a real interpolation and needs the arithmetic, so
 * both modes are implemented here.
 *
 * The geometry is fully static: out_dim_* come from shape inference, so the
 * `scales` operand (input_2) is never read.  It stays in the signature because
 * the .pi declares it as a FIFO and PREESM emits the argument.
 *
 * Interpolating quantised codes directly is exact, not an approximation.  A
 * folded Q/DQ graph gives the Resize input and output the same scale s and
 * zero-point z, and interpolation is a convex combination (sum of weights = 1):
 *
 *     sum_i w_i * ((q_i - z) * s)  ==  ((sum_i w_i * q_i) - z) * s
 *
 * so interpolating in the int8 domain and dequantising later give the same
 * real values, up to the final rounding to int8.
 *
 * Parameter encodings match scripts/converter.py:
 *     mode                0 nearest  1 linear  2 cubic
 *     coordTransformMode  0 half_pixel  1 pytorch_half_pixel  2 align_corners
 *                         3 asymmetric  4 tf_crop_and_resize  5 half_pixel_symmetric
 *     nearestMode         0 round_prefer_floor  1 round_prefer_ceil
 *                         2 floor  3 ceil
 *
 * Unsupported combinations degrade instead of producing silent garbage: cubic
 * falls back to linear, tf_crop_and_resize to asymmetric (it needs the roi
 * operand), and a nonzero excludeOutside or antialias is ignored — each warns
 * once on stderr.  No model in the set uses any of them.
 *
 * One function per element type: PREESM emits C99, so there is no overloading.
 * `resize` is float, `resize_int8` is int8 — the same convention as
 * load_weights_float / load_weights_int64.  structure.py picks the name.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define RESIZE_ARGS(T)                                                        \
    int rank,                                                                 \
    int in_dim_0,  int in_dim_1,  int in_dim_2,  int in_dim_3,                \
    int out_dim_0, int out_dim_1, int out_dim_2, int out_dim_3,               \
    int mode, int coordTransformMode, int nearestMode,                        \
    int excludeOutside, int antialias,                                        \
    const T* input_0, const float* input_2, T* output_0

void resize      (RESIZE_ARGS(float));
void resize_int8 (RESIZE_ARGS(int8_t));
void resize_uint8(RESIZE_ARGS(uint8_t));

#ifdef __cplusplus
}
#endif

#endif /* RESIZE_H */
