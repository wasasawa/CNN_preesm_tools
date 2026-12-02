#include "slice.h"

#include <stdio.h>

/*
 * Resolve one axis' slice spec against its dimension, per the ONNX rules:
 * a negative index counts from the end, bounds clamp, and a negative step
 * walks backwards.  Writes the first index and the count.
 */
static void resolve(int64_t start, int64_t end, int64_t step, int dim,
                    int *first, int *count, int *step_out)
{
    int64_t lo, hi;

    if (step == 0) step = 1;                 /* ONNX forbids it; do not divide */
    if (start < 0) start += dim;
    if (end   < 0) end   += dim;

    if (step > 0) {
        lo = start < 0 ? 0 : (start > dim ? dim : start);
        hi = end   < 0 ? 0 : (end   > dim ? dim : end);
        *count = hi > lo ? (int)((hi - lo + step - 1) / step) : 0;
    } else {
        lo = start < 0 ? -1 : (start > dim - 1 ? dim - 1 : start);
        hi = end   < -1 ? -1 : (end   > dim - 1 ? dim - 1 : end);
        *count = lo > hi ? (int)((lo - hi - step - 1) / (-step)) : 0;
    }
    *first    = (int)lo;
    *step_out = (int)step;
}

/*
 * The body, once, as a macro: three element types have to agree exactly and
 * C99 has no templates.  Only the pointer type differs — a slice moves
 * elements and never looks at their values.
 */
#define SLICE_IMPL(T)                                                         \
    static int warned_axis;                                                   \
    int dims[4] = { in_dim_0, in_dim_1, in_dim_2, in_dim_3 };                  \
    int stride[4], d, axis, first, count, step;                                \
    int i0, i1, i2, i3, out = 0;                                               \
    int idx[4];                                                                \
                                                                               \
    if (!input_0 || !output_0 || !input_1 || !input_2 || rank <= 0 || rank > 4) \
        return;                                                                \
                                                                               \
    for (d = rank; d < 4; ++d) dims[d] = 1;                                    \
    for (d = 0; d < 4; ++d) if (dims[d] <= 0) dims[d] = 1;                     \
                                                                               \
    axis = input_3 ? (int)input_3[0] : 0;                                       \
    if (axis < 0) axis += rank;                                                 \
    if (axis < 0 || axis >= rank) {                                             \
        if (!warned_axis) {                                                     \
            warned_axis = 1;                                                    \
            fprintf(stderr, "[slice] axis %d outside rank %d; copying input\n", \
                    axis, rank);                                                \
        }                                                                       \
        axis = 0;                                                               \
    }                                                                           \
                                                                               \
    resolve(input_1[0], input_2[0], input_4 ? input_4[0] : 1,                   \
            dims[axis], &first, &count, &step);                                 \
                                                                               \
    stride[3] = 1;                                                              \
    for (d = 2; d >= 0; --d) stride[d] = stride[d + 1] * dims[d + 1];           \
                                                                               \
    /* Walk the output in order.  Every axis but `axis` is traversed whole; on  \
       `axis` the walk starts at `first` and advances by `step`, which may be   \
       negative. */                                                            \
    for (i0 = 0; i0 < (axis == 0 ? count : dims[0]); ++i0) {                    \
    idx[0] = axis == 0 ? first + i0 * step : i0;                                \
    for (i1 = 0; i1 < (axis == 1 ? count : dims[1]); ++i1) {                    \
    idx[1] = axis == 1 ? first + i1 * step : i1;                                \
    for (i2 = 0; i2 < (axis == 2 ? count : dims[2]); ++i2) {                    \
    idx[2] = axis == 2 ? first + i2 * step : i2;                                \
    for (i3 = 0; i3 < (axis == 3 ? count : dims[3]); ++i3) {                    \
        idx[3] = axis == 3 ? first + i3 * step : i3;                            \
        output_0[out++] = input_0[idx[0] * stride[0] + idx[1] * stride[1]       \
                                + idx[2] * stride[2] + idx[3]];                 \
    }}}}

void slice(SLICE_ARGS(float))
{
    SLICE_IMPL(float)
}

void slice_int8(SLICE_ARGS(int8_t))
{
    SLICE_IMPL(int8_t)
}

void slice_int64(SLICE_ARGS(int64_t))
{
    SLICE_IMPL(int64_t)
}
