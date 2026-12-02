#include "pad.h"

#include <math.h>
#include <stdio.h>

/*
 * Output index -> source index, per ONNX mode.  Returns -1 when the element
 * has no source, which only happens in constant mode.
 */
static int source_index(int out_idx, int begin, int in_len, int mode)
{
    int i = out_idx - begin;

    if (i >= 0 && i < in_len) return i;
    if (in_len <= 0)          return -1;

    switch (mode) {
    case 1:  /* edge — clamp to the nearest real element */
        return i < 0 ? 0 : in_len - 1;

    case 2:  /* reflect — mirror without repeating the edge element */
        if (in_len == 1) return 0;
        while (i < 0 || i >= in_len) {
            if (i < 0)       i = -i;
            if (i >= in_len) i = 2 * (in_len - 1) - i;
        }
        return i;

    case 3:  /* wrap — modulo, biased positive */
        i %= in_len;
        return i < 0 ? i + in_len : i;

    case 0:  /* constant */
    default:
        return -1;
    }
}

/*
 * The body, once, as a macro: three element types have to agree exactly and
 * C99 has no templates.  AXES expands to the axes lookup or to the identity,
 * which is the only difference between pad() and pad_axes().
 */
#define PAD_IMPL(T, N_PAIRS, AXIS_OF)                                         \
    static int warned_rank;                                                   \
    int in[4]    = { in_dim_0, in_dim_1, in_dim_2, in_dim_3 };                \
    int begin[4] = { 0, 0, 0, 0 };                                            \
    int out[4], in_stride[4], out_stride[4];                                  \
    int d, p, i0, i1, i2, i3;                                                 \
    T   fill;                                                                 \
                                                                              \
    if (!input_0 || !output_0 || !input_1 || rank <= 0 || rank > 4) {          \
        if (!warned_rank) {                                                   \
            warned_rank = 1;                                                  \
            fprintf(stderr, "[pad] rank %d unsupported\n", rank);             \
        }                                                                     \
        return;                                                               \
    }                                                                         \
                                                                              \
    for (d = rank; d < 4; ++d) in[d] = 1;                                     \
    for (d = 0; d < 4; ++d) if (in[d] <= 0) in[d] = 1;                        \
    for (d = 0; d < 4; ++d) out[d] = in[d];                                   \
                                                                              \
    /* pads is [begin_0..begin_k, end_0..end_k], so the end of pair p is at    \
       p + N_PAIRS.  Negative values crop. */                                 \
    for (p = 0; p < (N_PAIRS); ++p) {                                         \
        const int axis = (AXIS_OF);                                           \
        if (axis < 0 || axis >= 4) continue;                                  \
        begin[axis] = (int)input_1[p];                                        \
        out[axis]   = in[axis] + (int)input_1[p] + (int)input_1[p + (N_PAIRS)];\
        if (out[axis] < 0) out[axis] = 0;                                     \
    }                                                                         \
                                                                              \
    in_stride[3]  = 1;                                                        \
    out_stride[3] = 1;                                                        \
    for (d = 2; d >= 0; --d) {                                                \
        in_stride[d]  = in_stride[d + 1]  * in[d + 1];                        \
        out_stride[d] = out_stride[d + 1] * out[d + 1];                       \
    }                                                                         \
                                                                              \
    fill = (T)(input_2 ? (double)lrintf(input_2[0]) : 0.0);                   \
                                                                              \
    for (i0 = 0; i0 < out[0]; ++i0) {                                         \
    const int s0 = source_index(i0, begin[0], in[0], mode);                   \
    for (i1 = 0; i1 < out[1]; ++i1) {                                         \
    const int s1 = source_index(i1, begin[1], in[1], mode);                   \
    for (i2 = 0; i2 < out[2]; ++i2) {                                         \
    const int s2 = source_index(i2, begin[2], in[2], mode);                   \
    for (i3 = 0; i3 < out[3]; ++i3) {                                         \
        const int s3 = source_index(i3, begin[3], in[3], mode);               \
        T* dst = &output_0[i0 * out_stride[0] + i1 * out_stride[1]            \
                         + i2 * out_stride[2] + i3];                          \
        if (s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0)                             \
            *dst = fill;                                                      \
        else                                                                  \
            *dst = input_0[s0 * in_stride[0] + s1 * in_stride[1]              \
                         + s2 * in_stride[2] + s3];                           \
    }}}}

/* No axes operand: one pads pair per axis, in order. */
#define PAD_PLAIN(T) PAD_IMPL(T, rank, p)

/* With axes: the pairs apply to the axes listed, and pads has 2 per axis.
   A negative axis counts from the end, as everywhere else in ONNX. */
#define PAD_WITH_AXES(T)                                                      \
    PAD_IMPL(T, n_pairs,                                                      \
             (int)(input_3[p] < 0 ? input_3[p] + rank : input_3[p]))

void pad(PAD_ARGS(float))
{
    PAD_PLAIN(float)
}

void pad_int8(PAD_ARGS(int8_t))
{
    PAD_PLAIN(int8_t)
}

void pad_uint8(PAD_ARGS(uint8_t))
{
    PAD_PLAIN(uint8_t)
}

/*
 * The axes variant needs the pair count before the macro body, because
 * N_PAIRS appears in the loop bound and in the end-of-pair index.  It is the
 * number of axes, which the .pi rates as the axes FIFO length; rank is the
 * upper bound and every model in the set uses exactly rank axes.
 */
void pad_axes(PAD_AXES_ARGS(float))
{
    const int n_pairs = input_3 ? rank : 0;
    PAD_WITH_AXES(float)
}

void pad_axes_int8(PAD_AXES_ARGS(int8_t))
{
    const int n_pairs = input_3 ? rank : 0;
    PAD_WITH_AXES(int8_t)
}

void pad_axes_uint8(PAD_AXES_ARGS(uint8_t))
{
    const int n_pairs = input_3 ? rank : 0;
    PAD_WITH_AXES(uint8_t)
}
