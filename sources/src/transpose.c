#include "transpose.h"

/* ----------------------------------------------------------------------------
 * Generic N-dimensional transpose (up to 4-D).
 *
 * `ndim` is the true rank; extra slots in shape/perm are ignored.
 * The algorithm works in linearised coordinates:
 *   - strides are computed for both input and permuted output shapes.
 *   - For each input element, its output index is derived from permuted coords.
 *
 * One definition per element type, from one macro: the permutation is the same
 * arithmetic whatever the elements are, and C99 has no templates, so the macro
 * is what keeps the float and int8 paths from drifting apart.
 * --------------------------------------------------------------------------*/
#define TRANSPOSE_BODY(T)                                                     \
    /* Build shape and permutation arrays — only the first `ndim` entries      \
       matter.  Pad with 1 / identity for safety. */                          \
    int shape[4] = { in_dim_0, in_dim_1, in_dim_2, in_dim_3 };                \
    int perm[4]  = { perm_0,   perm_1,   perm_2,   perm_3   };                \
    int out_shape[4], stride_in[4], stride_out[4];                            \
    int i, lin, total = 1;                                                    \
                                                                              \
    if (!input_0 || !output_0 || ndim <= 0 || ndim > 4) return;                \
                                                                              \
    /* Output shape = input shape reordered by perm */                        \
    for (i = 0; i < ndim; i++) out_shape[i] = shape[perm[i]];                 \
                                                                              \
    /* Row-major (C-order) strides */                                         \
    stride_in[ndim - 1]  = 1;                                                 \
    stride_out[ndim - 1] = 1;                                                 \
    for (i = ndim - 2; i >= 0; i--) {                                         \
        stride_in[i]  = stride_in[i  + 1] * shape[i  + 1];                    \
        stride_out[i] = stride_out[i + 1] * out_shape[i + 1];                 \
    }                                                                         \
    (void)stride_in;                                                          \
                                                                              \
    for (i = 0; i < ndim; i++) total *= shape[i];                             \
                                                                              \
    /* Every input element, to its permuted output index */                   \
    for (lin = 0; lin < total; lin++) {                                       \
        int coords[4];                                                        \
        int tmp = lin, out_idx = 0;                                           \
        for (i = ndim - 1; i >= 0; i--) {                                     \
            coords[i] = tmp % shape[i];                                       \
            tmp      /= shape[i];                                             \
        }                                                                     \
        for (i = 0; i < ndim; i++)                                            \
            out_idx += coords[perm[i]] * stride_out[i];                       \
        output_0[out_idx] = input_0[lin];                                     \
    }

/*
 * Non-hierarchical, and the hierarchical form, which is identical — an
 * arbitrary permutation needs the whole tensor, so its rates are size/size
 * rather than 1/1 and there is nothing to specialise.
 */
#define TRANSPOSE_DEFINE(NAME, T)                                             \
    void NAME(TRANSPOSE_ARGS(T))          { TRANSPOSE_BODY(T) }               \
    void NAME##_neuron(TRANSPOSE_ARGS(T)) { TRANSPOSE_BODY(T) }

#define TRANSPOSE_ARGS_float TRANSPOSE_ARGS(float)

void transpose(TRANSPOSE_ARGS(float))        { TRANSPOSE_BODY(float) }
void transpose_neuron(TRANSPOSE_ARGS(float)) { TRANSPOSE_BODY(float) }

TRANSPOSE_DEFINE(transpose_int8,  int8_t)
TRANSPOSE_DEFINE(transpose_uint8, uint8_t)
TRANSPOSE_DEFINE(transpose_int32, int32_t)
TRANSPOSE_DEFINE(transpose_int64, int64_t)
