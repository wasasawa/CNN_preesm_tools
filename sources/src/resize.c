#include "resize.h"

#include <math.h>
#include <stdio.h>

/* ---------------------------------------------------------------------------
 * Warn once per condition, so a fallback is visible without flooding a run
 * that fires the same actor thousands of times.
 * ------------------------------------------------------------------------ */
static void warn_once(int *flag, const char *what)
{
    if (*flag) return;
    *flag = 1;
    fprintf(stderr, "[resize] %s\n", what);
}

static int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
 * Output index -> continuous source coordinate, per ONNX
 * coordinate_transformation_mode.
 */
static float orig_coord(int x_out, int in_len, int out_len, int coordMode)
{
    const float scale = (float)out_len / (float)in_len;

    switch (coordMode) {
    case 2:  /* align_corners */
        return out_len == 1 ? 0.0f
             : (float)x_out * (float)(in_len - 1) / (float)(out_len - 1);

    case 3:  /* asymmetric */
        return (float)x_out / scale;

    case 1:  /* pytorch_half_pixel */
        return out_len > 1 ? ((float)x_out + 0.5f) / scale - 0.5f : 0.0f;

    case 5: { /* half_pixel_symmetric */
        const float adjust = (float)out_len / (scale * (float)in_len);
        const float center = (float)in_len / 2.0f;
        const float offset = center * (1.0f - adjust);
        return offset + ((float)x_out + 0.5f) / scale - 0.5f;
    }

    case 4:  /* tf_crop_and_resize — needs the roi operand; see header */
    case 0:  /* half_pixel */
    default:
        return coordMode == 4 ? (float)x_out / scale
                              : ((float)x_out + 0.5f) / scale - 0.5f;
    }
}

/* Continuous source coordinate -> source index, per ONNX nearest_mode. */
static int nearest_of(float x, int nearestMode, int in_len)
{
    int idx;
    switch (nearestMode) {
    case 1:  /* round_prefer_ceil  — .5 goes up */
        idx = (int)floorf(x + 0.5f);
        break;
    case 2:  /* floor */
        idx = (int)floorf(x);
        break;
    case 3:  /* ceil */
        idx = (int)ceilf(x);
        break;
    case 0:  /* round_prefer_floor — .5 goes down */
    default:
        idx = (int)ceilf(x - 0.5f);
        break;
    }
    return clampi(idx, 0, in_len - 1);
}

/*
 * The body, once, as a macro.
 *
 * Two element types have to share this logic exactly — a divergence between
 * the float and the int8 path would be a bug that only shows up in one
 * pipeline — and C99 has neither templates nor overloading.  STORE handles the
 * only genuine difference: float writes the accumulator straight through,
 * int8/uint8 round it and clamp to the type's range.
 */
#define RESIZE_IMPL(T, STORE)                                                 \
    static int warned_cubic, warned_crop, warned_exclude, warned_antialias;   \
                                                                              \
    int in[4]  = { in_dim_0,  in_dim_1,  in_dim_2,  in_dim_3  };              \
    int out[4] = { out_dim_0, out_dim_1, out_dim_2, out_dim_3 };              \
    int d, n, c, h, w;                                                        \
    int in_stride[4], out_stride[4];                                          \
                                                                              \
    if (!input_0 || !output_0 || rank <= 0 || rank > 4) return;                \
    (void)input_2;  /* geometry is static; scales is never read */            \
                                                                              \
    /* rank < 4: the unused trailing slots are 1, which makes the 4-D loops    \
       below collapse to the real rank with no special casing. */             \
    for (d = rank; d < 4; ++d) { in[d] = 1; out[d] = 1; }                     \
    for (d = 0; d < 4; ++d) {                                                 \
        if (in[d] <= 0)  in[d]  = 1;                                          \
        if (out[d] <= 0) out[d] = 1;                                          \
    }                                                                         \
                                                                              \
    if (mode == 2) {                                                          \
        warn_once(&warned_cubic, "cubic is not implemented; using linear");    \
        mode = 1;                                                             \
    }                                                                         \
    if (coordTransformMode == 4)                                              \
        warn_once(&warned_crop,                                               \
                  "tf_crop_and_resize needs roi; using asymmetric");          \
    if (excludeOutside)                                                       \
        warn_once(&warned_exclude, "exclude_outside ignored");                \
    if (antialias)                                                            \
        warn_once(&warned_antialias, "antialias ignored");                    \
                                                                              \
    in_stride[3]  = 1;                                                        \
    out_stride[3] = 1;                                                        \
    for (d = 2; d >= 0; --d) {                                                \
        in_stride[d]  = in_stride[d + 1]  * in[d + 1];                        \
        out_stride[d] = out_stride[d + 1] * out[d + 1];                       \
    }                                                                         \
                                                                              \
    if (mode == 0) {                                                          \
        /* Nearest: one source element per output element. */                 \
        for (n = 0; n < out[0]; ++n) {                                        \
        const int sn = nearest_of(orig_coord(n, in[0], out[0],                \
                                  coordTransformMode), nearestMode, in[0]);   \
        for (c = 0; c < out[1]; ++c) {                                        \
        const int sc = nearest_of(orig_coord(c, in[1], out[1],                \
                                  coordTransformMode), nearestMode, in[1]);   \
        for (h = 0; h < out[2]; ++h) {                                        \
        const int sh = nearest_of(orig_coord(h, in[2], out[2],                \
                                  coordTransformMode), nearestMode, in[2]);   \
        for (w = 0; w < out[3]; ++w) {                                        \
            const int sw = nearest_of(orig_coord(w, in[3], out[3],            \
                                      coordTransformMode), nearestMode, in[3]);\
            output_0[n * out_stride[0] + c * out_stride[1]                    \
                   + h * out_stride[2] + w]                                   \
              = input_0[sn * in_stride[0] + sc * in_stride[1]                 \
                      + sh * in_stride[2] + sw];                              \
        }}}}                                                                  \
        return;                                                               \
    }                                                                         \
                                                                              \
    /* Multilinear: two taps per axis, 16 in the worst case.  An axis that     \
       does not change gets weight 0 and lo == hi, so it contributes its own   \
       single element and the general form stays correct. */                   \
    for (n = 0; n < out[0]; ++n) {                                            \
    int   n_lo, n_hi; float n_w;                                              \
    RESIZE_TAPS(n, 0, n_lo, n_hi, n_w)                                        \
    for (c = 0; c < out[1]; ++c) {                                            \
    int   c_lo, c_hi; float c_w;                                              \
    RESIZE_TAPS(c, 1, c_lo, c_hi, c_w)                                        \
    for (h = 0; h < out[2]; ++h) {                                            \
    int   h_lo, h_hi; float h_w;                                              \
    RESIZE_TAPS(h, 2, h_lo, h_hi, h_w)                                        \
    for (w = 0; w < out[3]; ++w) {                                            \
        int   w_lo, w_hi; float w_w;                                          \
        float acc = 0.0f;                                                     \
        int   i, j, k, l;                                                     \
        RESIZE_TAPS(w, 3, w_lo, w_hi, w_w)                                    \
        for (i = 0; i < 2; ++i) {                                             \
        const int    ni = i ? n_hi : n_lo;                                    \
        const float  nf = i ? n_w  : 1.0f - n_w;                              \
        if (nf == 0.0f) continue;                                             \
        for (j = 0; j < 2; ++j) {                                             \
        const int    ci = j ? c_hi : c_lo;                                    \
        const float  cf = j ? c_w  : 1.0f - c_w;                              \
        if (cf == 0.0f) continue;                                             \
        for (k = 0; k < 2; ++k) {                                             \
        const int    hi_ = k ? h_hi : h_lo;                                   \
        const float  hf  = k ? h_w  : 1.0f - h_w;                             \
        if (hf == 0.0f) continue;                                             \
        for (l = 0; l < 2; ++l) {                                             \
            const int   wi = l ? w_hi : w_lo;                                 \
            const float wf = l ? w_w  : 1.0f - w_w;                           \
            if (wf == 0.0f) continue;                                         \
            acc += nf * cf * hf * wf                                          \
                 * (float)input_0[ni * in_stride[0] + ci * in_stride[1]       \
                                + hi_ * in_stride[2] + wi];                   \
        }}}}                                                                  \
        STORE(output_0[n * out_stride[0] + c * out_stride[1]                  \
                     + h * out_stride[2] + w], acc);                          \
    }}}}

/* lo/hi neighbours and the fractional weight for one axis. */
#define RESIZE_TAPS(idx, axis, lo, hi, frac)                                  \
    do {                                                                      \
        const float _x = orig_coord((idx), in[axis], out[axis],               \
                                    coordTransformMode);                      \
        const int   _f = (int)floorf(_x);                                     \
        (frac) = _x - (float)_f;                                              \
        (lo)   = clampi(_f,     0, in[axis] - 1);                             \
        (hi)   = clampi(_f + 1, 0, in[axis] - 1);                             \
        if ((lo) == (hi)) (frac) = 0.0f;                                      \
    } while (0);

#define STORE_FLOAT(dst, acc) ((dst) = (acc))

#define STORE_CLAMPED(dst, acc, lo, hi)                                       \
    do {                                                                      \
        long _r = (long)lrintf(acc);                                          \
        if (_r < (lo)) _r = (lo);                                             \
        if (_r > (hi)) _r = (hi);                                             \
        (dst) = _r;                                                           \
    } while (0)

#define STORE_INT8(dst, acc)  STORE_CLAMPED(dst, acc, -128, 127)
#define STORE_UINT8(dst, acc) STORE_CLAMPED(dst, acc,    0, 255)

void resize(RESIZE_ARGS(float))
{
    RESIZE_IMPL(float, STORE_FLOAT)
}

void resize_int8(RESIZE_ARGS(int8_t))
{
    RESIZE_IMPL(int8_t, STORE_INT8)
}

void resize_uint8(RESIZE_ARGS(uint8_t))
{
    RESIZE_IMPL(uint8_t, STORE_UINT8)
}
