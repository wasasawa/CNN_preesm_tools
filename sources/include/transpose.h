#ifndef TRANSPOSE_H
#define TRANSPOSE_H

/* Parameter order (PREESM/converter convention):
 *   ndim                           ← actual number of dimensions (1–4)
 *   in_dim_0, in_dim_1, in_dim_2, in_dim_3   ← input shape (unused dims = 1)
 *   perm_0,   perm_1,   perm_2,   perm_3     ← permutation (unused = identity)
 */

#include <stdint.h>

#define TRANSPOSE_ARGS(T)                                                     \
    int ndim,                                                                 \
    int in_dim_0, int in_dim_1, int in_dim_2, int in_dim_3,                   \
    int perm_0,   int perm_1,   int perm_2,   int perm_3,                     \
    T* input_0, T* output_0

/* Non-hierarchical — full tensor reorder at once.  Hierarchical is
   identical: rates are size/size, not 1/1, because the full tensor is
   required for an arbitrary permutation. */
void transpose(TRANSPOSE_ARGS(float));
void transpose_neuron(TRANSPOSE_ARGS(float));


/* ---------------------------------------------------------------------------
 * Element-type variants.
 *
 * The permutation is the same arithmetic whatever the elements are — only the
 * pointer type changes — but PREESM emits C99, so there is no overloading and
 * each type needs its own name.  Every Transpose in the folded model set is
 * int8 (24 actors, in the yolodv2 and yunet heads).
 *
 * Plain name stays float, so an existing float .pi keeps working.
 * structure.py picks the name.
 * ------------------------------------------------------------------------ */

void transpose_int8 (TRANSPOSE_ARGS(int8_t));
void transpose_uint8(TRANSPOSE_ARGS(uint8_t));
void transpose_int32(TRANSPOSE_ARGS(int32_t));
void transpose_int64(TRANSPOSE_ARGS(int64_t));

void transpose_int8_neuron (TRANSPOSE_ARGS(int8_t));
void transpose_uint8_neuron(TRANSPOSE_ARGS(uint8_t));
void transpose_int32_neuron(TRANSPOSE_ARGS(int32_t));
void transpose_int64_neuron(TRANSPOSE_ARGS(int64_t));

#endif
