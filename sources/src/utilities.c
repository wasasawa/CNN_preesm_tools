#include "utilities.h"

#define CONSTANT_FILL_IMPL(T)                                                 \
    int i;                                                                    \
    if (!output) return;                                                      \
    for (i = 0; i < size_CONSTANT; ++i) output[i] = (T)value_CONSTANT;

#define RANGE_FILL_IMPL(T)                                                    \
    int i;                                                                    \
    if (!output) return;                                                      \
    for (i = 0; i < size_RANGE; ++i)                                          \
        output[i] = (T)(start_RANGE + i * step_RANGE);

void constant_fill(int size_CONSTANT, int value_CONSTANT, float* output)
{
    CONSTANT_FILL_IMPL(float)
}

void constant_fill_int8(int size_CONSTANT, int value_CONSTANT, int8_t* output)
{
    CONSTANT_FILL_IMPL(int8_t)
}

void constant_fill_int32(int size_CONSTANT, int value_CONSTANT, int32_t* output)
{
    CONSTANT_FILL_IMPL(int32_t)
}

void constant_fill_int64(int size_CONSTANT, int value_CONSTANT, int64_t* output)
{
    CONSTANT_FILL_IMPL(int64_t)
}

void range_fill(int size_RANGE, int start_RANGE, int step_RANGE, float* output)
{
    RANGE_FILL_IMPL(float)
}

void range_fill_int32(int size_RANGE, int start_RANGE, int step_RANGE, int32_t* output)
{
    RANGE_FILL_IMPL(int32_t)
}

void range_fill_int64(int size_RANGE, int start_RANGE, int step_RANGE, int64_t* output)
{
    RANGE_FILL_IMPL(int64_t)
}
