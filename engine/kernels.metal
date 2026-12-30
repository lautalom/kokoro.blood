#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint BLOCK = 32;
constant uint HAS_BIAS = 1;
constant uint HAS_RESIDUAL = 2;
constant uint HAS_GELU = 4;
constant uint HAS_MASK = 8;
constant uint HAS_GATHER = 16;
constant uint HAS_STYLE = 32;
constant uint HAS_LEAK = 128;
constant uint HAS_MOMENTS = 256;

struct Span {
    uint start;
    uint len;
};

struct Rows {
    uint scale;
    uint extra;
};

inline bool is_live(device const Span *spans, device const uint *owner, uint row, Rows rows) {
    Span s = spans[owner[row / rows.scale]];
    return row >= s.start * rows.scale && row < (s.start + s.len) * rows.scale + rows.extra;
}

inline float gelu_tanh(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(inner, -20.0f, 20.0f)));
}

inline float4 bounded_tanh(float4 x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

inline float4 bounded_sigmoid(float4 x) {
    return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

struct MatmulArgs {
    uint taps;
    uint in_width;
    uint out_width;
    int first_tap;
    int tap_rows;
    int in_shift;
    int out_shift;
    uint flags;
    Rows rows;
    uint residual_repeat;
    float gain;
};

template <typename T, int COLUMNS, bool SPLIT>
kernel void matmul_taps(
    device const half *in [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device const half *bias [[buffer(2)]],
    device const T *residual [[buffer(3)]],
    device const Span *spans [[buffer(4)]],
    device const uint *owner [[buffer(5)]],
    device T *out [[buffer(6)]],
    device float *moments [[buffer(7)]],
    constant MatmulArgs &a [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_in_simd [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = 32;
    constexpr auto shape = matmul2d_descriptor(ROWS, COLUMNS, static_cast<int>(dynamic_extent), false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    typedef extents<int, dynamic_extent, ROWS> LeftShape;
    typedef extents<int, COLUMNS, dynamic_extent> RightShape;
    typedef tensor<device half, LeftShape, tensor_inline> Left;
    typedef tensor<device half, RightShape, tensor_inline> Right;

    int row0 = tile.y * ROWS;
    int col0 = tile.x * COLUMNS;
    uint live = ~0u;
    if (a.flags & HAS_MASK) {
        bool mine = is_live(spans, owner, row0 + thread_in_simd, a.rows);
        live = simd_or(uint(mine) << thread_in_simd);
    }

    auto sum = op.template get_destination_cooperative_tensor<Left, Right, float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        sum[i] = 0;
    }
    int width = a.in_width;
    int stride = SPLIT ? 2 * width : width;
    int out_width = a.out_width;
    for (int t = 0; t < int(a.taps); ++t) {
        device half *x = const_cast<device half *>(in) + (row0 + (t - a.first_tap) * a.tap_rows) * stride + a.in_shift;
        device half *w = const_cast<device half *>(weight) + t * width * out_width + col0;
        Left left(x, LeftShape(width), array<int, 2>{1, stride});
        Right right(w, RightShape(width), array<int, 2>{1, out_width});
        op.run(left, right, sum);
        if (SPLIT) {
            Left remainder(x + width, LeftShape(width), array<int, 2>{1, stride});
            op.run(remainder, right, sum);
        }
    }
    auto result = op.template get_destination_cooperative_tensor<Left, Right, T>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        auto at = sum.get_multidimensional_index(i);
        int row = row0 + at[1];
        int col = col0 + at[0];
        float v = sum[i];
        if (a.flags & HAS_BIAS) {
            v += float(bias[col]);
        }
        if (a.flags & HAS_RESIDUAL) {
            v += float(residual[(row / int(a.residual_repeat)) * out_width + col + a.out_shift]);
        }
        if (a.flags & HAS_GELU) {
            v = gelu_tanh(v);
        }
        result[i] = (live >> at[1]) & 1 ? T(v * a.gain) : T(0);
        sum[i] = float(result[i]);
    }
    tensor<device T, extents<int, COLUMNS, ROWS>, tensor_inline> store(out + row0 * out_width + col0 + a.out_shift, extents<int, COLUMNS, ROWS>(), array<int, 2>{1, out_width});
    result.store(store);
    if (a.flags & HAS_MOMENTS) {
        device float *mine = moments + tile.y * 2 * out_width + col0;
        auto total = op.template get_column_reduction_destination_cooperative_tensor<Left, Right, float>();
        reduce_columns(sum, total);
        tensor<device float, extents<int, COLUMNS>, tensor_inline> totals(mine, extents<int, COLUMNS>(), array<int, 1>{1});
        total.store(totals);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) {
            sum[i] *= sum[i];
        }
        reduce_columns(sum, total);
        tensor<device float, extents<int, COLUMNS>, tensor_inline> squares(mine + out_width, extents<int, COLUMNS>(), array<int, 1>{1});
        total.store(squares);
    }
}

kernel void split(
    device const float4 *in [[buffer(0)]],
    device half4 *out [[buffer(1)]],
    constant uint &vectors_per_row [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
    float4 x = in[at.y * vectors_per_row + at.x];
    half4 high = half4(x);
    uint i = 2 * at.y * vectors_per_row + at.x;
    out[i] = high;
    out[i + vectors_per_row] = half4(x - float4(high));
}

struct MomentsArgs {
    uint width;
    Rows rows;
};

inline void store_moments(device float *moments, uint span, uint width, uint col, uint n, float4 shift, float4 sum, float4 squares) {
    float4 offset = sum / n;
    device float *row = moments + span * 2 * width + col;
    *(device float4 *)row = shift + offset;
    *(device float4 *)(row + width) = max(squares / n - offset * offset, 0.0f);
}

kernel void merge_moments(
    device const float *tiles [[buffer(0)]],
    device const Span *spans [[buffer(1)]],
    device float *moments [[buffer(2)]],
    constant MomentsArgs &a [[buffer(3)]],
    threadgroup float4 *partial [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE = 32;
    uint col = (group.x * BLOCK + lane) * 4;
    Span s = spans[group.y];
    uint n = s.len * a.rows.scale + a.rows.extra;
    uint first = s.start * a.rows.scale / TILE;
    uint end = first + (n + TILE - 1) / TILE;
    float4 sum = 0;
    float4 squares = 0;
    if (col < a.width) {
        for (uint t = first + simd; t < end; t += simds) {
            device const float *tile = tiles + t * 2 * a.width + col;
            sum += *(device const float4 *)tile;
            squares += *(device const float4 *)(tile + a.width);
        }
    }
    threadgroup float4 *held = partial + 2 * (simd * BLOCK + lane);
    held[0] = sum;
    held[1] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0 || col >= a.width) {
        return;
    }
    for (uint i = 1; i < simds; ++i) {
        sum += partial[2 * (i * BLOCK + lane)];
        squares += partial[2 * (i * BLOCK + lane) + 1];
    }
    store_moments(moments, group.y, a.width, col, n, 0, sum, squares);
}

template <typename T>
kernel void measure(
    device const T *in [[buffer(0)]],
    device const Span *spans [[buffer(1)]],
    device float *moments [[buffer(2)]],
    constant MomentsArgs &a [[buffer(3)]],
    threadgroup float4 *partial [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint col = (group.x * BLOCK + lane) * 4;
    if (col >= a.width) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    Span s = spans[group.y];
    uint begin = s.start * a.rows.scale;
    uint n = s.len * a.rows.scale + a.rows.extra;
    device const T *x = in + begin * a.width + col;
    float4 shift = float4(*(device const vec<T, 4> *)x);
    uint chunk = (n + simds - 1) / simds;
    uint from = min(simd * chunk, n);
    uint to = min(from + chunk, n);
    float4 sum = 0;
    float4 squares = 0;
    for (uint r = from; r < to; ++r) {
        float4 d = float4(*(device const vec<T, 4> *)(x + r * a.width)) - shift;
        sum += d;
        squares += d * d;
    }
    threadgroup float4 *held = partial + 2 * (simd * BLOCK + lane);
    held[0] = sum;
    held[1] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) {
        return;
    }
    for (uint i = 1; i < simds; ++i) {
        sum += partial[2 * (i * BLOCK + lane)];
        squares += partial[2 * (i * BLOCK + lane) + 1];
    }
    store_moments(moments, group.y, a.width, col, n, shift, sum, squares);
}

struct ActivateArgs {
    uint width;
    uint flags;
    Rows rows;
    float leak;
    uint style_width;
};

template <typename T>
kernel void adain_activate(
    device const T *in [[buffer(0)]],
    device const float *moments [[buffer(1)]],
    device const float *style [[buffer(2)]],
    device const half *alpha [[buffer(3)]],
    device const Span *spans [[buffer(4)]],
    device const uint *owner [[buffer(5)]],
    device T *out [[buffer(6)]],
    constant ActivateArgs &a [[buffer(7)]],
    uint2 at [[thread_position_in_grid]]) {
    uint col = at.x * 4;
    uint index = at.y * a.width + col;
    device vec<T, 4> *y = (device vec<T, 4> *)(out + index);
    uint span = owner[at.y / a.rows.scale];
    uint begin = spans[span].start * a.rows.scale;
    if (at.y < begin || at.y >= begin + spans[span].len * a.rows.scale + a.rows.extra) {
        *y = 0;
        return;
    }
    device const float *mean = moments + span * 2 * a.width + col;
    device const float *gamma = style + span * a.style_width + col;
    float4 x = float4(*(device const vec<T, 4> *)(in + index)) - *(device const float4 *)mean;
    x *= (1.0f + *(device const float4 *)gamma) * rsqrt(*(device const float4 *)(mean + a.width) + 1e-5f);
    x += *(device const float4 *)(gamma + a.width);
    if (a.flags & HAS_LEAK) {
        x = select(x, x * a.leak, x < 0);
    } else {
        float4 k = float4(*(device const half4 *)(alpha + col));
        float4 turns = k * x * M_1_PI_F;
        float4 s = sinpi(turns - rint(turns));
        x += s * s / k;
    }
    *y = vec<T, 4>(x);
}

struct NormArgs {
    uint width;
    uint flags;
    float epsilon;
    float leak;
    uint style_width;
    Rows rows;
};

kernel void layer_norm(
    device const float *in [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const half *gamma [[buffer(2)]],
    device const half *beta [[buffer(3)]],
    device const float *style [[buffer(4)]],
    device const Span *spans [[buffer(5)]],
    device const uint *owner [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant NormArgs &a [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float held[32];
    uint count = a.width / BLOCK;
    device float *y = out + row * a.width;
    if (!is_live(spans, owner, row, a.rows)) {
        for (uint i = 0; i < count; ++i) {
            y[i * BLOCK + lane] = 0;
        }
        return;
    }
    float sum = 0;
    for (uint i = 0; i < count; ++i) {
        uint c = i * BLOCK + lane;
        float v = in[row * a.width + c];
        if (a.flags & HAS_RESIDUAL) {
            v += residual[row * a.width + c];
        }
        held[i] = v;
        sum += v;
    }
    float mean = simd_sum(sum) / a.width;
    float squares = 0;
    for (uint i = 0; i < count; ++i) {
        held[i] -= mean;
        squares += held[i] * held[i];
    }
    float scale = rsqrt(simd_sum(squares) / a.width + a.epsilon);
    device const float *mine = style + owner[row] * a.style_width;
    for (uint i = 0; i < count; ++i) {
        uint c = i * BLOCK + lane;
        float v = held[i] * scale;
        if (a.flags & HAS_STYLE) {
            v = v * (1.0f + mine[c]) + mine[a.width + c];
        } else {
            v = v * float(gamma[c]) + float(beta[c]);
        }
        y[c] = (a.flags & HAS_LEAK) && v < 0 ? v * a.leak : v;
    }
}

kernel void attention(
    device const float *qkv [[buffer(0)]],
    device const Span *spans [[buffer(1)]],
    device const uint *owner [[buffer(2)]],
    device float *out [[buffer(3)]],
    threadgroup float *scores [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = 16;
    constexpr int HEAD = 64;
    constexpr int HIDDEN = 768;
    constexpr int STRIDE = 3 * HIDDEN;
    constexpr int CONTEXT = 512;
    int row0 = group.y * ROWS;
    Span s = spans[owner[row0]];
    int len = s.len;
    if (row0 < int(s.start) || row0 >= int(s.start) + len) {
        return;
    }
    device float *q = const_cast<device float *>(qkv) + group.x * HEAD + row0 * STRIDE;
    device float *k = const_cast<device float *>(qkv) + group.x * HEAD + HIDDEN + s.start * STRIDE;
    device float *v = k + HIDDEN;

    constexpr auto score_shape = matmul2d_descriptor(ROWS, 32, HEAD, false, true);
    matmul2d<score_shape, execution_simdgroup> score;
    tensor<device float, extents<int, HEAD, ROWS>, tensor_inline> queries(q, extents<int, HEAD, ROWS>(), array<int, 2>{1, STRIDE});
    for (int c = 0; c < len; c += 32) {
        tensor<device float, extents<int, HEAD, 32>, tensor_inline> keys(k + c * STRIDE, extents<int, HEAD, 32>(), array<int, 2>{1, STRIDE});
        tensor<threadgroup float, extents<int, 32, ROWS>, tensor_inline> part(scores + c, extents<int, 32, ROWS>(), array<int, 2>{1, CONTEXT});
        score.run(queries, keys, part);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < ROWS; ++r) {
        threadgroup float *row = scores + r * CONTEXT;
        float peak = -INFINITY;
        for (int c = lane; c < len; c += 32) {
            peak = max(peak, row[c]);
        }
        peak = simd_max(peak);
        float total = 0;
        for (int c = lane; c < len; c += 32) {
            row[c] = exp((row[c] - peak) * 0.125f);
            total += row[c];
        }
        float inverse = 1.0f / simd_sum(total);
        for (int c = lane; c < len; c += 32) {
            row[c] *= inverse;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto mix_shape = matmul2d_descriptor(ROWS, HEAD, static_cast<int>(dynamic_extent));
    matmul2d<mix_shape, execution_simdgroup> mix;
    typedef extents<int, dynamic_extent, ROWS> WeightShape;
    typedef extents<int, HEAD, dynamic_extent> ValueShape;
    tensor<threadgroup float, WeightShape, tensor_inline> weights(scores, WeightShape(len), array<int, 2>{1, CONTEXT});
    tensor<device float, ValueShape, tensor_inline> values(v, ValueShape(len), array<int, 2>{1, STRIDE});
    tensor<device float, extents<int, HEAD, ROWS>, tensor_inline> mixed(out + row0 * HIDDEN + group.x * HEAD, extents<int, HEAD, ROWS>(), array<int, 2>{1, HIDDEN});
    mix.run(weights, values, mixed);
}

struct LstmArgs {
    uint flags;
    uint style_width;
};

kernel void lstm(
    device const float *in [[buffer(0)]],
    device const float *style [[buffer(1)]],
    device const half4 *recurrent [[buffer(2)]],
    device const uint *gather [[buffer(3)]],
    device const Span *spans [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant LstmArgs &a [[buffer(6)]],
    threadgroup float4 *hidden [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint j [[thread_index_in_threadgroup]]) {
    constexpr uint HIDDEN = 256;
    uint direction = group.x;
    Span s = spans[group.y];
    device const half4 *w = recurrent + (direction * HIDDEN + j) * HIDDEN;
    uint gates = direction * 4 * HIDDEN + j;
    float4 constant_input = 0;
    if (a.flags & HAS_STYLE) {
        device const float *mine = style + group.y * a.style_width + gates;
        constant_input = float4(mine[0], mine[HIDDEN], mine[2 * HIDDEN], mine[3 * HIDDEN]);
    }
    threadgroup float *cell_out = (threadgroup float *)hidden;
    cell_out[j] = 0;
    float cell = 0;
    for (uint step = 0; step < s.len; ++step) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = s.start + (direction ? s.len - 1 - step : step);
        uint source = a.flags & HAS_GATHER ? gather[row] : row;
        device const float *x = in + source * 8 * HIDDEN + gates;
        float4 g = constant_input + float4(x[0], x[HIDDEN], x[2 * HIDDEN], x[3 * HIDDEN]);
        for (uint k = 0; k < HIDDEN / 4; ++k) {
            float4 h = hidden[k];
            g += float4(w[4 * k]) * h.x + float4(w[4 * k + 1]) * h.y + float4(w[4 * k + 2]) * h.z + float4(w[4 * k + 3]) * h.w;
        }
        float4 open = bounded_sigmoid(g);
        cell = open.y * cell + open.x * bounded_tanh(g.zzzz).x;
        float h = open.w * bounded_tanh(float4(cell)).x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cell_out[j] = h;
        out[row * 2 * HIDDEN + direction * HIDDEN + j] = h;
    }
}

struct EmbedArgs {
    uint width;
    uint flags;
};

kernel void embed(
    device const uint *tokens [[buffer(0)]],
    device const half *table [[buffer(1)]],
    device const half *positions [[buffer(2)]],
    device const Span *spans [[buffer(3)]],
    device const uint *owner [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant EmbedArgs &a [[buffer(6)]],
    uint2 at [[thread_position_in_grid]]) {
    float v = 0;
    if (is_live(spans, owner, at.y, Rows{1, 0})) {
        v = float(table[tokens[at.y] * a.width + at.x]);
        if (a.flags & HAS_BIAS) {
            v += float(positions[(at.y - spans[owner[at.y]].start) * a.width + at.x]);
        }
    }
    out[at.y * a.width + at.x] = v;
}

struct PlaceArgs {
    uint in_width;
    uint out_width;
    uint out_column;
    uint copied_columns;
    uint flags;
};

template <typename T>
kernel void place(
    device const T *in [[buffer(0)]],
    device const uint *gather [[buffer(1)]],
    device const Span *spans [[buffer(2)]],
    device const uint *owner [[buffer(3)]],
    device half *out [[buffer(4)]],
    constant PlaceArgs &a [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
    half v = 0;
    if (at.x < a.copied_columns && is_live(spans, owner, at.y, Rows{1, 0})) {
        uint row = a.flags & HAS_GATHER ? gather[at.y] : at.y;
        v = half(in[row * a.in_width + at.x]);
    }
    out[at.y * a.out_width + a.out_column + at.x] = v;
}

struct PoolArgs {
    uint width;
    Rows rows;
};

template <typename T>
kernel void depthwise_upsample(
    device const T *in [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device const half *bias [[buffer(2)]],
    device const Span *spans [[buffer(3)]],
    device const uint *owner [[buffer(4)]],
    device T *out [[buffer(5)]],
    constant PoolArgs &a [[buffer(6)]],
    uint2 at [[thread_position_in_grid]]) {
    float v = 0;
    if (is_live(spans, owner, at.y, a.rows)) {
        device const T *x = in + (at.y / 2) * a.width + at.x;
        device const half *w = weight + at.x * 3;
        v = at.y & 1 ? float(w[2]) * float(x[0]) + float(w[0]) * float(x[a.width]) : float(w[1]) * float(x[0]);
        v += float(bias[at.x]);
    }
    out[at.y * a.width + at.x] = T(v);
}

kernel void curve(
    device const float *in [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device const half *bias [[buffer(2)]],
    device const Span *spans [[buffer(3)]],
    device const uint *owner [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint WIDTH = 256;
    float sum = 0;
    for (uint c = lane; c < WIDTH; c += BLOCK) {
        sum += in[row * WIDTH + c] * float(weight[c * BLOCK]);
    }
    sum = simd_sum(sum) + float(bias[0]);
    if (lane == 0) {
        out[row] = is_live(spans, owner, row, Rows{2, 0}) ? sum : 0;
    }
}

kernel void halve_rate(
    device const float *in [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device const half *bias [[buffer(2)]],
    device const Span *spans [[buffer(3)]],
    device const uint *owner [[buffer(4)]],
    device half *out [[buffer(5)]],
    uint row [[thread_position_in_grid]]) {
    float v = 0;
    if (is_live(spans, owner, row, Rows{1, 0})) {
        device const float *x = in + 2 * row;
        v = x[-1] * float(weight[0]) + x[0] * float(weight[1]) + x[1] * float(weight[2]) + float(bias[0]);
    }
    out[row] = half(v);
}

constant uint SAMPLES_PER_FRAME = 600;
constant uint SAMPLES_PER_F0 = 300;
constant uint HARMONICS = 9;

inline uint noise_bits(uint stream, uint index) {
    uint z = index + 0x9E3779B9u * (stream + 1);
    z ^= z >> 16;
    z *= 0x21f0aaadu;
    z ^= z >> 15;
    z *= 0x735a2d97u;
    return z ^ (z >> 15);
}

inline float noise_uniform(uint stream, uint index) {
    return (float(noise_bits(stream, index) >> 8) + 0.5f) * 0x1p-24f;
}

inline float noise_normal(uint stream, uint index) {
    return sqrt(-2.0f * precise::log(noise_uniform(stream, 2 * index))) * precise::cos(2.0f * M_PI_F * noise_uniform(stream, 2 * index + 1));
}

kernel void phase_turns(
    device const float *f0 [[buffer(0)]],
    device const Span *spans [[buffer(1)]],
    device uint *turns [[buffer(2)]],
    uint span [[thread_position_in_grid]]) {
    uint begin = spans[span].start * 2;
    uint end = begin + spans[span].len * 2;
    uint acc = 0;
    for (uint i = begin; i < end; ++i) {
        acc += uint(fract(f0[i] * (float(SAMPLES_PER_F0) / 24000.0f)) * 0x1p24f) << 8;
        turns[i] = acc;
    }
}

kernel void harmonic_source(
    device const float *f0 [[buffer(0)]],
    device const uint *turns [[buffer(1)]],
    device const half *mix [[buffer(2)]],
    device const half *bias [[buffer(3)]],
    device const Span *spans [[buffer(4)]],
    device const uint *owner [[buffer(5)]],
    device float *out [[buffer(6)]],
    uint row [[thread_position_in_grid]]) {
    Span s = spans[owner[row / SAMPLES_PER_FRAME]];
    uint begin = s.start * SAMPLES_PER_FRAME;
    if (row < begin || row >= begin + s.len * SAMPLES_PER_FRAME) {
        return;
    }
    uint t = row - begin;
    uint first = s.start * 2;
    uint last = first + s.len * 2 - 1;
    uint centered = max(t, SAMPLES_PER_F0 / 2) - SAMPLES_PER_F0 / 2;
    uint low = first + centered / SAMPLES_PER_F0;
    float into_next = t < SAMPLES_PER_F0 / 2 ? 0.0f : float(centered % SAMPLES_PER_F0) + 0.5f;
    float next_f0 = f0[min(low + 1, last)];
    bool voiced = f0[first + t / SAMPLES_PER_F0] > 10.0f;
    float sum = float(bias[0]);
    for (uint h = 0; h < HARMONICS; ++h) {
        float v = noise_normal(1, HARMONICS * t + h) * (voiced ? 0.003f : 0.1f / 3.0f);
        if (voiced) {
            float base = float(turns[low] * (h + 1)) * 0x1p-32f;
            float rate = low == last ? 0.0f : fract(next_f0 * float(h + 1) / 24000.0f);
            float turn = base + fract(into_next * rate);
            v += 0.1f * sinpi(2.0f * (turn - rint(turn)));
        }
        sum += v * float(mix[h]);
    }
    out[row] = precise::tanh(sum);
}

constant uint FFT = 20;
constant uint HOP = 5;
constant uint BINS = 11;
constant uint SPECTRUM_ROWS_PER_FRAME = 120;
constant float COS20[20] = {
    1.0f, 0.95105651629515357f, 0.80901699437494742f, 0.58778525229247313f, 0.30901699437494742f,
    0.0f, -0.30901699437494742f, -0.58778525229247313f, -0.80901699437494742f, -0.95105651629515357f,
    -1.0f, -0.95105651629515357f, -0.80901699437494742f, -0.58778525229247313f, -0.30901699437494742f,
    0.0f, 0.30901699437494742f, 0.58778525229247313f, 0.80901699437494742f, 0.95105651629515357f};

inline float hann(uint n) {
    return 0.5f - 0.5f * COS20[n];
}

inline float cos20(uint n) {
    return COS20[n % FFT];
}

inline float sin20(uint n) {
    return COS20[(n + 15) % FFT];
}

kernel void spectrum(
    device const float *in [[buffer(0)]],
    device const Span *spans [[buffer(1)]],
    device const uint *owner [[buffer(2)]],
    device half *out [[buffer(3)]],
    uint row [[thread_position_in_grid]]) {
    device half *y = out + row * 2 * BINS;
    if (!is_live(spans, owner, row, Rows{SPECTRUM_ROWS_PER_FRAME, 1})) {
        for (uint k = 0; k < 2 * BINS; ++k) {
            y[k] = 0;
        }
        return;
    }
    Span s = spans[owner[row / SPECTRUM_ROWS_PER_FRAME]];
    int count = s.len * SAMPLES_PER_FRAME;
    int from = int(row - s.start * SPECTRUM_ROWS_PER_FRAME) * int(HOP) - int(FFT / 2);
    device const float *x = in + s.start * SAMPLES_PER_FRAME;
    float windowed[20];
    for (int n = 0; n < int(FFT); ++n) {
        int i = abs(from + n);
        i = i >= count ? 2 * (count - 1) - i : i;
        windowed[n] = x[i] * hann(n);
    }
    for (uint k = 0; k < BINS; ++k) {
        float re = 0;
        float im = 0;
        for (uint n = 0; n < FFT; ++n) {
            re += windowed[n] * cos20(k * n);
            im -= windowed[n] * sin20(k * n);
        }
        bool real_bin = k == 0 || k == BINS - 1;
        im = real_bin ? 0.0f : im;
        y[k] = half(sqrt(re * re + im * im));
        y[BINS + k] = half(real_bin ? (re < 0 ? M_PI_F : 0.0f) : precise::atan2(im, re));
    }
}

kernel void inverse_spectrum(
    device const half *in [[buffer(0)]],
    device const Span *spans [[buffer(1)]],
    device const uint *owner [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint row [[thread_position_in_grid]]) {
    constexpr uint IN_WIDTH = 32;
    Span s = spans[owner[row / SPECTRUM_ROWS_PER_FRAME]];
    uint begin = s.start * SPECTRUM_ROWS_PER_FRAME;
    uint count = s.len * SPECTRUM_ROWS_PER_FRAME;
    if (row < begin || row >= begin + count) {
        return;
    }
    int q = row - begin;
    float sum[5] = {0, 0, 0, 0, 0};
    float envelope[5] = {0, 0, 0, 0, 0};
    for (int t = max(q - 1, 0); t <= min(q + 2, int(count)); ++t) {
        device const half *x = in + (begin + t) * IN_WIDTH;
        uint n0 = (q + 2 - t) * HOP;
        float re[11];
        float im[11];
        for (uint k = 0; k < BINS; ++k) {
            float magnitude = exp(float(x[k])) * (k == 0 || k == BINS - 1 ? 1.0f : 2.0f);
            float phase = precise::sin(float(x[BINS + k]));
            re[k] = magnitude * precise::cos(phase);
            im[k] = magnitude * precise::sin(phase);
        }
        for (uint j = 0; j < HOP; ++j) {
            uint n = n0 + j;
            float v = 0;
            for (uint k = 0; k < BINS; ++k) {
                v += re[k] * cos20(k * n) - im[k] * sin20(k * n);
            }
            float w = hann(n);
            sum[j] += v * w / float(FFT);
            envelope[j] += w * w;
        }
    }
    for (uint j = 0; j < HOP; ++j) {
        out[row * HOP + j] = sum[j] / envelope[j];
    }
}

struct MixArgs {
    uint width;
    Rows rows;
    float leak;
};

kernel void mean_of_three(
    device const half4 *a [[buffer(0)]],
    device const half4 *b [[buffer(1)]],
    device const half4 *c [[buffer(2)]],
    device const Span *spans [[buffer(3)]],
    device const uint *owner [[buffer(4)]],
    device half4 *out [[buffer(5)]],
    constant MixArgs &args [[buffer(6)]],
    uint2 at [[thread_position_in_grid]]) {
    uint i = at.y * args.width / 4 + at.x;
    float4 v = (float4(a[i]) + float4(b[i]) + float4(c[i])) / 3.0f;
    out[i] = is_live(spans, owner, at.y, args.rows) ? half4(select(v, v * args.leak, v < 0)) : half4(0);
}

kernel void leaky(
    device const half4 *in [[buffer(0)]],
    device half4 *out [[buffer(1)]],
    constant MixArgs &args [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
    uint i = at.y * args.width / 4 + at.x;
    half4 v = in[i];
    out[i] = select(v, v * half(args.leak), v < 0);
}

kernel void reflect_join(
    device const half4 *upsampled [[buffer(0)]],
    device const half4 *source [[buffer(1)]],
    device const Span *spans [[buffer(2)]],
    device const uint *owner [[buffer(3)]],
    device half4 *out [[buffer(4)]],
    constant MixArgs &args [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
    uint stride = args.width / 4;
    uint i = at.y * stride + at.x;
    if (!is_live(spans, owner, at.y, args.rows)) {
        out[i] = 0;
        return;
    }
    bool is_first = at.y == spans[owner[at.y / args.rows.scale]].start * args.rows.scale;
    out[i] = upsampled[is_first ? i + stride : i - stride] + source[i];
}

template [[host_name("matmul_wide")]] kernel decltype(matmul_taps<float, 32, true>) matmul_taps<float, 32, true>;
template [[host_name("matmul_wide_64")]] kernel decltype(matmul_taps<float, 64, true>) matmul_taps<float, 64, true>;
template [[host_name("matmul_half")]] kernel decltype(matmul_taps<half, 32, false>) matmul_taps<half, 32, false>;
template [[host_name("matmul_half_64")]] kernel decltype(matmul_taps<half, 64, false>) matmul_taps<half, 64, false>;
template [[host_name("measure_wide")]] kernel decltype(measure<float>) measure<float>;
template [[host_name("measure_half")]] kernel decltype(measure<half>) measure<half>;
template [[host_name("activate_wide")]] kernel decltype(adain_activate<float>) adain_activate<float>;
template [[host_name("activate_half")]] kernel decltype(adain_activate<half>) adain_activate<half>;
template [[host_name("place_wide")]] kernel decltype(place<float>) place<float>;
template [[host_name("place_half")]] kernel decltype(place<half>) place<half>;
template [[host_name("depthwise_wide")]] kernel decltype(depthwise_upsample<float>) depthwise_upsample<float>;
template [[host_name("depthwise_half")]] kernel decltype(depthwise_upsample<half>) depthwise_upsample<half>;
