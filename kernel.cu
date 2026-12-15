// Six ordered two-qubit gates on the six high bits A B C D E F.
// A column contains 64 amplitudes with the same 16 low address bits.
extern "C" {
__constant__ float2 U[6][16];
}

__device__ __forceinline__ float2 mac(float2 w, float2 z, float2 sum) {
    return make_float2(fmaf(-w.y, z.y, fmaf(w.x, z.x, sum.x)),
                       fmaf( w.y, z.x, fmaf(w.x, z.y, sum.y)));
}

__device__ __forceinline__ float2 row(const float2 *w, float2 a, float2 b,
                                      float2 c, float2 d) {
    float2 s = mac(w[0], a, make_float2(0, 0));
    s = mac(w[1], b, s);
    s = mac(w[2], c, s);
    return mac(w[3], d, s);
}

// Arguments follow the target pair in binary order 00, 01, 10, 11.
__device__ __forceinline__ void gate(const float2 *w, float2 &a, float2 &b,
                                     float2 &c, float2 &d) {
    float2 p = row(w,      a, b, c, d);
    float2 q = row(w + 4,  a, b, c, d);
    float2 r = row(w + 8,  a, b, c, d);
    float2 s = row(w + 12, a, b, c, d);
    a = p;
    b = q;
    c = r;
    d = s;
}

// Transpose a slot bit with a lane bit. Only 01 and 10 change owner.
// XOR exchanges raw float bits without rounding the amplitudes.
__device__ __forceinline__ void exchange(float &low, float &high, unsigned bit) {
    unsigned mask = 0u - ((threadIdx.x >> bit) & 1u);
    unsigned a = __float_as_uint(low);
    unsigned b = __float_as_uint(high);
    unsigned sent = (a & mask) | (b & ~mask);
    unsigned partner = __shfl_xor_sync(0xffffffffu, sent, 1u << bit);
    unsigned change = sent ^ partner;
    low  = __uint_as_float(a ^ (change & mask));
    high = __uint_as_float(b ^ (change & ~mask));
}

__device__ __forceinline__ void swap_bit(float2 &low, float2 &high, unsigned bit) {
    exchange(low.x, high.x, bit);
    exchange(low.y, high.y, bit);
}

extern "C" __global__ void fuse(const float2 *__restrict__ x, float2 *__restrict__ y) {
    constexpr unsigned cols = 1u << 16;
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned column = (t >> 5) * 4 + (t & 3);
    unsigned lane_bits = (t >> 2) & 7;

    // Slots ABC, lanes DEF. Each warp covers four columns.
    const float2 *in = x + column + lane_bits * cols;
    float2 z0 = in[ 0 * cols];
    float2 z1 = in[ 8 * cols];
    float2 z2 = in[16 * cols];
    float2 z3 = in[24 * cols];
    float2 z4 = in[32 * cols];
    float2 z5 = in[40 * cols];
    float2 z6 = in[48 * cols];
    float2 z7 = in[56 * cols];

    gate(U[0], z0, z2, z4, z6);  // AB
    gate(U[0], z1, z3, z5, z7);
    gate(U[1], z0, z1, z2, z3);  // BC
    gate(U[1], z4, z5, z6, z7);

    // Exchange B and D. Slots ADC, lanes BEF.
    swap_bit(z0, z2, 4);
    swap_bit(z1, z3, 4);
    swap_bit(z4, z6, 4);
    swap_bit(z5, z7, 4);
    gate(U[2], z0, z2, z1, z3);  // CD
    gate(U[2], z4, z6, z5, z7);

    // Exchange C and E. Slots ADE, lanes BCF.
    swap_bit(z0, z1, 3);
    swap_bit(z2, z3, 3);
    swap_bit(z4, z5, 3);
    swap_bit(z6, z7, 3);
    gate(U[3], z0, z1, z2, z3);  // DE
    gate(U[3], z4, z5, z6, z7);

    // Exchange D and F. Slots AFE, lanes BCD.
    swap_bit(z0, z2, 2);
    swap_bit(z1, z3, 2);
    swap_bit(z4, z6, 2);
    swap_bit(z5, z7, 2);
    gate(U[4], z0, z2, z1, z3);  // EF
    gate(U[4], z4, z6, z5, z7);
    gate(U[5], z0, z4, z2, z6);  // FA
    gate(U[5], z1, z5, z3, z7);

    // Scatter AFE around BCD to restore the original global order.
    float2 *out = y + column + lane_bits * 4 * cols;
    out[ 0 * cols] = z0;
    out[ 2 * cols] = z1;
    out[ 1 * cols] = z2;
    out[ 3 * cols] = z3;
    out[32 * cols] = z4;
    out[34 * cols] = z5;
    out[33 * cols] = z6;
    out[35 * cols] = z7;
}
