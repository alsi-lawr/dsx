// Native EXL3 mul1: TC-ordered streams and symmetric 128-wide Hadamards.
// Preserve the stream bytes on upload. Move the two scale vectors behind
// them so that resident experts share DSX's existing pre/post kernels.
extern "C" __global__ void repack_exl3(int k2, const uint32_t *src, uint32_t *dst, int k, int n) {
  const size_t tr = t16_trellis_bytes(k2, k, n) / 4, scales = (k + n) / 2;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < tr + scales) dst[i] = src[i < tr ? i + scales + 1 : i - tr];
}

__device__ __forceinline__ int exl3_position(int r, int c) {
  return ((c & 7) << 5) | ((r & 6) << 2) | ((c & 8) >> 1) | ((r & 8) >> 2) | (r & 1);
}

__device__ __forceinline__ __half exl3_value(uint32_t state) {
  const uint32_t b = __dp4a(state * 0x83dcd12du, 0x01010101u, 0u);
  return __hfma(__int2half_rn(1024 + b), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

// One warp per tile. Each lane reads its eight consecutive positions, writing
// two pairs of rows in each of the two output column groups.
template<int K2>
__device__ __forceinline__ void exl3_tile(const uint32_t *w, __half *out, int n, int k) {
  const int lane = threadIdx.x & 31, tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (tile >= (k / 16) * (n / 16)) return;
  const int kb = tile / (n / 16), nb = tile % (n / 16);
  const uint32_t *p = w + (size_t)tile * 4 * K2;
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const int r = 2 * (lane & 3) + 8 * (pair & 1), c = lane / 4 + 8 * (pair / 2);
    const int t = 8 * lane + 2 * pair;
    __half2 h = __halves2half2(exl3_value(t16_state(p, K2, t)), exl3_value(t16_state(p, K2, t + 1)));
    *(__half2 *)(out + (size_t)(16 * nb + c) * k + 16 * kb + r) = h;
  }
}

extern "C" __global__ void dequant_exl3_f16(int k2, const uint32_t *w, __half *out, int n, int k) {
  if (k2 == 4) exl3_tile<4>(w, out, n, k);
  else if (k2 == 5) exl3_tile<5>(w, out, n, k);
  else if (k2 == 12) exl3_tile<12>(w, out, n, k);
}

// DSX's int8 activation groups, split-K schedule and reduction buffers.
// Sum the four unsigned product bytes against one replicated signed input.
template<int K2>
__device__ __forceinline__ void exl3_gemv(const uint32_t *xp, const float *xd, const int *xs,
    const int *sel, const ExpSlot *tab, const unsigned char *base,
    int layer, int E, int K, int T, int role, int k, int n, int S, float *part) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int pairs = n / 32, picks = T * K, groups = k / 256;
  if (warp >= picks * pairs * S) return;
  const int s = warp / (picks * pairs), j = (warp / pairs) % picks;
  const int nb = 2 * (warp % pairs) + lane / 16, c = lane & 15;
  const ExpSlot sl = tab[layer * E + sel[j]];
  if (sl.gate == ~0ull) return;
  const uint32_t *tr = (const uint32_t *)t16_mat(sl, base, role);
  const uint32_t *x = xp + (size_t)j * (k / 2);
  float f = 0.f;
  for (int gr = groups * s / S; gr < groups * (s + 1) / S; gr++) {
    int acc = 0;
#pragma unroll 2
    for (int kb = 16 * gr; kb < 16 * gr + 16; kb++) {
      const uint32_t *p = tr + ((size_t)kb * (n / 16) + nb) * (4 * K2);
#pragma unroll
      for (int r = 0; r < 16; r += 2) {
        const uint32_t q = __ldg(x + 8 * kb + r / 2);
        const int t = exl3_position(r, c);
        acc = t16_dp4a(t16_state(p, K2, t) * 0x83dcd12du, (int)__byte_perm(q, q, 0x0000), acc);
        acc = t16_dp4a(t16_state(p, K2, t + 1) * 0x83dcd12du, (int)__byte_perm(q, q, 0x2222), acc);
      }
    }
    const size_t off = (size_t)j * groups + gr;
    f += xd[off] * (0.00676727294921875f * (float)acc - 3.453125f * (float)xs[off]);
  }
  part[((size_t)s * picks + j) * n + 16 * nb + c] = f;
}

#define EXL3_GEMV(K2) \
extern "C" __global__ void exl3d_gemv_##K2(const uint32_t *xp, const float *xd, const int *xs, const int *sel, \
    const ExpSlot *tab, const unsigned char *base, int layer, int E, int K, int T, int role, int k, int n, int S, float *part) { \
  exl3_gemv<K2>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part); \
}
EXL3_GEMV(4)
EXL3_GEMV(5)
#undef EXL3_GEMV

// Dense EXL3 uses a Hadamard on each side of the inner product. Only the
// activations are transformed. For prefill the inner tiles share the existing
// temporary cuBLAS workspace, while decode consumes the six-bit stream directly.
extern "C" __global__ void exl3_dense_pre(const void *x, const __half *suh, void *out,
    int k, int ldx, int t, int half_in, int half_out) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= t * (k / 128)) return;
  const int row = warp / (k / 128), base = warp % (k / 128) * 128 + lane;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = base + j * 32, i = row * ldx + c;
    const float a = half_in ? __half2float(((const __half *)x)[i]) : ((const float *)x)[i];
    v[j] = a * __half2float(suh[c]);
  }
  t16_had128_strided(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = row * k + base + j * 32;
    const float z = v[j] * 0.08838834764831845f;
    if (half_out) ((__half *)out)[i] = __float2half(z);
    else ((float *)out)[i] = z;
  }
}

extern "C" __global__ void exl3_dense_post(float *y, const __half *svh, int n, int ldy, int t) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= t * (n / 128)) return;
  const int row = warp / (n / 128), base = warp % (n / 128) * 128 + lane;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = y[row * ldy + base + j * 32];
  t16_had128_strided(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = base + j * 32;
    y[row * ldy + c] = v[j] * 0.08838834764831845f * __half2float(svh[c]);
  }
}

// One CTA per 16 outputs. Four adjacent lanes cover all 16 inputs of a tile
// for a pair of output columns. The same eight weights feed all verify rows.
template<int T>
__device__ __forceinline__ void exl3_dense_dot(const uint32_t *tr, const float *x, float *y,
    int k, int n, int ldy, int t) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = 2 * (lane & 3), c = lane >> 2;
  float a[T] = {}, b[T] = {};
  for (int kb = warp; kb < k / 16; kb += 8) {
    const uint32_t *p = tr + ((size_t)kb * (n / 16) + blockIdx.x) * 48;
    // Each lane needs 48 bits and the preceding state. Only lane 0 wraps.
    const int i = 3 * lane / 2;
    const uint64_t bits = (lane & 1)
        ? ((uint64_t)p[i] << 32) | p[i+1]
        : ((uint64_t)p[i ? i-1 : 47] << 48) | ((uint64_t)p[i] << 16) | (p[i+1] >> 16);
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      w[j] = __half2float(exl3_value((uint32_t)(bits >> (42 - 6 * j)) & 65535u));
#pragma unroll
    for (int s = 0; s < T; ++s) {
      if (s >= t) break;
      const float *v = x + s * k + kb * 16 + r;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float z = v[(j & 1) + 4 * (j & 2)];
        a[s] += w[j] * z;
        b[s] += w[j + 4] * z;
      }
    }
  }
  __shared__ float part[T][8][16];
#pragma unroll
  for (int s = 0; s < T; ++s) {
    if (s >= t) break;
#pragma unroll
    for (int delta = 2; delta; delta >>= 1) {
      a[s] += __shfl_down_sync(0xffffffffu, a[s], delta, 4);
      b[s] += __shfl_down_sync(0xffffffffu, b[s], delta, 4);
    }
    if (!(lane & 3)) {
      part[s][warp][c] = a[s];
      part[s][warp][c + 8] = b[s];
    }
  }
  __syncthreads();
  if (threadIdx.x < t * 16) {
    const int s = threadIdx.x / 16, j = threadIdx.x % 16;
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += part[s][w][j];
    y[s * ldy + blockIdx.x * 16 + j] = sum;
  }
}

extern "C" __global__ void exl3_dense_gemv(const uint32_t *tr, const float *x, float *y,
    int k, int n, int ldy, int t) {
  if (t == 1) exl3_dense_dot<1>(tr, x, y, k, n, ldy, t);
  else if (t <= 4) exl3_dense_dot<4>(tr, x, y, k, n, ldy, t);
  else exl3_dense_dot<8>(tr, x, y, k, n, ldy, t);
}
