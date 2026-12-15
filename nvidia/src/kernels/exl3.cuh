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
  else exl3_tile<5>(w, out, n, k);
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
