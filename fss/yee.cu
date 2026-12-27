// One transverse Yee plane per blockIdx.y. Magnetic fields are stored as Z0 H.
// N is the number of cells across a period, P the absorbing layer thickness.
constexpr int N = FSS_N;
constexpr int P = FSS_P;
constexpr int A = N * N;
constexpr int W = (A + 31) / 32;

__device__ __forceinline__ void stretch(float &x, float &y, float *memory,
                                         const float *coef, int q, int k, int nz) {
    if (k >= P && k < nz - 1 - P) return;
    int slot = (k < P ? k : k - nz + 1 + 2*P) * A + q;
    float u = coef[0] * memory[slot] + coef[1] * x;
    float v = coef[0] * memory[slot + 2*P*A] + coef[1] * y;
    memory[slot] = u;
    memory[slot + 2*P*A] = v;
    x = coef[2] * x + u;
    y = coef[2] * y + v;
}

extern "C" __global__ void magnetic(const float *__restrict__ e, float *__restrict__ h,
    const float *__restrict__ coeff, float *memory, int nz, float courant) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    if (q >= A) return;
    int i = k*A + q, m = nz*A;
    int rx = i + (q%N == N-1 ? 1-N : 1);
    int ry = i + (q >= A-N ? N-A : N);
    float ex = e[i], ey = e[m+i], ez = e[2*m+i];
    float dx = e[i+A] - ex, dy = e[m+i+A] - ey;
    stretch(dx, dy, memory, coeff + 3*k, q, k, nz);
    h[i]     += courant * (dy - (e[2*m+ry] - ez));
    h[m+i]   += courant * ((e[2*m+rx] - ez) - dx);
    h[2*m+i] += courant * ((e[ry] - ex) - (e[m+rx] - ey));
}

__device__ __forceinline__ float partial_sum(float value, int q) {
    unsigned lanes = __activemask();
    for (int d = 16; d; d >>= 1) {
        float other = __shfl_down_sync(lanes, value, d);
        if ((q & 31) + d < 32 && q + d < A) value += other;
    }
    return value;
}

extern "C" __global__ void electric(float *__restrict__ e, const float *__restrict__ h,
    const float *__restrict__ coeff, float *memory, int nz, int sheet,
    const unsigned char *pec, const float *pulse, const int *base, int offset,
    float *samples) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    if (q >= A) return;
    int i = k*A + q, m = nz*A;
    int lx = i + (q%N == 0 ? N-1 : -1);
    int ly = i + (q < N ? A-N : -N);
    const float *p = coeff + k*7;
    float hx = h[i], hy = h[m+i], hz = h[2*m+i];
    e[2*m+i] = p[2]*e[2*m+i] + p[3]*((hy - h[m+lx]) - (hx - h[ly]));
    // Tangential E on the outside of the absorbing layer stays zero.
    if (k == 0) return;
    float dx = hx - h[i-A], dy = hy - h[m+i-A];
    stretch(dx, dy, memory, p+4, q, k, nz);
    float ex = p[0]*e[i] + p[1]*((hz - h[2*m+ly]) - dy);
    float ey = p[0]*e[m+i] + p[1]*(dx - (hz - h[2*m+lx]));
    if (k == P+3) ex += pulse[*base + offset];
    if (k == sheet) {
        unsigned char b = pec[q];
        if (b & 1) ex = 0;
        if (b & 2) ey = 0;
    }
    e[i] = ex;
    e[m+i] = ey;
    if (k == P+7 || k == nz-1-P-7) {
        float sx = partial_sum(ex, q);
        float sy = partial_sum(ey, q);
        if ((q & 31) == 0) {
            int pos = (4*(*base+offset) + (k == P+7 ? 0 : 2))*W + (q >> 5);
            samples[pos] = sx;
            samples[pos+W] = sy;
        }
    }
}

extern "C" __global__ void advance(int *base, int count) {
    *base += count;
}

// Fourier components of the tangential electric field on the patterned plane.
extern "C" __global__ void tangential(const float *e, int nz, int sheet,
    const int *base, int offset, const double2 *phase, double2 *field, int steps) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int band = blockIdx.y, component = blockIdx.z;
    if (q >= A) return;
    int j = (2*band + component)*A + q;
    double2 w = phase[band*steps + *base + offset];
    double value = e[(component*nz + sheet)*A + q];
    field[j].x += value*w.x;
    field[j].y += value*w.y;
}
