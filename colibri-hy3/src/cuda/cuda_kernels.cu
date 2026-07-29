// Colibri-Hy3 CUDA Kernels
// Targets: RTX 5090 (sm_89) and RTX 4090 (sm_89)
#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" {

// GQA Attention kernel
__global__ void attention_gqa_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int N, int H, int KH, int HD, int G,
    int seq_len, int kv_len
) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int kh = h / G;
    if (s >= N || h >= H) return;

    const float* qs = q + (int64_t)s * H * HD + (int64_t)h * HD;
    float max_score = -1e20f;
    float exp_sum = 0;
    float attn_vals[128];
    int tid = threadIdx.x;

    __shared__ float s_attn[256];

    for (int t = 0; t < kv_len; t++) {
        const float* kt = k + (int64_t)t * KH * HD + (int64_t)kh * HD;
        float score = 0;
        for (int i = tid; i < HD; i += blockDim.x)
            score += qs[i] * kt[i];
        __syncthreads();
        if (tid == 0) {
            score /= sqrtf((float)HD);
            s_attn[t] = score;
            if (t == 0 || score > max_score) max_score = score;
        }
        __syncthreads();
    }

    for (int t = 0; t < kv_len; t++) {
        float e = __expf(s_attn[t] - max_score);
        if (tid == 0) s_attn[t] = e;
        exp_sum += e;
    }
    __syncthreads();

    float* out_h = out + (int64_t)s * H * HD + (int64_t)h * HD;
    for (int i = tid; i < HD; i += blockDim.x) {
        float val = 0;
        for (int t = 0; t < kv_len; t++) {
            const float* vt = v + (int64_t)t * KH * HD + (int64_t)kh * HD;
            val += (s_attn[t] / exp_sum) * vt[i];
        }
        out_h[i] = val;
    }
}

// Expert Matmul: gate + up computation
__global__ void expert_matmul_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_gate,
    const float* __restrict__ w_up,
    float* __restrict__ gate_out,
    float* __restrict__ up_out,
    int S, int I, int O
) {
    int s = blockIdx.x;
    int o = blockIdx.y;
    if (s >= S || o >= O) return;

    float g_sum = 0, u_sum = 0;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        float xv = x[(int64_t)s * I + i];
        g_sum += xv * w_gate[(int64_t)o * I + i];
        u_sum += xv * w_up[(int64_t)o * I + i];
    }

    __shared__ float g_red[256], u_red[256];
    g_red[threadIdx.x] = g_sum;
    u_red[threadIdx.x] = u_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            g_red[threadIdx.x] += g_red[threadIdx.x + stride];
            u_red[threadIdx.x] += u_red[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        gate_out[(int64_t)s * O + o] = g_red[0];
        up_out[(int64_t)s * O + o] = u_red[0];
    }
}

// SiLU activation + element-wise multiply
__global__ void silu_mul_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = gate[i];
    gate[i] = (g / (1 + __expf(-g))) * up[i];
}

// RMSNorm kernel
__global__ void rmsnorm_kernel(
    float* __restrict__ x,
    const float* __restrict__ w,
    int N, float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float ss_shared;
    if (threadIdx.x == 0) ss_shared = 0;
    __syncthreads();

    float ss = 0;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        ss += x[i] * x[i];
    atomicAdd(&ss_shared, ss);
    __syncthreads();

    float s = rsqrt(ss_shared / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        x[i] *= s * w[i];
}

// RoPE kernel
__global__ void rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    int pos, int head_dim, int n_heads, int n_kv_heads
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (i >= head_dim / 2) return;

    float freq = 1.0f / powf(10000.0f, (float)(i * 2) / head_dim);
    float theta = pos * freq;
    float c = cosf(theta), s = sinf(theta);

    if (h < n_heads) {
        float* qh = q + (int64_t)h * head_dim;
        float v0 = qh[i * 2], v1 = qh[i * 2 + 1];
        qh[i * 2] = v0 * c - v1 * s;
        qh[i * 2 + 1] = v0 * s + v1 * c;
    }
    if (h < n_kv_heads) {
        float* kh = k + (int64_t)h * head_dim;
        float v0 = kh[i * 2], v1 = kh[i * 2 + 1];
        kh[i * 2] = v0 * c - v1 * s;
        kh[i * 2 + 1] = v0 * s + v1 * c;
    }
}

// Launch wrappers
extern "C" int launch_attention_gqa(
    const float* q, const float* k, const float* v, float* out,
    int N, int H, int KH, int HD, int seq_len, int kv_len,
    cudaStream_t stream
) {
    dim3 grid(N, H);
    attention_gqa_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, out, N, H, KH, HD, H / KH, seq_len, kv_len);
    return cudaGetLastError();
}

extern "C" int launch_expert_matmul(
    const float* x, const float* w_gate, const float* w_up,
    float* gate_out, float* up_out,
    int S, int I, int O, cudaStream_t stream
) {
    dim3 grid(S, O);
    expert_matmul_kernel<<<grid, 128, 0, stream>>>(
        x, w_gate, w_up, gate_out, up_out, S, I, O);
    return cudaGetLastError();
}

extern "C" int launch_silu_mul(float* gate, const float* up, int N, cudaStream_t stream) {
    int blocks = (N + 255) / 256;
    silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, N);
    return cudaGetLastError();
}

extern "C" int launch_rmsnorm(float* x, const float* w, int N, float eps, cudaStream_t stream) {
    rmsnorm_kernel<<<1, 256, 0, stream>>>(x, w, N, eps);
    return cudaGetLastError();
}

extern "C" int launch_rope(float* q, float* k, int pos, int hd, int nh, int nkh, cudaStream_t stream) {
    int n = nh > nkh ? nh : nkh;
    rope_kernel<<<n, hd / 2, 0, stream>>>(q, k, pos, hd, nh, nkh);
    return cudaGetLastError();
}

} // extern "C"
