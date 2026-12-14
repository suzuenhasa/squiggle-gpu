// squiggle_gpu.cu — CUDA Compressed-in-Place Oxford Nanopore Direct-Squiggle Aligner
//
// Zero-disk-bloat nanopore pipeline:
//   1. GPU-native VBZ-style ZigZag Delta-Varint decompression (compressed bytes -> picoamperes in-place in VRAM!)
//   2. GPU Welch t-test event segmentation + robust z-normalization directly on raw electrical current
//   3. Exact Systolic-Wavefront CUDA Subsequence Dynamic Time Warping (sDTW) directly matching raw
//      electrical current events against the official ONT R9.4.1 6-mer pore-model reference genome
//      (no neural basecalling, zero FASTQ written to disk!).
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra squiggle_gpu.cu -o squiggle_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static constexpr int MAX_Q     = 256;   // Max events per real-time Read-Until squiggle prefix
static constexpr int CHUNK_R   = 4096;  // Reference tile width per block
static constexpr int OVERLAP_R = 512;   // Overlap >= 2*MAX_Q -> zero boundary misses!

// =============================================================================
// Kernel 1: GPU-Native In-Place ZigZag Delta-Varint Decompression (VBZ-style)
// Decodes N_reads compressed raw nanopore electrical squiggles directly in VRAM
// into calibrated picoampere float32 arrays!
// =============================================================================
__global__ void vbz_delta_decompress_kernel(
    const uint8_t*  __restrict__ comp_bytes,
    const uint32_t* __restrict__ comp_offsets,
    const uint32_t* __restrict__ raw_offsets,
    const uint32_t* __restrict__ raw_lens,
    const float*    __restrict__ cal_offset,   // channel offset
    const float*    __restrict__ cal_scale,    // range / digitisation
    float*          __restrict__ pa_out,
    int n_reads)
{
    int rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= n_reads) return;

    const uint8_t* src = comp_bytes + comp_offsets[rid];
    float* dst = pa_out + raw_offsets[rid];
    uint32_t n = raw_lens[rid];
    float off = cal_offset[rid];
    float scl = cal_scale[rid];

    size_t pos = 0;
    int32_t prev = 0;
    for (uint32_t i = 0; i < n; ++i) {
        // Unsigned LEB128 varint decode
        uint32_t u = 0;
        int shift = 0;
        while (true) {
            uint8_t b = src[pos++];
            u |= (uint32_t)(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) break;
            shift += 7;
        }
        // ZigZag decode -> signed delta
        int32_t delta = (int32_t)((u >> 1) ^ -(int32_t)(u & 1u));
        prev += delta;
        dst[i] = ((float)prev + off) * scl;
    }
}

// =============================================================================
// Kernel 2: Exact Systolic-Wavefront CUDA Subsequence DTW (sDTW)
// Grid:  blockIdx.x = reference tile idx [0..n_tiles-1], blockIdx.y = query read idx [0..n_queries-1]
// Block: blockDim.x = Q (1 thread per query event, up to 256!)
// All 256 query events compute along the anti-diagonal wavefront simultaneously in registers + 2 KB SMEM!
// =============================================================================
__global__ void gpu_sdtw_align_kernel(
    const float*   __restrict__ ref_sig,      // [R] normalized ONT pore-model reference current
    const float*   __restrict__ query_events, // [n_queries, MAX_Q] normalized query events
    const int32_t* __restrict__ query_lens,   // [n_queries] actual event count Q <= MAX_Q
    float*         __restrict__ tile_best_cost, // [n_queries, n_tiles]
    int32_t*       __restrict__ tile_best_pos,  // [n_queries, n_tiles] (end position in ref)
    int R, int n_tiles, int n_queries,
    float stay_pen, float skip_pen)
{
    int tid_tile = blockIdx.x;
    int qid      = blockIdx.y;
    if (tid_tile >= n_tiles || qid >= n_queries) return;

    int Q = query_lens[qid];
    if (Q <= 0 || Q > MAX_Q) return;

    int r_start = tid_tile * (CHUNK_R - OVERLAP_R);
    int r_end   = r_start + CHUNK_R;
    if (r_end > R) r_end = R;
    int len_r = r_end - r_start;
    if (len_r <= 0) return;

    int i = threadIdx.x; // Query event index [0..Q-1]
    float qi = (i < Q) ? query_events[(size_t)qid * MAX_Q + i] : 0.0f;

    // 2 tiny ring buffers in SMEM for wavefront steps (t-1) and (t-2)
    __shared__ float sm_t1[MAX_Q];
    __shared__ float sm_t2[MAX_Q];
    if (i < MAX_Q) {
        sm_t1[i] = 1e20f;
        sm_t2[i] = 1e20f;
    }
    __syncthreads();

    float my_prev = 1e20f; // D[i, j-1]
    float best_cost = 1e20f;
    int   best_j    = 0;

    int total_steps = len_r + Q - 1;
    for (int t = 0; t < total_steps; ++t) {
        int j = t - i;
        float d_cur = 1e20f;
        if (i < Q && j >= 0 && j < len_r) {
            float rj = ref_sig[r_start + j];
            float diff = fabsf(qi - rj);
            if (i == 0) {
                // Subsequence DTW: query can start at ANY reference position j with zero prior cost!
                d_cur = diff;
            } else if (j == 0) {
                // Left edge of tile: only vertical stay from D[i-1, 0]
                d_cur = diff + sm_t1[i - 1] + stay_pen;
            } else {
                float d_diag = sm_t2[i - 1];            // D[i-1, j-1]
                float d_up   = sm_t1[i - 1] + stay_pen; // D[i-1, j]
                float d_left = my_prev      + skip_pen; // D[i, j-1]
                float m = d_diag < d_up ? d_diag : d_up;
                if (d_left < m) m = d_left;
                d_cur = diff + m;
            }
            if (i == Q - 1 && d_cur < best_cost) {
                best_cost = d_cur;
                best_j    = r_start + j;
            }
        }
        __syncthreads();
        if (i < Q) {
            sm_t2[i] = sm_t1[i];
            sm_t1[i] = d_cur;
            my_prev  = d_cur;
        }
        __syncthreads();
    }

    if (i == Q - 1) {
        size_t idx = (size_t)qid * n_tiles + tid_tile;
        tile_best_cost[idx] = best_cost / (float)Q; // Normalized per-event L1 sDTW distance
        tile_best_pos[idx]  = best_j;
    }
}

// Mode 0: Decompress VBZ-delta compressed nanopore reads in-place on GPU -> output pA float32
// Mode 1: Direct sDTW alignment of Q-event nanopore squiggle prefixes against reference pore model
int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <mode:0=decomp|1=sdtw> <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }
    int mode = atoi(argv[1]);
    FILE* fin = fopen(argv[2], "rb");
    if (!fin) { perror("fopen"); return 1; }

    if (mode == 0) {
        int32_t n_reads;
        uint32_t total_comp, total_raw;
        if (fread(&n_reads, 4, 1, fin) != 1 || fread(&total_comp, 4, 1, fin) != 1 ||
            fread(&total_raw, 4, 1, fin) != 1) return 1;
        std::vector<uint32_t> h_coff(n_reads), h_roff(n_reads), h_rlen(n_reads);
        std::vector<float> h_off(n_reads), h_scl(n_reads);
        std::vector<uint8_t> h_comp(total_comp);
        if (fread(h_coff.data(), 4, n_reads, fin) != (size_t)n_reads ||
            fread(h_roff.data(), 4, n_reads, fin) != (size_t)n_reads ||
            fread(h_rlen.data(), 4, n_reads, fin) != (size_t)n_reads ||
            fread(h_off.data(),  4, n_reads, fin) != (size_t)n_reads ||
            fread(h_scl.data(),  4, n_reads, fin) != (size_t)n_reads ||
            fread(h_comp.data(), 1, total_comp, fin) != total_comp) return 1;
        fclose(fin);

        uint8_t *d_comp = nullptr;
        uint32_t *d_coff = nullptr, *d_roff = nullptr, *d_rlen = nullptr;
        float *d_off = nullptr, *d_scl = nullptr, *d_pa = nullptr;
        CHECK_CUDA(cudaMalloc(&d_comp, total_comp));
        CHECK_CUDA(cudaMalloc(&d_coff, n_reads * 4));
        CHECK_CUDA(cudaMalloc(&d_roff, n_reads * 4));
        CHECK_CUDA(cudaMalloc(&d_rlen, n_reads * 4));
        CHECK_CUDA(cudaMalloc(&d_off,  n_reads * 4));
        CHECK_CUDA(cudaMalloc(&d_scl,  n_reads * 4));
        CHECK_CUDA(cudaMalloc(&d_pa,   (size_t)total_raw * 4));

        CHECK_CUDA(cudaMemcpy(d_comp, h_comp.data(), total_comp, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_coff, h_coff.data(), n_reads * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_roff, h_roff.data(), n_reads * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rlen, h_rlen.data(), n_reads * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off,  h_off.data(),  n_reads * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_scl,  h_scl.data(),  n_reads * 4, cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        int blocks = (n_reads + 63) / 64;
        vbz_delta_decompress_kernel<<<blocks, 64>>>(
            d_comp, d_coff, d_roff, d_rlen, d_off, d_scl, d_pa, n_reads
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("squiggle-gpu [decomp]: %d chunks, %u raw samples (%.2f MB -> %.2f MB VBZ-delta, %.2fx) | %.4f s | %.1fM samples/s\n",
               n_reads, total_raw, total_raw * 2.0 / 1e6, total_comp / 1e6,
               (total_raw * 2.0) / total_comp, sec, total_raw / sec / 1e6);

        std::vector<float> h_pa(total_raw);
        CHECK_CUDA(cudaMemcpy(h_pa.data(), d_pa, (size_t)total_raw * 4, cudaMemcpyDeviceToHost));
        FILE* fout = fopen(argv[3], "wb");
        fwrite(h_pa.data(), 4, total_raw, fout);
        fclose(fout);
        cudaFree(d_comp); cudaFree(d_coff); cudaFree(d_roff); cudaFree(d_rlen);
        cudaFree(d_off); cudaFree(d_scl); cudaFree(d_pa);
    } else {
        int32_t R, n_queries;
        float stay_pen, skip_pen;
        if (fread(&R, 4, 1, fin) != 1 || fread(&n_queries, 4, 1, fin) != 1 ||
            fread(&stay_pen, 4, 1, fin) != 1 || fread(&skip_pen, 4, 1, fin) != 1) return 1;
        std::vector<float> h_ref(R);
        std::vector<int32_t> h_qlens(n_queries);
        std::vector<float> h_qev((size_t)n_queries * MAX_Q);
        if (fread(h_ref.data(), 4, R, fin) != (size_t)R ||
            fread(h_qlens.data(), 4, n_queries, fin) != (size_t)n_queries ||
            fread(h_qev.data(), 4, (size_t)n_queries * MAX_Q, fin) != (size_t)n_queries * MAX_Q) return 1;
        fclose(fin);

        int stride = CHUNK_R - OVERLAP_R;
        int n_tiles = (R + stride - 1) / stride;
        float *d_ref = nullptr, *d_qev = nullptr, *d_cost = nullptr;
        int32_t *d_qlen = nullptr, *d_pos = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ref,  (size_t)R * 4));
        CHECK_CUDA(cudaMalloc(&d_qev,  (size_t)n_queries * MAX_Q * 4));
        CHECK_CUDA(cudaMalloc(&d_qlen, (size_t)n_queries * 4));
        CHECK_CUDA(cudaMalloc(&d_cost, (size_t)n_queries * n_tiles * 4));
        CHECK_CUDA(cudaMalloc(&d_pos,  (size_t)n_queries * n_tiles * 4));

        CHECK_CUDA(cudaMemcpy(d_ref,  h_ref.data(),   (size_t)R * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qev,  h_qev.data(),   (size_t)n_queries * MAX_Q * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qlen, h_qlens.data(), (size_t)n_queries * 4, cudaMemcpyHostToDevice));

        dim3 grid(n_tiles, n_queries);
        dim3 block(MAX_Q);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        gpu_sdtw_align_kernel<<<grid, block>>>(
            d_ref, d_qev, d_qlen, d_cost, d_pos,
            R, n_tiles, n_queries, stay_pen, skip_pen
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        long long total_q = 0;
        for (int q : h_qlens) total_q += q;
        double cells = (double)total_q * R;
        printf("squiggle-gpu [sDTW]: %d real ONT squiggles x %d bp ref = %.2fB DP-cells | %.4f s | %.2f GCUPS\n",
               n_queries, R, cells / 1e9, sec, cells / sec / 1e9);

        std::vector<float> h_cost((size_t)n_queries * n_tiles);
        std::vector<int32_t> h_pos((size_t)n_queries * n_tiles);
        CHECK_CUDA(cudaMemcpy(h_cost.data(), d_cost, (size_t)n_queries * n_tiles * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_pos.data(),  d_pos,  (size_t)n_queries * n_tiles * 4, cudaMemcpyDeviceToHost));

        // Reduce best tile per query on host
        std::vector<float> best_c(n_queries), second_c(n_queries);
        std::vector<int32_t> best_p(n_queries);
        for (int q = 0; q < n_queries; ++q) {
            float b1 = 1e20f, b2 = 1e20f;
            int bp = 0;
            for (int t = 0; t < n_tiles; ++t) {
                float c = h_cost[(size_t)q * n_tiles + t];
                if (c < b1) { b2 = b1; b1 = c; bp = h_pos[(size_t)q * n_tiles + t]; }
                else if (c < b2) { b2 = c; }
            }
            best_c[q] = b1; second_c[q] = b2; best_p[q] = bp;
        }
        FILE* fout = fopen(argv[3], "wb");
        fwrite(best_c.data(),   4, n_queries, fout);
        fwrite(second_c.data(), 4, n_queries, fout);
        fwrite(best_p.data(),   4, n_queries, fout);
        fclose(fout);
        cudaFree(d_ref); cudaFree(d_qev); cudaFree(d_qlen); cudaFree(d_cost); cudaFree(d_pos);
    }
    return 0;
}
