#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"

// Kernel 1: per-block reduction into partial sums
__global__ void reduceBlock(const unsigned char* img1, 
                            const unsigned char* img2, 
                            float* partialSums, 
                            int totalElements) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float mySum = 0.0f;
    if (i < totalElements) {
        float diff = (float)img1[i] - (float)img2[i];
        mySum = diff * diff;
    }

    sdata[tid] = mySum;
    __syncthreads();

    // Tree reduction inside block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partialSums[blockIdx.x] = sdata[0];
    }
}

// Kernel 2: final reduction of the partial sums (small array)
__global__ void reduceFinal(float* partialSums, float* finalSum, int numBlocks) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    float sum = 0.0f;

    // Each thread loads one partial sum (grid-stride loop for safety)
    for (int i = tid; i < numBlocks; i += blockDim.x) {
        sum += partialSums[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    // Final tree reduction in block 0
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *finalSum = sdata[0];
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./image_compare_v3 <image1> <image2>\n";
        return 1;
    }

    int w1, h1, c1, w2, h2, c2;
    unsigned char* h_img1 = stbi_load(argv[1], &w1, &h1, &c1, 0);
    unsigned char* h_img2 = stbi_load(argv[2], &w2, &h2, &c2, 0);

    if (!h_img1 || !h_img2) {
        std::cerr << "Failed to load images!\n";
        return 1;
    }
    if (w1 != w2 || h1 != h2 || c1 != c2) {
        std::cerr << "Images must be same size!\n";
        stbi_image_free(h_img1); stbi_image_free(h_img2);
        return 1;
    }

    int width = w1, height = h1, channels = c1;
    int totalElements = width * height * channels;
    size_t size = totalElements * sizeof(unsigned char);

    std::cout << "Comparing " << width << "x" << height << " " << channels << "-channel images...\n";

    // CPU baseline (for comparison)
    auto start_cpu = std::chrono::high_resolution_clock::now();
    float cpu_mse = 0.0f;
    for (int i = 0; i < totalElements; ++i) {
        float diff = h_img1[i] - h_img2[i];
        cpu_mse += diff * diff;
    }
    cpu_mse /= totalElements;
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();

    // GPU setup
    unsigned char *d_img1, *d_img2;
    float *d_partialSums, *d_finalSum;
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalElements + threadsPerBlock - 1) / threadsPerBlock;

    cudaMalloc(&d_img1, size);
    cudaMalloc(&d_img2, size);
    cudaMalloc(&d_partialSums, blocksPerGrid * sizeof(float));
    cudaMalloc(&d_finalSum, sizeof(float));

    cudaMemcpy(d_img1, h_img1, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_img2, h_img2, size, cudaMemcpyHostToDevice);

    auto start_gpu = std::chrono::high_resolution_clock::now();

    // Kernel 1: block-level reduction
    reduceBlock<<<blocksPerGrid, threadsPerBlock, threadsPerBlock * sizeof(float)>>>(
        d_img1, d_img2, d_partialSums, totalElements);

    // Kernel 2: final reduction on GPU
    int finalThreads = 256;
    reduceFinal<<<1, finalThreads, finalThreads * sizeof(float)>>>(
        d_partialSums, d_finalSum, blocksPerGrid);

    float gpu_mse = 0.0f;
    cudaMemcpy(&gpu_mse, d_finalSum, sizeof(float), cudaMemcpyDeviceToHost);
    gpu_mse /= totalElements;

    auto end_gpu = std::chrono::high_resolution_clock::now();
    double gpu_time = std::chrono::duration<double, std::milli>(end_gpu - start_gpu).count();

    std::cout << "✅ MSE = " << gpu_mse << "\n";
    std::cout << "CPU time: " << cpu_time << " ms\n";
    std::cout << "GPU time (v3): " << gpu_time << " ms  ← Fully on-GPU!\n";
    std::cout << "Speedup: " << (cpu_time / gpu_time) << "×\n";

    // Cleanup
    cudaFree(d_img1); cudaFree(d_img2); cudaFree(d_partialSums); cudaFree(d_finalSum);
    stbi_image_free(h_img1); stbi_image_free(h_img2);

    return 0;
}
