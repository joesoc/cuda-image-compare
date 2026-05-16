#include <iomanip>
#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "../include/stb_image_resize.h"

__global__ void computeMSE_reduced(const unsigned char* img1, 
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

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) partialSums[blockIdx.x] = sdata[0];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./image_compare_v4 <image1> <image2>\n";
        return 1;
    }

    // Load both images
    int w1, h1, c1, w2, h2, c2;
    unsigned char* h_img1 = stbi_load(argv[1], &w1, &h1, &c1, 0);
    unsigned char* h_img2_orig = stbi_load(argv[2], &w2, &h2, &c2, 0);

    if (!h_img1 || !h_img2_orig) {
        std::cerr << "Failed to load one or both images!\n";
        return 1;
    }

    unsigned char* h_img2 = h_img2_orig;
    bool resized = false;

    // Auto-resize second image if needed
    if (w1 != w2 || h1 != h2 || c1 != c2) {
        std::cout << "⚠️  Images have different sizes (" 
                  << w2 << "x" << h2 << " vs " << w1 << "x" << h1 
                  << "). Resizing second image...\n";
        resized = true;

        size_t new_size = w1 * h1 * c1;
        h_img2 = (unsigned char*)malloc(new_size);

        stbir_resize_uint8(h_img2_orig, w2, h2, 0,
                           h_img2, w1, h1, 0,
                           c1);
    }

    int width = w1, height = h1, channels = c1;
    int totalElements = width * height * channels;
    size_t size = totalElements * sizeof(unsigned char);

    std::cout << "Comparing " << width << "x" << height << " " << channels 
              << "-channel images (after resize if needed)...\n";

    // CPU baseline
    auto start_cpu = std::chrono::high_resolution_clock::now();
    float cpu_mse = 0.0f;
    for (int i = 0; i < totalElements; ++i) {
        float diff = h_img1[i] - h_img2[i];
        cpu_mse += diff * diff;
    }
    cpu_mse /= totalElements;
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();

    // GPU version (fast v2 reduction)
    unsigned char *d_img1, *d_img2;
    float *d_partialSums;
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalElements + threadsPerBlock - 1) / threadsPerBlock;

    cudaMalloc(&d_img1, size);
    cudaMalloc(&d_img2, size);
    cudaMalloc(&d_partialSums, blocksPerGrid * sizeof(float));

    cudaMemcpy(d_img1, h_img1, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_img2, h_img2, size, cudaMemcpyHostToDevice);

    auto start_gpu = std::chrono::high_resolution_clock::now();

    computeMSE_reduced<<<blocksPerGrid, threadsPerBlock, threadsPerBlock * sizeof(float)>>>(d_img1, d_img2, d_partialSums, totalElements);

    float* h_partialSums = new float[blocksPerGrid];
    cudaMemcpy(h_partialSums, d_partialSums, blocksPerGrid * sizeof(float), cudaMemcpyDeviceToHost);

    float gpu_mse = 0.0f;
    for (int i = 0; i < blocksPerGrid; ++i) gpu_mse += h_partialSums[i];
    gpu_mse /= totalElements;

    auto end_gpu = std::chrono::high_resolution_clock::now();
    double gpu_time = std::chrono::duration<double, std::milli>(end_gpu - start_gpu).count();

    std::cout << "✅ MSE = " << gpu_mse << "\n";
    std::cout << "CPU time: " << cpu_time << " ms\n";
    std::cout << "GPU time (v4): " << gpu_time << " ms\n";
    std::cout << "Speedup: " << (cpu_time / gpu_time) << "×\n";

    // === JSON OUTPUT FOR FASTAPI (easy to parse) ===
    std::cout << "\n===JSON_RESULT_BEGIN===\n";
    std::cout << "{\n";
    std::cout << "  \"success\": true,\n";
    std::cout << "  \"mse\": " << std::fixed << std::setprecision(8) << gpu_mse << ",\n";
    std::cout << "  \"cpu_time_ms\": " << std::fixed << std::setprecision(3) << cpu_time << ",\n";
    std::cout << "  \"gpu_time_ms\": " << std::fixed << std::setprecision(3) << gpu_time << ",\n";
    std::cout << "  \"speedup\": " << std::fixed << std::setprecision(2) << (cpu_time / gpu_time) << ",\n";
    std::cout << "  \"resized\": " << std::boolalpha << resized << ",\n";
    std::cout << "  \"width\": " << width << ",\n";
    std::cout << "  \"height\": " << height << ",\n";
    std::cout << "  \"channels\": " << channels << ",\n";
    std::cout << "  \"total_elements\": " << totalElements << "\n";
    std::cout << "}\n";
    std::cout << "===JSON_RESULT_END===\n";
    // Cleanup
    delete[] h_partialSums;
    cudaFree(d_img1); cudaFree(d_img2); cudaFree(d_partialSums);
    stbi_image_free(h_img1);
    stbi_image_free(h_img2_orig);
    if (resized) free(h_img2);

    return 0;
}
