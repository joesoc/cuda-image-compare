#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"

__global__ void computeMSE(const unsigned char* img1, const unsigned char* img2, float* mse, int width, int height, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalPixels = width * height * channels;
    
    if (idx < totalPixels) {
        float diff = img1[idx] - img2[idx];
        atomicAdd(mse, diff * diff);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./image_compare <image1> <image2>\n";
        return 1;
    }

    // Load images on CPU
    int w1, h1, c1, w2, h2, c2;
    unsigned char* h_img1 = stbi_load(argv[1], &w1, &h1, &c1, 0);
    unsigned char* h_img2 = stbi_load(argv[2], &w2, &h2, &c2, 0);

    if (!h_img1 || !h_img2) {
        std::cerr << "Failed to load images!\n";
        return 1;
    }
    if (w1 != w2 || h1 != h2 || c1 != c2) {
        std::cerr << "Images must be same size and channels!\n";
        stbi_image_free(h_img1); stbi_image_free(h_img2);
        return 1;
    }

    int width = w1, height = h1, channels = c1;
    size_t size = width * height * channels * sizeof(unsigned char);

    std::cout << "Comparing " << width << "x" << height << " " << channels << "-channel images...\n";

    // Timing CPU version (simple baseline)
    auto start_cpu = std::chrono::high_resolution_clock::now();
    float cpu_mse = 0.0f;
    for (size_t i = 0; i < width * height * channels; ++i) {
        float diff = h_img1[i] - h_img2[i];
        cpu_mse += diff * diff;
    }
    cpu_mse /= (width * height * channels);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();

    // GPU version
    unsigned char *d_img1, *d_img2;
    float *d_mse;
    cudaMalloc(&d_img1, size);
    cudaMalloc(&d_img2, size);
    cudaMalloc(&d_mse, sizeof(float));
    cudaMemset(d_mse, 0, sizeof(float));

    cudaMemcpy(d_img1, h_img1, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_img2, h_img2, size, cudaMemcpyHostToDevice);

    auto start_gpu = std::chrono::high_resolution_clock::now();

    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height * channels + threadsPerBlock - 1) / threadsPerBlock;
    computeMSE<<<blocksPerGrid, threadsPerBlock>>>(d_img1, d_img2, d_mse, width, height, channels);

    float gpu_mse = 0.0f;
    cudaMemcpy(&gpu_mse, d_mse, sizeof(float), cudaMemcpyDeviceToHost);
    gpu_mse /= (width * height * channels);

    auto end_gpu = std::chrono::high_resolution_clock::now();
    double gpu_time = std::chrono::duration<double, std::milli>(end_gpu - start_gpu).count();

    std::cout << "✅ MSE = " << gpu_mse << "\n";
    std::cout << "CPU time: " << cpu_time << " ms\n";
    std::cout << "GPU time: " << gpu_time << " ms  ← your A10G wins!\n";
    std::cout << "Speedup: " << (cpu_time / gpu_time) << "×\n";

    // Cleanup
    cudaFree(d_img1); cudaFree(d_img2); cudaFree(d_mse);
    stbi_image_free(h_img1); stbi_image_free(h_img2);

    return 0;
}
