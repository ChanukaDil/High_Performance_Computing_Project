

#include <opencv2/opencv.hpp>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

__constant__ int blurKernel[3][3] = { {1,2,1}, {2,4,2}, {1,2,1} };

__global__ void blurKernelCUDA(unsigned char* input, unsigned char* output, int width, int height, int step) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width-1 && y > 0 && y < height-1) {
        float sum = 0;
        int totalWeight = 16;
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                int i = (y + ky) * step + (x + kx) * 3;
                sum += (input[i] + input[i+1] + input[i+2]) / 3 * blurKernel[ky+1][kx+1];
            }
        }
        output[y * width + x] = sum / totalWeight;
    }
}

int main() {
    cv::Mat image = loadImage("images/sample.jpg");
    int width = image.cols, height = image.rows;
    size_t imageSize = width * height * image.elemSize();
    size_t graySize = width * height;

    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, imageSize);
    cudaMalloc(&d_output, graySize);
    cudaMemcpy(d_input, image.data, imageSize, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    START_TIMER
    blurKernelCUDA<<<grid, block>>>(d_input, d_output, width, height, image.step);
    cudaDeviceSynchronize();
    END_TIMER("CUDA Blur")

    cv::Mat blur(height, width, CV_8UC1);
    cudaMemcpy(blur.data, d_output, graySize, cudaMemcpyDeviceToHost);
    saveImage("build/blur_cuda.jpg", blur);

    cudaFree(d_input); cudaFree(d_output);
    return 0;
}
