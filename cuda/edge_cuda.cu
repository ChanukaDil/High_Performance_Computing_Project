


#include <opencv2/opencv.hpp>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

__global__ void edgeKernel(unsigned char* gray, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int Gx[3][3] = { {-1,0,1}, {-2,0,2}, {-1,0,1} };
    int Gy[3][3] = { {-1,-2,-1}, {0,0,0}, {1,2,1} };

    if (x > 0 && x < width-1 && y > 0 && y < height-1) {
        int grad_x = 0, grad_y = 0;
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                int pixel = gray[(y + ky) * width + (x + kx)];
                grad_x += pixel * Gx[ky+1][kx+1];
                grad_y += pixel * Gy[ky+1][kx+1];
            }
        }
        output[y * width + x] = min(255, abs(grad_x) + abs(grad_y));
    }
}

int main() {
    cv::Mat image = loadImage("images/sample.jpg");
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    int width = gray.cols, height = gray.rows;
    unsigned char *d_input, *d_output;
    size_t graySize = width * height;

    cudaMalloc(&d_input, graySize);
    cudaMalloc(&d_output, graySize);
    cudaMemcpy(d_input, gray.data, graySize, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    START_TIMER
    edgeKernel<<<grid, block>>>(d_input, d_output, width, height);
    cudaDeviceSynchronize();
    END_TIMER("CUDA Edge Detection")

    cv::Mat edge(height, width, CV_8UC1);
    cudaMemcpy(edge.data, d_output, graySize, cudaMemcpyDeviceToHost);
    saveImage("build/edge_cuda.jpg", edge);

    cudaFree(d_input); cudaFree(d_output);
    return 0;
}
