


#include <opencv2/opencv.hpp>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

__global__ void resizeKernel(unsigned char* input, unsigned char* output, int in_w, int in_h, int out_w, int out_h, int step) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_w && y < out_h) {
        int src_x = x * in_w / out_w;
        int src_y = y * in_h / out_h;
        int src_i = src_y * step + src_x * 3;
        output[y * out_w + x] = (input[src_i] + input[src_i+1] + input[src_i+2]) / 3;
    }
}

int main() {
    cv::Mat image = loadImage("images/sample.jpg");
    int in_w = image.cols, in_h = image.rows;
    int out_w = in_w / 2, out_h = in_h / 2;

    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, in_w * in_h * image.elemSize());
    cudaMalloc(&d_output, out_w * out_h);
    cudaMemcpy(d_input, image.data, in_w * in_h * image.elemSize(), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((out_w + 15) / 16, (out_h + 15) / 16);

    START_TIMER
    resizeKernel<<<grid, block>>>(d_input, d_output, in_w, in_h, out_w, out_h, image.step);
    cudaDeviceSynchronize();
    END_TIMER("CUDA Resize")

    cv::Mat resized(out_h, out_w, CV_8UC1);
    cudaMemcpy(resized.data, d_output, out_w * out_h, cudaMemcpyDeviceToHost);
    saveImage("build/resize_cuda.jpg", resized);

    cudaFree(d_input); cudaFree(d_output);
    return 0;
}
