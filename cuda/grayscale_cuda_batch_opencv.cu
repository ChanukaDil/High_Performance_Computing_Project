


#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <filesystem>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>

namespace fs = std::filesystem;

__global__ void grayscale_kernel(uint8_t *input, uint8_t *output, int width, int height, int step) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * step + x * 3;
        uint8_t b = input[idx];
        uint8_t g = input[idx + 1];
        uint8_t r = input[idx + 2];
        output[y * width + x] = 0.3f * r + 0.59f * g + 0.11f * b;
    }
}

bool has_image_extension(const std::string &filename) {
    std::string ext = fs::path(filename).extension().string();
    return ext == ".jpg" || ext == ".png";
}

void process_image_cuda(const std::string &input_path, const std::string &output_path) {
    cv::Mat image = cv::imread(input_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "❌ Failed to load image: " << input_path << std::endl;
        return;
    }

    int width = image.cols;
    int height = image.rows;
    size_t imageSize = image.step * image.rows;
    size_t graySize = width * height;

    uint8_t *d_input, *d_output;
    cudaMalloc(&d_input, imageSize);
    cudaMalloc(&d_output, graySize);

    cudaMemcpy(d_input, image.data, imageSize, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    grayscale_kernel<<<grid, block>>>(d_input, d_output, width, height, image.step);
    cudaDeviceSynchronize();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "⏱️ " << input_path << ": " << milliseconds << " ms\n";

    cv::Mat gray(height, width, CV_8UC1);
    cudaMemcpy(gray.data, d_output, graySize, cudaMemcpyDeviceToHost);
    cv::imwrite(output_path, gray);

    std::cout << "✅ Saved: " << output_path << std::endl;

    cudaFree(d_input);
    cudaFree(d_output);
}

int main() {
    std::string input_folder = "images";
    std::string output_folder = "build/grayscale_cuda";

    // Create output folder if missing
    fs::create_directories(output_folder);

    DIR *dir = opendir(input_folder.c_str());
    if (!dir) {
        perror("❌ Failed to open 'images/' directory");
        return 1;
    }

    struct dirent *entry;
    clock_t start = clock();
    while ((entry = readdir(dir)) != nullptr) {
        if (entry->d_type == DT_REG && has_image_extension(entry->d_name)) {
            std::string input_path = input_folder + "/" + entry->d_name;
            std::string output_path = output_folder + "/gray_cuda_" + entry->d_name;
            process_image_cuda(input_path, output_path);
        }
    }
    closedir(dir);
    double total_time = (double)(clock() - start) / CLOCKS_PER_SEC;
    std::cout << "🧮 Total processing time: " << total_time << " seconds" << std::endl;

    return 0;
}
