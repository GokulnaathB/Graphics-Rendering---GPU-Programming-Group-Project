#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <sys/stat.h>

using namespace std;

#define WIDTH 512
#define HEIGHT 512

struct Vec3 {
    float x, y, z;

    __host__ __device__
    Vec3 operator+(const Vec3& v) const {
        return {x + v.x, y + v.y, z + v.z};
    }

    __host__ __device__
    Vec3 operator-(const Vec3& v) const {
        return {x - v.x, y - v.y, z - v.z};
    }

    __host__ __device__
    Vec3 operator*(float s) const {
        return {x * s, y * s, z * s};
    }
};

__host__ __device__
float dot(Vec3 a, Vec3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

__host__ __device__
Vec3 normalize(Vec3 v) {
    float len = sqrtf(dot(v, v));

    if (len < 1e-8f)
        return {0.0f, 0.0f, 0.0f};

    return v * (1.0f / len);
}

struct Sphere {
    Vec3 center;
    float radius;
    Vec3 color;
};

struct Ray {
    Vec3 origin;
    Vec3 direction;
};

__device__
bool intersectSphere(
    const Ray& ray,
    const Sphere& sphere,
    float& t
) {
    Vec3 oc = ray.origin - sphere.center;

    float a = dot(ray.direction, ray.direction);
    float half_b = dot(oc, ray.direction);
    float c = dot(oc, oc) -
              sphere.radius * sphere.radius;

    float discriminant = half_b*half_b - a*c;

    if (discriminant < 0.0f)
        return false;

    float sqrtd = sqrtf(discriminant);

    float root = (-half_b - sqrtd) / a;

    if (root < 0.001f)
        root = (-half_b + sqrtd) / a;

    if (root < 0.001f)
        return false;

    t = root;
    return true;
}

__device__
Vec3 traceRay(
    const Ray& ray,
    const Sphere* spheres,
    int sphereCount
) {
    float closest = 1e30f;
    int hitIndex = -1;

    for (int i = 0; i < sphereCount; i++) {
        float t;

        if (intersectSphere(ray, spheres[i], t)) {
            if (t < closest) {
                closest = t;
                hitIndex = i;
            }
        }
    }

    // Background gradient
    if (hitIndex == -1) {
        float t = 0.5f * (ray.direction.y + 1.0f);

        Vec3 white = {1.0f, 1.0f, 1.0f};
        Vec3 blue  = {0.5f, 0.7f, 1.0f};

        return white * (1.0f - t) + blue * t;
    }

    const Sphere& sphere = spheres[hitIndex];

    Vec3 hitPoint =
        ray.origin + ray.direction * closest;

    Vec3 normal =
        normalize(hitPoint - sphere.center);

    Vec3 lightPosition = {-3.0f, 5.0f, -1.0f};

    Vec3 lightDirection =
        normalize(lightPosition - hitPoint);

    float diffuse =
        fmaxf(0.0f, dot(normal, lightDirection));

    float intensity = 0.15f + 0.85f * diffuse;

    return sphere.color * intensity;
}

// One CUDA thread renders one pixel.
__global__
void renderKernel(
    unsigned char* image,
    const Sphere* spheres,
    int sphereCount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= WIDTH || y >= HEIGHT)
        return;

    float u =
        (2.0f * (x + 0.5f) / WIDTH - 1.0f)
        * (float)WIDTH / HEIGHT;

    float v =
        1.0f - 2.0f * (y + 0.5f) / HEIGHT;

    Ray ray;

    ray.origin = {0.0f, 0.0f, 0.0f};
    ray.direction = normalize({u, v, -1.0f});

    Vec3 color = traceRay(ray, spheres, sphereCount);

    int idx = (y * WIDTH + x) * 3;

    image[idx] = (unsigned char)
        (255.0f * fminf(1.0f, fmaxf(0.0f, color.x)));

    image[idx + 1] = (unsigned char)
        (255.0f * fminf(1.0f, fmaxf(0.0f, color.y)));

    image[idx + 2] = (unsigned char)
        (255.0f * fminf(1.0f, fmaxf(0.0f, color.z)));
}

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            cerr << "CUDA error: "                            \
                 << cudaGetErrorString(err) << endl;          \
            return 1;                                         \
        }                                                     \
    } while (0)

int main() {

    mkdir("output", 0755);

    const int sphereCount = 3;

    Sphere h_spheres[sphereCount] = {
        {{-0.9f, 0.0f, -4.0f}, 0.8f, {1.0f, 0.1f, 0.1f}},
        {{ 0.9f, 0.0f, -4.0f}, 0.8f, {0.1f, 1.0f, 0.1f}},
        {{ 0.0f,-0.9f, -3.0f}, 0.65f,{0.1f, 0.2f, 1.0f}}
    };

    size_t imageSize = WIDTH * HEIGHT * 3;

    vector<unsigned char> h_image(imageSize);

    unsigned char* d_image = nullptr;
    Sphere* d_spheres = nullptr;

    // Allocate GPU memory.
    CUDA_CHECK(cudaMalloc(
        (void**)&d_image, imageSize
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_spheres,
        sizeof(Sphere) * sphereCount
    ));

    // Transfer sphere data to GPU.
    CUDA_CHECK(cudaMemcpy(
        d_spheres,
        h_spheres,
        sizeof(Sphere) * sphereCount,
        cudaMemcpyHostToDevice
    ));

    // Configure CUDA execution.
    dim3 block(16, 16);

    dim3 grid(
        (WIDTH + block.x - 1) / block.x,
        (HEIGHT + block.y - 1) / block.y
    );

    // Measure kernel execution using CUDA events.
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto totalStart = chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaEventRecord(start));

    renderKernel<<<grid, block>>>(
        d_image,
        d_spheres,
        sphereCount
    );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernelTime = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &kernelTime, start, stop
    ));

    // Transfer rendered image back to CPU.
    CUDA_CHECK(cudaMemcpy(
        h_image.data(),
        d_image,
        imageSize,
        cudaMemcpyDeviceToHost
    ));

    auto totalEnd = chrono::high_resolution_clock::now();

    double totalTime =
        chrono::duration<double, milli>(
            totalEnd - totalStart
        ).count();

    // Save PPM image.
    ofstream file(
        "output/gpu_raytrace.ppm",
        ios::binary
    );

    if (!file.is_open()) {
        cerr << "Could not create output image!" << endl;
        cudaFree(d_image);
        cudaFree(d_spheres);
        return 1;
    }

    file << "P6\n" << WIDTH << " "
         << HEIGHT << "\n255\n";

    file.write(
        reinterpret_cast<const char*>(h_image.data()),
        imageSize
    );

    file.close();

    // Report results.
    cout << "\n====================================\n";
    cout << "     GPU RAY TRACING COMPLETED\n";
    cout << "====================================\n";

    cout << "GPU resolution    : "
         << WIDTH << " x " << HEIGHT << endl;

    cout << "Number of spheres : "
         << sphereCount << endl;

    cout << "Block dimensions  : "
         << block.x << " x " << block.y << endl;

    cout << "Grid dimensions   : "
         << grid.x << " x " << grid.y << endl;

    cout << "Total CUDA threads: "
         << grid.x * grid.y * block.x * block.y
         << endl;

    cout << "Kernel time       : "
         << kernelTime << " ms" << endl;

    cout << "GPU total time    : "
         << totalTime << " ms" << endl;

    cout << "Output image      : output/gpu_raytrace.ppm"
         << endl;

    cout << "====================================\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_image);
    cudaFree(d_spheres);

    return 0;
}
