This project was implemented on Google Colab: https://colab.research.google.com/drive/1z2ey_2BGAmBMU0NYMpcpiE133SxtJ4ea?usp=sharing

# GPU Ray Tracing using Cuda Programming 

A simple GPU-based ray tracing renderer implemented in **C++ and NVIDIA CUDA**. The program renders a 3D scene containing three coloured spheres with diffuse lighting and a gradient background.

The implementation demonstrates how ray tracing can be parallelized using CUDA by assigning one GPU thread to each pixel.

## Features

- GPU-accelerated ray tracing using CUDA.
- Ray-sphere intersection using the quadratic equation.
- Closest intersection detection for determining visible objects.
- Diffuse lighting using Lambertian shading.
- Ambient illumination to prevent completely dark surfaces.
- White-to-blue gradient background.
- Parallel pixel rendering using a 2D CUDA grid.
- GPU kernel execution time measurement using CUDA events.
- Image output in binary PPM format.

## Scene

The rendered scene consists of three spheres:

| Sphere | Position (X, Y, Z) | Radius | Colour |
|---|---|---|---|
| Red | (-0.9, 0.0, -4.0) | 0.8 | Red |
| Green | (0.9, 0.0, -4.0) | 0.8 | Green |
| Blue | (0.0, -0.9, -3.0) | 0.65 | Blue |

The camera is positioned at the origin (0, 0, 0) and looks towards the negative Z direction.

## How It Works

### 1. Ray Generation

Each pixel corresponds to a ray originating from the camera.

The ray is represented as:

\[
P(t) = O + tD
\]

Where:
- `O` is the ray origin.
- `D` is the ray direction.
- `t` is the distance along the ray.

Pixel coordinates are converted into normalized screen coordinates to determine the ray direction.

### 2. Ray-Sphere Intersection

For each ray, the program checks whether it intersects any of the spheres.

The intersection calculation substitutes the ray equation into the sphere equation, producing a quadratic equation.

The discriminant determines whether an intersection exists:

- Positive: Two intersection points.
- Zero: One tangent intersection.
- Negative: No intersection.

The nearest valid positive intersection is selected.

### 3. Closest Object Detection

The `traceRay()` function checks all spheres and identifies the closest intersection.

If no sphere is intersected, the pixel receives a gradient background colour.

Otherwise, the intersection point and surface normal are calculated.

### 4. Lighting and Shading

A point light source is positioned at `(-3, 5, -1)`.

Diffuse illumination is calculated using Lambert's cosine law:

\[
I_d = \max(0, N \cdot L)
\]

Where:
- `N` is the surface normal.
- `L` is the normalized direction towards the light.

The final intensity combines ambient and diffuse illumination:

\[
I = 0.15 + 0.85I_d
\]

The resulting intensity is multiplied by the sphere's base colour to obtain the final pixel colour.

## CUDA Parallelization

The central idea is to assign **one CUDA thread to each image pixel**.

Each thread independently:

1. Determines its pixel coordinates.
2. Generates a ray from the camera.
3. Checks intersections with all three spheres.
4. Determines the visible object.
5. Calculates lighting and the final RGB colour.
6. Writes the pixel colour into GPU memory.

Since pixel calculations are independent, they can be performed in parallel without inter-thread synchronization.

### Execution Configuration

The image resolution is:

```cpp
#define WIDTH 512
#define HEIGHT 512
```

The CUDA execution configuration is:

```cpp
dim3 block(16, 16);

dim3 grid(
    (WIDTH + block.x - 1) / block.x,
    (HEIGHT + block.y - 1) / block.y
);
```

This produces:

| Parameter | Value |
|---|---:|
| Image resolution | 512 × 512 |
| Threads per block | 16 × 16 = 256 |
| Grid dimensions | 32 × 32 |
| Total blocks | 1,024 |
| Total CUDA threads | 262,144 |
| Total pixels | 262,144 |

Thus, every pixel is processed by exactly one CUDA thread.

## CPU-GPU Memory Management

The program uses explicit host-device memory transfers.

**1. GPU Memory Allocation**

`cudaMalloc()` allocates memory for the image and sphere data on the GPU.

**2. Host-to-Device Transfer**

`cudaMemcpyHostToDevice` transfers sphere information from CPU memory to GPU memory.

**3. Kernel Execution**

The CPU launches `renderKernel()` using the configured grid and block dimensions.

**4. Device-to-Host Transfer**

`cudaMemcpyDeviceToHost` transfers the rendered RGB image back to CPU memory.

**5. Image Generation**

The CPU writes the retrieved pixel data into a binary PPM image.

## Performance Measurement

CUDA events are used to measure GPU kernel execution time.

```cpp
cudaEventRecord(start);

renderKernel<<<grid, block>>>(
    d_image,
    d_spheres,
    sphereCount
);

cudaEventRecord(stop);
cudaEventSynchronize(stop);

cudaEventElapsedTime(&kernelTime, start, stop);
```

The program reports:

- Kernel execution time in milliseconds.
- Overall GPU processing time, including kernel execution and image transfer back to the CPU.

## Requirements

- NVIDIA GPU with CUDA support.
- NVIDIA CUDA Toolkit.
- CUDA-compatible C++ compiler (`nvcc`).
- C++ standard library.

## Compilation and Execution

Compile the CUDA program:

```bash
nvcc gpu_renderer.cu -o gpu_renderer
```

Run the executable:

```bash
./gpu_renderer
```

The program automatically creates an `output` directory and saves the rendered image as:

```text
output/gpu_raytrace.ppm
```

To convert the PPM image to PNG using ImageMagick:

```bash
magick output/gpu_raytrace.ppm output/gpu_raytrace.png
```

## Project Structure

```text
.
├── gpu_renderer.cu
└── output/
    └── gpu_raytrace.ppm
```

## Key CUDA Concepts Demonstrated

- CUDA kernel programming (`__global__`).
- Host and device functions (`__host__`, `__device__`).
- 2D grid and block organization.
- Thread indexing using `blockIdx`, `blockDim`, and `threadIdx`.
- GPU memory allocation using `cudaMalloc()`.
- Host-device data transfers using `cudaMemcpy()`.
- Kernel execution and synchronization.
- GPU performance measurement using CUDA events.

## Limitations

This implementation is a basic ray tracer intended to demonstrate GPU parallelization. It currently supports sphere geometry, diffuse lighting, ambient illumination, and a gradient background.

It does not implement shadows, reflections, refraction, textures, or recursive ray tracing.

---

**Technologies:** C++ | NVIDIA CUDA | GPU Parallel Computing | Computer Graphics | Ray Tracing
