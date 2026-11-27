# PLAN.md — Orbital Debris GPU Collision Simulator

## 1. Goals & Constraints

### Target Outcomes:
- Simulate & screen **100k+ orbital objects** using real-world CelesTrak TLE data (deterministically expanded to 100k+ for scale benchmarks).
- Achieve **50x+ speedup** over CPU baseline via **SoA + Shared-Memory Tiling** (and compare against both single-threaded and multi-threaded CPU).
- Profile with **NVIDIA Nsight (`nsys` & `ncu`)** to measure and optimize SM occupancy, global memory bandwidth, and kernel/transfer overlap.

### Technical & Hardware Constraints
- **Local Dev Machine:** Apple Silicon MacBook Pro (M5) — **no NVIDIA GPU / no local `nvcc` execution.**
- **Build & Execution Strategy:**
  - **Local (macOS):** Compile and test all C++20 host code, TLE parser, Keplerian propagator, CPU conjunction baselines, and unit tests (`clang++` + CMake with `-DENABLE_CUDA=OFF`).
  - **Cloud NVIDIA GPU (Free/Low-Cost):**
    - **Google Colab / Kaggle (Free T4/P100):** Compile and run `.cu` targets, correctness verification, speedup benchmarks, and `nsys` timeline profiling.
    - **RunPod / Vast.ai (~$0.20–$0.40/hr):** Use for final `ncu --set full` hardware counter profiling (some free virtualized VMs restrict `ncu` performance counters).
  - **Build System Requirement:** `CMakeLists.txt` **must** support `-DENABLE_CUDA=OFF` (default when `nvcc` is absent) so all host code and unit tests build and pass natively on macOS.

---

## 2. Architecture & Data Flow

### High-Level Pipeline
```text
[TLE Catalog (.txt)]
        │
        ▼
[1. TLE Parser & Catalog Builder (C++20)]
   - Parses real CelesTrak 3LE/TLE data (~10k-30k objects)
   - Deterministic catalog multiplier (small orbital perturbations) to reach 100k+ objects
        │
        ▼
[2. Orbital Propagator (CPU Baseline + CUDA Kernel)]
   - Simplified 2-body Keplerian propagation (Newton-Raphson solver for M = E - e*sin(E))
   - Outputs 3D ECI positions (x, y, z) in km across timesteps t_0..t_k
        │
        ▼
[3. Conjunction Screening Engine]
   - Finds all pairs (i, j) with i < j where ||pos_i - pos_j|| <= threshold_km
   - Implementations:
     a) CPU Single-Threaded Baseline (O(N^2))
     b) CPU Multi-Threaded Baseline (O(N^2) via std::thread)
     c) CUDA Naive Kernel (global memory, AoS)
     d) CUDA Tiled Kernel (SoA layout + __shared__ memory tiling + __restrict__)
     e) CUDA Pipelined Multi-Timestep Runner (CUDA Streams + pinned host memory)
     f) [Phase 5 Stretch] 3D Uniform Grid Spatial Hash (Thrust sort + narrow-phase)
        │
        ▼
[4. Verification, Benchmarking & Profiling]
   - Exact pair-set comparison against CPU reference (--verify)
   - CSV benchmark output (ms, pairs/sec, speedup vs 1-thread & multi-thread CPU)
   - Nsight Systems (nsys) & Nsight Compute (ncu) reports
```

### Key Data Layouts
Separating **AoS** and **SoA** makes memory-coalescing gains directly measurable in Nsight Compute:

```cpp
// Host-side parsed orbital element (simplified Keplerian / TLE-derived)
struct OrbitalElements {
    uint32_t norad_id;
    float semi_major_axis_km; // a (derived from mean motion)
    float eccentricity;       // e
    float inclination_rad;    // i
    float raan_rad;           // Omega (Right Ascension of Ascending Node)
    float arg_perigee_rad;    // omega
    float mean_anomaly_rad;   // M0 at epoch
    float mean_motion_rad_s;  // n
    double epoch_jd;          // Julian date of TLE epoch
};

// AoS Position (CPU baselines & Naive CUDA comparison)
struct Vec3f {
    float x, y, z;
};

// SoA Positions (Coalesced + Shared-Memory Tiled CUDA)
struct PositionsSoA {
    float* x;
    float* y;
    float* z;
    size_t count;
};

// Conjunction Hit Record
struct ConjunctionHit {
    uint32_t id_a;
    uint32_t id_b;
    float distance_km;
};
```

---

## 3. Repository Structure

```text
debris-simulator/
├── CMakeLists.txt                # Supports -DENABLE_CUDA=ON/OFF
├── PLAN.md                       # This specification
├── README.md                     # Project overview & benchmark summary
├── data/
│   ├── sample_tle.txt            # Small real TLE sample checked into repo (~100 objects)
│   └── fetch_tles.sh             # Script to download CelesTrak active/debris TLEs
├── include/
│   ├── tle_parser.hpp            # TLE parsing & 100k+ catalog expansion
│   ├── propagator.hpp            # Keplerian orbit propagation (CPU + CUDA interface)
│   ├── conjunction.hpp           # Conjunction screening interface & hit structs
│   └── timer.hpp                 # High-resolution CPU timer & CSV benchmark logger
├── src/
│   ├── main.cpp                  # CLI (--tle, --count, --steps, --threshold, --mode, --verify)
│   ├── tle_parser.cpp            # TLE parser implementation
│   ├── propagator_cpu.cpp        # CPU Keplerian propagator
│   ├── conjunction_cpu.cpp       # CPU 1-thread & multi-thread O(N^2) screeners
│   └── cuda/
│       ├── cuda_utils.cuh        # CUDA_CHECK macro & device buffer RAII wrappers
│       ├── propagator.cu         # CUDA Keplerian propagation kernel
│       ├── conjunction_naive.cu  # Naive global-memory O(N^2) CUDA kernel
│       └── conjunction_tiled.cu  # SoA + Shared-Memory tiled kernel + Streams runner
├── tests/
│   ├── test_tle_parser.cpp       # Unit tests for TLE parsing & orbital element math
│   └── test_conjunction.cpp      # Verifies conjunction logic on known synthetic geometries
└── scripts/
    ├── run_cloud_bench.sh        # One-command build + benchmark + nsys/ncu runner for Linux/Colab
    └── plot_benchmarks.py        # Optional script to chart CPU vs Naive vs Tiled speedups
```

---

## 4. Phased Implementation Milestones

### Phase 1: Foundation & CPU Baselines (Local on Mac)
**Goal:** Working end-to-end C++20 pipeline that parses real TLEs, propagates orbits, and detects conjunctions on CPU.
- **Tasks:**
  1. Set up `CMakeLists.txt` with C++20 (`ENABLE_CUDA=OFF` fallback when CUDA is unavailable).
  2. Implement `tle_parser`: parse standard 2-line/3-line TLE format (extracts `i`, `Omega`, `e`, `omega`, `M0`, `n`, `epoch`). Add deterministic catalog expansion (`--count 100000`) that clones real TLEs with small deterministic perturbations.
  3. Implement `propagator_cpu`: solve Kepler's equation ($M = E - e \sin E$) via 6–8 Newton-Raphson iterations and transform perifocal coordinates to 3D ECI `(x, y, z)`.
  4. Implement `conjunction_cpu`:
     - Single-threaded $O(N^2)$ pairwise distance check (`dx*dx + dy*dy + dz*dz` `<= thresh*thresh`) returning `(id_a, id_b, distance_km)`.
     - Multi-threaded $O(N^2)$ baseline using `std::thread` across `std::thread::hardware_concurrency()` cores.
  5. Implement CLI in `main.cpp` and CSV benchmark logging in `timer.hpp`.
  6. Add unit tests (`test_tle_parser`, `test_conjunction`) with known synthetic collision pairs.
- **Acceptance Criteria:** `cmake -B build && cmake --build build && ctest` passes locally on macOS; `./debris_sim --tle data/sample_tle.txt --mode cpu` outputs deterministic conjunctions and timings.

### Phase 2: Naive CUDA Implementation & Verification (Cloud GPU)
**Goal:** Port propagation and conjunction screening to CUDA and verify exact numerical parity with CPU.
- **Tasks:**
  1. Create `cuda_utils.cuh` with `CUDA_CHECK` error handling and RAII device buffer wrapper.
  2. Implement `propagator.cu`: 1 thread per satellite, writes ECI `(x, y, z)`.
  3. Implement `conjunction_naive.cu`: 1 thread per object $i$, loops over $j > i$ in global memory (AoS), records hits via `atomicAdd` into a capacity-bounded device hit buffer.
  4. Add `--verify` flag in `main.cpp` to compare GPU hit count and sorted hit pairs against CPU reference (e.g., at $N = 10{,}000$).
  5. Create `scripts/run_cloud_bench.sh` and run on Google Colab/Kaggle to log baseline CPU (1-thread & multi-thread) vs. Naive CUDA times for $N = 10\text{k}, 50\text{k}, 100\text{k}$.
- **Acceptance Criteria:** GPU output matches CPU output within `float32` tolerance, and baseline CSV timings are recorded.

### Phase 3: Shared-Memory Tiling, Coalescing & CUDA Streams
**Goal:** Achieve 50x+ speedup over CPU and significant speedup over Naive CUDA using SoA layout, `__shared__` tiling, and async streams.
- **Tasks:**
  1. Convert GPU position buffers to **SoA (`PositionsSoA`)** for coalesced 128-byte warp memory transactions.
  2. Implement `conjunction_tiled.cu`:
     - Block size `TILE_SIZE` (e.g., 128 or 256 threads).
     - Each thread caches its `i` position `(xi, yi, zi)` in registers.
     - Loop over tiles `t = 0 .. ceil(N / TILE_SIZE)`:
       - Cooperatively load tile `t` of `(xj, yj, zj)` into `__shared__ float sx[TILE_SIZE], sy[TILE_SIZE], sz[TILE_SIZE]`.
       - `__syncthreads()`.
       - Compute squared distances against valid tile elements (`j > i` and `j < N`) using `__restrict__` pointers.
       - `__syncthreads()`.
  3. Add **CUDA Streams + Pinned Host Memory (`cudaMallocHost`)** for multi-timestep runs (`--steps K`) to overlap D2H hit-buffer transfers with the next timestep's propagation/screening kernels.
  4. Benchmark $N = 100{,}000$ across CPU (1T), CPU (MT), Naive CUDA, and Tiled CUDA.
- **Acceptance Criteria:** Tiled CUDA matches CPU/Naive results and achieves target speedup (50x+ vs. 1-thread CPU).

### Phase 4: NVIDIA Nsight Profiling & Optimization
**Goal:** Inspect hardware bottlenecks with `nsys` and `ncu` and document measurable optimizations.
- **Tasks:**
  1. Run `nsys profile` on multi-timestep runs to verify H2D/kernel/D2H overlap across CUDA streams.
  2. Run `ncu --set full` (e.g., on RunPod/Vast.ai) on `conjunction_naive` vs. `conjunction_tiled` and record:
     - Global Load Efficiency / Memory Throughput (GB/s)
     - Achieved SM Occupancy (%)
     - Shared Memory Bank Conflicts
     - Register usage (`--ptxas-options=-v`)
  3. Tune `TILE_SIZE` (128 vs. 256), `--use_fast_math`, and `#pragma unroll` on inner tile loops.
  4. Document final benchmark table and Nsight findings in `README.md`.
- **Acceptance Criteria:** `README.md` contains reproducible benchmark numbers and before/after Nsight metrics.

### Phase 5 (Stretch / Optional): 3D Uniform Grid Spatial Hash Broad-Phase
**Goal:** Replace $O(N^2)$ screening with $O(N)$ spatial hashing for multi-timestep 100k+ runs.
- **Tasks:**
  1. Discretize ECI space into 3D grid cells of width `>= threshold_km` and compute a 1D Morton/hash cell ID per object.
  2. Sort objects by cell ID using `thrust::sort_by_key` and compute `[cell_start, cell_end)` ranges.
  3. Screen each object only against objects in its 27 neighboring cells ($3 \times 3 \times 3$).
  4. Benchmark $O(N)$ Spatial Hash vs. $O(N^2)$ Shared-Memory Tiled at $N = 100\text{k}, 250\text{k}, 500\text{k}$.

---

## 5. Technical Guardrails for Implementation

1. **Precision:** Use `float` (`float32`) for GPU positions and distance checks to maximize shared-memory capacity and FP32 throughput; use `double` only during TLE epoch/mean-motion parsing before casting to `float`.
2. **Pair Deduplication:** Every conjunction `(i, j)` must be reported at most once with `i < j`.
3. **Hit Buffer Overflow Safety:** Device hit buffer must have a fixed `max_hits` capacity: `int idx = atomicAdd(d_hit_count, 1); if (idx < max_hits) { ... }` to prevent out-of-bounds writes.
4. **No Heavy Dependencies:** Keep the core C++/CUDA binary dependency-free (C++20 STL + CUDA Runtime/Thrust only). Fetch TLEs with `curl` via `data/fetch_tles.sh`.
5. **macOS Compatibility:** Never include `<cuda_runtime.h>` unconditionally in headers compiled by host-only macOS builds. Guard CUDA declarations behind `#ifdef USE_CUDA`.
