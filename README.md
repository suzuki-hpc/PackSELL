# PackSELL
PackSELL is a sparse matrix format building on the sliced ELLPACK (SELL) format.
This repository provides the software accompanying a research paper currently under review.

## Hardware Requirements
- **CPU**
  - Architecture x86-64 or AArch64
  - Memory:
    - 120GB (full reproduction)
    - 16GB (quick reproduction)
- **GPU**
  - NVIDIA A100 (80 GB) GPU
    - Any NVIDIA GPU with compute capability ≥ 6.0 should work
  - Memory
    - 80GB (full reproduction)
    - 16GB (quick reproduction)

## Software Requirements
#### Option 1: Using Containers
- Apptainer 1.4.5 (or equivalent Singularity)
  - Older versions may work (only basic functionalities are used)
  
#### Option 2: Native Environment
- curl 8.5.0
- GNU Make 4.3
- NVIDIA CUDA Toolkit version 13.0.2
- GNU C++ Compiler version 13.3.0
- Python 3.12.3 with:
  - pandas 2.3.3, seaborn 0.13.2, matplotlib 3.10.6, numpy 2.3.3

## Setup Instructions
#### 1. Clone this repository
```bash
git clone https://github.com/suzuki-hpc/PackSELL.git
cd PackSELL
```
Or manually download it from the URL. We refer to this directory as `PACKSELL_ROOT`.

#### 2. Setup environments and datasets
**Using Containers**

```bash
cd ${PACKSELL_ROOT}
apptainer build env.sif env.def
bash activate.sh
```

**Without Containers**
Install the required software manually using your system’s package manager.

#### 3. Download Test Matrices
Test matrices are sourced from the SuiteSparse Matrix Collection.
```bash
cd ${PACKSELL_ROOT}/matrix
python download.py functional.txt
```

**Available Matrix Lists**
| File               | Description                                         |
| ------------------ | --------------------------------------------------- |
| `functional.txt`   | Single matrix (`tmt_sym`) for functionality testing |
| `spmv-full.txt`    | Full dataset for SpMV experiments                   |
| `spmv-quick.txt`   | 10 matrices for quick SpMV evaluation               |
| `krylov-full.txt`  | Full dataset for Krylov solvers                     |
| `krylov-quick.txt` | 5 matrices for quick Krylov evaluation              |


#### 4. Compile Source Code

Use `make` to build the executables. If using a GPU other than A100 (sm_80), update the `arch` option in `Makefile` accordingly.

##### Build SpMV kernels
```bash
cd ${PACKSELL_ROOT}/spmv
make
```
##### Build Krylov solvers
```bash
cd ${PACKSELL_ROOT}/krylov
make
```

## Execution
#### 1. Functionality Testing
Run basic tests using the default matrix `tmt_sym` written in `${PACKSELL_ROOT}/matrix/functional.txt`:
```bash
cd ${PACKSELL_ROOT}/spmv # standalone SpMV kernels
bash spmv16.sh
bash spmv32.sh
cd ${PACKSELL_ROOT}/spmv # Krylov solvers
bash f3r.sh
bash iocg.sh
```
##### Expected Output
CSV files named `tmt_sym.csv` will be generated in `spmv/spmv16`, `spmv/spmv32`, `krylov/f3r`, and `krylov/iocg`.

Use the following two columns in each CSV to briefly verify correctness and performance consistency:
- `method`: evaluated format/solver
- `elapsed`: execution time (seconds)

#### 2. Reproducing Experimental Results

Pass other matrix lists for more comprehensive reproductions.
- `spmv-quick.txt` and `krylov-quick.txt`: a quick reproduction, taking several tens of minutes in sequential execution.
- `spmv-full.txt` and `krylov-full.txt`: a full reproduction, taking several hours in sequential execution.

##### SpMV Results

```bash
cd ${PACKSELL_ROOT}/matrix
python download.py spmv-quick.txt

cd ${PACKSELL_ROOT}/spmv
bash spmv16.sh --matrix_list ../matrix/spmv-quick.txt
bash spmv32.sh --matrix_list ../matrix/spmv-quick.txt
```
**Available Options**
- `--matrix_list`: file listing matrices to test (default: `../matrix/functional.txt`)
- `--matrix_dir`: directory including matrices (default: `../matrix`)
- `--num_iters`: number of measured iterations (default: 500)
- `--num_warmups`: warm-up iterations (default: 50)
- `--full`: enable full test cases (default: false)

##### Krylov solvers
```bash
cd ${PACKSELL_ROOT}/matrix
python download.py krylov-quick.txt

cd ${PACKSELL_ROOT}/krylov
bash f3r.sh --matrix_list ../matrix/krylov-quick.txt
bash iocg.sh --matrix_list ../matrix/krylov-quick.txt
```
**Available Options**
- `--matrix_list`: file listing matrices to test (default: `../matrix/functional.txt`)
- `--matrix_dir`: directory including matrices (default: `../matrix`)
- `--repetition`: number of repetitions for average (default: 1)

## Visualization
##### SpMV Results

```bash
cd ${PACKSELL_ROOT}/spmv/artworks
python spmv16.py         # Generates spmv16.pdf
python spmv16-speedup.py # Generates spmv16-speedup.pdf
python spmv32.py         # Generates spmv32.pdf
```
- `spmv16.pdf`
  Shows achieved GFLOPS of FP16 SpMV kernels, including the PackSELL-based kernel and cuSPARSE kernels
- `spmv16-speedup.pdf`
  Highlights the speedup of PackSELL relative to cuSPARSE
- `spmv32.pdf`
  Illustrates the relationship between performance and accuracy when combining PackSELL with the E8MY floating-point format (1 sign, 8 exponent, and Y mantissa bits), indicating that PackSELL achieves FP32-level accurary with FP16-level performance

##### Krylov solvers
```bash
cd krylov/artworks
python f3r.py   # Generates f3r.pdf
python iocg.py  # Generates iocg.pdf
```
**`f3r.pdf`**
Three different variants of the F3R solver are compared.
- FP64-F3R: Baseline implementation using FP64 throughout
- FP16-F3R: Uses FP16 SELL-based SpMV in inner iterations
- PackSELL-F3R: Uses FP16 PackSELL-based SpMV in inner computations

The results show that replacing SELL with PackSELL in FP16 SpMV consistently improves performance, demonstrating the effectiveness of PackSELL

**`iocg.pdf`**
Four different variants of an inner-out CG (IO-CG) method are compared.
- FP64-IO-CG: Baseline FP64 implementation
- FP32-IO-CG: Inner iterations are performed in FP32
- FP16-IO-CG: Inner iterations in FP32, with inner FP16 SpMV
- E8MY-IO-CG: Inner iterations in FP32, with inner E8MY SpMV using PackSELL
  
`iocg.pdf` shows
- FP16-IO-CG suffers from degraded convergence, leading to even worse performance than FP32-IO-CG
- E8MY-IO-CG achieved consistent speedups over all other variants, highlighting the advantage of PackSELL in enabling custom data representations.

