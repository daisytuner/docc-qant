# docc-qant

A plugin for [DOCC](https://github.com/daisytuner/docc) (Daisytuner Optimizing Compiler Collection) that adds support for the Q.ANT native computing toolkit, enabling efficient execution of numerical computations with bfloat16 precision.

For Python/PyPI usage, see [`python/README.md`](python/README.md).

## Prerequisites

### System Requirements
- Linux (Ubuntu 24.04 or similar)
- Git with LFS support
- CMake 3.15+
- Ninja build system
- Clang 21
- Python 3.11, 3.12, 3.13, or 3.14

### System Dependencies

Install required packages:

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install -y \
    git-lfs \
    cmake \
    ninja-build \
    clang-21 \
    libgmp-dev \
    libcurl4-gnutls-dev \
    libisl-dev \
    nlohmann-json3-dev \
    libopenblas-dev
```

Optional development tools:

```bash
sudo apt install -y clang-format-21
```

Install DLPack v1.4 headers (required by toolkit v2.5 for `kDLBcomplex`):

```bash
cd /tmp
wget https://github.com/dmlc/dlpack/archive/refs/tags/v1.4.tar.gz
tar -xzf v1.4.tar.gz
cd dlpack-1.4
sudo cp -r include/dlpack /usr/local/include/
```

You will also need version v2.5.1 of the Q.ANT Native Computing Toolkit (v2.5 adds `native::dft`). This can be downloaded from [GitHub](https://github.com/Q-ANT-GmbH/qant_native_computing_toolkit):
```bash
sudo apt install ./qant-native-computing-toolkit.2.5.1-1-amd64.deb
```

> **Deprecated:** toolkit v2.3 (`qant-native-computing-toolkit.2.3.1-1-amd64.deb`, with DLPack v1.2) still
> works, but is only tested weekly and support will be removed in docc-qant 0.3.0. Compiling for the `qant`
> target against it prints a deprecation warning. Please upgrade to v2.5.1.

### Toolkit Version Selection

The generated code depends on the Q.Ant toolkit version. docc-qant
resolves the version to generate code for in this order:

1. the `DOCC_QANT_TOOLKIT_VERSION` environment variable (`<major>.<minor>[.<patch>]`, e.g. `2.3`),
2. the version in `qant_native_computing_toolkit_info.h`, searched in `CPLUS_INCLUDE_PATH`, `CPATH`,
   `/usr/local/include`, `/usr/include/<multiarch>` and `/usr/include`,
3. v2.5 (the supported toolkit version) if no toolkit headers are found.

If you use the deprecated toolkit v2.3 and its headers are installed in a non-standard location (none of the
directories above), you have to set the environment variable. Otherwise docc-qant falls back to v2.5 and the
generated code does not compile against v2.3:

```bash
export DOCC_QANT_TOOLKIT_VERSION=2.3
```

`docc.qant.toolkit_version()` returns the resolved version.

## Building from Source

### 1. Clone the Repository

```bash
git clone --recursive https://github.com/your-org/docc-qant.git
cd docc-qant
git lfs pull
```

### 2. Build C++ Plugin

```bash
mkdir build && cd build

cmake -G Ninja \
  -DCMAKE_C_COMPILER=clang-21 \
  -DCMAKE_CXX_COMPILER=clang++-21 \
  -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DCMAKE_BUILD_TYPE=Release \
  ..

ninja -j$(nproc)
sudo ninja install
```

**Build Options:**
- `CMAKE_BUILD_TYPE`: `Release` (optimized) or `Debug` (with debug symbols)
- `DOCC_QANT_ENABLE_COVERAGE`: Enable code coverage (default: OFF)
- `BUILD_TESTS`: Build C++ tests (default: OFF)

### 3. Install Python Bindings

```bash
cd ..  # Back to repository root

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install build dependencies
pip install scikit-build-core pybind11

# Install DOCC Python bindings (includes numpy, scipy, ml_dtypes)
pip install -e 3rdParty/docc/python/

# Install docc-qant Python package. --no-deps keeps the docc-compiler built above: its dev version
# (0.9.dev0+g<hash>) sorts before the required 0.9.0, so pip would otherwise replace it with the PyPI release
pip install --no-deps -e python/

# Install pytorch support (torch.compile backend "docc"; installs torch/torchvision for CPU)
pip install -r 3rdParty/docc/pytorch/requirements.txt
pip install -e 3rdParty/docc/pytorch/

# Optional: Install development tools
pip install pytest  # For running tests
pip install black   # For code formatting
```

### 4. Verify Installation

```bash
# Set library path
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

# Test Python import
python -c "from docc.qant import register_docc_plugin; print('Success!')"

# Run unit tests (optional)
cd build
./plugin/tests/docc-qant-plugin_test
```


## Development

### Running Tests

### C++ Tests

```bash
cd build
./plugin/tests/docc-qant-plugin_test
```

### Python Tests

```bash
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
pytest -v python/tests/
```

### Code Formatting

The project uses consistent code formatting:

**C++ (clang-format):**
```bash
# Check formatting
clang-format-21 -style=file --dry-run --Werror plugin/**/*.h plugin/**/*.cpp

# Auto-format
clang-format-21 -style=file -i plugin/**/*.h plugin/**/*.cpp
```

**Python (black):**
```bash
# Check formatting
black --check python/docc/ python/tests/

# Auto-format
black python/docc/ python/tests/
```
