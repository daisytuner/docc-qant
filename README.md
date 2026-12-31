# Q.ANT for DoCC

The Q.ANT backend has moved to [DoCC’s targets/qant directory](https://github.com/daisytuner/docc/tree/main/targets/qant).
Please submit issues and changes in [DoCC](https://github.com/daisytuner/docc).
The optional `docc-qant` wheel follows DoCC’s version and release cycle.
Q.ANT is disabled by default. The plugin is registered only by the Q.ANT tests.

## Getting started

Install the [DoCC build dependencies](https://github.com/daisytuner/docc/blob/main/python/README.md),
g++ with C++23 support, DLPack 1.4 and the
[Q.ANT Native Computing Toolkit 2.5.1](https://github.com/Q-ANT-GmbH/qant_native_computing_toolkit).

```bash
git clone --recursive https://github.com/daisytuner/docc.git
cd docc
cmake -S . -B build -G Ninja -DDOCC_BUILD_TARGET_QANT=ON -DSDFG_BUILD_TESTS=ON
cmake --build build --target docc-qant-version_test docc-target-qant_test
ctest --test-dir build -L docc-target-qant --output-on-failure
```

See the [Q.ANT test and toolkit guide](https://github.com/daisytuner/docc/blob/main/targets/qant/README.md)
for Python test instructions. The [nightly compatibility check](.github/workflows/docc-compatibility.yml)
runs the ResNet and Faster R-CNN notebooks against DoCC `main` on Python 3.11 and 3.12
at 02:00 UTC. You can also run it manually from GitHub Actions.
