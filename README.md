<h1 align="center">MLP_Framework</h1>

<p align="center">
  A machine learning Python framework with a C++ computational core designed to allow machine learning novices to train simple multi-layer perceptron models easily.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17">
  <img src="https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white" alt="Python 3.10 to 3.14">
  <img src="https://img.shields.io/badge/pybind11-bindings-4B8BBE" alt="pybind11">
  <img src="https://img.shields.io/badge/Eigen-3.4-F28C28" alt="Eigen 3.4">
  <img src="https://img.shields.io/github/v/release/hameta/MLP_Framework" alt="Latest release">
</p>

<hr>

<h2>Installation</h2>

<p>
  Pre-built packages are available on the <a href="https://github.com/hameta/MLP_Framework/releases">Releases</a> page, so no C++ compiler is needed.
</p>

<h3>Any platform (recommended)</h3>

<p>This command picks the correct package for your operating system and Python version automatically:</p>

```bash
pip install mlp_framework --find-links https://github.com/hameta/MLP_Framework/releases/expanded_assets/v1.0.0
```

<h3>Platform-specific</h3>

<p>
  The commands below are for <b>Python 3.13</b>. For another version, replace <code>cp313-cp313</code> with your version, e.g. <code>cp312-cp312</code> for Python 3.12.
</p>

<details>
<summary><b>macOS (Intel), <code>macos-15-intel</code></b></summary>

```bash
pip install https://github.com/hameta/MLP_Framework/releases/download/v1.0.0/mlp_framework-1.0.0-cp313-cp313-macosx_10_15_x86_64.whl
```

</details>

<details>
<summary><b>macOS (Apple Silicon), <code>macos-latest</code></b></summary>

```bash
pip install https://github.com/hameta/MLP_Framework/releases/download/v1.0.0/mlp_framework-1.0.0-cp313-cp313-macosx_11_0_arm64.whl
```

</details>

<details>
<summary><b>Linux (x86-64), <code>ubuntu-latest</code></b></summary>

```bash
pip install https://github.com/hameta/MLP_Framework/releases/download/v1.0.0/mlp_framework-1.0.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

</details>

<details>
<summary><b>Windows (64-bit), <code>windows-latest</code></b></summary>

```bash
pip install https://github.com/hameta/MLP_Framework/releases/download/v1.0.0/mlp_framework-1.0.0-cp313-cp313-win_amd64.whl
```

</details>

<p>Check the installation:</p>

```bash
python -c "import mlp_framework; print('mlp_framework is installed')"
```

<hr>

<h2>Quick start</h2>

```python
import mlp_framework as mb

model = mb.Model(2)
model.add_layer(4, mb.relu, mb.he_init, mb.bias_zero_init)
model.add_layer(1, mb.sigmoid, mb.xavier_init, mb.bias_zero_init)

print(model.get_structure())
```
