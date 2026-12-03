# Architectures
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch_Lightning-2.6-purple.svg)](https://lightning.ai/)
[![ROCm](https://img.shields.io/badge/ROCm-gfx1200-red.svg)](https://rocm.docs.amd.com/)

Implementations of deep learning architectures for educational purposes, built with PyTorch and PyTorch Lightning on AMD ROCm.

Each architecture lives in its own directory alongside its reference paper and documentation.

## Architectures

| Architecture | Task | Dataset | Details |
|---|---|---|---|
| **AlexNet** (2012) | Image Classification | Tiny ImageNet | [AlexNet/README.md](AlexNet/README.md) |
| **ResNet** (2015) | WIP | Tiny ImageNet | [ResNet/](ResNet/README.md) |
| **Transformer** (2017) | Neural Machine Translation (`en` → `it`) | Opus Books | [Transformer/README.md](Transformer/README.md) |

---
*Transformer implementation inspired by [Umar Jamil](https://github.com/hkproj/pytorch-transformer).*