# Transformer

From-scratch encoder–decoder Transformer trained on `Helsinki-NLP/opus_books` (`en` → `it`) with PyTorch Lightning.

```bash
# Train
python -m Transformer.main train

# Interactive inference
python -m Transformer.main infer
```

Hyperparameters in [config.py](config.py).

---
*Partly inspired by [Umar Jamil's PyTorch Transformer tutorial](https://github.com/hkproj/pytorch-transformer).*
