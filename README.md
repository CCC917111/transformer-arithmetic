# Transformer for Arithmetic Operations

A deep learning project that implements a Transformer model to learn arithmetic operations on two-digit numbers from examples.

## 🎯 Project Overview

This project demonstrates how Transformers can learn to perform mathematical operations (addition, subtraction, etc.) on two-digit numbers through sequence-to-sequence learning, without being explicitly programmed with arithmetic rules.

## 🏗️ Architecture

```
Input: "BOS POSITIVE 0333 add POSITIVE 0696 EOS"
       ↓
    Tokenization & Embedding
       ↓
    Transformer Encoder (Self-Attention)
       ↓
    Transformer Decoder (Cross-Attention)
       ↓
Output: "BOS POSITIVE 1029 EOS"
```

### Key Components:
1. **Token Embedding**: Converts digits and operators to vectors
2. **Positional Encoding**: Adds position information to sequences
3. **Multi-Head Attention**: Captures relationships between tokens
4. **Encoder-Decoder Architecture**: Maps input operations to results

## 📁 Project Structure

```
├── Transformers.ipynb          # Interactive notebook with experiments
├── transformers.py             # Main Transformer implementation
├── transformer.pt              # Pre-trained model weights
├── two_digit_op.json          # Dataset (arithmetic problems)
├── hw_helper.py               # Helper functions
└── helper/
    ├── data.py                # Data processing utilities
    ├── solver.py              # Training solver
    ├── grad.py                # Gradient checking
    └── utils.py               # Utility functions
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install torch numpy matplotlib jupyter
```

### Usage

**Option 1: Jupyter Notebook (Recommended)**
```bash
jupyter notebook Transformers.ipynb
```

**Option 2: Python Script**
```bash
python transformers.py
```

## 🎓 Technical Details

### Model Architecture:
- **Encoder Layers**: Multi-layer Transformer encoder
- **Decoder Layers**: Multi-layer Transformer decoder
- **Attention Heads**: Multi-head self-attention and cross-attention
- **Positional Encoding**: Sinusoidal position embeddings
- **Token Vocabulary**: Digits (0-9), operators (+, -, etc.), special tokens

### Training:
- **Dataset**: Synthetically generated arithmetic problems
- **Input Format**: Tokenized sequences with special tokens (BOS, EOS, POSITIVE/NEGATIVE)
- **Output**: Predicted arithmetic results
- **Loss**: Cross-entropy loss on token predictions
- **Optimization**: Adam optimizer

### Example Operations:
```
Input:  "BOS POSITIVE 0045 add POSITIVE 0023 EOS"
Output: "BOS POSITIVE 0068 EOS"

Input:  "BOS POSITIVE 0099 subtract POSITIVE 0012 EOS"
Output: "BOS POSITIVE 0087 EOS"
```

## 📊 Key Features

✅ Pure Transformer implementation (no RNNs)  
✅ Learns arithmetic patterns from data  
✅ Handles variable-length sequences  
✅ Multi-head attention visualization  
✅ Positional encoding for sequence order  
✅ Token-level prediction with teacher forcing  

## 🛠️ Implementation Highlights

- Custom Transformer encoder and decoder from scratch
- Attention mask handling for proper sequence processing
- Token dictionary and preprocessing pipeline
- Gradient checking utilities for debugging
- Modular design for easy experimentation

## 💡 Learning Outcomes

This project demonstrates:
- How Transformers process sequential data
- Self-attention and cross-attention mechanisms
- The power of learning algorithms from examples
- Position encoding in sequence models
- Encoder-decoder architecture patterns

## 📝 License

Academic project for deep learning coursework.

## 🔗 Related Work

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)

---

**Author**: Chen Yike  
**GitHub**: [@CCC917111](https://github.com/CCC917111)
