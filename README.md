# Self-Pruning Neural Network

## Overview

This project implements a neural network that learns to prune its own weights during training using learnable gate parameters and L1 regularization.

## Key Idea

Each weight is controlled by a gate:
weight \* sigmoid(gate_score)

## Methodology

- Custom PrunableLinear layer
- L1 sparsity regularization
- Dynamic pruning during training

## Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 0.001  | ~52%     | ~1%      |
| 3.0    | ~40%     | ~30%     |
| 10.0   | ~20%     | ~50%     |

## Visualization

Gate distribution histogram shows pruning behavior.

## How to Run

pip install -r requirements.txt  
python src/train.py
