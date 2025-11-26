# Modern A3C: Asynchronous Advantage Actor-Critic with Generalized Advantage Estimation

**Created by [Anuj0x](https://github.com/Anuj0x)**

An advanced, optimized implementation of A3C using PyTorch and Gymnasium. This modern codebase leverages the latest deep learning techniques to deliver superior reinforcement learning performance through distributed training and state-of-the-art algorithms.

## Features

- **Modern PyTorch Implementation**: Full type hints, optimized tensor operations, Xavier initialization
- **Gymnasium Integration**: Compatible with latest reinforcement learning environments
- **Distributed Async Training**: Multi-process Hogwild implementation for scalable training
- **Generalized Advantage Estimation**: Lower variance, improved sample efficiency
- **Dual Architecture Support**: LSTM-based networks for both discrete and image environments
- **Adaptive Exploration**: Dynamic entropy regularization for optimal exploration
- **Comprehensive Monitoring**: Automatic checkpointing, reward logging, and video recording
- **Environment Flexibility**: Specialized handling for CartPole, MountainCar, CarRacing, and custom environments

## Quick Start

### Installation
```bash
pip install torch gymnasium numpy matplotlib seaborn
```

### Training Examples
```bash
# Basic discrete environment training
python a3c.py --env="CartPole-v1" --episodes=500 --num_processes=4

# Visual environment with advanced settings
python a3c.py --env="CarRacing-v2" --episodes=2000 --num_processes=8 --size_hidden=512 --lr=1e-4

# Custom hyperparameters
python a3c.py --env="LunarLander-v2" --gamma=0.995 --beta=0.01 --Lambda=0.95
```

### Testing Trained Models
```python
from a3c import *
from utils import *

# Load trained model
args = load_args("results/timestamp/")
model = AC(args)
model = load_model(model, "results/timestamp/")
test_reward = test(model, args, verbose=True)
```

## Architecture

### Core Components
- **Actor Network**: Policy prediction with entropy regularization
- **Critic Network**: Value estimation for stable advantage computation
- **LSTM Memory**: Temporal dependencies for improved sample efficiency
- **Environment Adapters**: Specialized preprocessing for different observation spaces

### Algorithm Features
- Asynchronous parameter updates using Hogwild parallelization
- Generalized Advantage Estimation (GAE) for reduced variance
- Adaptive entropy coefficients for exploration control
- Gradient clipping and advanced optimization schedules
- Bootstrap estimation for truncated episodes

## Supported Environments

| Environment | Type | Training Difficulty |
|-------------|------|-------------------|
| CartPole-v1 | Discrete, Easy | ~100-200 episodes |
| MountainCar-v0 | Discrete, Medium | ~500-1000 episodes |
| LunarLander-v2 | Discrete, Medium-Hard | ~500-2000 episodes |
| CarRacing-v2 | Continuous, Hard | ~1000-5000 episodes |
| Custom Environments | Any | Variable |

## Performance Optimizations

- **Memory Efficiency**: Minimized overhead with modern PyTorch operations
- **GPU Acceleration**: Automatic CUDA detection and utilization
- **Scalable Training**: Linear performance scaling with process count
- **Robust Convergence**: Advanced initialization and regularization techniques

## Project Files

- `a3c.py` - Main training and algorithm implementation
- `utils.py` - Utilities, plotting, and model management functions
- `test.py` - Standalone testing and evaluation script
- `README.md` - This documentation

## Usage

### Basic Training
```bash
python a3c.py --env="CartPole-v1"
```

### Advanced Training
```bash
python a3c.py \
  --env="CarRacing-v2" \
  --episodes=3000 \
  --num_processes=16 \
  --size_hidden=512 \
  --lr=8e-5 \
  --gamma=0.995 \
  --Lambda=0.95 \
  --beta=0.005
```

### Model Evaluation
```bash
# Using the test script
python test.py results/2025-11-25-22-55-00
```

---

Created by Anuj0x with expertise in Programming & Scripting Languages, Deep Learning & State-of-the-Art AI Models, Generative Models & Autoencoders, Advanced Attention Mechanisms & Model Optimization, Multimodal Fusion & Cross-Attention Architectures, Reinforcement Learning & Neural Architecture Search, AI Hardware Acceleration & MLOps, Computer Vision & Image Processing, Data Management & Vector Databases, Agentic LLMs & Prompt Engineering, Forecasting & Time Series Models, Optimization & Algorithmic Techniques, Blockchain & Decentralized Applications, DevOps, Cloud & Cybersecurity, Quantum AI & Circuit Design, Web Development Frameworks.
