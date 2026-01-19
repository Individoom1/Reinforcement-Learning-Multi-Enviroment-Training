# 🤖 Reinforcement Learning Training Project

Multi-Environment RL Agent Training with Stable-Baselines3 and Gymnasium

> A comprehensive Python project for training and evaluating reinforcement learning agents across multiple environments using state-of-the-art algorithms (PPO, A2C, SAC).

---

## 📋 Features

- ✅ **Multiple Environments**: CartPole, MountainCar, Pendulum, Acrobot, and MountainCarContinuous
- ✅ **Three RL Algorithms**: PPO (Proximal Policy Optimization), A2C (Actor-Critic), SAC (Soft Actor-Critic)
- ✅ **Custom Training Callbacks**: Real-time logging of rewards, episode lengths, and metrics
- ✅ **Comprehensive Visualization**: 6-panel training plots with moving averages, distributions, and trend analysis
- ✅ **Algorithm Comparison**: Compare performance of different algorithms on the same environment
- ✅ **Model Evaluation**: Test trained models with visualization and detailed statistics
- ✅ **TensorBoard Integration**: Monitor training in real-time with TensorBoard
- ✅ **Interactive CLI Menu**: User-friendly interface for easy access to all features

---

## 🔧 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

```bash
# Clone the repository
git clone https://github.com/Individoom1/emotion-detector.git
cd emotion-detector

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install gymnasium stable-baselines3 matplotlib numpy

# Optional: For TensorBoard visualization
pip install tensorboard
```

---

## 🚀 Quick Start

### Basic Usage

```bash
# Run the interactive menu
python train.py
```

The menu will appear with these options:

```
REINFORCEMENT LEARNING TRAINING PROJECT

MAIN MENU:
 [1] Train a single agent
 [2] Compare algorithms
 [3] Evaluate existing model
 [4] Quick demo (CartPole, 50k steps)
 [5] Exit
```

### Example: Train PPO on CartPole

1. Run `python train.py`
2. Select `[1] Train a single agent`
3. Select `[1] CartPole-v1`
4. Select `[1] PPO`
5. Wait for training to complete (~5-10 minutes)

Trained model will be saved to `models/ppo_cartpole_v1.zip`

---

## 📊 Available Environments

| # | Environment | Description | Difficulty | Timesteps |
|---|---|---|---|---|
| 1 | **CartPole-v1** | Balance a pole on a cart | Easy | 100,000 |
| 2 | **MountainCar-v0** | Drive a car up a mountain | Medium | 200,000 |
| 3 | **Pendulum-v1** | Swing up an inverted pendulum | Medium | 150,000 |
| 4 | **Acrobot-v1** | Swing up a two-link robot | Medium-Hard | 150,000 |
| 5 | **MountainCarContinuous-v0** | Mountain Car with continuous actions | Hard | 200,000 |

---

## 🧠 Algorithms Explained

### PPO (Proximal Policy Optimization)
- **Best for**: Discrete and continuous control tasks
- **Strengths**: Stable, sample-efficient, good convergence
- **Use case**: CartPole, MountainCar, Acrobot
- **Hyperparameters**:
  - Learning rate: `3e-4`
  - Batch size: `64`
  - N epochs: `10`
  - Clip range: `0.2`

### A2C (Actor-Critic)
- **Best for**: Environments with continuous action spaces
- **Strengths**: Fast training, good for parallel environments
- **Use case**: Pendulum, MountainCarContinuous
- **Hyperparameters**:
  - Learning rate: `7e-4`
  - N steps: `5`
  - GAE lambda: `1.0`

### SAC (Soft Actor-Critic)
- **Best for**: Complex continuous control tasks
- **Strengths**: Off-policy, sample-efficient, entropy regularization
- **Use case**: MountainCarContinuous, Pendulum
- **Hyperparameters**:
  - Learning rate: `3e-4`
  - Buffer size: `100,000`
  - Batch size: `256`
  - Tau: `0.02`

---

## 📁 Project Structure

```
.
├── train.py                          # Main training script
├── models/                           # Trained model storage
│   ├── ppo_cartpole_v1.zip
│   ├── a2c_pendulum_v1.zip
│   └── sac_mountaincarcontinuous.zip
├── results/                          # Training visualization outputs
│   ├── ppo_cartpole_v1_results.png
│   ├── ppo_cartpole_v1_summary.png
│   └── algorithm_comparison_cartpole_v1.png
├── tensorboard_logs/                 # TensorBoard event files
└── README.md
```

---

## 📈 Output Files

### Training Results
- **`results/*_results.png`**: 6-panel comprehensive training visualization
  - Episode rewards over time
  - Moving average rewards
  - Rewards vs training steps (with trend line)
  - Episode lengths
  - Reward distribution histogram
  - Learning progress by training phase (quartiles)

- **`results/*_summary.png`**: Training statistics bar chart
  - Mean, median, min, max rewards
  - Standard deviation
  - Final 10 episodes average

- **`results/algorithm_comparison_*.png`**: Side-by-side algorithm comparison

### Trained Models
- **`models/*.zip`**: Trained agent models (loadable with `PPO.load()`, `A2C.load()`, `SAC.load()`)

### TensorBoard Logs
- **`tensorboard_logs/`**: Real-time training metrics
  - Launch with: `tensorboard --logdir=./tensorboard_logs/`

---

## 💻 Code Components

### 1. TrainingCallback Class
Custom callback for tracking training metrics:
- Episode rewards
- Episode lengths
- Training statistics at completion

```python
callback = TrainingCallback()
model.learn(total_timesteps=100000, callback=callback)
```

### 2. train_agent() Function
Main training function supporting all three algorithms:
```python
model, callback = train_agent(
    env_choice="1",      # CartPole
    algorithm="PPO",     # Algorithm type
    timesteps=100000     # Training steps
)
```

### 3. Plotting Functions
- `plot_training_results()`: Comprehensive 6-panel visualization
- `create_summary_plot()`: Statistics summary
- `plot_algorithm_comparison()`: Algorithm comparison plots

### 4. evaluate_model() Function
Test a trained model:
```python
rewards, lengths = evaluate_model(
    model_path="models/ppo_cartpole_v1",
    env_id="CartPole-v1",
    n_episodes=10,
    render=True
)
```

### 5. compare_algorithms() Function
Compare PPO, A2C, and SAC on the same environment:
```python
compare_algorithms(env_choice="1", timesteps=50000)
```

---

## 📊 Training Process

### Step-by-Step Training Flow

```
[1/5] Creating environment
      └─ Initialize Gymnasium environment

[2/5] Initializing model
      └─ Create PPO/A2C/SAC agent

[3/5] Starting training
      └─ Train for specified timesteps
      └─ Log episode rewards and lengths

[4/5] Saving trained model
      └─ Save to models/ directory as .zip

[5/5] Generating training plots
      └─ Create visualization in results/ directory
```

---

## 🎯 Usage Examples

### Example 1: Train PPO on CartPole
```bash
python train.py
# Select: 1 → 1 → 1
```

### Example 2: Compare Algorithms on MountainCar
```bash
python train.py
# Select: 2 → 2
```

### Example 3: Evaluate Trained Model
```bash
python train.py
# Select: 3
# Enter: models/ppo_cartpole_v1
# Enter: CartPole-v1
```

### Example 4: Quick Demo
```bash
python train.py
# Select: 4
# Trains PPO on CartPole with 50k steps (quick test)
```

---

## 📚 Understanding the Output

### Training Statistics
```
============================================================
TRAINING COMPLETED!
============================================================
Total episodes: 237
Average reward: 342.15
Max reward: 500.00
Final 10 episodes avg: 485.32
============================================================
```

### Evaluation Summary
```
EVALUATION SUMMARY:
Average Reward: 423.50 ± 67.23
Max Reward: 500.00
Min Reward: 285.30
Average Episode Length: 412.14
```

### Visualization Interpretation

| Plot | Meaning |
|---|---|
| **Episode Rewards** | Raw reward per episode (noisy) |
| **Moving Average** | Smoothed performance trend |
| **Rewards vs Steps** | Shows learning curve with trend |
| **Episode Lengths** | How long each episode lasted |
| **Distribution** | Mean and median performance |
| **Learning Progress** | Improvement across training phases |

---

## 🔍 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'gymnasium'"
```bash
pip install gymnasium
```

### Issue: "ModuleNotFoundError: No module named 'stable_baselines3'"
```bash
pip install stable-baselines3
```

### Issue: Training is very slow
- Reduce timesteps in the code
- Use CartPole-v1 for testing (fastest to train)
- Consider using `--profile` to identify bottlenecks

### Issue: Model file not found during evaluation
- Ensure model path is correct (without .zip extension)
- Check that `models/` directory exists
- Train a model first before evaluating

### Issue: Plots not generating
- Ensure `results/` directory exists and is writable
- Check that `matplotlib` is installed
- Verify sufficient disk space

---

## 📈 Performance Benchmarks

Approximate training times on standard hardware (MacBook Air M1):

| Environment | Algorithm | Timesteps | Time |
|---|---|---|---|
| CartPole-v1 | PPO | 100,000 | ~2 min |
| MountainCar-v0 | PPO | 200,000 | ~8 min |
| Pendulum-v1 | SAC | 150,000 | ~5 min |
| Acrobot-v1 | PPO | 150,000 | ~6 min |
| MountainCarContinuous-v0 | SAC | 200,000 | ~7 min |

---

## 🚀 Advanced Usage

### Custom Training with Script

```python
from train import train_agent, evaluate_model

# Train PPO on CartPole with custom timesteps
model, callback = train_agent("1", "PPO", timesteps=150000)

# Evaluate the trained model
rewards, lengths = evaluate_model(
    model_path="models/ppo_cartpole_v1",
    env_id="CartPole-v1",
    n_episodes=20,
    render=True
)

print(f"Average Reward: {np.mean(rewards):.2f}")
```

### Using TensorBoard

```bash
# During or after training
tensorboard --logdir=./tensorboard_logs/

# Open browser to http://localhost:6006
```

### Modify Hyperparameters

Edit the hyperparameter dictionaries in `train_agent()`:

```python
# For PPO
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,      # Change this
    n_steps=2048,            # Change this
    batch_size=64,           # Change this
    # ... more parameters
)
```

---

## 📚 References

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [SAC Paper](https://arxiv.org/abs/1801.01290)
- [A2C/A3C Paper](https://arxiv.org/abs/1602.01783)

---

## 📝 License

This project is open source and available under the MIT License.

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Add support for more environments
- Improve documentation
- Optimize training performance

---

## 👨‍💻 Author

**Created for Deep Reinforcement Learning Education**

---

## 📞 Support

For questions or issues:
1. Check the **Troubleshooting** section above
2. Review the code comments
3. Consult Stable-Baselines3 documentation
4. Open an issue on GitHub

---

**Happy Training! 🚀**
