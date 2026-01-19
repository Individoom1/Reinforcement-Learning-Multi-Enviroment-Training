"""
Reinforcement Learning Project: Multi-Environment Training
Using PPO Algorithm with Stable-Baselines3
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
import os
import time


# AVAILABLE ENVIRONMENTS

ENVIRONMENTS = {
    "1": {
        "name": "CartPole-v1",
        "id": "CartPole-v1",
        "description": "Balance a pole on a cart (Classic!)",
        "timesteps": 100000,
        "difficulty": "Easy"
    },
    "2": {
        "name": "MountainCar-v0", 
        "id": "MountainCar-v0",
        "description": "Drive a car up a mountain",
        "timesteps": 200000,
        "difficulty": "Medium"
    },
    "3": {
        "name": "Pendulum-v1",
        "id": "Pendulum-v1",
        "description": "Swing up an inverted pendulum",
        "timesteps": 150000,
        "difficulty": "Medium"
    },
    "4": {
        "name": "Acrobot-v1",
        "id": "Acrobot-v1",
        "description": "Swing up a two-link robot",
        "timesteps": 150000,
        "difficulty": "Medium-Hard"
    },
    "5": {
        "name": "MountainCarContinuous-v0",
        "id": "MountainCarContinuous-v0",
        "description": "Mountain Car with continuous actions",
        "timesteps": 200000,
        "difficulty": "Hard"
    }
}


# 1. CUSTOM CALLBACK FOR LOGGING

class TrainingCallback(BaseCallback):
    """
    Custom callback for logging training metrics
    """
    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps_list = []
        self.current_timestep = 0
        
    def _on_step(self) -> bool:
        self.current_timestep += 1

        if len(self.model.ep_info_buffer) > 0:
            for info in self.model.ep_info_buffer:
                self.episode_rewards.append(info['r'])
                self.episode_lengths.append(info['l'])
                self.timesteps_list.append(self.current_timestep)
        return True
    
    def _on_training_end(self) -> None:
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED!")
        print(f"{'='*60}")
        if len(self.episode_rewards) > 0:
            print(f"Total episodes: {len(self.episode_rewards)}")
            print(f"Average reward: {np.mean(self.episode_rewards):.2f}")
            print(f"Max reward: {np.max(self.episode_rewards):.2f}")
            print(f"Final 10 episodes avg: {np.mean(self.episode_rewards[-10:]):.2f}")
        print(f"{'='*60}")



# 2. TRAINING FUNCTION

def train_agent(env_choice="1", algorithm="PPO", timesteps=None):
    """
    Train RL agent on selected environment
    """

    env_info = ENVIRONMENTS[env_choice]
    env_id = env_info["id"]
    if timesteps is None:
        timesteps = env_info["timesteps"]
    
    print("\n" + "=" * 60)
    print("RL TRAINING PROJECT - STABLE-BASELINES3")
    print("=" * 60)
    print(f"Environment: {env_info['name']}")
    print(f"Description: {env_info['description']}")
    print(f"Difficulty: {env_info['difficulty']}")
    print(f"Algorithm: {algorithm}")
    print(f"Training steps: {timesteps:,}")
    print("=" * 60)

    print("\n[1/5] Creating environment...")
    try:
        env = gym.make(env_id)
        print(f"✓ Environment created: {env_id}")
    except Exception as e:
        print(f"✗ Error creating environment: {e}")
        return None, None
    
    env = Monitor(env)
    env = DummyVecEnv([lambda: env])

    print(f"[2/5] Initializing {algorithm} model...")
    
    if algorithm == "PPO":
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            tensorboard_log="./tensorboard_logs/"
        )
    elif algorithm == "SAC":
        model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=100000,
            batch_size=256,
            gamma=0.99,
            tau=0.02,
            verbose=1,
            tensorboard_log="./tensorboard_logs/"
        )
    elif algorithm == "A2C":
        model = A2C(
            policy="MlpPolicy",
            env=env,
            learning_rate=7e-4,
            n_steps=5,
            gamma=0.99,
            gae_lambda=1.0,
            verbose=1,
            tensorboard_log="./tensorboard_logs/"
        )
    else:
        print(f"✗ Unknown algorithm: {algorithm}")
        return None, None
    
    print(f"✓ {algorithm} model initialized")

    callback = TrainingCallback()

    print(f"[3/5] Starting training...")
    print(f"Estimated time: {timesteps//10000}-{timesteps//5000} minutes")
    print("Press Ctrl+C to stop training early\n")
    
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=timesteps,
            callback=callback,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user!")
        print("Saving current model...")
    
    training_time = time.time() - start_time
    print(f"\n✓ Training completed in {training_time/60:.1f} minutes")

    print("[4/5] Saving trained model...")
    os.makedirs("models", exist_ok=True)
    model_name = f"{algorithm.lower()}_{env_id.replace('-', '_')}"
    model.save(f"models/{model_name}")
    print(f"✓ Model saved to: models/{model_name}.zip")

    if len(callback.episode_rewards) > 0:
        print("[5/5] Generating training plots...")
        plot_training_results(
            callback.episode_rewards, 
            callback.episode_lengths,
            callback.timesteps_list,
            env_info['name'],
            algorithm
        )
    else:
        print("[5/5] Not enough data to generate plots")
    
    env.close()
    
    return model, callback

# 3. PLOTTING FUNCTIONS

def plot_training_results(rewards, lengths, timesteps, env_name, algorithm):
    """
    Plot comprehensive training results
    """
    os.makedirs("results", exist_ok=True)
    
    if len(rewards) < 2:
        print("Not enough data to plot")
        return

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(f'{env_name} - {algorithm} Training Results', 
                 fontsize=18, fontweight='bold')

    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(rewards, alpha=0.4, linewidth=0.5, color='#8b5cf6', label='Episode Reward')
    ax1.set_title('Episode Rewards Over Time', fontweight='bold', fontsize=12)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.3)

    ax2 = plt.subplot(2, 3, 2)
    window = min(50, len(rewards) // 10)
    if len(rewards) >= window and window > 1:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax2.plot(moving_avg, color='#3b82f6', linewidth=2.5, label=f'MA-{window}')
        ax2.fill_between(range(len(moving_avg)), moving_avg, alpha=0.3, color='#3b82f6')
        ax2.set_title(f'Moving Average Reward (window={window})', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Average Reward')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

    ax3 = plt.subplot(2, 3, 3)
    if len(timesteps) == len(rewards):
        ax3.scatter(timesteps, rewards, alpha=0.3, s=10, color='#a855f7')
        z = np.polyfit(timesteps, rewards, 2)
        p = np.poly1d(z)
        ax3.plot(timesteps, p(timesteps), "r-", linewidth=2, label='Trend')
        ax3.set_title('Rewards vs Training Steps', fontweight='bold', fontsize=12)
        ax3.set_xlabel('Timesteps')
        ax3.set_ylabel('Reward')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(lengths, alpha=0.4, linewidth=0.5, color='#10b981')
    if len(lengths) >= window and window > 1:
        moving_avg_len = np.convolve(lengths, np.ones(window)/window, mode='valid')
        ax4.plot(moving_avg_len, color='#059669', linewidth=2, label=f'MA-{window}')
    ax4.set_title('Episode Lengths', fontweight='bold', fontsize=12)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Steps')
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    ax5 = plt.subplot(2, 3, 5)
    n_bins = min(50, len(rewards)//2)
    counts, bins, patches = ax5.hist(rewards, bins=n_bins, alpha=0.7, 
                                      color='#a855f7', edgecolor='black')

    cm = plt.cm.RdYlGn
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    col = cm((bin_centers - bin_centers.min()) / (bin_centers.max() - bin_centers.min()))
    for c, p in zip(col, patches):
        p.set_facecolor(c)
    
    mean_reward = np.mean(rewards)
    median_reward = np.median(rewards)
    ax5.axvline(mean_reward, color='red', linestyle='--', linewidth=2,
                label=f'Mean: {mean_reward:.2f}')
    ax5.axvline(median_reward, color='blue', linestyle='--', linewidth=2,
                label=f'Median: {median_reward:.2f}')
    ax5.set_title('Reward Distribution', fontweight='bold', fontsize=12)
    ax5.set_xlabel('Reward')
    ax5.set_ylabel('Frequency')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    ax6 = plt.subplot(2, 3, 6)
    if len(rewards) >= 20:

        quartile_size = len(rewards) // 4
        quartiles = [
            rewards[:quartile_size],
            rewards[quartile_size:2*quartile_size],
            rewards[2*quartile_size:3*quartile_size],
            rewards[3*quartile_size:]
        ]
        
        quartile_means = [np.mean(q) for q in quartiles]
        quartile_stds = [np.std(q) for q in quartiles]
        
        x_pos = np.arange(1, 5)
        bars = ax6.bar(x_pos, quartile_means, yerr=quartile_stds, 
                       alpha=0.7, color=['#ef4444', '#f59e0b', '#10b981', '#3b82f6'],
                       capsize=5, edgecolor='black', linewidth=1.5)
        
        ax6.set_title('Learning Progress by Quartile', fontweight='bold', fontsize=12)
        ax6.set_xlabel('Training Phase')
        ax6.set_ylabel('Average Reward')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(['Q1\n(Early)', 'Q2', 'Q3', 'Q4\n(Late)'])
        ax6.grid(True, alpha=0.3, axis='y')

        for bar, mean in zip(bars, quartile_means):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{mean:.1f}',
                    ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()

    filename = f"{algorithm.lower()}_{env_name.replace(' ', '_').lower()}_results.png"
    filepath = f'results/{filename}'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Training plots saved to: {filepath}")
    plt.close()

    create_summary_plot(rewards, env_name, algorithm)


def create_summary_plot(rewards, env_name, algorithm):
    """
    Create a summary statistics visualization
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    stats = {
        'Mean': np.mean(rewards),
        'Median': np.median(rewards),
        'Max': np.max(rewards),
        'Min': np.min(rewards),
        'Std Dev': np.std(rewards),
        'Final 10 Avg': np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
    }

    colors = ['#8b5cf6', '#3b82f6', '#10b981', '#ef4444', '#f59e0b', '#ec4899']
    bars = ax.barh(list(stats.keys()), list(stats.values()), 
                   color=colors, alpha=0.8, edgecolor='black', linewidth=2)

    for i, (bar, value) in enumerate(zip(bars, stats.values())):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
               f' {value:.2f}',
               ha='left', va='center', fontweight='bold', fontsize=12)
    
    ax.set_xlabel('Value', fontsize=12, fontweight='bold')
    ax.set_title(f'{env_name} - {algorithm} Training Statistics', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    filename = f"{algorithm.lower()}_{env_name.replace(' ', '_').lower()}_summary.png"
    plt.savefig(f'results/{filename}', dpi=300, bbox_inches='tight')
    plt.close()

# 4. EVALUATION FUNCTION

def evaluate_model(model_path, env_id, n_episodes=10, render=True):
    """
    Evaluate trained model
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Load environment
    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)

    try:
        if "ppo" in model_path.lower():
            model = PPO.load(model_path)
        elif "sac" in model_path.lower():
            model = SAC.load(model_path)
        elif "a2c" in model_path.lower():
            model = A2C.load(model_path)
        else:
            model = PPO.load(model_path)
        print(f"✓ Model loaded from: {model_path}")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None, None

    print(f"\nRunning {n_episodes} evaluation episodes...")
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        steps = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        print(f"  Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {steps}")
    
    env.close()

    print("\n" + "-" * 60)
    print("EVALUATION SUMMARY:")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Max Reward: {np.max(episode_rewards):.2f}")
    print(f"Min Reward: {np.min(episode_rewards):.2f}")
    print(f"Average Episode Length: {np.mean(episode_lengths):.2f}")
    print("-" * 60)
    
    return episode_rewards, episode_lengths


# 5. COMPARE ALGORITHMS

def compare_algorithms(env_choice="1", timesteps=50000):
    """
    Compare PPO, SAC, and A2C on the same environment
    """
    env_info = ENVIRONMENTS[env_choice]
    
    print("\n" + "=" * 60)
    print("ALGORITHM COMPARISON")
    print("=" * 60)
    print(f"Environment: {env_info['name']}")
    print(f"Timesteps per algorithm: {timesteps:,}")
    print("=" * 60)
    
    algorithms = ["PPO", "A2C"]
    results = {}
    
    for algo in algorithms:
        print(f"\n{'='*60}")
        print(f"Training {algo}...")
        print(f"{'='*60}")
        
        try:
            _, callback = train_agent(env_choice, algo, timesteps)
            if callback and len(callback.episode_rewards) > 0:
                results[algo] = callback.episode_rewards
                print(f"✓ {algo} completed - Final avg: {np.mean(callback.episode_rewards[-10:]):.2f}")
        except Exception as e:
            print(f"✗ Error training {algo}: {e}")

    if len(results) > 0:
        plot_algorithm_comparison(results, env_info['name'])


def plot_algorithm_comparison(results, env_name):
    """
    Plot comparison of different algorithms
    """
    plt.figure(figsize=(14, 8))
    
    colors = {'PPO': '#8b5cf6', 'SAC': '#3b82f6', 'A2C': '#10b981'}
    
    for algo, rewards in results.items():
        window = min(20, len(rewards) // 5)
        if len(rewards) >= window and window > 1:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            plt.plot(moving_avg, label=f'{algo} (MA-{window})', 
                    linewidth=2.5, color=colors.get(algo, '#gray'))
    
    plt.title(f'Algorithm Comparison: {env_name}', fontsize=16, fontweight='bold')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Moving Average Reward', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename = f"algorithm_comparison_{env_name.replace(' ', '_').lower()}.png"
    plt.savefig(f'results/{filename}', dpi=300, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved to: results/{filename}")
    plt.close()


# 6. MAIN MENU

def main():
    """
    Main menu for the RL training project
    """
    while True:
        print("\n" + "=" * 60)
        print("REINFORCEMENT LEARNING TRAINING PROJECT")
        print("=" * 60)
        print("\nMAIN MENU:")
        print("  [1] Train a single agent")
        print("  [2] Compare algorithms")
        print("  [3] Evaluate existing model")
        print("  [4] Quick demo (CartPole, 50k steps)")
        print("  [5] Exit")
        print("\n" + "=" * 60)
        
        choice = input("Enter your choice (1-5): ").strip()
        
        if choice == "1":

            print("\n📦 SELECT ENVIRONMENT:")
            for key, env in ENVIRONMENTS.items():
                print(f"  [{key}] {env['name']} - {env['description']} ({env['difficulty']})")
            
            env_choice = input("\nSelect environment (1-5): ").strip()
            if env_choice not in ENVIRONMENTS:
                print("✗ Invalid choice!")
                continue

            print("\nSELECT ALGORITHM:")
            print("  [1] PPO")
            print("  [2] A2C")
            print("  [3] SAC (Only for continuous actions)")
            
            algo_choice = input("Select algorithm (1-3): ").strip()
            algo_map = {"1": "PPO", "2": "A2C", "3": "SAC"}
            algorithm = algo_map.get(algo_choice, "PPO")

            train_agent(env_choice, algorithm)
        
        elif choice == "2":
            print("\n📦 SELECT ENVIRONMENT FOR COMPARISON:")
            for key, env in ENVIRONMENTS.items():
                print(f"  [{key}] {env['name']}")
            
            env_choice = input("\nSelect environment (1-5): ").strip()
            if env_choice not in ENVIRONMENTS:
                print("✗ Invalid choice!")
                continue
            
            compare_algorithms(env_choice, timesteps=50000)
        
        elif choice == "3":
            model_path = input("\nEnter model path (e.g., models/ppo_cartpole_v1): ").strip()
            env_id = input("Enter environment ID (e.g., CartPole-v1): ").strip()
            
            try:
                evaluate_model(model_path, env_id, n_episodes=5, render=True)
            except Exception as e:
                print(f"✗ Error: {e}")
        
        elif choice == "4":
            print("\nRUNNING QUICK DEMO...")
            train_agent("1", "PPO", timesteps=50000)
        
        elif choice == "5":
            print("\n" + "=" * 60)
            print("Thank you for using the RL Training Project!")
            print("=" * 60)
            break
        
        else:
            print("✗ Invalid choice! Please select 1-5.")


# 7. ENTRY POINT

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║   REINFORCEMENT LEARNING TRAINING PROJECT                ║
    ║   Using Stable-Baselines3 & Gymnasium                    ║
    ╚══════════════════════════════════════════════════════════╝
    """)

    print("Checking installations...")
    try:
        import gymnasium
        import stable_baselines3
        import matplotlib
        print("✓ All packages installed correctly!\n")
    except ImportError as e:
        print(f"✗ Missing package: {e}")
        print("\nPlease install required packages:")
        print("  pip install gymnasium stable-baselines3 matplotlib\n")
        exit(1)

    main()