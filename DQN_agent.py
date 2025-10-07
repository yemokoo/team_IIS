import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy

class TrafficDQNAgent:
    """
    DQN-based traffic signal control agent
    """
    def __init__(self, env, learning_rate=0.001, buffer_size=15000,
                 learning_starts=0, batch_size=64, tau=0.95, gamma=0.95,
                 train_freq=1, gradient_steps=2, target_update_interval=50,
                 exploration_fraction=0.1, exploration_initial_eps=1.0,
                 exploration_final_eps=0.05, max_grad_norm=10,
                 tensorboard_log_name="DQN_Traffic_Control"):
        """
        Initialization
        Args:
            env: Reinforcement learning environment
            learning_rate: Learning rate
            buffer_size: Replay buffer size
            learning_starts: Number of steps before learning starts
            batch_size: Batch size
            tau: Target network update rate
            gamma: Discount factor
            train_freq: Training frequency
            gradient_steps: Number of gradient steps
            target_update_interval: Target network update interval
            exploration_fraction: Exploration fraction
            exploration_initial_eps: Initial exploration probability
            exploration_final_eps: Final exploration probability
            max_grad_norm: Maximum gradient norm
            tensorboard_log_name: TensorBoard log name
        """
        self.env = env
        self.tb_log_name = tensorboard_log_name
        self.learning_step_count = 0
        self.last_loss = None
        self.checkpoint_dir = "checkpoints_logs_rl/checkpoints"
        self.best_model_dir = "checkpoints_logs_rl/best_model"
        self.tensorboard_log_dir = r"C:\Users\user\Desktop\예모\드림학기\D.Semester\checkpoints_logs_rl\tensorboard_logs"

        # Create directories
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.best_model_dir, exist_ok=True)
        os.makedirs(self.tensorboard_log_dir, exist_ok=True)

        # Create DQN model
        self.model = DQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            target_update_interval=target_update_interval,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=exploration_initial_eps,
            exploration_final_eps=exploration_final_eps,
            max_grad_norm=max_grad_norm,
            tensorboard_log=None,
            verbose=1
        )

        print(f"Training configuration check:")
        print(f" - Learning rate: {self.model.learning_rate}")
        print(f" - Learning starts: {self.model.learning_starts}")
        print(f" - Train freq: {self.model.train_freq}")
        print(f" - Buffer size: {self.model.buffer_size}")
        print(f" - TensorBoard log: {self.model.tensorboard_log}")

        if os.path.exists(self.tensorboard_log_dir):
            print(f"TensorBoard log directory exists: {self.tensorboard_log_dir}")
        else:
            print(f"TensorBoard log directory does not exist: {self.tensorboard_log_dir}")

    def check_tensorboard_files(self):
        import glob
        import os
        log_pattern = os.path.join(self.tensorboard_log_dir, "**", "events.out.tfevents.*")
        files = glob.glob(log_pattern, recursive=True)
        print(f"Found {len(files)} TensorBoard event files:")
        for f in files:
            size = os.path.getsize(f)
            print(f" - {f} ({size} bytes)")
        return files

    def learn(self, total_timesteps=100000, eval_freq=100, n_eval_episodes=10,
              callback=None, **kwargs):
        """
        Model training (with callback support) - optimized default values applied
        Args:
            total_timesteps: Total training steps (default: increased to 100000)
            eval_freq: Evaluation frequency (default: decreased to 500 for more frequent evaluation)
            n_eval_episodes: Number of evaluation episodes (default: increased to 10 for better reliability)
            callback: Additional callback function (visualization, custom monitoring, etc.)
            **kwargs: Other additional arguments
        """
        from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList

        checkpoint_callback = CheckpointCallback(
            save_freq=1000,
            save_path=self.checkpoint_dir,
            name_prefix="dqn_traffic_model",
            verbose=1
        )

        eval_logs_dir = os.path.join("checkpoints_logs_rl", "eval_logs")
        os.makedirs(eval_logs_dir, exist_ok=True)

        callbacks = [checkpoint_callback]

        if callback:
            if isinstance(callback, list):
                callbacks.extend(callback)
            else:
                callbacks.append(callback)

        callback_list = CallbackList(callbacks)

        print(f"Continuous learning mode started - {total_timesteps:,} steps")
        print(f"Starting EXTENDED training for {total_timesteps:,} timesteps...")
        print(f"Enhanced monitoring with {len(callbacks)} active callbacks:")
        print(f" - CheckpointCallback: Save every 1000 steps -> {self.checkpoint_dir}")
        print(f" - EvalCallback: Evaluate with {n_eval_episodes} episodes every {eval_freq} steps -> {self.best_model_dir}")
        print(f"Current training steps: {self.model.num_timesteps}")
        print(f"Replay buffer size: {self.model.replay_buffer.size()}")
        print(f"Current exploration rate: {self.model.exploration_rate}")

        estimated_episodes = total_timesteps // 100
        print(f"Estimated number of episodes: ~{estimated_episodes:,}")
        print(f"Number of evaluation runs: ~{total_timesteps // eval_freq:,}")

        self.check_tensorboard_files()

        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callback_list,
                tb_log_name=self.tb_log_name,
                reset_num_timesteps=False
            )

            print("Training completed")
            self.check_tensorboard_files()

            final_model_path = os.path.join(self.checkpoint_dir, "final_model.zip")
            self.model.save(final_model_path)
            print(f"Final model saved: {final_model_path}")

            print("Final performance evaluation...")
            final_mean_reward, final_std_reward = self.evaluate(n_episodes=20)
            print(f"Final performance: {final_mean_reward:.2f} ± {final_std_reward:.2f}")

        except Exception as e:
            print(f"Training error: {e}")
            error_model_path = os.path.join(self.checkpoint_dir, "error_model.zip")
            self.model.save(error_model_path)
            print(f"Error model saved: {error_model_path}")
            raise

    def predict(self, observation, deterministic=True):
        """
        Action prediction
        Args:
            observation: Environment observation
            deterministic: Whether to use deterministic prediction
        Returns:
            action: Predicted action
            state: Internal state
        """
        return self.model.predict(observation, deterministic=deterministic)

    def save(self, path):
        """
        Save model
        Args:
            path: Save path
        """
        self.model.save(path)
        print(f"Model saved to {path}")

    def load(self, path):
        """
        Load model
        Args:
            path: Load path
        """
        self.model = DQN.load(path, env=self.env)
        print(f"Model loaded from {path}")

    def evaluate(self, n_episodes=10):
        """
        Model evaluation
        Args:
            n_episodes: Number of evaluation episodes
        Returns:
            mean_reward: Mean reward
            std_reward: Standard deviation of reward
        """
        mean_reward, std_reward = evaluate_policy(
            self.model, self.env, n_eval_episodes=n_episodes, deterministic=True
        )

        print(f"Evaluation over {n_episodes} episodes:")
        print(f" Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        return mean_reward, std_reward
