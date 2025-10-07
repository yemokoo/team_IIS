import os
import time
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback


class VisualizationCallback(BaseCallback):
    """
    Custom Callback for visualization
    """
    def __init__(self, visualizer, env, update_freq=100, verbose=0):
        super().__init__(verbose)
        self.visualizer = visualizer
        self.env = env
        self.update_freq = update_freq
        self.step_count = 0
        self.episode_count = 0
        self.episode_rewards = []
        self.current_episode_reward = 0
        self.episode_start_time = time.time()
        self.last_update_time = time.time()
        self.min_update_interval = 0.1
        
    def _on_training_start(self) -> None:
        print("DQN training started with visualization!")
        print(f"Visualization update frequency: {self.update_freq} steps, minimum interval: {self.min_update_interval} seconds")
        
    def _on_step(self) -> bool:
        self.step_count += 1
        try:
            if hasattr(self.locals, 'rewards') and self.locals.get('rewards') and len(self.locals['rewards']) > 0:
                self.current_episode_reward += self.locals['rewards'][0]
        except (KeyError, IndexError, TypeError):
            pass
        
        current_time = time.time()
        if (self.step_count % self.update_freq == 0 and current_time - self.last_update_time >= self.min_update_interval):
            try:
                if not self.visualizer.update_display(self.env):
                    print("Visualization window closed. Training will be stopped.")
                    return False
                self.last_update_time = current_time
                if hasattr(self, 'num_timesteps') and self.num_timesteps > 0:
                    progress = (self.step_count / self.num_timesteps) * 100
                    print(f"Training progress: {self.step_count}/{self.num_timesteps} steps ({progress:.1f}%)")
            except Exception as e:
                print(f"Error during visualization update: {e}")
        
        if self.step_count % 500 == 0:
            if len(self.episode_rewards) > 0:
                recent_rewards = self.episode_rewards[-10:]
                avg_reward = sum(recent_rewards) / len(recent_rewards)
                print(f"Step {self.step_count}: Ep {self.episode_count}, average reward of last 10 episodes: {avg_reward:.2f}")
            else:
                print(f"Step {self.step_count}: Ep {self.episode_count}, no completed episodes yet")
        return True
    
    def _on_rollout_end(self) -> None:
        self.episode_count += 1
        episode_time = time.time() - self.episode_start_time
        if hasattr(self.locals, 'episode_rewards') and self.locals.get('episode_rewards'):
            episode_reward = self.locals['episode_rewards'][-1]
            self.episode_rewards.append(episode_reward)
            print(f"Episode {self.episode_count} completed: reward {episode_reward:.2f}, time {episode_time:.1f} seconds")
        self.current_episode_reward = 0
        self.episode_start_time = time.time()
    
    def _on_training_end(self) -> None:
        print("Visualization ended")



class TrainingProgressCallback(BaseCallback):
    """Callback for monitoring training progress and saving models"""
    def __init__(self, save_path: str, save_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq
        
    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = os.path.join(self.save_path, f"model_step_{self.n_calls}.zip")
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"Intermediate model saved: {model_path}")
        return True


class EarlyStoppingCallback(BaseCallback):
    """
    Callback that early stops training if performance doesn't improve for a certain period
    """
    def __init__(self, eval_freq: int, log_dir: str, patience: int = 5, min_delta: float = 10.0, verbose: int = 1):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.log_path = os.path.join(log_dir, "monitor.csv")
        self.patience = patience
        self.min_delta = min_delta
        self.patience_counter = 0
        self.best_mean_reward = -float('inf')


    def _on_step(self) -> bool:
        if self.n_calls > 0 and self.n_calls % self.eval_freq == 0:
            try:
                df = pd.read_csv(self.log_path, skiprows=1)
                if len(df['r']) >= 10:
                    latest_mean_reward = df['r'].tail(10).mean()
                    
                    if self.verbose > 0:
                        print(f"\n[EarlyStopping] Current average reward: {latest_mean_reward:.2f}, best average reward so far: {self.best_mean_reward:.2f}")


                    if latest_mean_reward > self.best_mean_reward + self.min_delta:
                        self.best_mean_reward = latest_mean_reward
                        self.patience_counter = 0
                        if self.verbose > 0:
                            print(f"[EarlyStopping] Best reward updated! -> {self.best_mean_reward:.2f}. Patience counter reset.")
                    else:
                        self.patience_counter += 1
                        if self.verbose > 0:
                            print(f"[EarlyStopping] No performance improvement. Patience counter: {self.patience_counter}/{self.patience}")


                    if self.patience_counter >= self.patience:
                        print(f"[EarlyStopping] Training early stopped as no performance improvement for {self.patience} evaluations.")
                        # Save model before termination
                        model_path = os.path.join(os.path.dirname(self.log_path), "early_stopped_model.zip")
                        self.model.save(model_path)
                        print(f"Early stopped model saved: {model_path}")
                        return False 
            except FileNotFoundError:
                if self.verbose > 0:
                    print(f"[EarlyStopping] Log file '{self.log_path}' not found. Will run after evaluation is complete.")
            except Exception as e:
                print(f"[EarlyStopping] Error occurred during callback execution: {e}")
        
        return True
