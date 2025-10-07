import os
import time
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

class VisualizationCallback(BaseCallback):
    """
    시각화용 커스텀 Callback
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
        print("🎯 시각화와 함께 DQN 학습 시작!")
        print(f"시각화 업데이트 주기: {self.update_freq} steps, 최소 간격: {self.min_update_interval}초")
        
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
                    print("❌ 시각화 창이 닫혔습니다. 학습을 중단합니다.")
                    return False
                self.last_update_time = current_time
                if hasattr(self, 'num_timesteps') and self.num_timesteps > 0:
                    progress = (self.step_count / self.num_timesteps) * 100
                    print(f"📊 학습 진행: {self.step_count}/{self.num_timesteps} steps ({progress:.1f}%)")
            except Exception as e:
                print(f"⚠️ 시각화 업데이트 중 오류: {e}")
        
        if self.step_count % 500 == 0:
            if len(self.episode_rewards) > 0:
                recent_rewards = self.episode_rewards[-10:]
                avg_reward = sum(recent_rewards) / len(recent_rewards)
                print(f"🔥 Step {self.step_count}: Ep {self.episode_count}, 최근 10 에피소드 평균 보상: {avg_reward:.2f}")
            else:
                print(f"🔥 Step {self.step_count}: Ep {self.episode_count}, 아직 완료된 에피소드 없음")
        return True
    
    def _on_rollout_end(self) -> None:
        self.episode_count += 1
        episode_time = time.time() - self.episode_start_time
        if hasattr(self.locals, 'episode_rewards') and self.locals.get('episode_rewards'):
            episode_reward = self.locals['episode_rewards'][-1]
            self.episode_rewards.append(episode_reward)
            print(f"✅ Episode {self.episode_count} 완료: 보상 {episode_reward:.2f}, 시간 {episode_time:.1f}초")
        self.current_episode_reward = 0
        self.episode_start_time = time.time()
    
    def _on_training_end(self) -> None:
        print("🔚 시각화 종료")


class TrainingProgressCallback(BaseCallback):
    """학습 진행 상황 모니터링 및 모델 저장 Callback"""
    def __init__(self, save_path: str, save_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq
        
    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = os.path.join(self.save_path, f"model_step_{self.n_calls}.zip")
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"💾 중간 모델 저장: {model_path}")
        return True

class EarlyStoppingCallback(BaseCallback):
    """
    성능이 일정 기간 향상되지 않으면 학습을 조기 종료하는 콜백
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
                        print(f"\n[EarlyStopping] 현재 평균 보상: {latest_mean_reward:.2f}, 현재까지 최고 평균 보상: {self.best_mean_reward:.2f}")

                    if latest_mean_reward > self.best_mean_reward + self.min_delta:
                        self.best_mean_reward = latest_mean_reward
                        self.patience_counter = 0
                        if self.verbose > 0:
                            print(f"[EarlyStopping] 최고 보상 갱신! -> {self.best_mean_reward:.2f}. 인내심 카운터 초기화.")
                    else:
                        self.patience_counter += 1
                        if self.verbose > 0:
                            print(f"[EarlyStopping] 성능 향상 없음. 인내심 카운터: {self.patience_counter}/{self.patience}")

                    if self.patience_counter >= self.patience:
                        print(f"[EarlyStopping] {self.patience}번의 평가 동안 성능 향상이 없어 학습을 조기 종료합니다.")
                        # 종료 직전 모델 저장
                        model_path = os.path.join(os.path.dirname(self.log_path), "early_stopped_model.zip")
                        self.model.save(model_path)
                        print(f"💾 조기 종료 모델 저장: {model_path}")
                        return False 
            except FileNotFoundError:
                if self.verbose > 0:
                    print(f"[EarlyStopping] 로그 파일 '{self.log_path}'를 찾을 수 없습니다. 평가가 끝난 후 실행됩니다.")
            except Exception as e:
                print(f"[EarlyStopping] 콜백 실행 중 오류 발생: {e}")
        
        return True