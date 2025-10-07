import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy

class TrafficDQNAgent:
    """
    DQN 기반 교통 신호 제어 에이전트
    """
    
    def __init__(self, env, learning_rate=0.001, buffer_size=15000, 
                 learning_starts=0, batch_size=64, tau=0.95, gamma=0.95,
                 train_freq=1, gradient_steps=2, target_update_interval=50,
                 exploration_fraction=0.1, exploration_initial_eps=1.0,
                 exploration_final_eps=0.05, max_grad_norm=10,
                 tensorboard_log_name="DQN_Traffic_Control"):
        """
        초기화
        
        Args:
            env: 강화학습 환경
            learning_rate: 학습률
            buffer_size: 리플레이 버퍼 크기
            learning_starts: 학습 시작 전 경험 수집 스텝 수
            batch_size: 배치 크기
            tau: 타겟 네트워크 업데이트 속도
            gamma: 할인 계수
            train_freq: 학습 빈도
            gradient_steps: 그래디언트 스텝 수
            target_update_interval: 타겟 네트워크 업데이트 간격
            exploration_fraction: 탐색 비율
            exploration_initial_eps: 초기 탐색 확률
            exploration_final_eps: 최종 탐색 확률
            max_grad_norm: 최대 그래디언트 노름
            tensorboard_log_name: 텐서보드 로그 이름
        """
        self.env = env
        self.tb_log_name = tensorboard_log_name
        self.learning_step_count = 0
        self.last_loss = None
        
        self.checkpoint_dir = "checkpoints_logs_rl/checkpoints"
        self.best_model_dir = "checkpoints_logs_rl/best_model"
        self.tensorboard_log_dir = r"C:\Users\user\Desktop\예모\드림학기\D.Semester\checkpoints_logs_rl\tensorboard_logs"
        # 디렉토리 생성
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.best_model_dir, exist_ok=True)
        os.makedirs(self.tensorboard_log_dir, exist_ok=True)
        
        # DQN 모델 생성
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
        print(f"🔍 학습 설정 확인:")
        print(f" - Learning rate: {self.model.learning_rate}")
        print(f" - Learning starts: {self.model.learning_starts}")
        print(f" - Train freq: {self.model.train_freq}")
        print(f" - Buffer size: {self.model.buffer_size}")
        print(f" - TensorBoard 로그: {self.model.tensorboard_log}")
        
        if os.path.exists(self.tensorboard_log_dir):
            print(f"✅ TensorBoard 로그 디렉토리 존재: {self.tensorboard_log_dir}")
        else:
            print(f"❌ TensorBoard 로그 디렉토리 없음: {self.tensorboard_log_dir}")


    def check_tensorboard_files(self):
        import glob
        import os
        log_pattern = os.path.join(self.tensorboard_log_dir, "**", "events.out.tfevents.*")
        files = glob.glob(log_pattern, recursive=True)
        print(f"📊 TensorBoard 이벤트 파일 {len(files)}개 발견:")
        for f in files:
            size = os.path.getsize(f)
            print(f"  - {f} ({size} bytes)")
        return files
    

    def learn(self, total_timesteps=100000, eval_freq=100, n_eval_episodes=10, 
          callback=None, **kwargs):
        """
        모델 학습 (Callback 지원) - 최적화된 기본값 적용
        
        Args:
            total_timesteps: 총 학습 스텝 수 (기본값: 100000으로 증가)
            eval_freq: 평가 빈도 (기본값: 500으로 감소하여 더 자주 평가)
            n_eval_episodes: 평가 에피소드 수 (기본값: 10으로 증가하여 신뢰성 향상)
            callback: 추가 콜백 함수 (시각화, 커스텀 모니터링 등)
            **kwargs: 기타 추가 인자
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
        print(f"🔄 연속 학습 모드 시작 - {total_timesteps:,} 스텝")

       
        print(f"🚀 Starting EXTENDED training for {total_timesteps:,} timesteps...")
        print(f"📊 Enhanced monitoring with {len(callbacks)} active callbacks:")
        print(f"  - CheckpointCallback: 매 1000스텝마다 저장 → {self.checkpoint_dir}")
        print(f"  - EvalCallback: 매 {eval_freq}스텝마다 {n_eval_episodes}개 에피소드로 평가 → {self.best_model_dir}")
        print(f"🔍 현재 학습 스텝: {self.model.num_timesteps}")
        print(f"🔍 리플레이 버퍼 크기: {self.model.replay_buffer.size()}")
        print(f"🔍 현재 탐색 확률: {self.model.exploration_rate}")
        
    
        estimated_episodes = total_timesteps // 100  
        print(f"📈 예상 에피소드 수: ~{estimated_episodes:,}개")
        print(f"📈 평가 실행 횟수: ~{total_timesteps // eval_freq:,}회")
        
        self.check_tensorboard_files()  

        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callback_list,
                tb_log_name=self.tb_log_name,
                reset_num_timesteps=False
            )
            print("✅ 학습완료료")
            self.check_tensorboard_files()  
        
            final_model_path = os.path.join(self.checkpoint_dir, "final_model.zip")
            self.model.save(final_model_path)
            print(f"✅ Final model saved: {final_model_path}")
            
            print("🎯 Final performance evaluation...")
            final_mean_reward, final_std_reward = self.evaluate(n_episodes=20)
            print(f"🏆 Final performance: {final_mean_reward:.2f} ± {final_std_reward:.2f}")
            
        except Exception as e:
            print(f"❌ Training error: {e}")
            error_model_path = os.path.join(self.checkpoint_dir, "error_model.zip")
            self.model.save(error_model_path)
            print(f"💾 Error model saved: {error_model_path}")
            raise

    
    def predict(self, observation, deterministic=True):
        """
        행동 예측
        
        Args:
            observation: 환경 관측값
            deterministic: 결정적 예측 여부
            
        Returns:
            action: 예측된 행동
            state: 내부 상태
        """
        return self.model.predict(observation, deterministic=deterministic)
    
    def save(self, path):
        """
        모델 저장
        
        Args:
            path: 저장 경로
        """
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """
        모델 로드
        
        Args:
            path: 로드 경로
        """
        self.model = DQN.load(path, env=self.env)
        print(f"Model loaded from {path}")
    
    def evaluate(self, n_episodes=10):
        """
        모델 평가
        
        Args:
            n_episodes: 평가 에피소드 수
            
        Returns:
            mean_reward: 평균 보상
            std_reward: 보상 표준편차
        """
        mean_reward, std_reward = evaluate_policy(
            self.model, self.env, n_eval_episodes=n_episodes, deterministic=True
        )
        print(f"Evaluation over {n_episodes} episodes:")
        print(f"  Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        return mean_reward, std_reward
    
