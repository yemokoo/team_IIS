import carla
import os
import torch
import argparse
import time
import numpy as np
import traceback
from Signal_control.traffic_signal_env_final import TrafficSignalEnv
from DQN_agent import TrafficDQNAgent
try:
    from visualization import CarlaVisualizer
    visualization_available = True
except ImportError:
    visualization_available = False
    print("Visualization module not available")
import config as cfg

def main():
    """메인 테스트 실행 함수"""
    parser = argparse.ArgumentParser(description="Test CARLA + YOLOv8 + DQN Traffic Signal Control")
    parser.add_argument('--host', default=cfg.CARLA_HOST, help="CARLA 서버 호스트")
    parser.add_argument('-p', '--port', type=int, default=cfg.CARLA_PORT, help="CARLA 서버 포트")
    parser.add_argument('--dqn-model-path', 
                        default=r"C:\Users\user\Desktop\예모\드림학기\D.Semester\checkpoints_logs_rl\model_step_4000.zip")
    parser.add_argument('--yolo-model-path', default=cfg.YOLO_MODEL_PATH, help="YOLO 모델의 경로")
    parser.add_argument('--test-episodes', type=int, default=10, help="테스트를 진행할 에피소드 수")
    parser.add_argument('--headless', action='store_true', help="시각화 없이 헤드리스 모드로 실행")

    args = parser.parse_args()
    
    world = None
    original_settings = None
    visualizer = None
    env = None

    try:
        # --- 1. CARLA 시뮬레이터 연결 및 동기 모드 설정 ---
        client = carla.Client(args.host, args.port)
        client.set_timeout(cfg.CARLA_TIMEOUT)
        world = client.get_world()


        spectator = world.get_spectator()
        initial_location = carla.Location(x=-45.49, y=-57.45, z=47.10)
        initial_rotation = carla.Rotation(pitch=-86.18, yaw=-88.45, roll=0.00)
        initial_transform = carla.Transform(initial_location, initial_rotation)
        spectator.set_transform(initial_transform)
        print(f"초기 Spectator 시점 설정 완료: {initial_transform}")

        time.sleep(3)
        
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        print("✅ CARLA 동기 모드 활성화됨.")

        # --- 2. 시각화 모듈 설정 ---
        if not args.headless and visualization_available:
            try:
                visualizer = CarlaVisualizer(world, width=cfg.SCREEN_WIDTH, height=cfg.SCREEN_HEIGHT, 
                                             camera_width=cfg.CAMERA_WIDTH, camera_height=cfg.CAMERA_HEIGHT)
                print("✅ 시각화 모듈 활성화됨.")
            except Exception as e:
                print(f"⚠️ 시각화 모듈 초기화 실패: {e}. 헤드리스 모드로 강제 실행합니다.")
                args.headless = True
        else:
            print("💨 헤드리스 모드로 실행됩니다.")

        # --- 3. 강화학습 환경 생성 ---
        yolo_config = {
            'model_path': args.yolo_model_path,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'conf_threshold': cfg.YOLO_CONF_THRESHOLD,
            'iou_threshold': cfg.YOLO_IOU_THRESHOLD
        }
        
        
        env = TrafficSignalEnv(
            carla_world=world,
            controlled_light_coords=cfg.TARGET_TRAFFIC_LIGHT_COORDS,
            num_approaches=cfg.NUM_APPROACHES,
            decision_interval=cfg.DECISION_INTERVAL,
            fixed_delta_seconds=0.1,
            yolo_model_config=yolo_config,
            spawn_vehicles=True,
            spawn_pedestrians=True,
            use_visualization_cameras=(not args.headless) 
        )
        env.setup_carla_environment(client)
        print("✅ TrafficSignalEnv 환경 생성 및 Client 설정 완료.")
        
        agent = TrafficDQNAgent(env)
        if os.path.exists(args.dqn_model_path):
            print(f"🧠 DQN 모델 로드: {args.dqn_model_path}")
            agent.load(args.dqn_model_path)
        else:
            print(f"❌ 치명적 오류: DQN 모델 파일을 찾을 수 없습니다! 경로: {args.dqn_model_path}")
            return

        episode_rewards = []
        episode_avg_wait_vehicles = []
        episode_throughputs = []

        print(f"\n--- 총 {args.test_episodes} 에피소드 테스트 시작 ---")
        
        for episode in range(args.test_episodes):
            obs, _ = env.reset()
            done = False
            total_reward = 0
            
            step_count = 0
            total_waiting_vehicles_in_episode = 0
            
            while not done:
                action, _ = agent.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                
                total_reward += reward
                step_count += 1
                total_waiting_vehicles_in_episode += sum(info.get('vehicle_counts', [])[::2])

                if visualizer:
                    if not visualizer.update_display(env):
                        done = True

            episode_rewards.append(total_reward)
            avg_wait_vehicles = (total_waiting_vehicles_in_episode / step_count) if step_count > 0 else 0
            episode_avg_wait_vehicles.append(avg_wait_vehicles)
            throughput = sum(info.get('accumulated_intersection_entries', []))
            episode_throughputs.append(throughput)
            
            print(f"  - 에피소드 {episode+1}/{args.test_episodes} 완료 | 보상: {total_reward:.2f} | 평균 대기차량: {avg_wait_vehicles:.2f} | 처리량: {throughput}")

    except KeyboardInterrupt:
        print("\n⏹️ 사용자 요청으로 테스트를 중단합니다.")
    except Exception as e:
        print(f"\n❌ 테스트 중 오류 발생: {e}")
        traceback.print_exc()
        
    finally:
        print("\n--- 📊 테스트 결과 요약 ---")
        if 'episode_rewards' in locals() and episode_rewards:
            num_completed = len(episode_rewards)
            print(f"  - 완료된 에피소드: {num_completed}")
            print(f"  - 평균 보상: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
            print(f"  - 전체 평균 대기 차량 수/스텝: {np.mean(episode_avg_wait_vehicles):.2f}")
            print(f"  - 에피소드 당 평균 처리량: {np.mean(episode_throughputs):.2f}")
        else:
            print("  - 완료된 에피소드가 없습니다.")
        
        print("\n🧹 자원을 정리합니다...")
        if visualizer:
            visualizer.close()
        if env:
            env.close()
        if original_settings and world:
            world.apply_settings(original_settings)
            print("  - CARLA 설정을 원래대로 복원했습니다.")
        
        print("🔚 테스트 스크립트 실행이 모두 종료되었습니다.")

if __name__ == "__main__":
    main()