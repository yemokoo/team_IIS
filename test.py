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
    """Main test execution function"""
    parser = argparse.ArgumentParser(description="Test CARLA + YOLOv8 + DQN Traffic Signal Control")
    parser.add_argument('--host', default=cfg.CARLA_HOST, help="CARLA server host")
    parser.add_argument('-p', '--port', type=int, default=cfg.CARLA_PORT, help="CARLA server port")
    parser.add_argument('--dqn-model-path', 
                        default=r"C:\Users\user\Desktop\예모\드림학기\D.Semester\checkpoints_logs_rl\model_step_4000.zip")
    parser.add_argument('--yolo-model-path', default=cfg.YOLO_MODEL_PATH, help="Path to YOLO model")
    parser.add_argument('--test-episodes', type=int, default=10, help="Number of test episodes")
    parser.add_argument('--headless', action='store_true', help="Run in headless mode without visualization")


    args = parser.parse_args()
    
    world = None
    original_settings = None
    visualizer = None
    env = None


    try:
        # --- 1. Connect to CARLA simulator and set synchronous mode ---
        client = carla.Client(args.host, args.port)
        client.set_timeout(cfg.CARLA_TIMEOUT)
        world = client.get_world()



        spectator = world.get_spectator()
        initial_location = carla.Location(x=-45.49, y=-57.45, z=47.10)
        initial_rotation = carla.Rotation(pitch=-86.18, yaw=-88.45, roll=0.00)
        initial_transform = carla.Transform(initial_location, initial_rotation)
        spectator.set_transform(initial_transform)
        print(f"Initial spectator viewpoint set: {initial_transform}")


        time.sleep(3)
        
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        print("CARLA synchronous mode activated.")


        # --- 2. Set up visualization module ---
        if not args.headless and visualization_available:
            try:
                visualizer = CarlaVisualizer(world, width=cfg.SCREEN_WIDTH, height=cfg.SCREEN_HEIGHT, 
                                             camera_width=cfg.CAMERA_WIDTH, camera_height=cfg.CAMERA_HEIGHT)
                print("Visualization module activated.")
            except Exception as e:
                print(f"Visualization module initialization failed: {e}. Forcing headless mode.")
                args.headless = True
        else:
            print("Running in headless mode.")


        # --- 3. Create reinforcement learning environment ---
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
        print("TrafficSignalEnv environment created and client setup complete.")
        
        agent = TrafficDQNAgent(env)
        if os.path.exists(args.dqn_model_path):
            print(f"Loading DQN model: {args.dqn_model_path}")
            agent.load(args.dqn_model_path)
        else:
            print(f"Fatal error: DQN model file not found! Path: {args.dqn_model_path}")
            return


        episode_rewards = []
        episode_avg_wait_vehicles = []
        episode_throughputs = []


        print(f"\n--- Starting test for {args.test_episodes} episodes ---")
        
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
            
            print(f"  - Episode {episode+1}/{args.test_episodes} complete | Reward: {total_reward:.2f} | Avg waiting vehicles: {avg_wait_vehicles:.2f} | Throughput: {throughput}")


    except KeyboardInterrupt:
        print("\nTest interrupted by user request.")
    except Exception as e:
        print(f"\nError during test: {e}")
        traceback.print_exc()
        
    finally:
        print("\n--- Test Results Summary ---")
        if 'episode_rewards' in locals() and episode_rewards:
            num_completed = len(episode_rewards)
            print(f"  - Completed episodes: {num_completed}")
            print(f"  - Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
            print(f"  - Overall average waiting vehicles per step: {np.mean(episode_avg_wait_vehicles):.2f}")
            print(f"  - Average throughput per episode: {np.mean(episode_throughputs):.2f}")
        else:
            print("  - No completed episodes.")
        
        print("\nCleaning up resources...")
        if visualizer:
            visualizer.close()
        if env:
            env.close()
        if original_settings and world:
            world.apply_settings(original_settings)
            print("  - CARLA settings restored to original.")
        
        print("Test script execution completed.")


if __name__ == "__main__":
    main()
