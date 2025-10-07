# train.py

import carla
import os
import torch
import argparse
import time
import pandas as pd
from stable_baselines3.common.monitor import Monitor
from callbacks import VisualizationCallback, TrainingProgressCallback, EarlyStoppingCallback
from Signal_control.traffic_signal_env_final import TrafficSignalEnv
from DQN_agent import TrafficDQNAgent
import config as cfg

try:
    from visualization import CarlaVisualizer
    visualization_available = True
except ImportError:
    visualization_available = False
    print("Visualization module not available")

def main():
    parser = argparse.ArgumentParser(description="CARLA + YOLOv8 + DQN Traffic Signal Control")
    parser.add_argument('--host', default=cfg.CARLA_HOST)
    parser.add_argument('-p', '--port', type=int, default=cfg.CARLA_PORT)
    parser.add_argument('--model-path', default=cfg.YOLO_MODEL_PATH)
    parser.add_argument('--visualize', action='store_true', default=cfg.VISUALIZATION_ENABLED)
    parser.add_argument('--load-model', action='store_true', help='Load pretrained DQN model')
    parser.add_argument('--model-load-path', default=cfg.BEST_MODEL_PATH)
    parser.add_argument('--total-timesteps', type=int, default=cfg.TOTAL_TIMESTEPS)
    args = parser.parse_args()

    try:
        # CARLA server connection
        client = carla.Client(args.host, args.port)
        client.set_timeout(cfg.CARLA_TIMEOUT)
        world = client.get_world()
        world = client.load_world("Town10HD")
        time.sleep(2)

        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.FIXED_DELTA_SECONDS
        world.apply_settings(settings)

        yolo_config = {
            'model_path': args.model_path,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'conf_threshold': cfg.YOLO_CONF_THRESHOLD,
            'iou_threshold': cfg.YOLO_IOU_THRESHOLD
        }

        visualizer = None
        if args.visualize and visualization_available:
            visualizer = CarlaVisualizer(world, width=cfg.SCREEN_WIDTH, height=cfg.SCREEN_HEIGHT, camera_width=cfg.CAMERA_WIDTH, camera_height=cfg.CAMERA_HEIGHT)
            print("Visualization enabled")

        env = TrafficSignalEnv(
            carla_world=world,
            controlled_light_coords=cfg.TARGET_TRAFFIC_LIGHT_COORDS,
            num_approaches=cfg.NUM_APPROACHES,
            decision_interval=cfg.DECISION_INTERVAL,
            fixed_delta_seconds=cfg.FIXED_DELTA_SECONDS,
            yolo_model_config=yolo_config,
            spawn_vehicles=True,
            spawn_pedestrians=True,
            use_visualization_cameras=args.visualize
        )

        env.setup_carla_environment(client)
        env.continuous_learning = True

        log_dir_rl = os.path.join(cfg.CHECKPOINT_DIR, "monitor")
        os.makedirs(log_dir_rl, exist_ok=True)
        env = Monitor(env, log_dir_rl)

        agent = TrafficDQNAgent(env=env, **cfg.get_dqn_config())

        if args.load_model and os.path.exists(args.model_load_path):
            print(f"Loading model from {args.model_load_path}")
            agent.load(args.model_load_path)

        print("Starting training...")

        callbacks = []

        # Model save callback
        progress_callback = TrainingProgressCallback(
            save_path=cfg.CHECKPOINT_DIR,
            save_freq=500,
            verbose=1
        )
        callbacks.append(progress_callback)

        # Visualization callback
        if args.visualize and visualizer:
            viz_callback = VisualizationCallback(
                visualizer=visualizer,
                env=env,
                update_freq=10
            )
            callbacks.append(viz_callback)
            print(f"Starting continuous learning mode with {len(callbacks)} callbacks")

        # Early stopping callback
        early_stopping_callback = EarlyStoppingCallback(
            eval_freq=cfg.EVAL_FREQ,
            log_dir=log_dir_rl,
            patience=3,
            min_delta=0.5,
            verbose=1
        )
        callbacks.append(early_stopping_callback)
        print(f"Early stopping callback added (Patience=5, Min Delta=1.0)")

        print(f"Starting training with {len(callbacks)} callbacks")

        agent.learn(
            total_timesteps=args.total_timesteps,
            eval_freq=cfg.EVAL_FREQ,
            n_eval_episodes=cfg.N_EVAL_EPISODES,
            callback=callbacks
        )

        final_save_path = os.path.join(cfg.CHECKPOINT_DIR, "final_model.zip")
        agent.save(final_save_path)
        print(f"Training finished. Model saved to {final_save_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user request...")
        if 'agent' in locals():
            interrupted_save_path = os.path.join(cfg.CHECKPOINT_DIR, "interrupted_model.zip")
            agent.save(interrupted_save_path)
            print(f"Interrupted model saved: {interrupted_save_path}")

    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if visualizer:
            visualizer.close()
        if 'env' in locals():
            env.close()
        if 'original_settings' in locals():
            world.apply_settings(original_settings)
        print("Program terminated completely")
        import sys
        sys.exit(0)

if __name__ == "__main__":
    main()
