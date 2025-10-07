# traffic_signal_env.py
import gymnasium as gym
import numpy as np
import carla
import time
import threading
import logging
from numpy import random
from gymnasium import spaces
from yolo_detector import YoloDetector

class TrafficSignalEnv(gym.Env):
    """
    myCarla8.py fully integrated environment - vehicle/pedestrian generation and signal control
    """
    metadata = {'render_modes': ['human'], 'render_fps': 30}

    def __init__(self, carla_world, controlled_light_coords, num_approaches=3,
                 decision_interval=10.0, fixed_delta_seconds=0.05,
                 yolo_model_config=None, spawn_vehicles=True, spawn_pedestrians=True,use_visualization_cameras=False):
        """
        Initialization (myCarla8.py fully integrated)
        """
        super(TrafficSignalEnv, self).__init__()
        
        self.world = carla_world
        self.client = None  
        self.controlled_light_coords = controlled_light_coords
        self.num_approaches = num_approaches
        self.decision_interval = decision_interval
        self.fixed_delta_seconds = fixed_delta_seconds
        self.spawn_vehicles = spawn_vehicles
        self.spawn_pedestrians = spawn_pedestrians
        self.stop_simulation = False
        self.continuous_learning = False
        
        # Actor management
        self.vehicle_list = []
        self.walker_list = []
        self.all_id = []
        self.all_actors = []
        self.controlled_lights = []
        self.cameras = []
        
        # YOLO detector
        self.yolo_model_config = yolo_model_config
        self.yolo_detector = None
        self.camera_images = [None] * self.num_approaches
        self.image_lock = threading.Lock()
        
        # Observation/Action space
        obs_dim = self.num_approaches * 3 + 1
        self.observation_space = spaces.Box(low=0.0, high=200.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        
        # Episode management
        self.time_step = 0
        self.max_steps = int(1800 / self.fixed_delta_seconds)
        self.current_phase_index = 0
        self.time_in_current_phase = 0.0
        self.last_decision_time = 0.0
        
        # Reward-related variables
        self.vehicle_counts = np.zeros(self.num_approaches, dtype=int)
        self.waiting_vehicle_counts = np.zeros(self.num_approaches, dtype=int)
        self.total_pedestrian_count = 0
        self.last_reward = 0.0
        self.last_action = 0
        
        # Phase definitions
        self.phases = [
            {'name': 'Phase_0', 'green_light_index': 0},
            {'name': 'Phase_1', 'green_light_index': 1},
            {'name': 'Phase_2', 'green_light_index': 2},
        ]
        
        self.use_visualization_cameras = use_visualization_cameras
        
        print(f"TrafficSignalEnv initialized: {self.num_approaches} approaches, "
              f"{self.decision_interval}s decision interval")

    def setup_carla_environment(self, client):
        """
        CARLA environment setup (myCarla8.py integration)
        """
        self.client = client
        print("Starting CARLA environment setup...")
        
        # 1. Traffic light freeze and initialization
        self._setup_traffic_lights()
        
        # 2. YOLO model initialization
        if self.yolo_model_config:
            self._setup_yolo()
        
        # 3. Camera sensor setup
        self._setup_cameras()
        
        # 4. Vehicle generation
        if self.spawn_vehicles:
            self._spawn_vehicles()
        
        # 5. Pedestrian generation
        if self.spawn_pedestrians:
            self._spawn_walkers()
        
        print("CARLA environment setup complete")
        print(f"  - Traffic lights: {len(self.controlled_lights)}")
        print(f"  - Cameras: {len(self.cameras)}")
        print(f"  - Vehicles: {len(self.vehicle_list)}")
        print(f"  - Pedestrians: {len(self.walker_list)}")

    def _setup_traffic_lights(self):
        """Find and setup target traffic lights"""
        all_lights = list(self.world.get_actors().filter('traffic.traffic_light'))
        
        for light in all_lights:
            light.freeze(True)
        
        for target_loc in self.controlled_light_coords:
            closest_light = min(
                all_lights,
                key=lambda tl: tl.get_location().distance(target_loc)
            )
            self.controlled_lights.append(closest_light)
        
        print(f"Found {len(self.controlled_lights)} target traffic lights")
        self._apply_phase(self.current_phase_index)

    def _setup_yolo(self):
        """YOLO detector initialization"""
        try:
            self.yolo_detector = YoloDetector(
                model_path=self.yolo_model_config['model_path'],
                device=self.yolo_model_config.get('device', 'cpu'),
                conf_threshold=self.yolo_model_config.get('conf_threshold', 0.25),
                iou_threshold=self.yolo_model_config.get('iou_threshold', 0.45)
            )
            print(f"YOLO detector loaded: {self.yolo_model_config['model_path']}")
        except Exception as e:
            print(f"YOLO detector initialization failed: {e}")
            self.yolo_detector = None

    def _setup_cameras(self):
        """Camera sensor setup"""
        if self.use_visualization_cameras:
            print("Using visualization cameras - skipping environment camera setup")
            return
            
        camera_transforms = [
            carla.Transform(
                carla.Location(x=-46.50, y=-62.79, z=11.72),
                carla.Rotation(pitch=-19.19, yaw=-1.70, roll=0.00)
            ),
            carla.Transform(
                carla.Location(x=-46.69, y=-62.79, z=11.72),
                carla.Rotation(pitch=-23.08, yaw=88.66, roll=0.00)
            ),
            carla.Transform(
                carla.Location(x=-46.69, y=-62.79, z=11.72),
                carla.Rotation(pitch=-21.40, yaw=179.61, roll=0.00)
            ),
        ]
        
        bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', '800')
        bp.set_attribute('image_size_y', '600')
        bp.set_attribute('fov', '90')
        
        for i, transform in enumerate(camera_transforms[:self.num_approaches]):
            camera = self.world.spawn_actor(bp, transform)
            camera.listen(lambda data, idx=i: self._process_camera_image(data, idx))
            self.cameras.append(camera)
            self.all_id.append(camera.id)
            self.all_actors.append(camera)
            print(f"  Camera {i} created at {transform.location}")

    def _process_camera_image(self, image, camera_idx):
        """Camera image processing callback"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            
            with self.image_lock:
                self.camera_images[camera_idx] = array
        except Exception as e:
            print(f"Camera {camera_idx} image processing error: {e}")

    def _spawn_vehicles(self):
        """Vehicle generation"""
        print("Starting vehicle spawn...")
        
        blueprints = self.world.get_blueprint_library().filter('vehicle.*')
        blueprints = [x for x in blueprints if int(x.get_attribute('number_of_wheels')) == 4]
        blueprints = [x for x in blueprints if not x.id.endswith('microlino')]
        blueprints = [x for x in blueprints if not x.id.endswith('carlacola')]
        blueprints = [x for x in blueprints if not x.id.endswith('cybertruck')]
        blueprints = [x for x in blueprints if not x.id.endswith('t2')]
        blueprints = [x for x in blueprints if not x.id.endswith('sprinter')]
        blueprints = [x for x in blueprints if not x.id.endswith('firetruck')]
        blueprints = [x for x in blueprints if not x.id.endswith('ambulance')]
        
        blueprints = sorted(blueprints, key=lambda bp: bp.id)
        
        spawn_points = self.world.get_map().get_spawn_points()
        number_of_spawn_points = len(spawn_points)
        number_of_vehicles = 100
        
        if number_of_vehicles < number_of_spawn_points:
            random.shuffle(spawn_points)
        elif number_of_vehicles > number_of_spawn_points:
            number_of_vehicles = number_of_spawn_points
        
        SpawnActor = carla.command.SpawnActor
        SetAutopilot = carla.command.SetAutopilot
        FutureActor = carla.command.FutureActor
        
        batch = []
        for n, transform in enumerate(spawn_points[:number_of_vehicles]):
            if n >= number_of_vehicles:
                break
            blueprint = random.choice(blueprints)
            if blueprint.has_attribute('color'):
                color = random.choice(blueprint.get_attribute('color').recommended_values)
                blueprint.set_attribute('color', color)
            if blueprint.has_attribute('driver_id'):
                driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                blueprint.set_attribute('driver_id', driver_id)
            
            blueprint.set_attribute('role_name', 'autopilot')
            batch.append(SpawnActor(blueprint, transform)
                        .then(SetAutopilot(FutureActor, True, self.client.get_trafficmanager().get_port())))
        
        for response in self.client.apply_batch_sync(batch, True):
            if response.error:
                logging.error(response.error)
            else:
                self.vehicle_list.append(response.actor_id)
        
        self.all_id.extend(self.vehicle_list)
        print(f"Vehicle spawn complete: {len(self.vehicle_list)} vehicles")

    def _spawn_walkers(self):
        """Pedestrian generation"""
        print("Starting pedestrian spawn...")
        
        blueprintsWalkers = self.world.get_blueprint_library().filter('walker.pedestrian.*')
        number_of_walkers = 100
        
        percentagePedestriansRunning = 0.0
        percentagePedestriansCrossing = 0.0
        
        SpawnActor = carla.command.SpawnActor
        
        spawn_points = []
        for i in range(number_of_walkers):
            spawn_point = carla.Transform()
            loc = self.world.get_random_location_from_navigation()
            if loc is not None:
                spawn_point.location = loc
                spawn_points.append(spawn_point)
        
        batch = []
        walker_speed = []
        for spawn_point in spawn_points:
            walker_bp = random.choice(blueprintsWalkers)
            if walker_bp.has_attribute('is_invincible'):
                walker_bp.set_attribute('is_invincible', 'false')
            
            if walker_bp.has_attribute('speed'):
                if random.random() > percentagePedestriansRunning:
                    walker_speed.append(walker_bp.get_attribute('speed').recommended_values[1])
                else:
                    walker_speed.append(walker_bp.get_attribute('speed').recommended_values[2])
            else:
                walker_speed.append(0.0)
            
            batch.append(SpawnActor(walker_bp, spawn_point))
        
        results = self.client.apply_batch_sync(batch, True)
        walker_speed2 = []
        for i in range(len(results)):
            if results[i].error:
                logging.error(results[i].error)
            else:
                self.walker_list.append({"id": results[i].actor_id})
                walker_speed2.append(walker_speed[i])
        walker_speed = walker_speed2
        
        batch = []
        walker_controller_bp = self.world.get_blueprint_library().find('controller.ai.walker')
        for i in range(len(self.walker_list)):
            batch.append(SpawnActor(walker_controller_bp, carla.Transform(), self.walker_list[i]["id"]))
        
        results = self.client.apply_batch_sync(batch, True)
        for i in range(len(results)):
            if results[i].error:
                logging.error(results[i].error)
            else:
                self.walker_list[i]["con"] = results[i].actor_id
        
        for i in range(len(self.walker_list)):
            self.all_id.append(self.walker_list[i]["con"])
            self.all_id.append(self.walker_list[i]["id"])
        
        self.all_actors = self.world.get_actors(self.all_id)
        
        self.world.tick()
        
        self.world.set_pedestrians_cross_factor(percentagePedestriansCrossing)
        for i in range(0, len(self.all_id), 2):
            self.all_actors[i].start()
            self.all_actors[i].go_to_location(self.world.get_random_location_from_navigation())
            self.all_actors[i].set_max_speed(float(walker_speed[int(i/2)]))
        
        print(f"Pedestrian spawn complete: {len(self.walker_list)} pedestrians")

    def reset(self, seed=None, options=None):
        """
        Reset environment
        """
        super().reset(seed=seed)
        
        print("\n" + "="*50)
        print("Environment Reset")
        print("="*50)
        
        self.time_step = 0
        self.current_phase_index = 0
        self.time_in_current_phase = 0.0
        self.last_decision_time = 0.0
        
        self.vehicle_counts = np.zeros(self.num_approaches, dtype=int)
        self.waiting_vehicle_counts = np.zeros(self.num_approaches, dtype=int)
        self.total_pedestrian_count = 0
        
        self._apply_phase(self.current_phase_index)
        
        for _ in range(10):
            self.world.tick()
        
        obs = self._get_observation()
        info = self._get_info()
        
        print(f"Reset complete - Initial phase: {self.phases[self.current_phase_index]['name']}")
        return obs, info

    def step(self, action):
        """
        Execute one step
        """
        self.last_action = action
        
        if action == 1 and self.time_in_current_phase >= self.decision_interval:
            self.current_phase_index = (self.current_phase_index + 1) % len(self.phases)
            self._apply_phase(self.current_phase_index)
            self.time_in_current_phase = 0.0
            print(f"[Action] Phase changed -> {self.phases[self.current_phase_index]['name']}")
        
        start_time = time.time()
        while (time.time() - start_time) < self.decision_interval:
            if self.stop_simulation:
                print("Simulation stop signal received")
                break
            self.world.tick()
            self.time_in_current_phase += self.fixed_delta_seconds
        
        self._update_detection()
        
        obs = self._get_observation()
        reward = self._calculate_reward()
        self.last_reward = reward
        
        self.time_step += 1
        
        terminated = False
        truncated = False
        
        if not self.continuous_learning:
            if self.time_step >= self.max_steps:
                truncated = True
                print(f"Episode ended: reached maximum step count ({self.max_steps})")
        
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info

    def _apply_phase(self, phase_index):
        """
        Apply traffic light phase
        """
        phase = self.phases[phase_index]
        green_idx = phase['green_light_index']
        
        for i, light in enumerate(self.controlled_lights):
            if i == green_idx:
                light.set_state(carla.TrafficLightState.Green)
            else:
                light.set_state(carla.TrafficLightState.Red)

    def _update_detection(self):
        """
        Update YOLO detection results
        """
        if self.yolo_detector is None:
            return
        
        with self.image_lock:
            images = [img.copy() if img is not None else None for img in self.camera_images]
        
        self.vehicle_counts = np.zeros(self.num_approaches, dtype=int)
        self.waiting_vehicle_counts = np.zeros(self.num_approaches, dtype=int)
        self.total_pedestrian_count = 0
        
        for cam_idx, img in enumerate(images):
            if img is None:
                continue
            
            try:
                results = self.yolo_detector.detect(img, camera_index=cam_idx)
                
                self.vehicle_counts[cam_idx] = results['total_vehicle_count']
                self.waiting_vehicle_counts[cam_idx] = results['waiting_vehicle_count']
                self.total_pedestrian_count += results['total_pedestrian_count']
                
            except Exception as e:
                print(f"Camera {cam_idx} detection error: {e}")

    def _get_observation(self):
        """
        Get current observation
        """
        obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        
        for i in range(self.num_approaches):
            obs[i * 3] = float(self.vehicle_counts[i])
            obs[i * 3 + 1] = float(self.waiting_vehicle_counts[i])
            obs[i * 3 + 2] = 1.0 if i == self.phases[self.current_phase_index]['green_light_index'] else 0.0
        
        obs[-1] = self.time_in_current_phase
        
        return obs

    def _calculate_reward(self):
        """
        Calculate reward
        """
        total_waiting = np.sum(self.waiting_vehicle_counts)
        green_idx = self.phases[self.current_phase_index]['green_light_index']
        green_waiting = self.waiting_vehicle_counts[green_idx]
        
        reward = 0.0
        
        # Negative reward proportional to total waiting vehicles
        reward -= total_waiting * 0.5
        
        # Positive reward when waiting vehicles pass through green light
        if green_waiting > 0:
            reward += green_waiting * 1.0
        
        # Small penalty when changing phase too early
        if self.last_action == 1 and self.time_in_current_phase < (self.decision_interval * 0.5):
            reward -= 5.0
        
        return reward

    def _get_info(self):
        """
        Get additional information
        """
        return {
            'time_step': self.time_step,
            'current_phase': self.phases[self.current_phase_index]['name'],
            'time_in_phase': self.time_in_current_phase,
            'vehicle_counts': self.vehicle_counts.tolist(),
            'waiting_counts': self.waiting_vehicle_counts.tolist(),
            'pedestrian_count': self.total_pedestrian_count,
        }

    def render(self):
        """
        Rendering (optional)
        """
        pass

    def close(self):
        """
        Clean up resources
        """
        print("\n" + "="*50)
        print("Environment Cleanup Started")
        print("="*50)
        
        self.stop_simulation = True
        
        # 1. Stop camera sensors
        print("Stopping camera sensors...")
        for i, camera in enumerate(self.cameras):
            try:
                if camera and camera.is_alive:
                    camera.stop()
                    print(f"  Camera {i} stopped")
            except Exception as e:
                print(f"  Camera {i} stop error: {e}")
        
        # 2. Destroy actors
        print(f"Destroying {len(self.all_id)} actors...")
        if self.client:
            try:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.all_id])
                print("  All actors destroyed")
            except Exception as e:
                print(f"  Actor destruction error: {e}")
        
        # 3. Unfreeze traffic lights
        print("Unfreezing traffic lights...")
        try:
            all_lights = list(self.world.get_actors().filter('traffic.traffic_light'))
            for light in all_lights:
                light.freeze(False)
            print("  All traffic lights unfrozen")
        except Exception as e:
            print(f"  Traffic light unfreeze error: {e}")
        
        # 4. Initialize variables
        self.vehicle_list = []
        self.walker_list = []
        self.all_id = []
        self.all_actors = []
        self.cameras = []
        self.camera_images = [None] * self.num_approaches
        
        print("="*50)
        print("Environment Cleanup Complete")
        print("="*50 + "\n")

    def set_camera_images_from_visualizer(self, visualizer):
        """
        Get camera images from external visualizer
        (Used when use_visualization_cameras=True)
        """
        if visualizer is None:
            return
        
        with self.image_lock:
            for i in range(self.num_approaches):
                img = visualizer.get_camera_image(i)
                if img is not None:
                    self.camera_images[i] = img

    def get_current_phase_name(self):
        """
        Get current phase name
        """
        return self.phases[self.current_phase_index]['name']

    def get_phase_time_remaining(self):
        """
        Get remaining time until phase change is possible
        """
        return max(0.0, self.decision_interval - self.time_in_current_phase)

    def is_phase_change_allowed(self):
        """
        Check if phase change is allowed
        """
        return self.time_in_current_phase >= self.decision_interval

    def get_statistics(self):
        """
        Get current statistics
        """
        return {
            'total_vehicles': int(np.sum(self.vehicle_counts)),
            'total_waiting': int(np.sum(self.waiting_vehicle_counts)),
            'total_pedestrians': self.total_pedestrian_count,
            'current_phase': self.get_current_phase_name(),
            'phase_time': self.time_in_current_phase,
            'green_light_approach': self.phases[self.current_phase_index]['green_light_index'],
        }

    def print_status(self):
        """
        Print current status
        """
        stats = self.get_statistics()
        print(f"\n--- Environment Status (Step {self.time_step}) ---")
        print(f"Current Phase: {stats['current_phase']} ({stats['phase_time']:.1f}s)")
        print(f"Green Light: Approach {stats['green_light_approach']}")
        print(f"Vehicle Count by Approach: {self.vehicle_counts}")
        print(f"Waiting Vehicle Count: {self.waiting_vehicle_counts}")
        print(f"Total Vehicles: {stats['total_vehicles']}, Waiting: {stats['total_waiting']}")
        print(f"Pedestrians: {stats['total_pedestrians']}")
        print(f"Last Reward: {self.last_reward:.2f}")
        print("-" * 45 + "\n")

    def set_continuous_learning_mode(self, enabled=True):
        """
        Set continuous learning mode
        (Episode does not end after max_steps)
        """
        self.continuous_learning = enabled
        if enabled:
            print("Continuous learning mode enabled - episode does not end")
        else:
            print(f"Episode mode enabled - ends after {self.max_steps} steps")

    def emergency_stop(self):
        """
        Emergency stop
        """
        print("\nEmergency Stop Requested")
        self.stop_simulation = True

    def __del__(self):
        """
        Destructor
        """
        try:
            if hasattr(self, 'all_id') and len(self.all_id) > 0:
                print("Cleanup in destructor...")
                self.close()
        except:
            pass
