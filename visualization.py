# visualization.py
import pygame
import numpy as np
import carla
from functools import partial

class CarlaVisualizer:
    """
    Class for visualizing CARLA environment and reinforcement learning process
    """
    def __init__(self, world, width=1600, height=900, camera_width=800, camera_height=600):
        """
        Initialization
        Args:
            world: CARLA world object
            width: Screen width
            height: Screen height
            camera_width: Camera image width
            camera_height: Camera image height
        """
        self.world = world
        self.width = width
        self.height = height
        self.camera_width = camera_width
        self.camera_height = camera_height
        
        # Camera related
        self.cameras = []
        self.camera_images = [None, None, None]  # for yolo
        self.latest_frames = [None, None, None]  # for screen output
        
        # Pygame initialization
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("CARLA Traffic Signal Control Visualization")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        
        # Camera setup
        self._setup_cameras()
        print("CarlaVisualizer initialized")

    def _setup_cameras(self):
        """Camera sensor setup"""
        camera_transforms = [
            carla.Transform(carla.Location(x=-46.50, y=-62.79, z=11.72),
                          carla.Rotation(pitch=-19.19, yaw=-1.70, roll=0.00)),
            carla.Transform(carla.Location(x=-46.69, y=-62.79, z=11.72),
                          carla.Rotation(pitch=-23.08, yaw=88.66, roll=0.00)),
            carla.Transform(carla.Location(x=-46.69, y=-62.79, z=11.72),
                          carla.Rotation(pitch=-21.40, yaw=179.61, roll=0.00))
        ]
        
        bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(self.camera_width))
        bp.set_attribute('image_size_y', str(self.camera_height))
        bp.set_attribute('fov', '90')
        
        for i, transform in enumerate(camera_transforms):
            camera = self.world.spawn_actor(bp, transform)
            self.cameras.append(camera)
            # Register unified callback function
            camera.listen(lambda data, cam_idx=i: self._unified_camera_callback(data, cam_idx))
            
            print(f"Visualization camera {i} spawned")

    def _unified_camera_callback(self, data, camera_idx):
        """Unified camera callback (processes numpy array + pygame surface simultaneously)"""
        try:
            if 0 <= camera_idx < len(self.camera_images):
                array = np.frombuffer(data.raw_data, dtype=np.dtype("uint8"))
                array = np.reshape(array, (data.height, data.width, 4))
                array_rgb = array[:, :, :3]  # RGBA -> RGB
                array_rgb = array_rgb[:, :, ::-1]  # BGR -> RGB
                self.camera_images[camera_idx] = array_rgb
                
                img_rgb_pygame = array[:, :, :3]  
                surf = pygame.surfarray.make_surface(img_rgb_pygame.swapaxes(0, 1))
                self.latest_frames[camera_idx] = surf
                
        except Exception as e:
            print(f"Error processing unified callback for camera {camera_idx}: {e}")

    def get_camera_image(self, camera_idx):
        """Return numpy array for YOLO processing"""
        if 0 <= camera_idx < len(self.camera_images):
            return self.camera_images[camera_idx]
        return None

    def update_display(self, env=None):
        """Update display (enhanced event handling)"""
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False

        self.screen.fill((0, 0, 0))

        for i, frame in enumerate(self.latest_frames):
            if frame:
                x = (i % 2) * (self.camera_width // 2)
                y = (i // 2) * (self.camera_height // 2)
                scaled_frame = pygame.transform.scale(frame, (self.camera_width // 2, self.camera_height // 2))
                self.screen.blit(scaled_frame, (x, y))

        if env:
            self._draw_env_info(env)

        pygame.display.flip()
        self.clock.tick(30)  # FPS limit
        return True



    def _draw_env_info(self, env): 
        """Display environment information (final revised version)"""
        try:
            y = 10

            if hasattr(env, 'current_phase_index') and hasattr(env, 'phases'):
                phase_text = self.font.render(f"Phase: {env.phases[env.current_phase_index]['name']}", 
                                            True, (255, 255, 0))
                self.screen.blit(phase_text, (10, y))
                y += 30

            if hasattr(env, 'time_in_current_phase') and hasattr(env, 'decision_interval'):
                time_text = self.font.render(f"Time: {env.time_in_current_phase:.1f}s / {env.decision_interval:.1f}s", 
                                            True, (255, 255, 255))
                self.screen.blit(time_text, (10, y))
                y += 30

            # Vehicle count information
            if hasattr(env, 'vehicle_counts'):
                vehicle_text = f"Vehicles: {list(env.vehicle_counts)}"
                text_surface = self.font.render(vehicle_text, True, (0, 255, 255))
                self.screen.blit(text_surface, (10, y))
                y += 30

            # Pedestrian count information
            if hasattr(env, 'total_pedestrian_count'):
                pedestrian_text = f"Pedestrians: {env.total_pedestrian_count}"
                text_surface = self.font.render(pedestrian_text, True, (255, 165, 0))
                self.screen.blit(text_surface, (10, y))
                y += 30

            # Pedestrian signal status
            if hasattr(env, 'PEDESTRIAN_CROSSING_ALLOWED'):
                crossing_status = "ALLOWED" if env.PEDESTRIAN_CROSSING_ALLOWED else "FORBIDDEN"
                color = (0, 255, 0) if env.PEDESTRIAN_CROSSING_ALLOWED else (255, 0, 0)
                crossing_text = self.font.render(f"Pedestrian Crossing: {crossing_status}", True, color)
                self.screen.blit(crossing_text, (10, y))
                y += 30

            # Last action and reward
            if hasattr(env, 'last_reward'):
                reward_color = (0, 255, 0) if env.last_reward >= 0 else (255, 0, 0)
                reward_text = self.font.render(f"Last Reward: {env.last_reward:.2f}", True, reward_color)
                self.screen.blit(reward_text, (10, y))
                y += 25

            if hasattr(env, 'last_action'):
                action_text = self.font.render(f"Last Action: {'Change Phase' if env.last_action == 1 else 'Keep Phase'}", 
                                            True, (255, 165, 0))
                self.screen.blit(action_text, (10, y))

        except Exception as e:
            error_text = self.font.render(f"Display Error: {str(e)[:50]}", True, (255, 0, 0))
            self.screen.blit(error_text, (10, 10))

    def close(self):
        """Clean up visualization resources"""
        print("Starting visualizer resource cleanup...")
        
        for i, camera in enumerate(self.cameras):
            if camera and camera.is_alive:
                try:
                    camera.stop()
                    print(f"Stopped listening for visualization camera {i}")
                except Exception as e:
                    print(f"Error stopping visualization camera {i}: {e}")
                
                try:
                    camera.destroy()
                    print(f"Visualization camera {i} destroyed")
                except Exception as e:
                    print(f"Error destroying visualization camera {i}: {e}")
        
        self.cameras = []
        self.camera_images = [None, None, None]
        self.latest_frames = [None, None, None]
        
        try:
            pygame.quit()
            print("Pygame terminated")
        except Exception as e:
            print(f"Error terminating Pygame: {e}")
        
        print("Visualizer closed")
