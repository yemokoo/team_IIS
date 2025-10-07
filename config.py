# config.py
import carla

# CARLA settings
CARLA_HOST = "localhost"
CARLA_PORT = 2000
CARLA_TIMEOUT = 20.0

TARGET_TRAFFIC_LIGHT_COORDS = [
    carla.Location(x=-46.19, y=-73.60, z=1.16),  # light_1
    carla.Location(x=-34.52, y=-50.99, z=1.13),  # light_2
    carla.Location(x=-59.28, y=-51.51, z=1.14),  # light_3
]

# Intersection settings
NUM_APPROACHES = 3  # Three-way intersection
DECISION_INTERVAL = 10.0  # Signal decision interval
FIXED_DELTA_SECONDS = 0.2  # CARLA simulation tick interval

# YOLO settings
YOLO_MODEL_PATH = r"C:\dream_data\dream_code\D.Semester\model_learning\runs\detect\train28\weights\best.pt"
YOLO_CONF_THRESHOLD = 0.25
YOLO_IOU_THRESHOLD = 0.45

# DQN settings
LEARNING_RATE = 0.001          
BUFFER_SIZE = 15000             
LEARNING_STARTS = 300          
BATCH_SIZE = 64                 
TAU = 0.95                      
GAMMA = 0.95                    
TRAIN_FREQ = 1                  
GRADIENT_STEPS = 2              
TARGET_UPDATE_INTERVAL = 50     
EXPLORATION_FRACTION = 0.3     
EXPLORATION_INITIAL_EPS = 1.0   
EXPLORATION_FINAL_EPS = 0.05
MAX_GRAD_NORM = 10           

TOTAL_TIMESTEPS = 80000        
EVAL_FREQ = 200                
N_EVAL_EPISODES = 5           

# Visualization settings
VISUALIZATION_ENABLED = True
SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900
CAMERA_WIDTH = 800
CAMERA_HEIGHT = 600

# Save paths
CHECKPOINT_DIR = "checkpoints_logs_rl"
BEST_MODEL_PATH = "checkpoints_logs_rl/best_model/best_model.zip"

# DQN configuration function
def get_dqn_config():
    """Return DQN configuration as dictionary"""
    return {
        'learning_rate': LEARNING_RATE,
        'buffer_size': BUFFER_SIZE,
        'learning_starts': LEARNING_STARTS,
        'batch_size': BATCH_SIZE,
        'tau': TAU,
        'gamma': GAMMA,
        'train_freq': TRAIN_FREQ,
        'gradient_steps': GRADIENT_STEPS,
        'target_update_interval': TARGET_UPDATE_INTERVAL,
        'exploration_fraction': EXPLORATION_FRACTION,
        'exploration_initial_eps': EXPLORATION_INITIAL_EPS,
        'exploration_final_eps': EXPLORATION_FINAL_EPS,
        'max_grad_norm': MAX_GRAD_NORM,
        'tensorboard_log_name': "DQN_CARLA_YOLO_myCarla8"
    }
