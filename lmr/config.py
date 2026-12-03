"""Hyperparameters. Values follow Tables 1-5 of the TRB 2026 paper."""

# ---- Grid world -----------------------------------------------------------
GRID_SIZE = 100

# Actions are (d_row, d_col).
TRUCK_MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DRONE_MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1),
               (-1, -1), (1, -1), (-1, 1), (1, 1)]

# The truck moves once every TRUCK_PERIOD simulation steps; the drone moves
# every step, so the drone is TRUCK_PERIOD times faster than the truck.
TRUCK_PERIOD = 3
HISTORY_LEN = 8          # recent positions used for the cycle penalty

# ---- Truck DQN (Table 1, Table 2) ----------------------------------------
TRUCK_EPISODES = 50_000
TRUCK_MAX_STEPS = 500
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.99995          # multiplicative, applied once per episode
REPLAY_SIZE = 50_000
DQN_BATCH = 1024
TARGET_UPDATE = 10           # gradient steps between hard target updates
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_INC = 0.001
PER_EPS = 1e-6
DQN_LR = 1e-4

R_TRUCK_GOAL = 100.0
R_TRUCK_OOB = -10.0
R_TRUCK_STEP = -0.001
R_TRUCK_CYCLE = -0.1

# ---- Drone PPO (Tables 3, 4, 5) ------------------------------------------
PPO_CLIP = 0.2
PPO_EPOCHS = 4
PPO_MINIBATCH = 512
PPO_LR = 3e-4
ENTROPY_COEF = 0.01
VALUE_COEF = 0.5
GAE_LAMBDA = 0.95
MAX_GRAD_NORM = 0.5
# Rewards are multiplied by this before GAE/value learning so the value loss
# does not dominate the shared encoder (terminal rewards are ~50).
REWARD_SCALE = 0.1
PPO_TRAIN_EPOCHS = 10_000
ROLLOUT_STEPS = 512          # environment steps collected per PPO epoch
DRONE_MAX_STEPS = 4 * GRID_SIZE

R_DELIVERY_SUCCESS = 50.0
R_DELIVERY_FAIL = -50.0
R_DELIVERY_SHAPE = 10.0      # times change in Manhattan distance
R_DELIVERY_STEP = -0.1
R_DELIVERY_CYCLE = -2.0

R_INTERCEPT_BASE = 50.0
R_INTERCEPT_EARLY = 1.0
R_INTERCEPT_GOAL_PEN = 1.0
R_INTERCEPT_FAIL = -1.0
R_INTERCEPT_STEP = -0.01
R_INTERCEPT_SHAPE = 0.1      # times change in Chebyshev distance
R_INTERCEPT_PRED = 0.05
R_INTERCEPT_NEAR = 0.2       # bonus when within NEAR_RADIUS of the truck
NEAR_RADIUS = 2

OBS_DIM = 16
