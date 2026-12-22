import numpy as np
import pygame
import random
import time

# --- CONFIGURATION ---
GRID_SIZE = int(input("ENTER THE GRID SIZE: "));
CELL_SIZE = 60
WIDTH = HEIGHT = GRID_SIZE * CELL_SIZE
FPS = 15 

START = (0, 0)
GOAL = (GRID_SIZE - 1, GRID_SIZE - 1)
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right

# Initialize Maze: 0=Empty, 1=Wall, 2=Start, 3=Goal
MAZE = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
MAZE[START] = 2
MAZE[GOAL] = 3

# Initialize Q-table
Q = np.zeros((GRID_SIZE, GRID_SIZE, 4))

# Pygame Setup
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 36)

COLORS = {
    0: (240, 240, 240),  # Path
    1: (40, 40, 40),      # Wall
    2: (100, 200, 100),  # Start
    3: (220, 50, 50),    # Goal
}
AGENT_COLOR = (255, 255, 255) # White agent to contrast with heatmap

def get_heatmap_color(q_value):
    # Normalize expected Q-values (roughly -10 to +50) to a 0.0 - 1.0 range
    norm_q = max(0.0, min(1.0, (q_value + 10) / 60.0))
    
    # Map to Hue: 240 (Blue/Cold) to 0 (Red/Hot)
    hue = (1.0 - norm_q) * 240 
    
    color = pygame.Color(0)
    color.hsva = (hue, 80, 100, 100) # Hue, Saturation, Value, Alpha
    return (color.r, color.g, color.b)

def draw_grid():
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            
            # Heatmap logic for path tiles
            if MAZE[r, c] == 0:
                max_q = np.max(Q[r, c])
                if max_q != 0:  # If the agent has learned something here
                    color = get_heatmap_color(max_q)
                else:
                    color = COLORS[0] # Unvisited path
            else:
                color = COLORS[MAZE[r, c]] # Wall, Start, or Goal
                
            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, (200, 200, 200), rect, 1)

def step_env(state, action_idx):
    dr, dc = ACTIONS[action_idx]
    next_r, next_c = state[0] + dr, state[1] + dc

    # Hit boundaries or walls
    if not (0 <= next_r < GRID_SIZE and 0 <= next_c < GRID_SIZE) or MAZE[next_r, next_c] == 1:
        return state, -5, False

    next_state = (next_r, next_c)
    if next_state == GOAL:
        return next_state, 50, True 
    
    return next_state, -1, False

# --- PHASE 1: INTERACTIVE MAZE BUILDER ---
pygame.display.set_caption("Q-Learning: Draw Maze then press ENTER")
drawing = True

while drawing:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_RETURN:
                drawing = False
                
    # Mouse drawing logic with boundary checks
    if pygame.mouse.get_pressed()[0]:  # Left click to draw walls
        mx, my = pygame.mouse.get_pos()
        r, c = my // CELL_SIZE, mx // CELL_SIZE
        if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
            if (r, c) != START and (r, c) != GOAL:
                MAZE[r, c] = 1
                
    elif pygame.mouse.get_pressed()[2]:  # Right click to erase walls
        mx, my = pygame.mouse.get_pos()
        r, c = my // CELL_SIZE, mx // CELL_SIZE
        if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
            if (r, c) != START and (r, c) != GOAL:
                MAZE[r, c] = 0

    draw_grid()
    pygame.display.flip()
    clock.tick(60)

# --- PHASE 2: TRAINING ---
pygame.display.set_caption("Training Agent...")
screen.fill((0, 0, 0))
text = font.render("Training Q-Table... Please wait.", True, (255, 255, 255))
screen.blit(text, (WIDTH//2 - text.get_width()//2, HEIGHT//2))
pygame.display.flip()

alpha = 0.2
gamma = 0.95
epsilon = 1.0       
epsilon_min = 0.01
epsilon_decay = 0.995
EPISODES = 1500     

for ep in range(EPISODES):
    state = START
    done = False
    steps = 0
    while not done and steps < 200:
        steps += 1
        if random.random() < epsilon:
            action = random.randint(0, 3)
        else:
            action = np.argmax(Q[state[0], state[1]])

        next_state, reward, done = step_env(state, action)
        best_next_q = np.max(Q[next_state[0], next_state[1]])
        Q[state[0], state[1], action] += alpha * (reward + gamma * best_next_q - Q[state[0], state[1], action])
        state = next_state
    
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

# --- PHASE 3: LIVE VISUALIZATION ---
pygame.display.set_caption("Q-Learning Heatmap Solver")
running = True
state = START
failsafe_steps = 0
is_stuck = False  # New flag to track if the agent should stop moving

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    draw_grid()
    
    # Draw Agent
    ar, ac = state
    center = (ac * CELL_SIZE + CELL_SIZE // 2, ar * CELL_SIZE + CELL_SIZE // 2)
    pygame.draw.circle(screen, AGENT_COLOR, center, CELL_SIZE // 3)
    
    # Draw Agent border for visibility against bright heatmap colors
    pygame.draw.circle(screen, (0, 0, 0), center, CELL_SIZE // 3, 2) 
    
    pygame.display.flip()
    clock.tick(FPS)

    if state == GOAL:
        time.sleep(1)
        state = START
        failsafe_steps = 0
        is_stuck = False # Reset stuck status on success
        continue

    # Only step if the agent hasn't been flagged as stuck
    if not is_stuck:
        failsafe_steps += 1
        if failsafe_steps > (GRID_SIZE * GRID_SIZE):
            print("Agent got stuck! Stopping.")
            is_stuck = True
            continue # Skip taking a step, but keep the window open

        action = np.argmax(Q[state[0], state[1]])
        state, _, _ = step_env(state, action)

pygame.quit()
