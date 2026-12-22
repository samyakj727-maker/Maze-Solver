# Q-Learning Interactive Maze Solver & Heatmap Visualizer

An interactive Reinforcement Learning (RL) project built with Python, NumPy, and Pygame. Design your own custom mazes with your mouse, train a Q-Learning agent in real time, and watch it navigate to the goal over a live Q-value heatmap.

## ✨ Features

* **Interactive Maze Builder:** Draw and erase walls directly on the grid using your mouse before training begins.  
* **Custom Grid Sizing:** Choose your preferred grid dimensions at startup.  
* **Q-Learning Agent:** Uses an $\epsilon$\-greedy policy with epsilon decay to explore the maze and learn the optimal path.  
* **Live Q-Value Heatmap:** Visualizes the agent's learned knowledge by coloring tiles from **Blue** (low Q-value / cold) to **Red** (high Q-value / hot).  
* **Stuck Failsafe:** Automatically detects if the agent is trapped in an unsolvable maze or infinite loop and halts movement safely.

## 📋 Prerequisites

Make sure you have Python 3.x installed, along with the following libraries:

* `numpy`  
* `pygame`

## 🚀 Installation

1. Clone this repository:

```sh
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Install the required dependencies:

```sh
pip install numpy pygame
```

## 🎮 Usage

Run the script from your terminal:

```sh
python maze2.py
```

1. **Set Grid Size:** Enter an integer in the terminal when prompted (e.g., `10` for a $10\times 10$ grid).  
2. **Phase 1 – Draw the Maze:**  
   * **Left-Click (and drag):** Draw walls (dark gray).  
   * **Right-Click (and drag):** Erase walls.  
   * **Start (Green):** Fixed at the top-left corner `(0, 0)`.  
   * **Goal (Red):** Fixed at the bottom-right corner `(N-1, N-1)`.  
   * Press **`ENTER`** when you are finished designing your maze.  
3. **Phase 2 – Training:** The agent will train for 1,500 episodes behind the scenes.  
4. **Phase 3 – Visualization:** Watch the white agent follow the optimal learned path across the color-coded Q-value heatmap. Once it reaches the goal, it pauses for 1 second and replays the run.

## 🧠 How It Works

### Q-Learning Algorithm

The agent maintains a Q-table of shape `(GRID_SIZE, GRID_SIZE, 4)` representing the expected future rewards for taking each of the 4 actions (Up, Down, Left, Right) from any cell. After each step, the Q-value is updated using the Bellman equation:

$$Q(s,a)\leftarrow Q(s,a)+\alpha \left[{r+\gamma \max\limits_{a'}Q(s',a')-Q(s,a)}\right]$$

### Reward Structure

| Event | Reward |
| :---- | :---: |
| Reaching the Goal | `+50` |
| Hitting a Wall or Boundary | `-5` |
| Standard Step (Path) | `-1` |

### Default Hyperparameters

* **Learning Rate ($\alpha$):** `0.2`  
* **Discount Factor ($\gamma$):** `0.95`  
* **Initial Exploration Rate ($\epsilon$):** `1.0`  
* **Epsilon Decay:** `0.995` (minimum `0.01`)  
* **Training Episodes:** `1500` (max `200` steps per episode)

### Heatmap Color Scale

The maximum Q-value of each visited path tile is normalized and mapped to an HSV hue:

* **Blue (Cold):** Lower Q-values (further from the goal or dead ends).  
* **Green / Yellow:** Intermediate Q-values.  
* **Red (Hot):** Higher Q-values (cells leading directly to the goal).

## 🛠️ Customization

You can easily tweak the simulation by modifying the constants at the top of `maze2.py`:

* `CELL_SIZE`: Adjust the pixel size of each grid square (default `60`).  
* `FPS`: Change the speed of the agent's playback animation (default `15`).  
* `EPISODES`: Increase for larger or more complex mazes so the agent has enough time to converge.

&nbsp;