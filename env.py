import numpy as np
import gymnasium as gym 
from gymnasium import spaces

#training enviorment for agents 
# Infection is modeled as a simple probability per shared-room contact.

class CampusEnv(gym.Env):
    def __init__(self, grid_size=5, n_agents=20, initial_infected=2, infection_prob=0.2):
        super().__init__()
        self.grid_size = grid_size
        self.n_agents = n_agents
        self.initial_infected = initial_infected
        self.infection_prob = infection_prob

        #Action=0 do nothing, 1..N = close room (row, col)
        self.n_rooms = grid_size * grid_size
        self.action_space = spaces.Discrete(self.n_rooms +1)
        self.observation_space = spaces.Box(low=0,
                                            high=n_agents, shape=(grid_size, grid_size), dtype=np.int32)

    #place agents and infections
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        #random placement of agents and infections
        self.agents_positions = self.np_random.integers(0, self.grid_size, size=(self.n_agents, 2))

        self.infected = np.zeros(self.n_agents, dtype=np.int32)
        self.infected[:self.initial_infected] = 1
        #clouser mask: 1 if room is closed, 0 otherwise
        self.closed = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        return self._get_obs(), {}
    
    def _get_obs(self):
        #retun a grid where each cell contains the number of agents in the room
        occupancy  = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        for r, c in self.agents_positions:
            occupancy[r, c] += 1
        return np.stack([occupancy, self.closed])
    
    #move agents 
    def step(self, action):
     if action == 0:
        pass
     else:
        room_indx = action - 1
        r, c = divmod(room_indx, self.grid_size)
        self.closed[r, c] = 1

        #move agents 
     moves = self.np_random.integers(-1, 2, size=(self.n_agents, 2))
     proposed= np.clip(self.agents_positions + moves, 0, self.grid_size - 1)

     #if proposed move is closed agent stays put
     for i in range(self.n_agents):
        r, c = proposed[i]
        if self.closed[r, c] == 0:
            self.agents_positions[i] = proposed[i]
    
     #spread infection
     self._spread_infection()

     #rewards = penelize infection and closuer
     n_infeceted = self.infected.sum()
     n_closed = self.closed.sum()
     reward = -float(n_infeceted) - n_closed

     terminated = bool(self.infected.all())
     truncated = False
     info = {"infected_count": n_infeceted, "closed_rooms": n_closed,}

     return self._get_obs(), reward, terminated, truncated, info

    def _spread_infection(self):
        #each room, infected agents try to infect healthy roomate
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                #find agents in this room
                in_room = np.where((self.agents_positions[:, 0] == r) & (self.agents_positions[:, 1] == c))[0]
                if len(in_room) < 2:
                    continue
                infected_in_room = [i for i in in_room if self.infected[i] == 1]
                healthy_in_room = [i for i in in_room if self.infected[i] == 0]
                
                for _ in infected_in_room:
                    for h in healthy_in_room:
                        if self.np_random.random() < self.infection_prob:
                            self.infected[h] = 1
            
