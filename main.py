"""
网络演化博弈仿真框架
- 基于 Q-learning 与费米规则的策略演化
- 支持自定义网络拓扑与收益矩阵
- 状态空间：邻居合作比例 × 自身收益相对水平
"""

import sys
import os
import networkx as nx
import numpy as np
import random
import csv
import matplotlib.pyplot as plt
from array import array

# -------------------- 全局参数 --------------------
R = 1.0
T = 1.5
P = 0.0
S_VAL = 0.0
K_FERMI = 0.1

NUM_C_LEVELS = 5
NUM_A_LEVELS = 5
STATE_SIZE = NUM_C_LEVELS * NUM_A_LEVELS

ALPHA_RL = 0.5
GAMMA = 0.5
INITIAL_EPSILON = 0.01
P_RL = 1.0
TIME_STEPS = 10000  # 精简为 10000 步
PLOT_ENABLED = True

# -------------------- 全局变量 --------------------
positions = []
players = []
G = None
player_id_counter = 0
player_id_to_player = {}
node_neighbors_cache = {}


class Position:
    def __init__(self, position_id, node_id):
        self.position_id = position_id
        self.node_id = node_id
        self.is_empty = True
        self.current_player_id = -1
        self.history_strategy = array('b')
        self.history_payoff = array('f')

    def add_record(self, strategy, payoff):
        self.history_strategy.append(strategy)
        self.history_payoff.append(payoff)

    def set_player(self, player_id):
        self.current_player_id = player_id
        self.is_empty = (player_id == -1)

    def get_all_attributes(self):
        return {
            'position_id': self.position_id,
            'node_id': self.node_id,
            'is_empty': self.is_empty,
            'current_player_id': self.current_player_id,
            'history_strategy': self.history_strategy.tolist(),
            'history_payoff': self.history_payoff.tolist()
        }


class Player:
    def __init__(self, player_id, initial_position, node_id, initial_strategy,
                 alpha_rl=0.5, gamma=0.5, epsilon=0.01):
        self.player_id = player_id
        self.current_position = initial_position
        self.node_id = node_id
        self.s = initial_strategy
        self.p = 0.0
        self.prev_p = 0.0
        self.raw_p = 0.0

        self.num_c_levels = NUM_C_LEVELS
        self.num_a_levels = NUM_A_LEVELS
        self.state_size = STATE_SIZE
        self.q_table = np.zeros((self.state_size, 2))
        self.last_state = None
        self.last_action = None
        self.alpha_rl = alpha_rl
        self.gamma = gamma
        self.epsilon = epsilon

        self.prev_neighbor_coop_ratio = 0.0
        self.a_level = 0

        self.history_strategy = array('b')
        self.history_payoff = array('f')
        self.neighbor_positions = []
        self.neighbor_payoffs = []

    def set_neighbors(self, neighbor_positions):
        self.neighbor_positions = neighbor_positions

    def update_neighbor_payoffs(self):
        self.neighbor_payoffs = []
        for pos in self.neighbor_positions:
            neighbor = player_id_to_player[positions[pos].current_player_id]
            self.neighbor_payoffs.append(neighbor.raw_p)

    def update_payoff(self, payoff):
        self.raw_p = payoff
        self.p = self.raw_p

    def ratio_to_level(self, r):
        if r >= 1.0:
            return self.num_c_levels - 1
        return int(r * self.num_c_levels)

    def update_a_level(self):
        if not self.neighbor_payoffs:
            self.a_level = self.num_a_levels // 2
            return
        avg_neighbor = sum(self.neighbor_payoffs) / len(self.neighbor_payoffs)
        diff = self.raw_p - avg_neighbor
        step = 1.0 / (self.num_a_levels - 1)
        level = int((diff + 0.6) / step)
        self.a_level = max(0, min(self.num_a_levels - 1, level))

    def get_current_state(self):
        c_level = self.ratio_to_level(self.prev_neighbor_coop_ratio)
        return c_level * self.num_a_levels + self.a_level

    def q_choose_action(self, epsilon):
        if random.random() < epsilon:
            return random.choice([0, 1])
        else:
            q_vals = self.q_table[self.last_state]
            if q_vals[0] == q_vals[1]:
                return random.choice([0, 1])
            else:
                return np.argmax(q_vals)

    def fermi_choose_action(self):
        if not self.neighbor_positions:
            return self.s
        neighbor_pos = random.choice(self.neighbor_positions)
        neighbor = player_id_to_player[positions[neighbor_pos].current_player_id]
        diff = self.p - neighbor.p
        x = diff / K_FERMI
        if x > 20:
            prob = 0.0
        elif x < -20:
            prob = 1.0
        else:
            prob = 1.0 / (1.0 + np.exp(x))
        if random.random() < prob:
            return neighbor.s
        else:
            return self.s

    def update_q(self, reward, next_state):
        best_next = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[self.last_state][self.last_action]
        self.q_table[self.last_state][self.last_action] += self.alpha_rl * td_error

    def update_prev_ratio(self, current_coop_ratio):
        self.prev_neighbor_coop_ratio = current_coop_ratio

    def get_all_attributes(self):
        return {
            'player_id': self.player_id,
            'current_position': self.current_position,
            'node_id': self.node_id,
            'strategy': self.s,
            'payoff': self.p,
            'raw_payoff': self.raw_p,
            'prev_p': self.prev_p,
            'last_state': self.last_state,
            'last_action': self.last_action,
            'prev_neighbor_coop_ratio': self.prev_neighbor_coop_ratio,
            'a_level': self.a_level,
            'neighbor_positions': self.neighbor_positions.copy(),
            'neighbor_payoffs': self.neighbor_payoffs.copy(),
            'history_strategy': self.history_strategy.tolist(),
            'history_payoff': self.history_payoff.tolist()
        }


def generate_network(n=1000, m=2):
    G = nx.barabasi_albert_graph(n, m, seed=42)
    mapping = {i: str(i) for i in range(n)}
    G = nx.relabel_nodes(G, mapping)
    print(f"生成 BA 网络，节点数：{G.number_of_nodes()}，边数：{G.number_of_edges()}")
    return G


def set_empty_position(e, quantity):
    nums = np.ones(quantity)
    nums[:int(e * quantity)] = 0
    np.random.shuffle(nums)
    return nums


def initialize_simulation(e=0.0):
    global positions, players, G, player_id_counter, player_id_to_player, node_neighbors_cache

    G = generate_network(n=1000, m=2)
    num_nodes = G.number_of_nodes()

    positions = []
    for i, node in enumerate(G.nodes):
        positions.append(Position(i, node))
        G.add_node(node, position=i)

    node_neighbors_cache = {}
    for node in G.nodes():
        pos = G.nodes[node]['position']
        neighbor_positions = [G.nodes[nb]['position'] for nb in G.neighbors(node)]
        node_neighbors_cache[node] = neighbor_positions

    empty_indices = set_empty_position(e, num_nodes)
    players = []
    player_id_counter = 0
    player_id_to_player = {}

    for i in range(num_nodes):
        if empty_indices[i] == 0:
            positions[i].set_player(-1)
        else:
            initial_strategy = random.choice([0, 1])
            player = Player(player_id_counter, i, list(G.nodes)[i], initial_strategy,
                            alpha_rl=ALPHA_RL, gamma=GAMMA, epsilon=INITIAL_EPSILON)
            players.append(player)
            positions[i].set_player(player_id_counter)
            player_id_to_player[player_id_counter] = player
            player_id_counter += 1

    for player in players:
        cached = node_neighbors_cache.get(player.node_id, [])
        neighbor_positions = [pos for pos in cached if not positions[pos].is_empty]
        player.set_neighbors(neighbor_positions)

    for player in players:
        if player.neighbor_positions:
            coop_count = sum(1 for pos in player.neighbor_positions
                             if player_id_to_player[positions[pos].current_player_id].s == 1)
            current_coop = coop_count / len(player.neighbor_positions)
        else:
            current_coop = 0.0
        player.prev_neighbor_coop_ratio = current_coop
        player.a_level = player.num_a_levels // 2
        player.last_state = player.get_current_state()
        player.last_action = player.s


def get_payoff(my_action, opp_action):
    if my_action == 1 and opp_action == 1:
        return R
    elif my_action == 1 and opp_action == 0:
        return S_VAL
    elif my_action == 0 and opp_action == 1:
        return T
    else:
        return P


def compute_all_payoffs():
    for player in players:
        player.raw_p = 0.0

    for u, v in G.edges():
        pos_u = G.nodes[u]['position']
        pos_v = G.nodes[v]['position']
        if positions[pos_u].is_empty or positions[pos_v].is_empty:
            continue
        pu = player_id_to_player[positions[pos_u].current_player_id]
        pv = player_id_to_player[positions[pos_v].current_player_id]
        payoff_u = get_payoff(pu.s, pv.s)
        payoff_v = get_payoff(pv.s, pu.s)
        pu.raw_p += payoff_u
        pv.raw_p += payoff_v

    for player in players:
        player.update_payoff(player.raw_p)


def calculate_cooperation_rate():
    total = sum(p.s for p in players if not positions[p.current_position].is_empty)
    count = sum(1 for p in players if not positions[p.current_position].is_empty)
    return total / count if count > 0 else 0.0


def save_tracking_data(tracking_data, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = ['time_step', 'player_id', 'current_position', 'node_id', 'strategy', 'payoff', 'raw_payoff',
                      'prev_p', 'last_state', 'last_action', 'prev_neighbor_coop_ratio', 'a_level',
                      'neighbor_positions', 'neighbor_payoffs',
                      'history_strategy', 'history_payoff', 'position_history_strategy', 'position_history_payoff']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for t, players_data in enumerate(tracking_data):
            for pdata in players_data:
                row = pdata.copy()
                row['neighbor_positions'] = str(row['neighbor_positions'])
                row['neighbor_payoffs'] = str(row['neighbor_payoffs'])
                row['history_strategy'] = str(row['history_strategy'])
                row['history_payoff'] = str(row['history_payoff'])
                row['position_history_strategy'] = str(row['position_history_strategy'])
                row['position_history_payoff'] = str(row['position_history_payoff'])
                row['time_step'] = t
                writer.writerow(row)


if __name__ == '__main__':
    print(f"网络演化博弈仿真启动")
    print(f"状态空间: {NUM_C_LEVELS}×{NUM_A_LEVELS}={STATE_SIZE}维")
    print(f"T={T}, p_rl={P_RL}, α_rl={ALPHA_RL}, γ={GAMMA}, K={K_FERMI}")

    os.makedirs("output", exist_ok=True)
    initialize_simulation(e=0.0)

    all_ids = [p.player_id for p in players]
    tracked_ids = random.sample(all_ids, min(7, len(all_ids)))
    print(f"跟踪玩家ID: {tracked_ids}")

    coop_hist = []
    tracking_data = []

    for step in range(TIME_STEPS):
        epsilon = max(0, INITIAL_EPSILON * (1 - step / TIME_STEPS))

        used_q = {}
        for player in players:
            if random.random() < P_RL:
                player.s = player.q_choose_action(epsilon)
                used_q[player.player_id] = True
            else:
                player.s = player.fermi_choose_action()
                used_q[player.player_id] = False

        compute_all_payoffs()

        for player in players:
            player.update_neighbor_payoffs()

        for player in players:
            player.update_a_level()

        current_coop = {}
        for player in players:
            if player.neighbor_positions:
                cnt = sum(1 for pos in player.neighbor_positions
                          if player_id_to_player[positions[pos].current_player_id].s == 1)
                current_coop[player.player_id] = cnt / len(player.neighbor_positions)
            else:
                current_coop[player.player_id] = 0.0

        next_states = {}
        for player in players:
            c_lev = player.ratio_to_level(player.prev_neighbor_coop_ratio)
            next_states[player.player_id] = c_lev * player.num_a_levels + player.a_level

        for player in players:
            if used_q[player.player_id]:
                player.update_q(player.p, next_states[player.player_id])

        for player in players:
            player.prev_p = player.p
            player.update_prev_ratio(current_coop[player.player_id])
            player.last_state = next_states[player.player_id]
            player.last_action = player.s

        for player in players:
            pos = player.current_position
            positions[pos].add_record(player.s, player.p)

        if step < 30:
            step_data = []
            for pid in tracked_ids:
                p = player_id_to_player[pid]
                if p:
                    data = p.get_all_attributes()
                    pos_data = positions[p.current_position].get_all_attributes()
                    data.update({
                        'position_history_strategy': pos_data['history_strategy'],
                        'position_history_payoff': pos_data['history_payoff']
                    })
                    step_data.append(data)
            tracking_data.append(step_data)

        coop = calculate_cooperation_rate()
        coop_hist.append(coop)

        if step % 500 == 0:
            print(f"Step {step}: Cooperation Rate = {coop:.4f}")

    save_tracking_data(tracking_data, "output/tracking.csv")
    with open("output/coop_history.txt", "w") as f:
        f.write(str(coop_hist))

    if PLOT_ENABLED:
        plt.figure(figsize=(10, 6))
        plt.plot(coop_hist, linewidth=1)
        plt.xlabel("Iteration")
        plt.ylabel("Cooperation Rate")
        plt.title("Network Evolutionary Game - Cooperation Rate")
        plt.grid(alpha=0.3)
        plt.savefig("output/cooperation_rate.png", dpi=150)
        plt.show()

    print("仿真完成。")