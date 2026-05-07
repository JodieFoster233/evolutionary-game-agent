"""
Network Evolutionary Game - Minimal Demo
独立演示版：基于 Q-learning 的网络合作演化仿真
"""

import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# -------------------- 参数配置 --------------------
R = 1.0
T = 1.5
P = 0.0
S = 0.0
K_FERMI = 0.1
NUM_C = 5
NUM_A = 5
STATE_SIZE = NUM_C * NUM_A
ALPHA = 0.5
GAMMA = 0.5
EPSILON = 0.01
TIME_STEPS = 10000


# -------------------- 智能体类 --------------------
class Agent:
    def __init__(self, agent_id, node_id, strategy):
        self.id = agent_id
        self.node_id = node_id
        self.s = strategy
        self.payoff = 0.0
        self.q_table = np.zeros((STATE_SIZE, 2))
        self.last_state = 0
        self.last_action = strategy
        self.prev_coop_ratio = 0.5
        self.a_level = NUM_A // 2
        self.neighbors = []

    def ratio_to_level(self, r):
        return min(int(r * NUM_C), NUM_C - 1)

    def update_a_level(self, neighbor_payoffs):
        if not neighbor_payoffs:
            self.a_level = NUM_A // 2
            return
        avg = sum(neighbor_payoffs) / len(neighbor_payoffs)
        diff = self.payoff - avg
        step = 1.0 / (NUM_A - 1)
        level = int((diff + 0.6) / step)
        self.a_level = max(0, min(NUM_A - 1, level))

    def get_state(self):
        c = self.ratio_to_level(self.prev_coop_ratio)
        return c * NUM_A + self.a_level

    def choose_action(self, epsilon):
        if random.random() < epsilon:
            return random.choice([0, 1])
        q = self.q_table[self.last_state]
        return 0 if q[0] > q[1] else 1 if q[1] > q[0] else random.choice([0, 1])

    def update_q(self, reward, next_state):
        best = np.max(self.q_table[next_state])
        target = reward + GAMMA * best
        error = target - self.q_table[self.last_state][self.last_action]
        self.q_table[self.last_state][self.last_action] += ALPHA * error


# -------------------- 网络与博弈 --------------------
def create_network(n=100, m=2):
    return nx.barabasi_albert_graph(n, m, seed=42)


def get_payoff(my_action, opp_action):
    if my_action == 1 and opp_action == 1:
        return R
    elif my_action == 1 and opp_action == 0:
        return S
    elif my_action == 0 and opp_action == 1:
        return T
    return P


def run_simulation():
    G = create_network(100, 2)
    node_to_agent = {}
    agents = []

    for i, node in enumerate(G.nodes()):
        strategy = random.choice([0, 1])
        agent = Agent(i, node, strategy)
        agents.append(agent)
        node_to_agent[node] = agent

    for node in G.nodes():
        agent = node_to_agent[node]
        agent.neighbors = [node_to_agent[nb] for nb in G.neighbors(node)]

    for agent in agents:
        if agent.neighbors:
            coop = sum(1 for nb in agent.neighbors if nb.s == 1) / len(agent.neighbors)
            agent.prev_coop_ratio = coop
        agent.last_state = agent.get_state()

    coop_history = []

    for step in range(TIME_STEPS):
        eps = max(0, EPSILON * (1 - step / TIME_STEPS))

        for agent in agents:
            agent.s = agent.choose_action(eps)

        for agent in agents:
            agent.payoff = 0.0

        for u, v in G.edges():
            au = node_to_agent[u]
            av = node_to_agent[v]
            au.payoff += get_payoff(au.s, av.s)
            av.payoff += get_payoff(av.s, au.s)

        for agent in agents:
            neighbor_payoffs = [nb.payoff for nb in agent.neighbors]
            agent.update_a_level(neighbor_payoffs)

        for agent in agents:
            if agent.neighbors:
                ratio = sum(1 for nb in agent.neighbors if nb.s == 1) / len(agent.neighbors)
                agent.prev_coop_ratio = ratio
            next_state = agent.get_state()
            agent.update_q(agent.payoff, next_state)
            agent.last_state = next_state
            agent.last_action = agent.s

        total_coop = sum(a.s for a in agents)
        coop_rate = total_coop / len(agents)
        coop_history.append(coop_rate)

        if step % 500 == 0:
            print(f"Step {step}: Cooperation Rate = {coop_rate:.4f}")

    return coop_history


# -------------------- 可视化 --------------------
def plot_results(coop_history):
    plt.figure(figsize=(10, 6))
    plt.plot(coop_history, linewidth=1, color='#2E86AB')
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Cooperation Rate", fontsize=12)
    plt.title("Network Evolutionary Game - Cooperation Rate Convergence", fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("cooperation_rate.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: cooperation_rate.png")


# -------------------- 主程序 --------------------
if __name__ == '__main__':
    print("=" * 50)
    print("Network Evolutionary Game Demo")
    print(f"Network: BA scale-free, 100 nodes")
    print(f"State space: {NUM_C}x{NUM_A}={STATE_SIZE}")
    print(f"T={T}, R={R}, P={P}, S={S}")
    print(f"Steps: {TIME_STEPS}")
    print("=" * 50)

    coop_history = run_simulation()
    plot_results(coop_history)

    print(f"\nFinal cooperation rate: {coop_history[-1]:.4f}")
    print("Simulation complete.")
