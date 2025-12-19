import networkx as nx
import numpy as np
import random
from collections import defaultdict
import community as community_louvain
from networkx.generators.community import LFR_benchmark_graph

# ======================================================
# 1. 网络创建（严格对齐 社会计算2.0.py）
# ======================================================

def create_lfr_network(
    n,
    tau1=3,
    tau2=1.5,
    mu=0.1,
    average_degree=10,
    seed=10
):
    """
    使用 LFR 基准模型创建具有社区结构的加权接触网络
    """
    G = LFR_benchmark_graph(
        n=n,
        tau1=tau1,
        tau2=tau2,
        mu=mu,
        average_degree=average_degree,
        min_community=30,
        seed=seed
    )

    # LFR 默认节点是 frozenset，必须转为 int
    G = nx.convert_node_labels_to_integers(G)

    # Louvain 初始社区划分
    partition = community_louvain.best_partition(G)
    nx.set_node_attributes(G, partition, 'community')

    # 边权：接触频率
    for u, v in G.edges():
        G[u][v]['weight'] = random.uniform(0.5, 2.0)

    print(f"网络创建完成: N={n}, 社区数={len(set(partition.values()))}")
    return G


# ======================================================
# 2. SIR 传播模型
# ======================================================

def run_sir_step(G, state, beta=0.3, gamma=0.1):
    new_state = state.copy()

    # S -> I
    for u in G.nodes():
        if state[u] == 'S':
            for v in G.neighbors(u):
                if state[v] == 'I':
                    w = G[u][v].get('weight', 1.0)
                    p = 1 - (1 - beta * w)
                    if random.random() < p:
                        new_state[u] = 'I'
                        break

    # I -> R
    for u in G.nodes():
        if state[u] == 'I' and random.random() < gamma:
            new_state[u] = 'R'

    return new_state


def run_sir_simulation(G, initial_infected_count, steps=20):
    nodes = list(G.nodes())
    state = {v: 'S' for v in nodes}

    infected = random.sample(nodes, initial_infected_count)
    for v in infected:
        state[v] = 'I'

    history_I = []

    for _ in range(steps):
        state = run_sir_step(G, state)
        I_count = sum(1 for s in state.values() if s == 'I')
        history_I.append(I_count)
        if I_count == 0:
            break

    return state, history_I


# ======================================================
# 3. 社区风险 Rc（论文公式）
# ======================================================

def calculate_rc(G, community_nodes, infected_nodes, alpha=0.5, gamma=0.5):
    if len(community_nodes) == 0:
        return 0.0

    # 感染比例
    infected_in_c = len(infected_nodes & community_nodes)
    P_inf = infected_in_c / len(community_nodes)

    # 对外连接强度
    N_ext = 0.0
    for u in community_nodes:
        for v in G.neighbors(u):
            if v not in community_nodes:
                N_ext += G[u][v].get('weight', 1.0)

    N_ext_norm = N_ext / len(community_nodes)
    return alpha * P_inf + gamma * N_ext_norm


# ======================================================
# 4. RACD 社区发现（Louvain + 风险感知）
# ======================================================

def racd_community_detection(G, infected_nodes, alpha=0.5, gamma=0.5):
    partition = community_louvain.best_partition(G)

    communities = defaultdict(set)
    for node, cid in partition.items():
        communities[cid].add(node)

    infected_set = set(infected_nodes)

    community_risks = {
        cid: calculate_rc(G, nodes, infected_set, alpha, gamma)
        for cid, nodes in communities.items()
    }

    return partition, community_risks


# ======================================================
# 5. 资源分配策略（UA / LA / RACD）
# ======================================================

def allocate_resources(partition, community_risks, total_resources, strategy):
    communities = defaultdict(list)
    for node, cid in partition.items():
        communities[cid].append(node)

    allocation = defaultdict(float)

    if strategy == 'UA':
        share = total_resources / len(communities)
        for cid in communities:
            allocation[cid] = share

    elif strategy == 'LA':
        total_size = sum(len(nodes) for nodes in communities.values())
        for cid, nodes in communities.items():
            allocation[cid] = total_resources * len(nodes) / total_size

    elif strategy == 'RACD':
        weights = {
            cid: community_risks[cid] * len(communities[cid])
            for cid in communities
        }
        Z = sum(weights.values())
        for cid in communities:
            allocation[cid] = total_resources * weights[cid] / Z if Z > 0 else 0

    return allocation


# ======================================================
# 6. 干预模拟
# ======================================================

def apply_intervention(G, state, allocation, partition, effectiveness=0.5):
    new_state = state.copy()
    max_res = max(allocation.values()) if allocation else 1

    for u in G.nodes():
        if new_state[u] == 'I':
            cid = partition[u]
            prob = effectiveness * (allocation[cid] / max_res)
            if random.random() < prob:
                new_state[u] = 'R'

    return new_state


# ======================================================
# 7. 实验主程序（生成表 5.1 / 5.2）
# ======================================================

def run_experiment(num_trials=30):
    N = 1000
    initial_infected = 50
    total_resources = 100
    pre_steps = 10
    interv_steps = 10

    results = defaultdict(list)

    for _ in range(num_trials):
        G = create_lfr_network(N)

        pre_state, _ = run_sir_simulation(G, initial_infected, pre_steps)
        infected_nodes = [v for v, s in pre_state.items() if s == 'I']

        # 无干预基线
        _, baseline_I = run_sir_simulation(G.copy(), initial_infected, pre_steps + interv_steps)
        baseline_sum = sum(baseline_I[pre_steps:])

        for strategy in ['UA', 'LA', 'RACD']:
            if strategy == 'RACD':
                partition, risks = racd_community_detection(G, infected_nodes)
            else:
                partition = community_louvain.best_partition(G)
                risks = defaultdict(float)

            allocation = allocate_resources(partition, risks, total_resources, strategy)

            state = pre_state.copy()
            interv_sum = 0

            for _ in range(interv_steps):
                state = apply_intervention(G, state, allocation, partition)
                state = run_sir_step(G, state)
                interv_sum += sum(1 for s in state.values() if s == 'I')

            RE = (baseline_sum - interv_sum) / total_resources
            results[strategy].append(RE)

    print("\n===== 实验结果（用于论文表 5.1）=====")
    for k in results:
        print(f"{k}: RE_mean={np.mean(results[k]):.4f}, RE_std={np.std(results[k]):.4f}")

    return results


# ======================================================
# 8. 运行实验
# ======================================================

if __name__ == "__main__":
    run_experiment(num_trials=0) 
