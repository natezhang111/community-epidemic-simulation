import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import rcParams
import community as community_louvain

# =====================================================
# 0. 全局设置
# =====================================================
rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False

N = 1000
TOTAL_R = 1000
STEPS = 50


# =====================================================
# 1. 稳定版 LFR 网络生成
# =====================================================
def create_lfr_network(
    n,
    tau1=3,
    tau2=1.5,
    mu=0.1,
    average_degree=10,
    min_community=30,
    max_retry=20
):
    for _ in range(max_retry):
        try:
            G = nx.LFR_benchmark_graph(
                n=n,
                tau1=tau1,
                tau2=tau2,
                mu=mu,
                average_degree=average_degree,
                min_community=min_community,
                seed=random.randint(0, 10**9)
            )
            G = nx.convert_node_labels_to_integers(G)
            for u, v in G.edges():
                G[u][v]["weight"] = random.randint(1, 5)
            return G
        except nx.ExceededMaxIterations:
            continue
    raise RuntimeError("LFR 网络生成失败")


# =====================================================
# 2. SIR（记录感染曲线）
# =====================================================
def run_sir_with_history(G, beta=0.03, gamma=0.01, init_ratio=0.02, steps=STEPS):
    state = {v: "S" for v in G.nodes()}
    infected = random.sample(list(G.nodes()), int(len(G) * init_ratio))
    for v in infected:
        state[v] = "I"

    history = []

    for _ in range(steps):
        history.append(sum(1 for v in state if state[v] == "I"))
        new_state = state.copy()

        for v in G.nodes():
            if state[v] == "I":
                for u in G.neighbors(v):
                    if state[u] == "S" and random.random() < beta:
                        new_state[u] = "I"
                if random.random() < gamma:
                    new_state[v] = "R"

        state = new_state

    return history


# =====================================================
# 3. 社区风险计算
# =====================================================
def compute_community_risk(G, partition, sir_state, alpha=0.5):
    communities = {}
    for node, c in partition.items():
        communities.setdefault(c, []).append(node)

    risks = {}
    for c, nodes in communities.items():
        infected_ratio = sum(1 for v in nodes if sir_state[v] == "I") / len(nodes)

        external = 0
        for v in nodes:
            for u in G.neighbors(v):
                if u not in nodes:
                    external += G[v][u].get("weight", 1)

        risks[c] = alpha * infected_ratio + (1 - alpha) * external

    return risks, communities


# =====================================================
# 4. RACD 社区发现
# =====================================================
def racd_community_detection(G, sir_state):
    base = community_louvain.best_partition(G, weight="weight")
    risks, _ = compute_community_risk(G, base, sir_state)

    order = sorted(risks.items(), key=lambda x: x[1], reverse=True)
    remap = {c: i for i, (c, _) in enumerate(order)}

    return {node: remap[c] for node, c in base.items()}


# =====================================================
# 5. 资源分配（RACD）
# =====================================================
def allocate_resources(total_R, communities, risks):
    weights = {c: risks[c] * len(nodes) for c, nodes in communities.items()}
    Z = sum(weights.values())
    return {c: total_R * weights[c] / Z for c in communities}


# =====================================================
# 6. 干预版 SIR
# =====================================================
def run_sir_with_intervention(
    G, allocation, partition,
    beta=0.03, gamma=0.01, init_ratio=0.02, steps=STEPS
):
    state = {v: "S" for v in G.nodes()}
    infected = random.sample(list(G.nodes()), int(len(G) * init_ratio))
    for v in infected:
        state[v] = "I"

    history = []

    for _ in range(steps):
        history.append(sum(1 for v in state if state[v] == "I"))
        new_state = state.copy()

        # 干预：资源促进恢复
        for v, c in partition.items():
            if state[v] == "I":
                if random.random() < min(1.0, allocation[c] / 500):
                    new_state[v] = "R"

        # 传播
        for v in G.nodes():
            if state[v] == "I":
                for u in G.neighbors(v):
                    if new_state[u] == "S" and random.random() < beta:
                        new_state[u] = "I"
                if random.random() < gamma:
                    new_state[v] = "R"

        state = new_state

    return history


# =====================================================
# 7. 单次 ΔT
# =====================================================
def run_once_delta_T():
    G = create_lfr_network(N)

    baseline = run_sir_with_history(G)

    sir_state = {i: "I" for i in range(N)}  # 仅用于风险计算占位
    racd_part = racd_community_detection(G, sir_state)
    risks, comms = compute_community_risk(G, racd_part, sir_state)

    allocation = allocate_resources(TOTAL_R, comms, risks)

    intervention = run_sir_with_intervention(G, allocation, racd_part)

    return np.argmax(baseline) - np.argmax(intervention)


# =====================================================
# 8. 50 次统计
# =====================================================
def run_delta_T_experiments(num_trials=50):
    delta_T_list = []
    for i in range(num_trials):
        dt = run_once_delta_T()
        delta_T_list.append(dt)
        print(f"Trial {i+1}/{num_trials}: ΔT = {dt}")
    return delta_T_list


# =====================================================
# 9. 分析与绘图
# =====================================================
def analyze_and_plot(delta_T_list):
    mean_T = np.mean(delta_T_list)
    std_T = np.std(delta_T_list)

    print("\n===== ΔT 统计结果 =====")
    print(f"平均值 = {mean_T:.2f}")
    print(f"标准差 = {std_T:.2f}")

    # 分布图
    plt.figure(figsize=(7, 5))
    plt.hist(delta_T_list, bins=range(min(delta_T_list), max(delta_T_list)+2),
             edgecolor="black", color="red")
    plt.xlabel("感染峰值提前量 ΔT（时间步）")
    plt.ylabel("出现频次")
    plt.title("RACD 模型疫情响应时间 ΔT 分布（50 次实验）")
    plt.tight_layout()
    plt.savefig("图5-3_ΔT分布.png", dpi=300)
    plt.show()

    # 均值 ± 标准差
    plt.figure(figsize=(5, 5))
    plt.bar(["RACD"], [mean_T], yerr=[std_T], capsize=8, color="red")
    plt.ylabel("平均疫情响应时间 ΔT（时间步）")
    plt.title("RACD 模型疫情响应时间统计结果")
    plt.tight_layout()
    plt.savefig("图5-4_ΔT均值.png", dpi=300)
    plt.show()


# =====================================================
# 10. 主入口
# =====================================================
if __name__ == "__main__":
    delta_T_results = run_delta_T_experiments(50)
    analyze_and_plot(delta_T_results)
