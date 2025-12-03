import random
from collections import deque, defaultdict

# ---------- FSM (flattened) ----------
S0, S1, S2, S3 = "S0 S1 S2 S3".split()
A = ["a","b","c","d","e","f"]
# delta: s --a--> s'
delta = {
    (S0,"a"): S1,
    (S0,"b"): S2,
    (S1,"c"): S2,
    (S1,"d"): S3,
    (S2,"e"): S3,
    (S2,"a"): S1,
    (S3,"f"): S0,
}
S = sorted({s for (s,_) in delta} | set(delta.values()))
A_enabled = {s: sorted({a for (ss,a) in delta if ss==s}) for s in S}
s0 = S0

# ---------- Recompensa por cobertura de transição ----------
covered = set()
def step(s, a):
    global covered
    if (s,a) not in delta:  # ação inválida
        return s, 0.0
    s2 = delta[(s,a)]
    r = 0.0
    if (s,a) not in covered:
        r = 1.0
        covered.add((s,a))
    return s2, r

# ---------- Q-Learning ----------
Q = defaultdict(lambda: defaultdict(float))
alpha, gamma, eps = 0.5, 0.95, 0.2
episodes, max_steps = 300, 20

for _ in range(episodes):
    s = s0
    for _ in range(max_steps):
        actions = A_enabled.get(s, [])
        if not actions: break
        a = random.choice(actions) if random.random() < eps else max(actions, key=lambda x: Q[s][x])
        s2, r = step(s,a)
        best_next = max([Q[s2][ap] for ap in A_enabled.get(s2, [])] or [0.0])
        Q[s][a] += alpha * (r + gamma*best_next - Q[s][a])
        s = s2

# ---------- Política gulosa aprendida ----------
pi = {s: (max(A_enabled.get(s,[]), key=lambda x: Q[s][x]) if A_enabled.get(s) else None) for s in S}

# ---------- Prefixo mínimo s0->s e casos por transição (All-Transitions) ----------
# BFS em grafo não ponderado sobre estados; arestas rotuladas por ação
adj = {s: [(delta[(s,a)], a) for a in A_enabled.get(s,[])] for s in S}

def shortest_actions_path(src, dst):
    if src == dst: return []
    q = deque([src]); prev = {src: (None, None)}  # estado: (estado_anterior, ação_usada)
    while q:
        u = q.popleft()
        for v, a in adj.get(u, []):
            if v not in prev:
                prev[v] = (u, a)
                if v == dst:
                    # reconstrói ações
                    path_actions = []
                    cur = v
                    while prev[cur][0] is not None:
                        pu, pa = prev[cur]
                        path_actions.append(pa)
                        cur = pu
                    return list(reversed(path_actions))
                q.append(v)
    return None  # não alcançável

test_cases = []  # (transição, sequência_de_ação)
for (s,a), s2 in delta.items():
    prefix = shortest_actions_path(s0, s)
    if prefix is None:
        continue  # transição inalcançável do s0
    case = prefix + [a]
    test_cases.append(((s,a,s2), case))

# ---------- Saída resumida ----------
print("Política gulosa aprendida:")
for s in S:
    print(f"  π({s}) = {pi[s]}")

print("\nCasos mínimos para All-Transitions:")
for (s,a,s2), case in test_cases:
    print(f"  cobre ({s} --{a}--> {s2})  ::  {case}")