import random, math

# ---------------------------------------------
# DEFINIÇÃO DA FST
# ---------------------------------------------
states = ["S0", "S1", "S2", "S3"]

valid_actions = {
    "S0": ["a", "b"],
    "S1": ["c", "d"],
    "S2": ["a", "e"],
    "S3": ["f"],
}

transitions = {
    ("S0", "a"): "S1",
    ("S0", "b"): "S2",
    ("S1", "c"): "S2",
    ("S1", "d"): "S3",
    ("S2", "a"): "S1",
    ("S2", "e"): "S3",
    ("S3", "f"): "S0",
}


# ---------------------------------------------
# FUNÇÃO DE Q-LEARNING PARA ALL-STATES
# ---------------------------------------------
def q_learning_all_states(episodes=5000,
                          alpha=0.1, gamma=0.95,
                          eps_start=1.0, eps_end=0.05):

    # Q(s,a) inicializado com zero
    Q = {(s, a): 0.0 for s in states for a in valid_actions[s]}
    S = set(states)

    for ep in range(episodes):
        state = "S0"
        visited = {state}
        steps  = 0

        # decaimento do epsilon
        eps = eps_end + (eps_start - eps_end) * math.exp(-3 * ep / episodes)

        while steps < 30 and len(visited) < len(S):
            actions = valid_actions[state]

            # política ε-greedy
            if random.random() < eps:
                action = random.choice(actions)
            else:
                qvals = [Q[(state, a)] for a in actions]
                max_q = max(qvals)
                best_actions = [a for a, q in zip(actions, qvals) if q == max_q]
                action = random.choice(best_actions)

            # transição no modelo
            next_state = transitions[(state, action)]

            # recompensa All-States
            R_step = -0.01
            R_new  = 1.0
            R_done = 5.0

            is_new = next_state not in visited
            visited.add(next_state)

            r = (R_new + R_step) if is_new else R_step

            done = (len(visited) == len(S)) or (steps >= 29)
            if done and len(visited) == len(S):
                r += R_done

            # max_a' Q(s', a')
            if not done:
                next_actions = valid_actions[next_state]
                max_next = max(Q[(next_state, a2)] for a2 in next_actions)
            else:
                max_next = 0.0

            # atualização Q-Learning
            Q[(state, action)] += alpha * (r + gamma * max_next - Q[(state, action)])

            state = next_state
            steps += 1

    return Q


# ---------------------------------------------
# EXTRAI A POLÍTICA GREEDY A PARTIR DA Q-TABLE
# ---------------------------------------------
def extract_policy(Q):
    policy = {}
    for s in states:
        acts = valid_actions[s]
        qs = [Q[(s, a)] for a in acts]
        max_q = max(qs)
        best = [a for a, q in zip(acts, qs) if q == max_q]
        policy[s] = random.choice(best)
    return policy


# ---------------------------------------------
# GERA O CASO DE TESTE USANDO A POLÍTICA
# ---------------------------------------------
def generate_test_case(policy):
    s = "S0"
    visited = {s}
    path = []

    while len(visited) < len(states):
        a = policy[s]
        s_next = transitions[(s, a)]
        path.append((s, a, s_next))
        visited.add(s_next)
        s = s_next

    return path


# ---------------------------------------------
# EXECUÇÃO
# ---------------------------------------------
Q = q_learning_all_states()
policy = extract_policy(Q)
test_case = generate_test_case(policy)


# ---------------------------------------------
# PRINTS SOLICITADOS
# ---------------------------------------------
print("\n==============================")
print("Q-TABLE APROXIMADA")
print("==============================")
for (s, a), v in Q.items():
    print(f"Q({s}, {a}) = {v:.3f}")


print("\n==============================")
print("POLÍTICA GREEDY APRENDIDA")
print("==============================")
for s in states:
    print(f"π({s}) = {policy[s]}")


print("\n==============================")
print("CASO DE TESTE GERADO (ALL-STATES)")
print("==============================")
for step, (s, a, s_next) in enumerate(test_case, 1):
    print(f"Passo {step}: Estado {s} --{a}--> {s_next}")