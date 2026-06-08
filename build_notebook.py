"""Generator for the IROPS Crew Recovery GRL Colab notebook.

Running this script produces `IROPS_Crew_Recovery_GRL.ipynb`.
Each entry in CELLS is one notebook cell: ("markdown"|"code", source).
"""
import json
import sys

CELLS = []


def md(src):
    CELLS.append(("markdown", src))


def code(src):
    CELLS.append(("code", src))


# ----------------------------------------------------------------------------
md(r"""# Graph Reinforcement Learning for IROPS Crew Recovery
### Veriprajna — research prototype

**IROPS** (Irregular Operations) happen when weather, mechanical issues or
crew sickness break an airline's planned schedule. *Crew Recovery* is the task
of re-assigning crews to flights so the day of operations can continue while
respecting hard rules (qualification, minimum rest, max duty time) and
minimising cost (cancellations, deadheads, delays).

This notebook models the problem as a **graph** and learns a recovery policy
with **Reinforcement Learning**:

- **Graph** — nodes are flights and crews; edges encode feasibility
  (which crew *could* fly which leg) and flight connections.
- **Agent** — a Graph Neural Network (GNN) encoder + an Actor-Critic head,
  trained with **PPO**.
- **Decision process** — flights are processed in departure order; at each step
  the agent assigns a crew to the current open flight (or cancels it).
- **Reward** — `+cover` for a covered flight, penalties for deadheads, delay
  and cancellation.

Everything is self-contained and runs on a free Colab CPU/GPU. We only use
`torch`, `numpy`, `matplotlib`, `networkx` (all pre-installed on Colab), so a
GNN message-passing layer is implemented by hand — no PyTorch-Geometric
install needed.""")

# ----------------------------------------------------------------------------
md(r"""## Cell 1 — Setup & imports
Sets seeds for reproducibility and picks the compute device.""")

code(r"""# If running outside Colab and torch is missing, uncomment:
# !pip install torch numpy matplotlib networkx

import os, math, random, time
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import networkx as nx

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| Device:", DEVICE)""")

# ----------------------------------------------------------------------------
md(r"""## Cell 2 — Configuration
All knobs in one place. Start small; scale `num_flights`, `num_crews` and
`episodes` once it trains.""")

code(r"""@dataclass
class Config:
    # --- scenario size ---
    num_airports: int = 5
    num_flights: int = 24
    num_crews: int = 10
    num_qual_types: int = 2          # e.g. narrow-body vs wide-body
    horizon_min: int = 18 * 60       # operating day length (minutes)

    # --- operational rules ---
    min_rest_min: int = 45           # rest required between two duties
    max_duty_min: int = 600          # max accumulated duty per crew (10h)

    # --- disruption ---
    frac_delayed: float = 0.25       # fraction of flights delayed
    num_unavailable_crew: int = 2    # crews knocked out by the disruption

    # --- reward shaping ---
    cover_reward: float = 2.0
    cancel_penalty: float = 12.0
    deadhead_penalty: float = 3.0    # crew not at the departure airport
    delay_penalty_per_min: float = 0.02

    # --- model ---
    hidden_dim: int = 64
    gnn_layers: int = 2

    # --- PPO ---
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # --- training loop ---
    episodes: int = 400
    update_every: int = 8            # episodes collected per PPO update

CFG = Config()
print(CFG)""")

# ----------------------------------------------------------------------------
md(r"""## Cell 3 — Synthetic IROPS scenario generator
We create a day of flights and a crew roster, then **inject a disruption**
(delays + a couple of crews going unavailable). The recovery problem is to
cover the resulting day as well as possible.""")

code(r"""@dataclass
class Flight:
    fid: int
    origin: int
    dest: int
    dep: int          # minutes from start of day
    arr: int
    qual: int         # required qualification
    delayed: bool = False

@dataclass
class Crew:
    cid: int
    base: int
    qual: int
    avail_from: int   # earliest minute the crew can start (disruption pushes this up)

@dataclass
class Scenario:
    flights: List[Flight]
    crews: List[Crew]

def generate_scenario(cfg: Config, rng: np.random.Generator) -> Scenario:
    A = cfg.num_airports
    flights = []
    for f in range(cfg.num_flights):
        o = int(rng.integers(A))
        d = int(rng.integers(A))
        while d == o:
            d = int(rng.integers(A))
        dur = int(rng.integers(60, 180))
        dep = int(rng.integers(0, max(1, cfg.horizon_min - dur - 60)))
        flights.append(Flight(f, o, d, dep, dep + dur, int(rng.integers(cfg.num_qual_types))))

    # --- inject disruption: delay a subset of flights ---
    n_delay = int(cfg.frac_delayed * cfg.num_flights)
    for fi in rng.choice(cfg.num_flights, size=n_delay, replace=False):
        fl = flights[fi]
        shift = int(rng.integers(60, 180))
        fl.dep += shift
        fl.arr += shift
        fl.delayed = True

    flights.sort(key=lambda x: x.dep)          # process in departure order
    for new_id, fl in enumerate(flights):
        fl.fid = new_id

    crews = []
    for c in range(cfg.num_crews):
        base = int(rng.integers(A))
        crews.append(Crew(c, base, int(rng.integers(cfg.num_qual_types)), 0))

    # --- disruption: some crews become unavailable until late in the day ---
    for ci in rng.choice(cfg.num_crews, size=cfg.num_unavailable_crew, replace=False):
        crews[ci].avail_from = int(rng.integers(cfg.horizon_min // 2, cfg.horizon_min))

    return Scenario(flights, crews)

# quick look
_demo = generate_scenario(CFG, np.random.default_rng(0))
print("Flights (first 5):")
for fl in _demo.flights[:5]:
    print(f"  F{fl.fid}: {fl.origin}->{fl.dest} dep={fl.dep} arr={fl.arr} q{fl.qual} delayed={fl.delayed}")
print("Crews (first 5):")
for cr in _demo.crews[:5]:
    print(f"  C{cr.cid}: base={cr.base} q{cr.qual} avail_from={cr.avail_from}")""")

# ----------------------------------------------------------------------------
md(r"""## Cell 4 — Static graph topology
The GNN runs on a fixed graph per scenario. Topology is **static** (built once
at reset); the dynamic state (crew positions, which flight is "current") is fed
as **node features** each step.

Nodes = `num_flights` flight nodes followed by `num_crews` crew nodes.
Edges:
- **crew ↔ flight** when the crew's qualification matches the leg (capability).
- **flight → flight** when one leg can connect to the next (dest==origin and
  enough time including rest).

We return a symmetric, self-looped, normalised adjacency for GCN aggregation.""")

code(r"""def build_adjacency(scn: Scenario, cfg: Config) -> torch.Tensor:
    F_ = cfg.num_flights
    C_ = cfg.num_crews
    N = F_ + C_
    A = np.zeros((N, N), dtype=np.float32)

    # flight -> flight connections
    for i, fi in enumerate(scn.flights):
        for j, fj in enumerate(scn.flights):
            if i == j:
                continue
            if fi.dest == fj.origin and fi.arr + cfg.min_rest_min <= fj.dep:
                A[i, j] = 1.0

    # crew <-> flight capability (qualification match)
    for ci, cr in enumerate(scn.crews):
        cnode = F_ + ci
        for fi, fl in enumerate(scn.flights):
            if cr.qual == fl.qual:
                A[cnode, fi] = 1.0
                A[fi, cnode] = 1.0

    # symmetric normalisation with self-loops:  D^-1/2 (A+I) D^-1/2
    A = A + np.eye(N, dtype=np.float32)
    deg = A.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    A = (A * dinv[:, None]) * dinv[None, :]
    return torch.tensor(A, dtype=torch.float32)

print("Adjacency shape:", build_adjacency(_demo, CFG).shape)""")

# ----------------------------------------------------------------------------
md(r"""## Cell 5 — The Crew-Recovery environment
A Gym-style environment. Flights are handled in departure order. At each step
the agent picks an action in `[0 .. num_crews]`:

- `0 .. num_crews-1` → assign that crew to the **current** flight,
- `num_crews` → **cancel** the current flight.

Infeasible crew actions are masked. After assigning, the crew's location,
availability (arrival + rest) and accumulated duty are updated.""")

code(r"""class CrewRecoveryEnv:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.A = cfg.num_airports
        self.F = cfg.num_flights
        self.C = cfg.num_crews
        self.cancel_action = self.C            # last action index
        self.n_actions = self.C + 1

    # ---- episode lifecycle ----
    def reset(self, scn: Optional[Scenario] = None, rng=None):
        rng = rng or np.random.default_rng()
        self.scn = scn or generate_scenario(self.cfg, rng)
        self.adj = build_adjacency(self.scn, self.cfg).to(DEVICE)
        # dynamic crew state
        self.crew_loc = np.array([c.base for c in self.scn.crews])
        self.crew_avail = np.array([c.avail_from for c in self.scn.crews], dtype=np.float32)
        self.crew_duty = np.zeros(self.C, dtype=np.float32)
        self.cur = 0                            # index of current flight
        self.assignment = [-1] * self.F         # crew id per flight, -1 = cancelled
        self.done = False
        return self._obs()

    # ---- feasibility of each crew for the current flight ----
    def _feasible_mask(self):
        fl = self.scn.flights[self.cur]
        dur = fl.arr - fl.dep
        mask = np.zeros(self.n_actions, dtype=bool)
        for ci in range(self.C):
            cr = self.scn.crews[ci]
            if cr.qual != fl.qual:
                continue
            if self.crew_avail[ci] > fl.dep:                 # not rested / not available yet
                continue
            if self.crew_duty[ci] + dur > self.cfg.max_duty_min:
                continue
            mask[ci] = True
        mask[self.cancel_action] = True                      # cancelling is always allowed
        return mask

    # ---- node feature tensors (dynamic) ----
    def _obs(self):
        cfg = self.cfg
        H = float(cfg.horizon_min)
        # flight features: [dep, arr, origin_onehot, dest_onehot, qual_onehot, is_current, covered]
        ffeat = []
        for i, fl in enumerate(self.scn.flights):
            row = [fl.dep / H, fl.arr / H]
            row += list(np.eye(self.A)[fl.origin])
            row += list(np.eye(self.A)[fl.dest])
            row += list(np.eye(cfg.num_qual_types)[fl.qual])
            row += [1.0 if i == self.cur else 0.0,
                    1.0 if self.assignment[i] != -1 else 0.0]
            ffeat.append(row)
        # crew features: [loc_onehot, qual_onehot, avail_norm, duty_norm, feasible_now]
        mask = self._feasible_mask()
        cfeat = []
        for ci, cr in enumerate(self.scn.crews):
            row = list(np.eye(self.A)[int(self.crew_loc[ci])])
            row += list(np.eye(cfg.num_qual_types)[cr.qual])
            row += [self.crew_avail[ci] / H,
                    self.crew_duty[ci] / cfg.max_duty_min,
                    1.0 if mask[ci] else 0.0]
            cfeat.append(row)
        obs = {
            "flight": torch.tensor(ffeat, dtype=torch.float32, device=DEVICE),
            "crew": torch.tensor(cfeat, dtype=torch.float32, device=DEVICE),
            "adj": self.adj,
            "cur": self.cur,
            "mask": torch.tensor(mask, dtype=torch.bool, device=DEVICE),
        }
        return obs

    @property
    def flight_feat_dim(self):
        return 2 + 2 * self.A + self.cfg.num_qual_types + 2

    @property
    def crew_feat_dim(self):
        return self.A + self.cfg.num_qual_types + 3

    # ---- transition ----
    def step(self, action: int):
        assert not self.done
        fl = self.scn.flights[self.cur]
        dur = fl.arr - fl.dep
        reward = 0.0

        if action == self.cancel_action:
            reward -= self.cfg.cancel_penalty
            self.assignment[self.cur] = -1
        else:
            ci = action
            # deadhead penalty if crew is not already at the departure airport
            if self.crew_loc[ci] != fl.origin:
                reward -= self.cfg.deadhead_penalty
            reward += self.cfg.cover_reward
            if fl.delayed:
                reward -= self.cfg.delay_penalty_per_min * (dur * 0.1)
            # update crew dynamic state
            self.crew_loc[ci] = fl.dest
            self.crew_avail[ci] = fl.arr + self.cfg.min_rest_min
            self.crew_duty[ci] += dur
            self.assignment[self.cur] = ci

        self.cur += 1
        if self.cur >= self.F:
            self.done = True
        obs = None if self.done else self._obs()
        info = {"flight": fl.fid, "action": action}
        return obs, reward, self.done, info

    # ---- summary metrics for an episode ----
    def summary(self):
        covered = sum(1 for a in self.assignment if a != -1)
        cancelled = self.F - covered
        return {"covered": covered, "cancelled": cancelled,
                "coverage": covered / self.F}

print("Env feat dims -> flight:", CrewRecoveryEnv(CFG).flight_feat_dim,
      "crew:", CrewRecoveryEnv(CFG).crew_feat_dim)""")

# ----------------------------------------------------------------------------
md(r"""## Cell 6 — GNN Actor-Critic
A hand-written GCN layer aggregates over the normalised adjacency. Flight and
crew nodes have different feature sizes, so each is projected to `hidden_dim`
before message passing.

- **Actor** scores each crew by combining the *current flight* embedding with
  each *crew* embedding, plus a separate **cancel** logit. Infeasible actions
  are masked to `-inf`.
- **Critic** estimates the state value from a global mean-pooled embedding.""")

code(r"""class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, h, adj):
        return self.lin(adj @ h)             # aggregate then transform


class GraphActorCritic(nn.Module):
    def __init__(self, cfg: Config, fdim: int, cdim: int, n_crews: int):
        super().__init__()
        H = cfg.hidden_dim
        self.n_crews = n_crews
        self.flight_in = nn.Linear(fdim, H)
        self.crew_in = nn.Linear(cdim, H)
        self.gcn = nn.ModuleList([GCNLayer(H, H) for _ in range(cfg.gnn_layers)])

        self.crew_scorer = nn.Sequential(
            nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1))
        self.cancel_head = nn.Sequential(
            nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1))
        self.critic = nn.Sequential(
            nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))

    def encode(self, obs):
        hf = self.flight_in(obs["flight"])           # [F, H]
        hc = self.crew_in(obs["crew"])               # [C, H]
        h = torch.cat([hf, hc], dim=0)               # [N, H]
        for layer in self.gcn:
            h = F.relu(layer(h, obs["adj"]))
        F_ = hf.shape[0]
        return h, F_

    def forward(self, obs):
        h, F_ = self.encode(obs)
        cur_emb = h[obs["cur"]]                       # [H] current flight
        crew_emb = h[F_:]                             # [C, H]
        glob = h.mean(dim=0)                          # [H]

        pair = torch.cat([cur_emb.unsqueeze(0).expand(self.n_crews, -1), crew_emb], dim=-1)
        crew_logits = self.crew_scorer(pair).squeeze(-1)        # [C]
        cancel_logit = self.cancel_head(torch.cat([cur_emb, glob])).squeeze(-1)  # scalar
        logits = torch.cat([crew_logits, cancel_logit.unsqueeze(0)], dim=0)      # [C+1]

        logits = logits.masked_fill(~obs["mask"], -1e9)
        value = self.critic(glob).squeeze(-1)
        return logits, value

# sanity check on shapes
_env = CrewRecoveryEnv(CFG)
_o = _env.reset(rng=np.random.default_rng(1))
_net = GraphActorCritic(CFG, _env.flight_feat_dim, _env.crew_feat_dim, _env.C).to(DEVICE)
_lg, _v = _net(_o)
print("logits:", _lg.shape, "value:", _v.shape)""")

# ----------------------------------------------------------------------------
md(r"""## Cell 7 — PPO agent
Standard PPO with Generalised Advantage Estimation (GAE). The rollout buffer
stores observations, actions, log-probs, values and rewards; the update does
clipped policy-gradient + value regression + an entropy bonus.""")

code(r"""class PPO:
    def __init__(self, net: GraphActorCritic, cfg: Config):
        self.net = net
        self.cfg = cfg
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def act(self, obs):
        logits, value = self.net(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action), value

    def evaluate(self, obs, action):
        logits, value = self.net(obs)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy(), value

    def compute_gae(self, rewards, values, dones):
        cfg = self.cfg
        adv = torch.zeros(len(rewards), device=DEVICE)
        last = 0.0
        for t in reversed(range(len(rewards))):
            next_v = 0.0 if (t == len(rewards) - 1 or dones[t]) else values[t + 1]
            delta = rewards[t] + cfg.gamma * next_v - values[t]
            last = delta + cfg.gamma * cfg.gae_lambda * (0.0 if dones[t] else last)
            adv[t] = last
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv, returns

    def update(self, buffer):
        cfg = self.cfg
        obs_list = buffer["obs"]
        actions = torch.tensor(buffer["actions"], device=DEVICE)
        old_logp = torch.stack(buffer["logp"]).detach()
        values = torch.stack(buffer["values"]).detach().squeeze(-1)
        rewards = torch.tensor(buffer["rewards"], device=DEVICE, dtype=torch.float32)
        dones = buffer["dones"]

        adv, returns = self.compute_gae(rewards, values, dones)

        for _ in range(cfg.ppo_epochs):
            new_logp, ent, new_val = [], [], []
            for i, obs in enumerate(obs_list):
                lp, e, v = self.evaluate(obs, actions[i])
                new_logp.append(lp); ent.append(e); new_val.append(v)
            new_logp = torch.stack(new_logp)
            ent = torch.stack(ent).mean()
            new_val = torch.stack(new_val).squeeze(-1)

            ratio = torch.exp(new_logp - old_logp)
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
            policy_loss = -torch.min(s1, s2).mean()
            value_loss = F.mse_loss(new_val, returns)
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
            self.opt.step()
        return float(policy_loss.item()), float(value_loss.item()), float(ent.item())""")

# ----------------------------------------------------------------------------
md(r"""## Cell 8 — Training loop
Collect `update_every` episodes into a buffer, then run a PPO update. We log
episode reward, coverage and cancellations.""")

code(r"""env = CrewRecoveryEnv(CFG)
net = GraphActorCritic(CFG, env.flight_feat_dim, env.crew_feat_dim, env.C).to(DEVICE)
agent = PPO(net, CFG)
train_rng = np.random.default_rng(SEED)

hist = {"reward": [], "coverage": [], "cancelled": [], "ploss": [], "vloss": []}
buffer = {k: [] for k in ["obs", "actions", "logp", "values", "rewards", "dones"]}

t0 = time.time()
for ep in range(1, CFG.episodes + 1):
    obs = env.reset(rng=train_rng)
    ep_reward = 0.0
    while True:
        action, logp, value = agent.act(obs)
        next_obs, reward, done, _ = env.step(action)
        buffer["obs"].append(obs)
        buffer["actions"].append(action)
        buffer["logp"].append(logp)
        buffer["values"].append(value)
        buffer["rewards"].append(reward)
        buffer["dones"].append(done)
        ep_reward += reward
        obs = next_obs
        if done:
            break

    s = env.summary()
    hist["reward"].append(ep_reward)
    hist["coverage"].append(s["coverage"])
    hist["cancelled"].append(s["cancelled"])

    if ep % CFG.update_every == 0:
        pl, vl, _ = agent.update(buffer)
        hist["ploss"].append(pl); hist["vloss"].append(vl)
        buffer = {k: [] for k in buffer}
        recent = np.mean(hist["reward"][-CFG.update_every:])
        cov = np.mean(hist["coverage"][-CFG.update_every:])
        print(f"ep {ep:4d} | reward {recent:7.2f} | coverage {cov:5.1%} "
              f"| ploss {pl:+.3f} | vloss {vl:.3f} | {time.time()-t0:5.1f}s")

print("Training done.")""")

# ----------------------------------------------------------------------------
md(r"""## Cell 9 — Baseline + evaluation
We compare the learned policy against a **greedy heuristic** (assign the
earliest-available feasible crew, preferring one already in position; cancel if
none). Evaluated over many fresh disrupted scenarios.""")

code(r"""def greedy_policy(env, obs):
    fl = env.scn.flights[env.cur]
    mask = obs["mask"].cpu().numpy()
    best, best_key = env.cancel_action, None
    for ci in range(env.C):
        if not mask[ci]:
            continue
        in_pos = 0 if env.crew_loc[ci] == fl.origin else 1   # prefer in-position
        key = (in_pos, env.crew_avail[ci])
        if best_key is None or key < best_key:
            best_key, best = key, ci
    return best

@torch.no_grad()
def rl_policy(env, obs):
    logits, _ = net(obs)
    return int(torch.argmax(logits).item())

def evaluate(policy_fn, n=200, seed=999):
    rng = np.random.default_rng(seed)
    cov, can, rew = [], [], []
    for _ in range(n):
        obs = env.reset(rng=rng)
        total = 0.0
        while True:
            a = policy_fn(env, obs)
            obs, r, done, _ = env.step(a)
            total += r
            if done:
                break
        s = env.summary()
        cov.append(s["coverage"]); can.append(s["cancelled"]); rew.append(total)
    return np.mean(cov), np.mean(can), np.mean(rew)

g_cov, g_can, g_rew = evaluate(greedy_policy)
r_cov, r_can, r_rew = evaluate(rl_policy)
print(f"{'policy':<10}{'coverage':>10}{'cancelled':>11}{'reward':>10}")
print(f"{'greedy':<10}{g_cov:>9.1%}{g_can:>11.2f}{g_rew:>10.2f}")
print(f"{'GRL-PPO':<10}{r_cov:>9.1%}{r_can:>11.2f}{r_rew:>10.2f}")""")

# ----------------------------------------------------------------------------
md(r"""## Cell 10 — Visualisation
Training curves, and a graph view of one recovered scenario (flight nodes
coloured by whether they were covered, with the assigned crew labelled).""")

code(r"""# --- training curves ---
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
def smooth(x, k=10):
    if len(x) < k: return x
    return np.convolve(x, np.ones(k)/k, mode="valid")
ax[0].plot(smooth(hist["reward"])); ax[0].set_title("Episode reward (smoothed)"); ax[0].set_xlabel("episode")
ax[1].plot(smooth(hist["coverage"])); ax[1].set_title("Coverage rate (smoothed)"); ax[1].set_ylim(0, 1)
ax[2].plot(hist["vloss"]); ax[2].set_title("Value loss / update")
plt.tight_layout(); plt.show()

# --- one recovered scenario ---
obs = env.reset(rng=np.random.default_rng(7))
while True:
    a = rl_policy(env, obs)
    obs, _, done, _ = env.step(a)
    if done:
        break

G = nx.DiGraph()
for fl in env.scn.flights:
    G.add_node(fl.fid, dep=fl.dep)
for i, fi in enumerate(env.scn.flights):
    for j, fj in enumerate(env.scn.flights):
        if i != j and fi.dest == fj.origin and fi.arr + CFG.min_rest_min <= fj.dep:
            G.add_edge(fi.fid, fj.fid)

covered = [fl.fid for fl in env.scn.flights if env.assignment[fl.fid] != -1]
cancelled = [fl.fid for fl in env.scn.flights if env.assignment[fl.fid] == -1]
pos = nx.spring_layout(G, seed=1)
plt.figure(figsize=(9, 7))
nx.draw_networkx_edges(G, pos, alpha=0.25, arrows=True)
nx.draw_networkx_nodes(G, pos, nodelist=covered, node_color="#2e9e5b", label="covered")
nx.draw_networkx_nodes(G, pos, nodelist=cancelled, node_color="#d64545", label="cancelled")
labels = {fl.fid: (f"F{fl.fid}\nC{env.assignment[fl.fid]}" if env.assignment[fl.fid] != -1 else f"F{fl.fid}\nX")
          for fl in env.scn.flights}
nx.draw_networkx_labels(G, pos, labels, font_size=7)
plt.legend(); plt.title("Recovered day — flight connection graph"); plt.axis("off"); plt.show()

print("Summary of shown scenario:", env.summary())""")

# ----------------------------------------------------------------------------
md(r"""## Where to go next
- **Bigger / real data** — swap `generate_scenario` for parsed flight & roster
  feeds; node features and the env logic stay the same.
- **Richer constraints** — pairings, base-return rules, soft fairness; add them
  to `_feasible_mask` (hard) or the reward (soft).
- **Stronger graph models** — attention (GAT) instead of mean GCN, or edge
  features for connection times.
- **Action space** — add deadhead-positioning and standby crews as explicit
  actions.
- **Algorithms** — try masked-DQN or action-decomposed PPO for larger fleets.""")


def build():
    nb = {
        "cells": [],
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb["cells"].append(cell)
    with open("IROPS_Crew_Recovery_GRL.ipynb", "w") as f:
        json.dump(nb, f, indent=1)
    print("Wrote IROPS_Crew_Recovery_GRL.ipynb with", len(CELLS), "cells")


def check_syntax():
    import ast
    ok = True
    for i, (kind, src) in enumerate(CELLS):
        if kind != "code":
            continue
        try:
            ast.parse(src)
        except SyntaxError as e:
            ok = False
            print(f"SYNTAX ERROR in code cell {i}: {e}")
    print("Syntax check:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if not check_syntax():
        sys.exit(1)
    build()
