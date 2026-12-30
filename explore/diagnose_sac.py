"""Why does a SAC run get worse? Looks inside saved policies; trains and changes nothing.

    python -m explore.diagnose_sac runs/sac_a/checkpoints/0001530713 runs/sac_a/checkpoints/0001701201

For each saved policy it plays some episodes with exploration, as in training, and prints
  value     what the critic expects against what the episode then really paid
  end       what the critic expects 50 ... 1 steps before a fall or a hit: does it see it coming?
  error     the critic's error by kind of step, and each kind's share of all the squared error
  update    one training update of a copy of the critic, on a batch without and with ONE fall or
            hit: loss, size of the gradient, and how much the values of all OTHER states move
  policy    size of the exploration noise, and whether the actions sit at their limits
  wear      for actor and critic: size of the weights, share of units that never fire, and how many
            independent directions the last layer still uses (of 256)

With --compare, the first policy (good) is set against the last one (bad): on the same situations,
which of their two actions does each critic like better? If the late critic prefers the bad
actions, the critic misled the actor; if it prefers the good ones, the actor did not follow it.
"""

import argparse
import copy

import numpy as np
import torch
from stable_baselines3 import SAC

from explore.env import ExploreEnv
from explore.runs import read_config, read_state
from explore.train import wrap

GAMMA, BATCH = 0.995, 256


def play(model, env, episodes, seed):
    """Lists of steps, as arrays: the normalised observations and what happened."""
    venv, steps = model.get_vec_normalize_env(), []
    venv.training = False
    venv.seed(seed)
    obs = venv.reset()
    done_episodes, t = 0, 0
    while done_episodes < episodes:
        with torch.no_grad():
            tensor, _ = model.policy.obs_to_tensor(obs)
            action, logp = model.actor.action_log_prob(tensor)
        before = {k: v.copy() for k, v in venv.get_original_obs().items()}
        after, reward, done, info = venv.step(action.cpu().numpy())
        info = info[0]
        last = info["terminal_observation"] if done[0] else {k: v[0] for k, v in after.items()}
        steps.append(dict(raw={k: v[0] for k, v in before.items()}, obs={k: v[0].copy() for k, v in obs.items()}, next={k: np.array(v) for k, v in last.items()},
                          action=action[0].cpu().numpy(), logp=float(logp), reward=float(reward[0]), episode=done_episodes, t=t,
                          end=bool(done[0]), died=bool(done[0]) and not info.get("TimeLimit.truncated", False),
                          gain=env.unwrapped.start_distance - env.unwrapped.distance if not done[0] else info["gain"]))
        obs, t = after, t + 1
        if done[0]:
            done_episodes, t = done_episodes + 1, 0
    return steps


def stack(steps, key):
    return {k: torch.as_tensor(np.stack([s[key][k] for s in steps])) for k in steps[0][key]}


def in_parts(function, steps, size=512):
    with torch.no_grad():
        return torch.cat([function(steps[i:i + size]) for i in range(0, len(steps), size)]).squeeze(-1).numpy()


def describe(name, x):
    return f"{name} {np.mean(x):7.1f}" if len(x) else f"{name}       -"


def wear(network, last_layers, run):
    """Weight size, share of dead units, and directions used by the last hidden layer, on the inputs given by run()."""
    fired, features, hooks = [], [], []
    for module in network.modules():
        if isinstance(module, torch.nn.ReLU):
            hooks.append(module.register_forward_hook(lambda _, __, out: fired.append((out > 0).transpose(0, 1).flatten(1).any(1))))
    for layer in last_layers:
        hooks.append(layer.register_forward_hook(lambda _, inputs, __: features.append(inputs[0])))
    with torch.no_grad():
        run()
    for hook in hooks:
        hook.remove()
    alive = torch.cat(fired).float().mean().item()
    share = [torch.linalg.svdvals(f).cumsum(0) for f in features]
    directions = np.mean([int((s / s[-1] < 0.99).sum()) + 1 for s in share])
    size = torch.sqrt(sum((p ** 2).sum() for p in network.parameters())).item()
    return f"weights {size:.0f}, {1 - alive:.0%} dead units, {directions:.0f} directions"


def compare(good, bad, seed):
    """good, bad: (folder, model, steps)."""
    rng = np.random.default_rng(seed)
    print(f"\n== actions of {good[0]} (good) against {bad[0]} (bad)")
    for where, (_, _, steps) in (("good", good), ("bad", bad)):
        chosen = [steps[i] for i in rng.choice(len(steps), min(1000, len(steps)), replace=False)]
        raw = {k: np.stack([s["raw"][k] for s in chosen]) for k in chosen[0]["raw"]}
        inputs = {name: {k: torch.as_tensor(v, dtype=torch.float32 if k != "image" else None) for k, v in model.get_vec_normalize_env().normalize_obs(raw).items()}
                  for name, (_, model, _) in (("good", good), ("bad", bad))}
        with torch.no_grad():
            action = {name: torch.tanh(model.actor.get_action_dist_params(inputs[name])[0]) for name, (_, model, _) in (("good", good), ("bad", bad))}
            for name, (_, model, _) in (("good", good), ("bad", bad)):
                value = {a: torch.min(torch.cat(model.critic(inputs[name], action[a]), 1), 1).values for a in action}
                gap = value["good"] - value["bad"]
                print(f"        situations of the {where:4} policy, critic of the {name:4} one: good action worth {gap.mean():+.2f} against the bad one "
                      f"(median {gap.median():+.2f}); prefers the good action in {(gap > 0).float().mean():.0%}")
        print(f"        situations of the {where:4} policy: the two actions differ by {(action['good'] - action['bad']).abs().mean():.2f} of a possible 2", flush=True)


def look(folder, episodes, seed):
    config, state = read_config(folder), read_state(folder)
    curriculum = state["curriculum"]
    density = state["density"]
    env = ExploreEnv(config["robot"], config["camera"], phase=curriculum["phase"], density=density, trial=config.get("trial", "none"))
    model = SAC.load(f"{folder}/model.zip", env=wrap(env, f"{folder}/normalizer.pkl"), device="cpu", custom_objects={"buffer_size": 2})
    model.policy.set_training_mode(False)
    steps = play(model, env, episodes, seed)
    alpha = float(torch.exp(model.log_ent_coef.detach()))
    actions = torch.as_tensor(np.stack([s["action"] for s in steps]))
    rewards = np.array([s["reward"] for s in steps])
    died = np.array([s["died"] for s in steps])
    ends = np.flatnonzero([s["end"] for s in steps])
    logp = np.array([s["logp"] for s in steps])
    index = {id(s): i for i, s in enumerate(steps)}

    def values(part):
        return torch.min(torch.cat(model.critic(stack(part, "obs"), actions[[index[id(s)] for s in part]]), 1), 1, keepdim=True).values

    def next_values(part):
        obs = stack(part, "next")
        action, new_logp = model.actor.action_log_prob(obs)
        return torch.min(torch.cat(model.critic_target(obs, action), 1), 1, keepdim=True).values - alpha * new_logp.reshape(-1, 1)

    q, after = in_parts(values, steps), in_parts(next_values, steps)
    target = rewards + GAMMA * (1 - died) * after
    error = q - target

    # What the episode really paid from each step on, with the entropy bonus SAC adds, the critic's own
    # value where the time was up
    paid, total = np.zeros(len(steps)), 0.0
    for i in reversed(range(len(steps))):
        if steps[i]["end"]:
            total = 0.0 if died[i] else after[i]
        else:
            total += -alpha * logp[i + 1]
        total = rewards[i] + GAMMA * total
        paid[i] = total

    to_end = np.full(len(steps), 10 ** 6)       # steps to the fall or hit of this episode
    start = 0
    for end in ends:
        if died[end]:
            to_end[start:end + 1] = end - np.arange(start, end + 1)
        start = end + 1
    gain = np.array([s["gain"] for s in steps])
    goal = gain > 37
    print(f"\n== {folder}  density {density:.3f}, {len(ends)} episodes, {len(steps)} steps, {int(died.sum())} ended in a fall or hit, "
          f"{int((died & goal).sum())} of them at the goal; entropy coefficient {alpha:.4f}")
    far = (to_end > 400) & ~goal
    print("value  ", describe("critic", q), describe("| paid", paid), describe("| critic - paid, far from an end", (q - paid)[far]),
          f"| correlation {np.corrcoef(q, paid)[0, 1]:.2f}, highest value {q.max():.0f}")
    print("end    ", "critic's value", " ".join(f"{k} before: {q[to_end == k].mean():.0f}" for k in (200, 100, 50, 25, 10, 5, 2, 0) if (to_end == k).any()),
          f"| the last step paid {rewards[died].mean():.0f}" if died.any() else "")
    square = error ** 2
    kinds = {"the fall or hit itself": died, "1-25 steps before it": (to_end > 0) & (to_end <= 25), "at the goal": goal & (to_end > 25),
             "all the others": ~goal & (to_end > 25)}
    print("error  ", "; ".join(f"{name}: {m.mean():.2%} of steps, typical error {np.sqrt(square[m].mean()):.1f}, {square[m].sum() / square.sum():.0%} of the squared error"
                               for name, m in kinds.items() if m.any()))

    # One update of a copy of the critic, with the optimiser's memory as it was saved
    rng = np.random.default_rng(seed)
    normal, deadly = np.flatnonzero(~died), np.flatnonzero(died)
    held = [steps[i] for i in rng.choice(normal, min(256, len(normal) // 2), replace=False)]
    results = {"without": [], "with one": []}
    for repeat in range(12):
        batch = rng.choice(normal, BATCH, replace=len(normal) < 2 * BATCH)
        for name in results:
            if name == "with one":
                if not len(deadly):
                    continue
                batch = batch.copy()
                batch[0] = rng.choice(deadly)
            critic = copy.deepcopy(model.critic)
            optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
            optimizer.load_state_dict(copy.deepcopy(model.critic.optimizer.state_dict()))
            part, wanted = [steps[i] for i in batch], torch.as_tensor(target[batch], dtype=torch.float32)[:, None]
            other = [s for s in held if not any(s is p for p in part)] or held
            now = lambda: critic(stack(other, "obs"), actions[[index[id(s)] for s in other]])[0]
            with torch.no_grad():
                before = now()
            loss = 0.5 * sum(torch.nn.functional.mse_loss(value, wanted) for value in critic(stack(part, "obs"), actions[batch]))
            optimizer.zero_grad()
            loss.backward()
            size = torch.sqrt(sum((p.grad ** 2).sum() for p in critic.parameters()))
            optimizer.step()
            with torch.no_grad():
                moved = now() - before
            results[name].append((loss.item(), size.item(), moved.abs().mean().item(), moved.mean().item()))
    for name, rows in results.items():
        if rows:
            m = np.median(rows, axis=0)
            print(f"update  {name:9} loss {m[0]:7.1f}, gradient {m[1]:8.1f}, other states' values move by {m[2]:.2f} (mean shift {m[3]:+.2f})")

    probe = rng.choice(len(steps), 512)
    seen = stack([steps[i] for i in probe], "obs")
    with torch.no_grad():
        mean, log_std, _ = model.actor.get_action_dist_params(seen)
    print(f"policy  noise before the tanh: median {log_std.exp().median():.2f}, largest joint {log_std.exp().mean(0).max():.2f}; "
          f"{(mean.abs() > 2).float().mean():.0%} of the mean actions at the limit; entropy {-logp.mean():.1f} (asked: {model.target_entropy:.0f})", flush=True)
    print("wear    actor:", wear(model.actor, [model.actor.mu], lambda: model.actor.get_action_dist_params(seen)),
          "| critic:", wear(model.critic, [q[-1] for q in model.critic.q_networks], lambda: model.critic(seen, actions[probe])),
          f"| {model._n_updates} updates", flush=True)
    env.close()
    return folder, model, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    torch.set_num_threads(2)
    looks = [look(folder, args.episodes, args.seed) for folder in args.policies]
    if args.compare:
        compare(looks[0], looks[-1], args.seed)


if __name__ == "__main__":
    main()
