---
title: "机器鸭复刻：学习训练"
date: 2026-12-28
categories: [robot, microduck]
---

大致链路（mjlab 沿用 Isaac Lab 的 manager 模式）：

```text
gym.make("Mjlab-Balance-Flat-MicroDuck-HD1910")
  └─ register_mjlab_task(...) 里注册的 entry_point
       └─ cfg = make_microduck_balance_env_cfg()      # 生成纯配置对象
       └─ env = ManagerBasedRlEnv(cfg)
            └─ self.reward_manager = RewardManager(cfg.rewards, self)
                 └─ __init__: for name, term_cfg in cfg.rewards.items():
                        term = RewardTerm(
                            func   = resolve(term_cfg.func),   # 字符串/函数 → callable
                            weight = term_cfg.weight,
                            params = term_cfg.params,
                        )

env.step(action)
  ├─ 应用 action, 做 cfg.decimation 次 sim.step() + scene.update(dt)   # 物理步进
  ├─ self.reward_manager.compute(dt)
  │    ├─ self._reward_buf.zero_()
  │    ├─ for term in terms:
  │    │     value = term.func(self._env, **term.params)   # 读 env.scene / command_manager 等
  │    │     self._reward_buf += term.weight * value       # 向量化 (num_envs,)
  │    │     log["Episode_Reward/<name>"] = mean(value)
  │    └─ return self._reward_buf
  ├─ observation_manager.compute()
  └─ 返回 obs, reward, terminated, truncated, info
```

几个容易卡住的点：

1. **`cfg.rewards` 不会在 step 里被重新读取**。`RewardManager.__init__` 时就把 `cfg.rewards` 里每个 `RewardTermCfg` 展开成 `RewardTerm`（持有 `func`、`weight`、`params`），之后每步只遍历这个已编译好的 term 列表。所以你改 cfg 字段是在构造前生效，运行时改 cfg 没用（除非直接改 manager 的 term）。

2. **`func` 的签名是 `func(env, **params)`，返回 shape `(num_envs,)` 的 tensor**。balance 这种 env 里通常是 `upright`、`base_height`、`stand_still` 之类：函数内部直接 `env.scene["robot"].data.*`、`env.command_manager.get_command(...)` 取状态，返回每个 env 的标量奖励；manager 只做 `weight * value` 加权求和，不关心函数名。

3. **`func` 可以是字符串**（如 `"mjlab.envs.mdp:track_lin_vel_xy_exp"`），manager 在初始化阶段 `resolve` 成 callable；也可以直接传 `mdp.xxx` 函数引用——microduck 的 cfg 多半是后者。

4. **一个控制步只算一次 reward**：物理以 `sim_dt` 跑 `decimation` 个子步，reward 在控制步末尾用 `dt = sim_dt * decimation` 算一次（部分 term 会用 `dt` 做积分，比如 `joint_torques_l2` 乘 dt）。

5. `weight=0` 的 term 一般仍保留在 manager 里，只是对总 reward 贡献为 0，方便在 `extras["log"]` 里观测该分项。

所以“`env.step` 怎么调到 `cfg.rewards`”本质上是 **配置 → RewardManager 编译 → env.step 调 manager.compute** 这三段，step 本身和 cfg 没有直接耦合，只认初始化时注入的 manager。