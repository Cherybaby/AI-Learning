# 11 种内置智能体 Python 极简实现（中文示例文档）

> **文档定位**
> 本文档是《强化学习背景与进阶知识-中文参考文档.md》第三部分「11 种内置智能体详解」的**配套代码篇**：
> 原文档把每种算法的**原理与区别**讲清楚；本文档则把每种算法写成**可直接运行的 Python 极简实现**，
> 目标是让你“看代码就知道算法怎么实现”——环境尽可能小、网络尽可能小、依赖尽可能少
> （只用 `numpy` + `torch`，不需要安装 gym，不需要 GPU）。
> 每个脚本都是「训练 + 评测 + 打印结果」一条龙，训练几秒钟到一两分钟即可完成，
> 便于你逐段动手实验、反复对照原文档第三部分。

---

## 目录

- **第一部分**：[公共基座（先运行这段代码）](#第一部分公共基座先运行这段代码) —— 两个环境 + 回放池 + 工具函数
- **第二部分**：[离散动作 7 种算法](#第二部分离散动作-7-种算法)（同一个“悬崖行走”环境）
  - [2.1 Q-Learning](#21-q-learning) · [2.2 SARSA](#22-sarsa) · [2.3 DQN](#23-dqn) · [2.4 PG](#24-pgpolicy-gradient) · [2.5 AC](#25-acactor-critic) · [2.6 PPO](#26-ppo) · [2.7 TRPO](#27-trpo)
- **第三部分**：[连续动作 4 种算法](#第三部分连续动作-4-种算法)（同一个“一维小球追踪”环境）
  - [3.1 DDPG](#31-ddpg) · [3.2 TD3](#32-td3) · [3.3 SAC](#33-sac) · [3.4 MBPO](#34-mbpo)
- **第四部分**：[总结与速查](#第四部分总结与速查)

---

## 运行方式（三步）

1. **保存公共基座**：把下面第一部分的代码保存为 `base_env.py`（UTF-8 编码），与各算法脚本放在同一个文件夹；
2. **保存算法脚本**：每节代码块的首行注释写明了建议文件名（如 `2_1_q_learning.py`），复制保存即可；
3. **运行**：`python 2_1_q_learning.py`（Windows PowerShell / CMD 均可）。

> - 依赖安装（只需要两个包，CPU 版即可）：`pip install numpy torch`
> - 所有脚本开头都会调用 `set_seed(0)`，随机实验可复现——你跑出的数字应与每节“运行观察”基本一致（允许小幅波动）。
> - 代码注释中的 **★** 标记，指向该算法最核心的更新公式所在行；阅读代码时先看 ★，再看其余部分。

---

## 先澄清一个问题：强化学习的“数据集”是什么？

监督学习有固定的数据集（一堆 \((x, y)\) 样本）；强化学习**没有**——它的“数据集”是智能体与环境
交互过程中产生的**转移样本** \((s, a, r, s')\)。数据“怎么来、存不存、用几次”，正是各算法的核心区别之一：

| 数据形式 | 谁在用 | 特点 |
| --- | --- | --- |
| **Q 表** | Q-Learning、SARSA | 表格本身就是“数据集”，每条经验写进对应格子 |
| **经验回放池（Replay Buffer）** | DQN、DDPG、TD3、SAC、MBPO | 数据存起来随机抽样、反复学习（off-policy 特权） |
| **当前策略的轨迹** | PG、AC、PPO、TRPO | 用当前策略现场采样，更新完即作废（on-policy） |

## 文档地图：原文档 3.x ↔ 本文档代码

| 原文档 | 算法 | 本文档 | 运行环境 | “数据集”形式 |
| --- | --- | --- | --- | --- |
| 3.1 | Q-Learning | [2.1](#21-q-learning) | 悬崖行走（离散状态/动作） | Q 表 |
| 3.2 | SARSA | [2.2](#22-sarsa) | 悬崖行走 | Q 表 |
| 3.3 | DQN | [2.3](#23-dqn) | 悬崖行走（one-hot 观测） | 经验回放池 |
| 3.4 | PG | [2.4](#24-pgpolicy-gradient) | 悬崖行走 | 当前策略的完整轨迹（用完即弃） |
| 3.5 | AC | [2.5](#25-acactor-critic) | 悬崖行走 | 当前策略的完整轨迹（Critic 网络当基线） |
| 3.6 | DDPG | [3.1](#31-ddpg) | 一维小球（连续动作） | 经验回放池 |
| 3.7 | TD3 | [3.2](#32-td3) | 一维小球 | 经验回放池 |
| 3.8 | SAC | [3.3](#33-sac) | 一维小球 | 经验回放池 |
| 3.9 | PPO | [2.6](#26-ppo) | 悬崖行走 | 一批轨迹（裁剪目标下多轮复用后丢弃） |
| 3.10 | TRPO | [2.7](#27-trpo) | 悬崖行走 | 一批轨迹（信赖域内用一次即弃） |
| 3.11 | MBPO | [3.4](#34-mbpo) | 一维小球 | 真实经验 + 模型生成经验的混合回放池 |

---

# 第一部分：公共基座（先运行这段代码）

本文档只准备**两个极小环境**，11 种算法全部复用它们：

- **环境一 `MiniCliffEnv`（悬崖行走）**：4×12 格子世界，离散状态/离散动作——用于 Q-Learning、SARSA、DQN、PG、AC、PPO、TRPO；
- **环境二 `BallEnv`（一维小球追踪）**：连续状态/连续动作，物理极简（双积分器），主题与本工程 `rlBallOneDim` 呼应——用于 DDPG、TD3、SAC、MBPO。

外加两个公共组件：**经验回放池 `ReplayBuffer`**（off-policy 算法的“数据集”）和几个**工具函数**
（`set_seed` 固定随机种子、`soft_update` 软更新目标网络、`evaluate_ball` 统一评测）。

```python
# 文件名：base_env.py
# ============================================================================
# 公共基座：两个极小环境 + 经验回放池 + 通用工具
# ----------------------------------------------------------------------------
# 使用方式：
#   1. 把本代码块整体保存为 base_env.py（UTF-8），与各算法脚本放在同一目录；
#   2. 各算法脚本开头用 `from base_env import ...` 引入所需组件；
#   3. 依赖：Python 3.8+、numpy、torch（CPU 版即可，无需 GPU、无需 gym）。
# ============================================================================
import random

import numpy as np
import torch


# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------
def set_seed(seed: int = 0):
    """固定 Python / numpy / torch 的随机种子，让“随机实验”可复现。

    RL 训练结果对随机性很敏感（探索、网络初始化、回合随机初值……），
    固定种子后，你两次运行会得到几乎一样的结果，方便对照本文档。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def soft_update(target_net: torch.nn.Module, online_net: torch.nn.Module, tau: float):
    """软更新目标网络（原文档 5.2 节）：θ_target ← τ·θ_online + (1−τ)·θ_target。

    用于 DDPG / TD3 / SAC / MBPO 的四套“在线网络 + 目标网络”结构；
    τ 很小（典型 0.005），目标网络就“慢慢跟随”在线网络，避免追自己尾巴式震荡。
    """
    with torch.no_grad():
        for tp, p in zip(target_net.parameters(), online_net.parameters()):
            # tp = (1-τ)·tp + τ·p，原地（in-place）修改，不建计算图
            tp.mul_(1.0 - tau).add_(p, alpha=tau)


# ----------------------------------------------------------------------------
# 环境 1：MiniCliffEnv —— “悬崖行走”格子世界（离散动作；Sutton & Barto 经典例子）
# ----------------------------------------------------------------------------
# 布局（与参考文档 3.2 节的示意图一致）：4 行 × 12 列，共 48 个格子
#
#     行 0:  .  .  .  .  .  .  .  .  .  .  .  .
#     行 1:  .  .  .  .  .  .  .  .  .  .  .  .
#     行 2:  .  .  .  .  .  .  .  .  .  .  .  .
#     行 3:  S  #  #  #  #  #  #  #  #  #  #  G
#
#   S = 起点 (行3,列0)；G = 终点 (行3,列11)；# = 悬崖 (行3,列1..10)
#
# 规则：
#   - 动作 0=上 1=右 2=下 3=左；撞墙则原地不动（位置被截断在网格内）
#   - 每走一步奖励 -1；踩中悬崖奖励 -100 并立即回到起点（回合继续，经典设定）
#   - 到达 G 结束回合；超过 max_steps 步也强制结束（防止原地打转无限游荡）
# 环境本身是确定性的：随机性只来自智能体自己的 ε-greedy 探索/策略采样。
# ----------------------------------------------------------------------------
class MiniCliffEnv:
    N_ROWS, N_COLS = 4, 12
    N_STATES = N_ROWS * N_COLS            # 48 个格子 = 48 个离散状态
    N_ACTIONS = 4
    START = (3, 0)
    GOAL = (3, 11)
    CLIFF = {(3, c) for c in range(1, 11)}  # 悬崖：底行中间 10 格

    def __init__(self, max_steps: int = 100):
        self.max_steps = max_steps
        self.state = self.START
        self.steps = 0

    # --- 环境标准接口：reset() -> 状态；step(a) -> (下一状态, 奖励, 是否结束) ---------
    def reset(self, start=None) -> int:
        """回合开始：默认回到起点；也可指定 start 作为本回合开始格子。

        start 参数服务于“探索性初值”技巧：策略梯度类算法（REINFORCE / AC / PPO /
        TRPO）从固定起点训练时，成功轨迹（需连续十余步正确动作）几乎不可能被
        随机初始策略采样到，梯度信号无从产生；训练时从随机非悬崖、非终点格子
        出发，能让“局部成功”（如从 (2,10) 两步到终点）频繁出现，好处信号得以
        逐段拼起完整路径。评测/展示仍从标准起点 (3,0) 出发（render_greedy_path
        不受影响）。
        """
        self.state = self.START if start is None else tuple(start)
        self.steps = 0
        return self.encode(self.state)

    @staticmethod
    def random_start():
        """均匀随机取一个“非悬崖、非终点”的格子作为训练起点（探索性初值）。"""
        while True:
            cell = (random.randrange(MiniCliffEnv.N_ROWS),
                    random.randrange(MiniCliffEnv.N_COLS))
            if cell not in MiniCliffEnv.CLIFF and cell != MiniCliffEnv.GOAL:
                return cell

    def step(self, action: int):
        """执行动作，返回 (下一状态, 奖励, done)。"""
        row, col = self.state
        if action == 0:      # 上
            row -= 1
        elif action == 1:    # 右
            col += 1
        elif action == 2:    # 下
            row += 1
        else:                # 左
            col -= 1
        # 撞墙：坐标被截断在网格内 = 原地不动
        row = min(max(row, 0), self.N_ROWS - 1)
        col = min(max(col, 0), self.N_COLS - 1)
        self.state = (row, col)
        self.steps += 1

        reward, done = -1.0, False
        if self.state in self.CLIFF:
            reward = -100.0
            self.state = self.START         # 掉崖：回到起点，回合继续（经典设定）
        elif self.state == self.GOAL:
            done = True                     # 到达终点：回合正常结束
        if self.steps >= self.max_steps:
            done = True                     # 超时：强制结束
        return self.encode(self.state), reward, done

    # --- 两种“状态 → 观测”的编码方式 ------------------------------------------
    @staticmethod
    def encode(state) -> int:
        """(行, 列) → 0..47 的整数编号。表格法（Q-Learning / SARSA）直接拿它当 Q 表下标。"""
        return state[0] * MiniCliffEnv.N_COLS + state[1]

    @staticmethod
    def one_hot(state_index: int) -> np.ndarray:
        """整数编号 → 48 维 one-hot 向量。神经网络类算法把状态当作“观测”输入网络。

        为什么不直接把整数编号喂给网络？因为编号是人为指定的，数字大小没有含义
        （格子 47 并不比格子 3“大”）。one-hot 让每个状态先互不相同，再由网络自己学相似性。
        """
        v = np.zeros(MiniCliffEnv.N_STATES, dtype=np.float32)
        v[state_index] = 1.0
        return v

    # --- 可视化：让策略从起点贪心走一遍，把选择的方向打印在格子里 ----------------
    def render_greedy_path(self, get_action):
        """get_action: 整数状态 → 动作（确定性、不带探索）。

        打印出的路径图让你一眼看出学到的是“贴崖路线”还是“内陆路线”（参考文档 3.2 的对比）。
        """
        state = self.START
        grid = [["." for _ in range(self.N_COLS)] for _ in range(self.N_ROWS)]
        grid[3][0], grid[3][11] = "S", "G"     # 标出起点、终点
        for _ in range(self.N_STATES * 4):     # 防御性上限：正常几拍就走出结果
            action = get_action(self.encode(state))
            grid[state[0]][state[1]] = "^>v<"[action]   # 在当前格画上这一步的方向
            row, col = state
            if action == 0:    row -= 1        # 与 env.step 相同的移动逻辑
            elif action == 1:  col += 1
            elif action == 2:  row += 1
            else:              col -= 1
            row = min(max(row, 0), 3)
            col = min(max(col, 0), 11)
            state = (row, col)
            if state in self.CLIFF:
                print("  [greedy path fell into the cliff: policy not learned yet]")
                break
            if state == self.GOAL:
                break
        for r in range(self.N_ROWS):           # 打印结果网格
            print("  " + " ".join(grid[r]))


# ----------------------------------------------------------------------------
# 环境 2：BallEnv —— “一维小球定点追踪”（连续动作；呼应本工程 rlBallOneDim 主题）
# ----------------------------------------------------------------------------
# 物理模型：离散时间双积分器（位置 x、速度 v、加速度指令 a），10 行代码的“物理引擎”：
#
#     v' = clip(v + a·dt, -vmax, +vmax)          ← 先更新速度
#     x' = clip(x + v'·dt, -xmax, +xmax)         ← 再更新位置（半隐式欧拉）
#
# 观测/动作（与工程一致的 3 维观测 + 连续动作）：
#     obs = [x/xmax, v/vmax, x_target/xmax]      ← 归一化，方便神经网络训练
#     a ∈ [-1, 1]                                ← 连续加速度指令
#
# 奖励：r = -(x - x_target)^2 - 0.01·a^2
#       越贴近目标越好；同时小惩罚动作幅度，鼓励“省力”
# 回合：固定 100 步；每回合随机初值 x0 ~ U(-4,4)、目标 x_target ~ U(-4,4)
# 成败标准：回合结束时 |x - x_target| 越小越好（evaluate_ball 会统一计算该指标）。
# ----------------------------------------------------------------------------
class BallEnv:
    DT, VMAX, XMAX, T = 0.1, 3.0, 5.0, 100
    OBS_DIM, ACT_DIM = 3, 1

    def __init__(self, seed: int = 0):
        # 用独立的随机数发生器：训练环境和评测环境的随机性互不干扰
        self.rng = np.random.default_rng(seed)

    def reset(self) -> np.ndarray:
        """回合开始：随机小球初位置与目标位置，返回观测。"""
        self.x = float(self.rng.uniform(-4.0, 4.0))      # 小球初位置
        self.v = 0.0                                     # 初速度 0
        self.t = 0
        self.x_target = float(self.rng.uniform(-4.0, 4.0))  # 目标位置
        return self._obs()

    def step(self, action):
        a = float(np.clip(action, -1.0, 1.0))            # 动作限幅，防止越界
        self.v = float(np.clip(self.v + a * self.DT, -self.VMAX, self.VMAX))
        self.x = float(np.clip(self.x + self.v * self.DT, -self.XMAX, self.XMAX))
        self.t += 1
        reward = -(self.x - self.x_target) ** 2 - 0.01 * a * a
        done = self.t >= self.T                          # 固定步数回合
        return self._obs(), reward, done

    def _obs(self) -> np.ndarray:
        """观测 = [位置, 速度, 目标位置]，全部归一化到大致 [-1,1] 量级。"""
        return np.array([self.x / self.XMAX, self.v / self.VMAX, self.x_target / self.XMAX],
                        dtype=np.float32)


def evaluate_ball(act_fn, n_episodes: int = 20, seed: int = 99):
    """在固定种子的 20 个回合上评测“确定性策略”，所有连续动作算法用同一套评测。

    参数 act_fn: 观测(np) → 动作(float)，确定性、不含探索噪声（部署时的用法）。
    返回 (平均回合回报, 平均最终距离 |x - x_target|)。
    """
    env = BallEnv(seed=seed)          # 固定 seed → 所有算法面对完全相同的 20 组初值
    returns, dists = [], []
    for _ in range(n_episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            obs, r, done = env.step(act_fn(obs))
            total += r
        returns.append(total)
        dists.append(abs(env.x - env.x_target))    # 回合结束时的“离目标还差多远”
    return float(np.mean(returns)), float(np.mean(dists))


# ----------------------------------------------------------------------------
# 经验回放池 —— off-policy 算法的“数据集”
# ----------------------------------------------------------------------------
# 强化学习没有监督学习那样的固定数据集：数据（转移样本）由智能体与环境交互产生。
# off-policy 算法把交互历史全部存进回放池，训练时随机抽样复用——既提高数据利用率，
# 又打破样本间的时间相关性（原文档 5.3 节详解了这四种作用）。
# ----------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buf = []            # 每个元素是一条经验 (s, a, r, s2, done)，均存 numpy 数组
        self.pos = 0             # 环形写入位置

    def push(self, s, a, r, s2, done):
        """存入一条经验。池子满后，新经验覆盖最旧的经验（环形缓冲）。"""
        item = (np.asarray(s, dtype=np.float32),
                np.asarray(a, dtype=np.float32).reshape(-1),
                np.float32(r),
                np.asarray(s2, dtype=np.float32),
                np.float32(done))
        if len(self.buf) < self.capacity:
            self.buf.append(item)
        else:
            self.buf[self.pos] = item
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int):
        """随机抽 batch_size 条，堆叠成批数据（numpy 格式，算法里再转 torch 张量）。

        为什么必须“随机”抽？连续经验高度相关（前后两步几乎一样），
        随机抽样近似恢复独立同分布假设，网络训练才稳定（原文档 5.3）。
        """
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = map(np.stack, zip(*batch))
        return s, a, r, s2, done

    def __len__(self):
        return len(self.buf)


# ----------------------------------------------------------------------------
# 自检（可选）：运行本文件可确认基座一切正常
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    set_seed(0)
    env = MiniCliffEnv()
    s = env.reset()
    print("[base check] MiniCliffEnv: reset state =", s,
          "| one_hot dim =", MiniCliffEnv.one_hot(s).shape)
    s2, r, done = env.step(1)          # 向右一步（起点右边就是悬崖）
    print("[base check] step(right) ->", s2, "reward =", r, "done =", done)

    benv = BallEnv(seed=0)
    obs = benv.reset()
    obs2, r2, done2 = benv.step(0.5)
    print("[base check] BallEnv: obs =", np.round(obs, 3), "-> r =", round(r2, 3))

    buf = ReplayBuffer(100)
    buf.push(obs, 0.5, r2, obs2, done2)
    bs, ba, br, bs2, bd = buf.sample(1)
    print("[base check] ReplayBuffer OK: batch shapes =", bs.shape, ba.shape, br.shape)
```

**自检**：`python base_env.py` 正常输出以上内容，说明基座代码没问题，可以进入下一部分。

**备注（这一节的设计取舍）**

- 两个环境都“小到可以一眼看完”，但保留了 RL 的两个关键形态：**离散**（表格/分类分布）与**连续**（回归/高斯分布）——这正是 11 种算法分家的第一原因（原文档 4.2 决策图的第一问就是“动作空间离散吗”）。
- 悬崖行走与一维小球分别对应原文档的经典例子和本工程主题，后面的对比讨论可以反复回到这两张图。
- 评测函数 `evaluate_ball` 用**固定种子**生成 20 个回合，所有算法面对同一套初值——这就相当于监督学习里“固定的测试集”，对比才公平。

# 第二部分：离散动作 7 种算法

7 种算法全部跑在**同一个** `MiniCliffEnv`（悬崖行走）上，方便横向比较“不同算法学的内容有什么不同”。

**任务速览**：从 S 走到 G。沿崖边直行最短（13 步），但探索期间容易掉崖（-100 重罚）；绕内陆安全但更远。
原文档 3.2 节正是用这张图讲清了 Q-Learning 与 SARSA 的分水岭——2.1 与 2.2 就是那个实验的代码重现。

---

## 2.1 Q-Learning

**对应原文档 3.1。** 一句话：用 TD 学习直接逼近最优 Q 函数的最简算法——一张 48×4 的表 + 一条贝尔曼更新公式。

**实现三件套**：

1. 数据存哪：Q 表本身就是“数据集”，`Q[s, a]` 是历次经验的滑动平均；
2. 怎么选动作：ε-greedy（ε=0.1：90% 贪心 + 10% 随机探索）；
3. 怎么更新：\(Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma\max_{a'} Q(s',a') - Q(s,a)]\)（★ 行）。

```python
# 文件名：2_1_q_learning.py
# ============================================================================
# 2.1 Q-Learning —— 表格型、off-policy 的 TD 学习（对应原文档 3.1）
# 运行：python 2_1_q_learning.py   （需先保存 base_env.py 到同一目录）
# ============================================================================
import numpy as np

from base_env import MiniCliffEnv, set_seed

# ------------------------- 超参数（可随意修改观察效果） ----------------------
EPISODES = 500        # 训练回合数
ALPHA = 0.5           # 学习率 α：每次把 Q 值往目标方向拉多少
GAMMA = 0.9           # 折扣因子 γ：未来奖励的现值系数
EPSILON = 0.1         # ε-greedy 的探索概率
SEED = 0


def train_q_learning(env, episodes=EPISODES, alpha=ALPHA, gamma=GAMMA,
                     epsilon=EPSILON, seed=SEED):
    """表格型 Q-Learning：不需要神经网络、不需要回放池，一张 Q 表走天下。"""
    set_seed(seed)
    n_s, n_a = MiniCliffEnv.N_STATES, MiniCliffEnv.N_ACTIONS
    Q = np.zeros((n_s, n_a))          # ★ Q 表：48 行(状态) × 4 列(动作)，全零初始化
    returns = []                      # 记录每回合总回报，用于观察学习曲线

    for ep in range(episodes):
        s = env.reset()
        done, total_r = False, 0.0
        while not done:
            # ---- 选择动作：ε-greedy --------------------------------------
            if np.random.rand() < epsilon:
                a = np.random.randint(n_a)         # 以 ε 概率随机探索
            else:
                a = int(np.argmax(Q[s]))           # 否则贪心选当前 Q 最大的动作

            # ---- 与环境交互一步 ------------------------------------------
            s2, r, done = env.step(a)

            # ---- ★ 核心更新（贝尔曼自举，原文档 3.1 的公式） --------------
            #   目标 = r + γ·max Q(s',·)：假装“下一步选最优动作”能拿到的价值。
            #   注意 max 用的是假想最优动作，与智能体下一步实际做什么无关
            #   —— 这就是 off-policy 的根源（旧数据也能用来学习）。
            target = r if done else r + gamma * np.max(Q[s2])
            Q[s, a] += alpha * (target - Q[s, a])

            s = s2
            total_r += r
        returns.append(total_r)

    return Q, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    Q, returns = train_q_learning(env)

    print("[2.1 Q-Learning] episodes =", EPISODES)
    print("  avg return  first 50 episodes:", round(float(np.mean(returns[:50])), 1))
    print("  avg return   last 50 episodes:", round(float(np.mean(returns[-50:])), 1))
    print("  learned greedy path (S -> G):")
    env.render_greedy_path(lambda s_idx: int(np.argmax(Q[s_idx])))
```

**运行观察**：

- 后 50 回合平均回报明显高于前 50 回合（从“乱撞掉崖”到“熟练到终点”）；
- 打印的贪心路径通常**贴着悬崖边直行**——理论最优路线，这是 Q-Learning 的经典特征。

**备注**

- off-policy 的根源就在 ★ 行：更新目标用 \(\max\)（假想最优动作），与下一步实际执行的动作无关，所以旧数据、别人的经验都能用——这正是 DQN 配回放池的理论基础（2.3）。
- 表格法的局限：48 个状态没问题；但状态连续时（如本工程观测 \([x, v, x_T]\)）表根本建不出来——这正是 DQN 的动机。
- 对照原文档 3.1：“奖励像水一样从终点逐格倒流回起点”，你可以把 `Q` 打印出来（`print(Q.reshape(4,12,4))`）亲眼看到这个过程。

---

## 2.2 SARSA

**对应原文档 3.2。** 与 Q-Learning 只差一行：更新目标用**实际执行的下一动作** \(a'\)，而不是 \(\max_{a'} Q(s',a')\)——\(s, a, r, s', a'\) 五元组就是算法名字的由来。

```python
# 文件名：2_2_sarsa.py
# ============================================================================
# 2.2 SARSA —— 表格型、on-policy 的 TD 学习（对应原文档 3.2）
# 与 Q-Learning 只差一处：更新目标用“实际执行的下一动作 a'”，而不是 max。
# 运行：python 2_2_sarsa.py
# ============================================================================
import numpy as np

from base_env import MiniCliffEnv, set_seed

EPISODES = 500
ALPHA = 0.5
GAMMA = 0.9
EPSILON = 0.1
SEED = 0


def train_sarsa(env, episodes=EPISODES, alpha=ALPHA, gamma=GAMMA,
                epsilon=EPSILON, seed=SEED):
    """表格型 SARSA：动作“选了就用、用了就学”，前后两个动作来自同一个策略。"""
    set_seed(seed)
    n_s, n_a = MiniCliffEnv.N_STATES, MiniCliffEnv.N_ACTIONS
    Q = np.zeros((n_s, n_a))
    returns = []

    def epsilon_greedy(s):
        """ε-greedy 策略：SARSA 前后两个动作都由它选出（含探索）。"""
        if np.random.rand() < epsilon:
            return np.random.randint(n_a)
        return int(np.argmax(Q[s]))

    for ep in range(episodes):
        s = env.reset()
        a = epsilon_greedy(s)              # 先选第一个动作 a
        done, total_r = False, 0.0
        while not done:
            s2, r, done = env.step(a)

            # ★ 关键区别：下一动作 a' 用同一个 ε-greedy 先选出来（含探索风险），
            #   更新目标用它，而且下一步真的执行 a2。
            a2 = epsilon_greedy(s2)
            target = r if done else r + gamma * Q[s2, a2]
            Q[s, a] += alpha * (target - Q[s, a])

            s, a = s2, a2                  # 刚选出的 a2 交给下一轮执行
            total_r += r
        returns.append(total_r)

    return Q, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    Q, returns = train_sarsa(env)

    print("[2.2 SARSA] episodes =", EPISODES)
    print("  avg return  first 50 episodes:", round(float(np.mean(returns[:50])), 1))
    print("  avg return   last 50 episodes:", round(float(np.mean(returns[-50:])), 1))
    print("  learned greedy path (S -> G):")
    env.render_greedy_path(lambda s_idx: int(np.argmax(Q[s_idx])))
```

**运行观察**：

- 两条曲线同样上升，但学到的**路线可能不同**：Q-Learning 通常直奔崖边，SARSA 更“怂”一些（可能绕内陆或离崖更远）；
- 把 `EPSILON` 调大到 0.3 再各跑一遍，两者的路线差异会更明显——这就是“on-policy 把探索风险算进价值”的直接后果。

**备注**

- 全套代码与 2.1 只有一行实质差别（\(\max \to Q(s',a')\)），却是 on-policy 与 off-policy 的分水岭（原文档 3.2 的对比表）。
- 直觉：SARSA“知道自己未来还会乱走（ε 探索），于是学得保守”；Q-Learning“幻想自己以后不犯错，于是学得激进”。
- 安全 RL 视角（原文档 3.2 末尾）：本工程用约束层把“掉落”从物理上消除，相当于让 DDPG 像“被 SARSA 化”一样放心学最优路径——同一个问题的两种解法。

---

## 2.3 DQN

**对应原文档 3.3。** 一句话：Q-Learning 的 Q 表换成神经网络，再用**经验回放**与**目标网络**两个稳定器护航。
这里是“数据集”概念第一次真正登场：`ReplayBuffer` 就是 DQN 的数据集，攒起来随机抽样、反复学习。

**为什么用 one-hot 观测**：网络只能吃向量；格子编号 0..47 直接喂进去会暗示“47 比 3 大”，而 one-hot 让 48 个格子先“互不相同”，再由网络自己学相似性（这正是神经网络的泛化优势）。

```python
# 文件名：2_3_dqn.py
# ============================================================================
# 2.3 DQN —— 用神经网络替代 Q 表（对应原文档 3.3）
# 两大支柱：经验回放（ReplayBuffer）+ 目标网络（Target Network）
# 运行：python 2_3_dqn.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import MiniCliffEnv, ReplayBuffer, set_seed

# ------------------------------- 超参数 -------------------------------------
EPISODES = 1200                   # 训练回合数（600 时往往还没学稳，1200 比较从容）
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
CAPACITY = 20000                  # 回放池容量
WARMUP = 500                      # 池里攒够这么多条经验才开始学习
TARGET_SYNC = 200                 # 目标网络每 N 步“硬复制”一次
EPS_START, EPS_END = 1.0, 0.05    # ε 从 1.0 线性衰减到 0.05（先猛探索后多利用）
EPS_DECAY_STEPS = 12000           # 衰减所需的全局步数（学习早期多探索更稳）
SEED = 0


class QNet(nn.Module):
    """Q 网络：输入 48 维 one-hot 观测，输出 4 个动作的 Q 值 Q(s,·)。"""

    def __init__(self, n_states=48, n_actions=4, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)        # 输出形状: (batch, 4)


def train_dqn(env):
    set_seed(SEED)
    device = torch.device("cpu")   # 本示例模型极小，CPU 足够；也可换 "cuda"

    n_s, n_a = MiniCliffEnv.N_STATES, MiniCliffEnv.N_ACTIONS
    online = QNet(n_s, n_a).to(device)          # 在线网络：每步都训练
    target = QNet(n_s, n_a).to(device)          # 目标网络：只被动“硬复制”，用于算 TD 目标
    target.load_state_dict(online.state_dict())
    optim = torch.optim.Adam(online.parameters(), lr=LR)
    buffer = ReplayBuffer(CAPACITY)             # ★ 数据集：经验回放池

    returns, global_step = [], 0
    for ep in range(EPISODES):
        s = env.reset()
        done, total_r = False, 0.0
        while not done:
            # ---- ε-greedy（ε 随全局步数线性衰减）--------------------------
            eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * global_step / EPS_DECAY_STEPS)
            if np.random.rand() < eps:
                a = np.random.randint(n_a)
            else:
                with torch.no_grad():
                    q = online(torch.as_tensor(MiniCliffEnv.one_hot(s), device=device))
                a = int(q.argmax().item())

            # ---- 与环境交互，把转移样本存入回放池 -------------------------
            s2, r, done = env.step(a)
            buffer.push(MiniCliffEnv.one_hot(s), a, r, MiniCliffEnv.one_hot(s2), float(done))
            s = s2
            total_r += r
            global_step += 1

            # ---- 从回放池随机抽一批开始学习（攒够 WARMUP 条才开始）--------
            if len(buffer) >= WARMUP:
                bs, ba, br, bs2, bd = buffer.sample(BATCH_SIZE)
                bs = torch.as_tensor(bs, device=device)
                ba = torch.as_tensor(ba, device=device).long().view(-1)
                br = torch.as_tensor(br, device=device)
                bs2 = torch.as_tensor(bs2, device=device)
                bd = torch.as_tensor(bd, device=device)

                with torch.no_grad():
                    # ★ TD 目标用“目标网络”算：y = r + γ(1-done)·max_a' Q_target(s',a')
                    #   - γ(1-done)：回合结束后没有未来价值，乘 0 截断
                    #   - 用 target 而不是 online：避免“追自己尾巴”式震荡（原文档 5.2）
                    q_next = target(bs2).max(dim=1).values
                    y = br + GAMMA * (1.0 - bd) * q_next

                # 只取“实际执行动作”对应的那个 Q 值：Q(s, a)
                q_sa = online(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                loss = nn.functional.mse_loss(q_sa, y)      # ★ 损失 = (y - Q(s,a))²

                optim.zero_grad()
                loss.backward()
                optim.step()

                # 目标网络硬复制（DQN 原版：每 N 步整体复制；软更新见原文档 5.2）
                if global_step % TARGET_SYNC == 0:
                    target.load_state_dict(online.state_dict())
        returns.append(total_r)

    return online, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    online, returns = train_dqn(env)

    print("[2.3 DQN] episodes =", EPISODES)
    print("  avg return  first 50 episodes:", round(float(np.mean(returns[:50])), 1))
    print("  avg return   last 50 episodes:", round(float(np.mean(returns[-50:])), 1))

    # 评测：贪心策略（对 Q 取 argmax），把状态转成 one-hot 喂给网络
    def greedy_action(s_int):
        with torch.no_grad():
            q = online(torch.as_tensor(MiniCliffEnv.one_hot(s_int)))
        return int(q.argmax().item())

    print("  learned greedy path (S -> G):")
    env.render_greedy_path(greedy_action)
```

**运行观察**：

- 学习曲线同样大幅上升，贪心路径能走到 G；
- 与 2.1 对照看：过程指标相似，但“学到的内容”完全不同——Q 表 vs 一个能泛化的网络。

**备注**

- **两大支柱缺一不可**（可以自己动手实验）：注释掉目标网络 → TD 目标天天变，训练会抖；把回放池换成“只用最新一条” → 样本高度相关，容易发散。这就是原文档 5.1“致命三要素”（函数逼近 + 自举 + 离策略）为什么要配这两个稳定器。
- DQN 只支持**离散动作**：\(\max_{a'} Q(s',a')\) 需要把所有动作枚举一遍，连续动作没法枚举——这正是本工程选 DDPG 的直接原因（原文档 3.3 末尾）。
- 与 2.1 的进一步对照：Q-Learning 亲自更新“走过的那一格”；DQN 用网络的参数更新影响“所有格子”——相似状态共享学习成果，这就是泛化。

## 2.4 PG（Policy Gradient）

**对应原文档 3.4。** 一句话：不学价值了，直接对“期望回报”求策略参数 θ 的梯度并上升（最基础版即 REINFORCE）。

与 2.1～2.3（“学价值，再按价值选动作”）不同，从这里开始是“**直接学策略**”范式：网络输出的是动作**概率分布** \(\pi_\theta(a|s)\)，采样得动作。

```python
# 文件名：2_4_pg_reinforce.py
# ============================================================================
# 2.4 PG（Policy Gradient, REINFORCE）—— 直接对期望回报做梯度上升（对应原文档 3.4）
# 运行：python 2_4_pg_reinforce.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import MiniCliffEnv, set_seed

EPISODES = 5000
GAMMA = 0.99
LR = 5e-3
ENTC = 0.02          # 熵奖励系数（防止策略过早“锁死”在某个动作上）
HIDDEN = 64
SEED = 0


class PolicyNet(nn.Module):
    """策略网络：输入 48 维 one-hot 观测，输出 4 个动作的概率分布 π(a|s)。"""

    def __init__(self, n_states=48, n_actions=4, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        # softmax 把原始输出变成合法概率分布（恒正、和为一）
        return torch.softmax(self.net(x), dim=-1)


def collect_episode(env, policy):
    """用一个完整回合采样轨迹——on-policy 算法的“数据集”，更新完即作废。

    训练时使用“探索性初值”：每回合从随机非悬崖、非终点格子开局。固定起点下
    成功率极低（需连续十几步都走对），随机初始策略几乎采不到成功轨迹，
    全负回报只会把策略推向“原地绕圈”的局部最优（实测确实如此）。
    评测展示仍从标准起点 (3,0) 出发。
    """
    s = env.reset(start=MiniCliffEnv.random_start())
    states, actions, rewards = [], [], []
    done = False
    while not done:
        obs = MiniCliffEnv.one_hot(s)
        with torch.no_grad():
            probs = policy(torch.as_tensor(obs))
            a = int(torch.multinomial(probs, 1).item())    # 从 π(a|s) 中采样动作
        s2, r, done = env.step(a)
        states.append(obs)
        actions.append(a)
        rewards.append(r)
        s = s2
    return np.array(states), np.array(actions), np.array(rewards, dtype=np.float32)


def train_pg(env, episodes=EPISODES, gamma=GAMMA, lr=LR, seed=SEED):
    set_seed(seed)
    policy = PolicyNet()
    optim = torch.optim.Adam(policy.parameters(), lr=lr)
    returns = []
    ret_hist = []          # 历史回合回报（用于移动平均基线 b）

    for ep in range(episodes):
        states, actions, rewards = collect_episode(env, policy)

        # ---- 蒙特卡洛回报：G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... ----
        #   必须等整条轨迹跑完才能倒着算出来（这是 REINFORCE 的一大痛点）
        G = np.zeros_like(rewards)
        acc = 0.0
        for t in reversed(range(len(rewards))):
            acc = rewards[t] + gamma * acc
            G[t] = acc
        G = torch.as_tensor(G)

        # ---- ★ 带基线（baseline）：advantage = G − 近期平均回报 --------------
        #   减法用的 b 是“最近 50 回合的平均回报”，与动作无关的常数，
        #   不改变期望梯度方向（原文档 3.4 的 baseline 技巧）：
        #   高于近期平均水平的动作被加强，低于平均的被削弱。
        ret_hist.append(float(rewards.sum()))
        G = G - float(np.mean(ret_hist[-50:]))

        # ---- ★ 策略梯度：∇θ J = ∇θ log π(a|s) · G 的蒙特卡洛估计 ----------
        #   loss = -(log π(a|s) · G).mean()
        #   取负号是因为优化器做“最小化”，而我们要“最大化”期望回报。
        #   直觉：G>0 就提高这条轨迹所有动作的概率；G<0 就降低它们的概率。
        probs = policy(torch.as_tensor(states))
        log_prob = torch.log(
            probs.gather(1, torch.as_tensor(actions).long().unsqueeze(1)).squeeze(1) + 1e-8)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
        loss = -(log_prob * G).mean() - ENTC * entropy   # 熵奖励：防策略过早锁死

        optim.zero_grad()
        loss.backward()
        optim.step()

        returns.append(float(rewards.sum()))

    return policy, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    policy, returns = train_pg(env)

    print("[2.4 PG (REINFORCE)] episodes =", EPISODES)
    print("  avg return  first 50 episodes:", round(float(np.mean(returns[:50])), 1))
    print("  avg return   last 50 episodes:", round(float(np.mean(returns[-50:])), 1))

    # 评测：贪心策略 = 选概率最大的动作（部署时不用采样）
    def greedy_action(s_int):
        with torch.no_grad():
            probs = policy(torch.as_tensor(MiniCliffEnv.one_hot(s_int)))
        return int(probs.argmax().item())

    print("  learned greedy path (S -> G):")
    env.render_greedy_path(greedy_action)
```

**运行观察**：

- 前 50 个回合平均回报约 −1009：随机开局下频繁掉崖（每掉一次 −100 并回起点重来），探索的“学费”一目了然；
- 最后 50 个回合平均回报约 −7，贪心路径从标准起点直通终点——上 → 右×11 → 下（13 步），正是最优路线；
- 提醒：训练回合是随机开局（探索性初值，见备注），回合长短不一，绝对值不必与 2.1～2.3 的固定起点数值直接比大小——判定成败看贪心路径。

**备注**

- 两大痛点在这段代码里能直接“摸”到：① 必须等回合结束才能更新（蒙特卡洛）；② 每次更新后旧轨迹全部作废（on-policy）——所以 PG 样本效率很低（原文档 3.4）。
- **基线（baseline）**：先算 G，再减去“最近 50 回合平均回报”b。b 与动作无关，数学上不改变梯度的期望方向，却把“高于近期平均”的动作变成正优势，方差大减（原文档 3.4 的 baseline 技巧）。实测：不做基线、直接拿全负的 G 更新，策略会赖在约 −100 的“贴墙绕圈”局部最优里出不来；加上基线后才收敛到最优路线。
- **探索性初值**：训练时每回合随机选非悬崖、非终点格子开局（`env.reset(start=MiniCliffEnv.random_start())`）。原因：从固定起点看，成功需要连续 13 步都走对，随机初始策略复现出整条成功轨迹的概率约 \((1/4)^{13}\)，梯度信号几乎无从产生；随机起点让“局部成功”（例如从 (2,10) 两步到终点）频繁出现，好处信号才有机会逐段拼成完整路径。QL/SARSA/DQN 靠 TD 把终点价值逐格回传，不需要这一技巧。
- 探索方式是“内生”的：直接采样天然带探索，再加一点熵奖励防锁死；不需要 ε-greedy 或外加噪声。把常数基线换成网络学出来的 \(V(s)\)，就是下一节 AC 的预告。

---

## 2.5 AC（Actor-Critic）

**对应原文档 3.5。** 一句话：2.4 的基线（近 50 回合平均回报）是“手工统计”的；AC 请一位**评论家（Critic）**用神经网络现场估计状态价值 \(V(s)\)——基线从此变成“逐状态、随训练同步进化”的活模型。

- **Actor（演员）**：策略网络 \(\pi(a|s)\)，负责选动作；
- **Critic（评论家）**：价值网络 \(V(s)\)，负责打分——“站在这个格子上，平均能拿多少回报？”；
- Actor 听 Critic 的：**实际回报高于预期**（\(A = G - V(s) > 0\)）→ 提高该动作概率；低于预期 → 压低。

与 2.4 的代码对照着看：结构只多了一个 `ValueNet`，并且把“减去 50 回合平均值”换成“减去 \(V(s)\)”——这就是 Actor-Critic 的核心增量。

```python
# 文件名：2_5_ac.py
# ============================================================================
# 2.5 AC（Actor-Critic）—— Critic 打分、Actor 听分（对应原文档 3.5）
# 与 PG 的区别：PG 用“近期平均回报”当基线；AC 请 Critic 网络现场估计 V(s)
# 运行：python 2_5_ac.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import MiniCliffEnv, set_seed

EPISODES = 5000
GAMMA = 0.99
LR_ACTOR = 5e-3      # Actor 学习率
LR_CRITIC = 1e-2     # Critic 学习率（略大：先把“打分”学准，Actor 再听）
ENTC = 0.02          # 熵奖励系数（防止策略过早“锁死”在某个动作上）
HIDDEN = 64
SEED = 0


class PolicyNet(nn.Module):
    """策略网络：输入 48 维 one-hot 观测，输出 4 个动作的概率分布 π(a|s)。"""

    def __init__(self, n_states=48, n_actions=4, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        # softmax 把原始输出变成合法概率分布（恒正、和为一）
        return torch.softmax(self.net(x), dim=-1)


class ValueNet(nn.Module):
    """Critic：输入 48 维观测，输出状态价值 V(s)（一个标量），只打分不选动作。"""

    def __init__(self, n_states=48, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)     # (batch,) 的标量打分


def collect_episode(env, actor):
    """用一个完整回合采样轨迹——on-policy 算法的“数据集”，更新完即作废。

    训练时使用“探索性初值”：每回合从随机非悬崖、非终点格子开局。固定起点下
    成功率极低（需连续十几步都走对），随机初始策略几乎采不到成功轨迹，
    全负回报只会把策略推向“原地绕圈”的局部最优（实测确实如此）。
    评测展示仍从标准起点 (3,0) 出发。
    """
    s = env.reset(start=MiniCliffEnv.random_start())
    states, actions, rewards = [], [], []
    done = False
    while not done:
        obs = MiniCliffEnv.one_hot(s)
        with torch.no_grad():
            probs = actor(torch.as_tensor(obs))
            a = int(torch.multinomial(probs, 1).item())    # 从 π(a|s) 中采样动作
        s2, r, done = env.step(a)
        states.append(obs)
        actions.append(a)
        rewards.append(r)
        s = s2
    return np.array(states), np.array(actions), np.array(rewards, dtype=np.float32)


def train_ac(env, episodes=EPISODES, gamma=GAMMA, seed=SEED):
    set_seed(seed)
    actor, critic = PolicyNet(), ValueNet()
    optim_a = torch.optim.Adam(actor.parameters(), lr=LR_ACTOR)
    optim_c = torch.optim.Adam(critic.parameters(), lr=LR_CRITIC)
    returns = []

    for ep in range(episodes):
        states, actions, rewards = collect_episode(env, actor)

        # ---- 蒙特卡洛回报：G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... ----
        #   必须等整条轨迹跑完才能倒着算出来（这是 REINFORCE 的一大痛点）
        G = np.zeros_like(rewards)
        acc = 0.0
        for t in reversed(range(len(rewards))):
            acc = rewards[t] + gamma * acc
            G[t] = acc
        G = torch.as_tensor(G)

        # ---- ★ 优势函数：A_t = G_t − V(s_t) ---------------------------------
        #   PG 的基线是“近 50 回合平均回报”（常数、粗粒度）；AC 请 Critic 网络
        #   现场估计 V(s)——逐状态、细粒度的基线。Critic 不打分动作，只回答：
        #   “站在这个格子上，平均能拿多少回报？”高于 V(s) 的动作才有正优势。
        with torch.no_grad():
            baseline = critic(torch.as_tensor(states))
        adv = G - baseline

        # ---- ★ 策略梯度：∇θ J = ∇θ log π(a|s) · A 的蒙特卡洛估计 ----------
        #   loss = -(log π(a|s) · A).mean()
        #   取负号是因为优化器做“最小化”，而我们要“最大化”期望回报。
        #   直觉：A>0 就提高这条轨迹所有动作的概率；A<0 就降低它们的概率。
        probs = actor(torch.as_tensor(states))
        log_prob = torch.log(
            probs.gather(1, torch.as_tensor(actions).long().unsqueeze(1)).squeeze(1) + 1e-8)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
        loss_actor = -(log_prob * adv).mean() - ENTC * entropy   # 熵奖励，保持探索

        # ---- Actor 更新：好于 V(s) 的动作提高概率，差于 V(s) 的压低 -----------
        optim_a.zero_grad()
        loss_actor.backward()
        optim_a.step()

        # ---- Critic 更新：把 V(s) 拉向本回合的蒙特卡洛回报 G -----------------
        #   G 在这里当“常数标签”（detach），梯度只进 Critic，不回传给环境回报
        v_pred = critic(torch.as_tensor(states))
        loss_critic = ((v_pred - G.detach()) ** 2).mean()
        optim_c.zero_grad()
        loss_critic.backward()
        optim_c.step()

        returns.append(float(rewards.sum()))

    return actor, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    actor, returns = train_ac(env)

    print("[2.5 AC (Actor-Critic)] episodes =", EPISODES)
    print("  avg return  first 50 episodes:", round(float(np.mean(returns[:50])), 1))
    print("  avg return   last 50 episodes:", round(float(np.mean(returns[-50:])), 1))

    # 评测：贪心策略 = 选概率最大的动作（部署时不用采样）
    def greedy_action(s_int):
        with torch.no_grad():
            probs = actor(torch.as_tensor(MiniCliffEnv.one_hot(s_int)))
        return int(probs.argmax().item())

    print("  learned greedy path (S -> G):")
    env.render_greedy_path(greedy_action)
```

**运行观察**：

- 前 50 个回合平均回报约 −935：随机开局下的探索学费（与 2.4 的 −1009 同量级）；
- 最后 50 个回合平均回报约 −7，贪心路径 = 上 → 右×11 → 下（13 步最优路线）——与 2.4 的 PG 持平；区别在于：这里的基线是 Critic **学出来的**，不再依赖手工统计；
- 训练为随机开局、判定成败仍看贪心路径（缘由见 2.4）。

**备注**

- **Critic 就是“活的基线”**：数学上，\(V(s)\) 只依赖状态、与所选动作无关，所以 \(G - V(s)\) 与 2.4 的常数基线一样不引入偏差；而逐状态估计能把方差压得更低。代价是：Critic 必须“打分打得准”，若它学得太差，Actor 会听错点评跟着学坏——`LR_CRITIC` 的敏感性正来源于此。
- **两个网络的学习速率**：本示例让 Critic 学得略快（`LR_CRITIC = 1e-2` vs Actor `5e-3`）：先让评论家把分打准，演员再照点评改进——原文档 3.5 的练琴比喻里，“老师先看懂谱子，学生再练琴”。
- **一步式 TD 版本**：原文档 3.5 的经典 AC 用一步 TD 误差 \(\delta = r + \gamma V(s') - V(s)\) 做在线更新（每走一步即时点评）。本示例的早期版本实测：在这个“只有终点给关键信号、其余步步 −1”的稀疏环境里，一步/短程 TD 的信号太弱、方差又大，容易锁死在“贴墙绕圈”的局部最优（约 −100）；换成“整局回报 − V(s)”（蒙特卡洛优势）后稳定收敛。骨架完全相同，差别只在**优势怎么估**——这正是 AC 家族最大的工程变量。
- **探索性初值**：与 2.4 完全相同的理由（训练回合随机非悬崖、非终点格子开局；评测仍从标准起点）。
- 本段仍是“回合结束批量更新一次”；把更新节奏改成“每走一步更新一次”，就回到原文档描述的在线 AC；给它配回放池 + 目标网络（3.1 节 DDPG）、或换上裁剪/信赖域（2.6/2.7），都是从这块骨架长出来的现代算法。

## 2.6 PPO

**对应原文档 3.9。** 一句话：用“裁剪的重要性采样比”限制每次策略更新幅度，换取极致稳定的 on-policy 训练。

与 2.4（REINFORCE）最大的区别：同一批数据允许**多轮复用**（代码里的 `TRAIN_EPOCHS = 6`），
靠裁剪项保证“每批数据只允许策略温和进化，绝不变异”——这正是 PPO 样本效率好于 REINFORCE、稳定性冠绝 on-policy 的原因。

**三件事的落实**：

1. 采样：一批完整轨迹，记录**旧策略**对数概率 `log π_old(a|s)`；
2. 优势：GAE（TD 误差的指数加权和，偏差-方差折中的经典技巧）；
3. 更新：\(L^{CLIP}=\mathbb{E}\big[\min\big(r_t(\theta)A_t,\ \text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\big)\big]\)，其中 \(r_t=\pi_\theta/\pi_{\theta_{old}}\)（★ 行）。

```python
# 文件名：2_6_ppo.py
# ============================================================================
# 2.6 PPO —— 用“裁剪的重要性采样比”限制策略每步更新幅度（对应原文档 3.9）
# 运行：python 2_6_ppo.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import MiniCliffEnv, set_seed

# ------------------------------- 超参数 -------------------------------------
UPDATES = 300               # 迭代轮数（每轮：采样 -> 多轮更新）
EPISODES_PER_UPDATE = 8     # 每轮先采 8 个回合的数据
TRAIN_EPOCHS = 6            # 同一批数据重复利用 6 遍（PPO 的特权 + 裁剪保护）
BATCH_SIZE = 128
GAMMA = 0.99
LAM = 0.95                  # GAE 的 λ
CLIP_EPS = 0.2              # 裁剪范围 ε
LR = 3e-3
VF_COEF = 0.5               # 价值损失权重
ENT_COEF = 0.01             # 熵奖励权重（鼓励保留一点探索）
HIDDEN = 64
SEED = 0


class PolicyNet(nn.Module):
    """策略网络：输出 4 个动作的概率分布。"""

    def __init__(self, n_states=48, n_actions=4, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


class ValueNet(nn.Module):
    """价值网络：输出 V(s)。"""

    def __init__(self, n_states=48, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def collect_rollout(env, policy, value, n_episodes):
    """用当前策略采样 n_episodes 个完整回合（on-policy 数据集）。

    每个回合存：states / actions / rewards / log_probs / values。
    log_probs 是“旧策略”对数概率，在多轮更新中当分母基准用。
    """
    data = []
    for _ in range(n_episodes):
        ep = {"states": [], "actions": [], "rewards": [], "log_probs": [], "values": []}
        # 训练用“探索性初值”：随机从非悬崖、非终点格子开局
        # （固定起点下成功轨迹几乎采不到，策略会陷入绕圈局部最优）
        s = env.reset(start=MiniCliffEnv.random_start())
        done = False
        while not done:
            obs = MiniCliffEnv.one_hot(s)
            with torch.no_grad():
                probs = policy(torch.as_tensor(obs))
                a = int(torch.multinomial(probs, 1).item())
                logp = float(torch.log(probs[a] + 1e-8))
                v = float(value(torch.as_tensor(obs)))
            s2, r, done = env.step(a)
            ep["states"].append(obs)
            ep["actions"].append(a)
            ep["rewards"].append(r)
            ep["log_probs"].append(logp)     # ★ 旧策略的 log π_old(a|s)：裁剪的基准
            ep["values"].append(v)
            s = s2
        data.append(ep)
    return data


def compute_gae(ep, gamma=GAMMA, lam=LAM):
    """广义优势估计 GAE：TD 误差的指数加权和（原文档未展开的常用技巧）。

    δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
    A_t = δ_t + γλ·A_{t+1}      （倒着递推）
    返回 (优势 A, 回报目标 = A + V)。

    说明：本示例把“超步数上限”也当作终止处理，真实工程应区分
    termination（真终止）与 truncation（超时截断）。
    """
    rewards, values = ep["rewards"], ep["values"]
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else 0.0   # 回合结束：后置价值为 0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    returns = adv + np.array(values, dtype=np.float32)
    return adv, returns


def train_ppo(env):
    set_seed(SEED)
    policy, value = PolicyNet(), ValueNet()
    optim = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()), lr=LR)
    returns = []

    for it in range(UPDATES):
        # ---- 1) 用当前策略采样一批轨迹（on-policy：采完就冻结） ------------
        data = collect_rollout(env, policy, value, EPISODES_PER_UPDATE)
        returns.extend([float(np.sum(ep["rewards"])) for ep in data])

        # ---- 2) 拼成大批次 + 算 GAE 优势并标准化 ---------------------------
        S = torch.as_tensor(np.stack([s for ep in data for s in ep["states"]]))
        A = torch.as_tensor(np.array([a for ep in data for a in ep["actions"]]), dtype=torch.long)
        LP_OLD = torch.as_tensor(np.array([lp for ep in data for lp in ep["log_probs"]]),
                                 dtype=torch.float32)
        adv_list, ret_list = [], []
        for ep in data:
            adv, ret = compute_gae(ep)
            adv_list.append(adv)
            ret_list.append(ret)
        ADV = torch.as_tensor(np.concatenate(adv_list))
        RET = torch.as_tensor(np.concatenate(ret_list))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)   # 优势标准化（常用稳定技巧）

        # ---- 3) 同一批数据重复训练 TRAIN_EPOCHS 遍（裁剪是安全闸门） --------
        n = len(S)
        for _ in range(TRAIN_EPOCHS):
            idx = np.random.permutation(n)
            for start in range(0, n, BATCH_SIZE):
                mb = torch.as_tensor(idx[start:start + BATCH_SIZE])

                probs = policy(S[mb])
                logp = torch.log(probs.gather(1, A[mb].unsqueeze(1)).squeeze(1) + 1e-8)

                # ★ 重要性采样比 r = π_new(a|s) / π_old(a|s)
                #   log 相减再 exp = 概率相除（数值上更稳定）
                ratio = torch.exp(logp - LP_OLD[mb])
                adv = ADV[mb]

                # ★ 裁剪目标：min( r·A, clip(r,1-ε,1+ε)·A ) —— 原文档 3.9 的公式
                #   A>0（好动作）：r 超过 1+ε 后不再奖励“继续拉大”
                #   A<0（坏动作）：r 低于 1-ε 后不再奖励“继续压低”
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv
                loss_policy = -torch.min(surr1, surr2).mean()

                loss_value = (value(S[mb]) - RET[mb]).pow(2).mean()
                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()

                # 总损失：策略 + 0.5×价值 - 0.01×熵（熵在损失里是“减”，即最大化熵）
                loss = loss_policy + VF_COEF * loss_value - ENT_COEF * entropy
                optim.zero_grad(); loss.backward(); optim.step()

    return policy, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    policy, returns = train_ppo(env)

    print("[2.6 PPO] updates =", UPDATES)
    print("  avg return  first 80 episodes:", round(float(np.mean(returns[:80])), 1))
    print("  avg return   last 80 episodes:", round(float(np.mean(returns[-80:])), 1))

    def greedy_action(s_int):
        with torch.no_grad():
            probs = policy(torch.as_tensor(MiniCliffEnv.one_hot(s_int)))
        return int(probs.argmax().item())

    print("  learned greedy path (S -> G):")
    env.render_greedy_path(greedy_action)
```

**运行观察**：

- 前 80 个回合平均回报约 −300：随机开局下的探索学费（比 2.4 的 −1009 小得多，因为同一批数据练 6 遍，早期就开始快速进步）；
- 最后 80 个回合平均回报约 −8；贪心路径从标准起点出发，绕行上方路线 17 步到达终点——虽非 13 步最优，但稳定成功；
- 学习曲线比 2.4（REINFORCE）平稳：同一批数据练 6 遍 + 裁剪闸门的效果。

**备注**

- 裁剪的直觉（原文档 3.9）：\(A_t>0\) 时允许比值上探到 \(1+\epsilon\) 就不再奖励继续拉大；\(A_t<0\) 时下探到 \(1-\epsilon\) 就不再奖励继续压低——效果 = 每批数据只允许策略“小步快跑”。
- 为什么需要“旧概率” `LP_OLD`？因为多轮更新后 \(\pi_\theta\) 已经变了，用旧数据估新策略梯度必须乘重要性比校正（原文档 3.9 第一步）。
- **探索性初值**：与 2.4 同理——从固定起点看成功轨迹几乎采不到，`collect_rollout` 每回合从随机非悬崖、非终点格子开局；评测展示仍从标准起点出发。
- PPO 是 on-policy：这批数据用完就丢（下一轮重新采样），所以比 off-policy 算法费交互；但换来的是**调参稳定、适应面广**（离散/连续通吃，RLHF 主力，原文档 3.9）。
- 可以试着把 `TRAIN_EPOCHS` 调大（如 30）感受“同一批数据过度复用”的代价：一旦策略跑出信赖区，裁剪只能兜底、无法修正——温和进化也有代价上限。
- 与上节的联系：把“裁剪目标”换成“KL 硬约束 + 二阶优化”，就是下一节的 TRPO——PPO 正是 TRPO 的一阶简化版。

## 2.7 TRPO

**对应原文档 3.10。** 一句话：PPO 的“理论加强版”——用 KL 硬约束（信赖域）而不是裁剪来限制策略更新幅度。

约束形式：\(\max_\theta \mathbb{E}[L(\theta)]\ \ s.t.\ \ \mathbb{E}[\text{KL}(\pi_{\theta_{old}}\|\pi_\theta)] \le \delta\)。
代价是每次更新都要解一个带约束的二阶优化问题——这段代码里你会亲手实现三个部件：
**Fisher 矩阵×向量（二次反向技巧）→ 共轭梯度求解 → 回溯线搜索**；
优势估计则直接沿用 2.5 的 MC 优势 \(A = G - V(s)\)，方便与上一节逐行对照。
这也是为什么说“TRPO 理论漂亮、实现繁琐”（原文档 3.10），而 PPO 用裁剪代替它换来 10 倍简洁。

```python
# 文件名：2_7_trpo.py
# ============================================================================
# 2.7 TRPO —— 用“信赖域（KL 硬约束）”限制策略更新幅度（对应原文档 3.10）
# 三大部件：Fisher 矩阵×向量（二次反向）、共轭梯度、回溯线搜索；
# 优势估计沿用 2.5 的 MC 优势（G − V(s)），与上一节可直接对照。
# 运行：python 2_7_trpo.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import MiniCliffEnv, set_seed

# ------------------------------- 超参数 -------------------------------------
ITERATIONS = 600         # 迭代轮数（每轮：采样 -> 拟合价值 -> 求信赖域步长）
EPISODES_PER_ITER = 16   # 每轮采样回合数（批次越大，自然梯度方向越稳）
GAMMA = 0.99
DELTA = 0.03             # KL 约束上限 δ（信赖域半径）
CG_ITERS = 10            # 共轭梯度迭代次数
DAMPING = 0.01           # Fisher 矩阵阻尼（保证数值正定、稳定）
ENT_COEF = 0.02          # 熵奖励系数：没有它，策略会快速饱和成“确定性按钮”，
                         #   ∇L 随之趋近于零，信赖域步长失去方向（实测）
BACKTRACK_ITERS = 10     # 线搜索最大回退次数
VALUE_STEPS = 80         # 每轮把价值网络拟合到回报目标的梯度步数
LR_VALUE = 5e-3
HIDDEN = 64
SEED = 0


class PolicyNet(nn.Module):
    """策略网络：输出 4 个动作的概率分布。"""

    def __init__(self, n_states=48, n_actions=4, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


class ValueNet(nn.Module):
    """价值网络：输出 V(s)，作为优势估计的基线。"""

    def __init__(self, n_states=48, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def collect_rollout(env, policy, value, n_episodes):
    """用当前策略采样 n_episodes 个完整回合（on-policy 数据集，TRPO 每轮只用一次）。"""
    data = []
    for _ in range(n_episodes):
        ep = {"states": [], "actions": [], "rewards": [], "values": []}
        # 训练用“探索性初值”：随机从非悬崖、非终点格子开局
        # （固定起点下成功轨迹几乎采不到，策略会陷入绕圈局部最优）
        s = env.reset(start=MiniCliffEnv.random_start())
        done = False
        while not done:
            obs = MiniCliffEnv.one_hot(s)
            with torch.no_grad():
                probs = policy(torch.as_tensor(obs))
                a = int(torch.multinomial(probs, 1).item())
                v = float(value(torch.as_tensor(obs)))
            s2, r, done = env.step(a)
            ep["states"].append(obs)
            ep["actions"].append(a)
            ep["rewards"].append(r)
            ep["values"].append(v)
            s = s2
        data.append(ep)
    return data


def compute_mc_advantage(ep, gamma=GAMMA):
    """蒙特卡洛优势（与 2.5 AC 完全相同的估计方式）：

        G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...
        A_t = G_t − V(s_t)
    返回 (优势 A, 回报目标 G)。
    注：原论文用 GAE(λ=0.95)（即 2.6 PPO 里那套）；本示例沿用 MC 优势，
    少引入一个新概念，且与 2.5 可直接对照（详见本节备注的实测经验）。
    """
    rewards = ep["rewards"]
    T = len(rewards)
    returns = np.zeros(T, dtype=np.float32)
    acc = 0.0
    for t in reversed(range(T)):
        acc = rewards[t] + gamma * acc
        returns[t] = acc
    adv = returns - np.array(ep["values"], dtype=np.float32)
    return adv, returns


def mean_kl(policy, states, old_probs):
    """平均 KL(old‖new)：信赖域的“度量尺”（原文档 3.10 的约束项）。"""
    new_probs = policy(states)
    return (old_probs * (torch.log(old_probs + 1e-8) - torch.log(new_probs + 1e-8))).sum(dim=1).mean()


def flat_grad(output, params):
    """对 output 求所有参数的梯度，并压成一维 numpy 向量。"""
    grads = torch.autograd.grad(output, params, retain_graph=True)
    return torch.cat([g.reshape(-1) for g in grads]).detach().numpy()


def get_flat_params(params):
    """把所有参数压成一维向量（TRPO 需要支持“整体读写”参数来做试探）。"""
    return torch.cat([p.reshape(-1) for p in params]).detach().numpy()


def set_flat_params(params, flat):
    """把一维向量写回各参数（用于“试探一步 -> 不行就回退”）。"""
    flat_t = torch.as_tensor(flat, dtype=torch.float32)
    idx = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(flat_t[idx:idx + n].reshape(p.shape))
            idx += n


def fisher_vector_product(policy, states, old_probs, vector):
    """Fisher 矩阵乘向量 H·v，用“二次反向技巧”实现（无需显式构造矩阵）：

        H·v = ∇θ [ (∇θ KL)ᵀ · v ]

    这就是 TRPO “实现繁琐”的关键步骤之一（原文档 3.10）。
    """
    kl = mean_kl(policy, states, old_probs)
    grads = torch.autograd.grad(kl, policy.parameters(), create_graph=True)
    flat = torch.cat([g.reshape(-1) for g in grads])
    v = torch.as_tensor(vector, dtype=torch.float32)
    hv = torch.autograd.grad((flat * v).sum(), policy.parameters())
    hv = torch.cat([h.reshape(-1) for h in hv]).detach().numpy()
    return hv + DAMPING * vector          # 阻尼项：保证矩阵正定、数值稳定


def conjugate_gradient(hvp, b, iters=CG_ITERS, tol=1e-10):
    """共轭梯度法：只靠“乘向量”接口求 H⁻¹·b 的近似解（不需要显式求矩阵逆）。"""
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = float(r.dot(r))
    for _ in range(iters):
        Ap = hvp(p)
        alpha = rr / (float(p.dot(Ap)) + 1e-12)
        x += alpha * p
        r -= alpha * Ap
        rr_new = float(r.dot(r))
        if rr_new < tol:
            break
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x


def train_trpo(env):
    set_seed(SEED)
    policy, value = PolicyNet(), ValueNet()
    optim_v = torch.optim.Adam(value.parameters(), lr=LR_VALUE)
    params = list(policy.parameters())
    returns = []

    for it in range(ITERATIONS):
        # ---- 1) 采样一批轨迹（on-policy） ----------------------------------
        data = collect_rollout(env, policy, value, EPISODES_PER_ITER)
        returns.extend([float(np.sum(ep["rewards"])) for ep in data])

        S = torch.as_tensor(np.stack([s for ep in data for s in ep["states"]]))
        A = torch.as_tensor(np.array([a for ep in data for a in ep["actions"]]), dtype=torch.long)

        # ---- 2) 优势：A_t = G_t − V(s_t)（蒙特卡洛优势，与 2.5 相同） --------
        advs, rets = [], []
        for ep in data:
            adv, ret = compute_mc_advantage(ep)
            advs.append(adv)
            rets.append(ret)
        ADV = np.concatenate(advs)
        RTG = torch.as_tensor(np.concatenate(rets))
        ADV_T = torch.as_tensor(ADV)

        # ---- 3) 拟合价值网络（只做基线，不参与信赖域步长） ------------------
        for _ in range(VALUE_STEPS):
            loss_v = (value(S) - RTG).pow(2).mean()
            optim_v.zero_grad(); loss_v.backward(); optim_v.step()

        # ---- 4) 信赖域策略更新 -----------------------------------------------
        #  4.1 冻结“旧策略概率”：KL 与重要性比的参照系
        with torch.no_grad():
            old_probs = policy(S).detach()
            old_logp = torch.log(old_probs.gather(1, A.unsqueeze(1)).squeeze(1) + 1e-8)

        def surrogate_at_current():
            """当前 θ 下的替代目标 L(θ) = E[ πθ/π_old · A ] + c·H(π)（越大越好）。

            熵奖励项是“防饱和保险”：纯替代目标会把 softmax 策略快速推向
            概率 0/1 的确定性状态，一旦饱和，∇L ≈ 0，信赖域步长只剩数值噪声。
            """
            probs = policy(S)
            logp = torch.log(probs.gather(1, A.unsqueeze(1)).squeeze(1) + 1e-8)
            ratio = torch.exp(logp - old_logp)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
            return (ratio * ADV_T).mean() + ENT_COEF * entropy

        #  4.2 当前替代目标值 + 它对参数的梯度 g = ∇L（一阶信息）
        surr = surrogate_at_current()
        old_surr = float(surr.detach())
        g = flat_grad(surr, params)

        #  4.3 解信赖域方向：x ≈ H⁻¹·g（H 是 KL 的曲率——Fisher 矩阵）
        hvp = lambda v: fisher_vector_product(policy, S, old_probs, v)
        direction = conjugate_gradient(hvp, g)
        Hdir = hvp(direction)

        #  4.4 步长规范化：让这一步的 KL 刚好用满信赖域 δ
        #      推导见 Schulman 2015：step = √(2δ / (xᵀHx)) · x
        step_scale = float(np.sqrt(2.0 * DELTA / (float(direction.dot(Hdir)) + 1e-8)))

        #  4.5 回溯线搜索：试探 -> 检查 KL 与替代目标 -> 不行就减半
        theta_old = get_flat_params(params)
        step_frac, accepted = 1.0, False
        for _ in range(BACKTRACK_ITERS):
            set_flat_params(params, theta_old + step_frac * step_scale * direction)
            with torch.no_grad():
                new_surr = float(surrogate_at_current())
                new_kl = float(mean_kl(policy, S, old_probs))
            if new_kl <= DELTA and new_surr > old_surr:
                accepted = True        # 既没出信赖域、替代目标又上升：接受这一步
                break
            step_frac *= 0.5           # 否则步长减半重试
        if not accepted:
            set_flat_params(params, theta_old)   # 全部试探失败：回退原参数

    return policy, returns


if __name__ == "__main__":
    env = MiniCliffEnv(max_steps=100)
    policy, returns = train_trpo(env)

    print("[2.7 TRPO] iterations =", ITERATIONS)
    print("  avg return  first 80 episodes:", round(float(np.mean(returns[:80])), 1))
    print("  avg return   last 80 episodes:", round(float(np.mean(returns[-80:])), 1))

    def greedy_action(s_int):
        with torch.no_grad():
            probs = policy(torch.as_tensor(MiniCliffEnv.one_hot(s_int)))
        return int(probs.argmax().item())

    print("  learned greedy path (S -> G):")
    env.render_greedy_path(greedy_action)
```

**运行观察**：

- 前 80 个回合平均回报约 −780：探索性初值下的“学费”，与 2.5 的 −935（前 50 回合）、2.4 的 −1009 同量级；
- 最后 80 个回合平均回报约 −7.1，贪心路径 = 上 → 右×11 → 下（13 步最优路线）——与 2.5 的 AC 最终水平一致，而且学到的是**最优路径本身**；
- 感受运行时间：每轮都要做 10 次 CG 迭代与最多 10 次线搜索试探（每次试探都含全批量前向），单轮开销明显高于 PPO——这就是“理论漂亮、实现繁琐”的日常代价。

**备注（“实现繁琐”到底繁琐在哪 + 两条实测经验）**

- 各步骤的几何意义：\(g=\nabla L\) 是“上升最快的方向”；\(H\)（Fisher）度量“策略分布会被拉多远”；\(x=H^{-1}g\) 把两个需求合成一个方向；线搜索保证不越界——合起来就是“信赖域内的最速上升”。
- 与 PPO 对比着看：同样是“限制更新幅度”，PPO 只用一行 `clamp`，TRPO 要写约 90 行二阶优化——这就是“牺牲一点理论保证，换来 10 倍简洁”（原文档 3.10）。
- **优势怎么估、熵怎么保，比“用什么约束”更决定成败（实测）**：本示例先按论文用 GAE(λ=0.95) + 优势标准化（即 2.6 的做法），实测在这个稀疏环境里会锁死在 −100 的“贴墙绕圈”局部最优、600 轮无法脱困；换成与 2.5 完全相同的原始 MC 优势（不做标准化）后，几十轮就明显好转、最终收敛到 −7.1 与最优路径。反之，替代目标里若不含熵奖励项，策略会迅速饱和成“确定性按钮”、\(\nabla L \approx 0\)，信赖域步长只剩数值噪声（实测步长尺度飙到数千而 KL ≈ 0）。两条经验与 2.5/2.6 的实测互相印证。
- **探索性初值**：与 2.4/2.5 相同——训练回合随机选非悬崖、非终点格子开局，评测仍从标准起点出发（原因见 2.4 备注）。
- 官方建议：观测较少的确定性环境更适合 TRPO（更新对扰动的敏感性高，强约束更稳）；实际工程大多数场景用 PPO 就够。
- 本示例为了看清主干，省略了 TRPO 完整的“期望改进量”线搜索判据（Spinning Up 版本），只检查 KL 与替代目标（其中替代目标额外含熵奖励项）；教学上足够，工程实现建议参考原论文。

# 第三部分：连续动作 4 种算法

动作是连续值时，“枚举所有动作取 max”失效（原文档 3.3 末尾）——DQN 系到此为止，
接下来是 **Actor-Critic + 连续策略** 的领域（原文档 5.5 确定性 vs 随机策略对比表）。
四个算法是逐级进化的关系（和原文档第三部分的脉络一致）：

```text
DDPG （≈ 一步 AC + 神经网络 + 回放池 + 目标网络，确定性策略）
  ├─ TD3  = DDPG + 双 Critic 取 min + 延迟更新 + 目标策略平滑
  ├─ SAC  = DDPG 换成随机策略 + 熵正则 + 双 Q + 重参数化采样
  └─ MBPO = 先学环境模型、生成虚拟经验，再喂给 SAC（提升样本效率）
```

**评测口径**：全部用 `evaluate_ball`（20 个固定种子回合，确定性策略，无噪声），
看两个指标：**平均回合回报**（越接近 0 越好）与**平均最终距离** |x − x_target|（越接近 0 越好）。
初始“水平”基准（实测）：乱打（a 恒为 0）的平均回报约 −710、平均最终距离约 2.1——学得好的算法应显著优于它（本部分四个算法都能把最终距离压到 0.6 以内）。

---

## 3.1 DDPG

**对应原文档 3.6（本工程所用算法）。** 一句话：把 DQN 的思想推进到连续动作——**确定性 Actor** 直接输出连续动作，Q Critic 为其提供梯度。

**组件与本工程 `createDDPGAgentBall.m` 对照**（体现“小程序 → 工程”的映射）：

| DDPG 组件 | 本示例 | 工程配置（原文档 3.6 对照表） |
| --- | --- | --- |
| Actor 网络 | 3→64→64→1，tanh | FC100→ReLU→FC100→FC1→tanh+scaling，lr 1e-4 |
| Critic 网络 | (3+1)→64→64→1 | 两路输入 concat→FC500→FC500→FC1，lr 1e-3 |
| 回放池容量 | 5×10⁴ | 10⁶ |
| 批大小 | 64 | 64 |
| 探索噪声 | 高斯噪声，σ：0.2→0.05 | OU 噪声（时间相关），方差 0.2、衰减 1e-5 |
| 目标网络更新 | 软更新 τ=0.005 | `rlDDPGAgent` 内部自动维护 |
| 采样时间 | 100 步/回合 | Ts = 0.1 s |

```python
# 文件名：3_1_ddpg.py
# ============================================================================
# 3.1 DDPG —— 连续动作的确定性 Actor-Critic（对应原文档 3.6，本工程所用算法）
# 组成：在线/目标 Actor + 在线/目标 Critic + 回放池 + 探索噪声
# 运行：python 3_1_ddpg.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import BallEnv, ReplayBuffer, evaluate_ball, set_seed, soft_update

# ------------------------------- 超参数 -------------------------------------
EPISODES = 300
GAMMA = 0.95
LR_ACTOR = 1e-3
LR_CRITIC = 1e-3
BATCH_SIZE = 64
CAPACITY = 50000
WARMUP = 1000              # 池里攒够这么多条经验才开始学习
TAU = 0.005                # 目标网络软更新系数（原文档 5.2）
NOISE_START = 0.2          # 高斯探索噪声标准差：从 0.2 逐回合衰减到 0.05
NOISE_END = 0.05
HIDDEN = 64
SEED = 0


class Actor(nn.Module):
    """确定性策略 μ(s)：输出 1 维连续动作，tanh 压缩到 [-1,1]。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, s):
        return torch.tanh(self.net(s))    # ★ 与工程一致：tanh 保证输出落在 [-1,1]


class Critic(nn.Module):
    """动作价值 Q(s,a)：评价“在状态 s 执行动作 a”值多少分。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


def train_ddpg(env):
    set_seed(SEED)
    actor, critic = Actor(), Critic()
    actor_t, critic_t = Actor(), Critic()          # 目标网络（滞后副本）
    actor_t.load_state_dict(actor.state_dict())    # 初始与在线网络完全一致
    critic_t.load_state_dict(critic.state_dict())
    optim_a = torch.optim.Adam(actor.parameters(), lr=LR_ACTOR)
    optim_c = torch.optim.Adam(critic.parameters(), lr=LR_CRITIC)
    buffer = ReplayBuffer(CAPACITY)                # ★ off-policy 数据集

    returns, sigma = [], NOISE_START
    for ep in range(EPISODES):
        s = env.reset()
        done, total_r = False, 0.0
        while not done:
            # ---- 选动作：确定性策略 + 高斯探索噪声 ----------------------
            #   （确定性策略没有内生探索，噪声是唯一的探索来源）
            with torch.no_grad():
                a = float(actor(torch.as_tensor(s))) + np.random.normal(0.0, sigma)
            a = float(np.clip(a, -1.0, 1.0))
            s2, r, done = env.step(a)

            buffer.push(s, a, r, s2, float(done))
            s = s2
            total_r += r

            # ---- 从回放池抽批训练 -----------------------------------------
            if len(buffer) >= WARMUP:
                bs, ba, br, bs2, bd = buffer.sample(BATCH_SIZE)
                bs = torch.as_tensor(bs); ba = torch.as_tensor(ba)
                br = torch.as_tensor(br); bs2 = torch.as_tensor(bs2)
                bd = torch.as_tensor(bd)

                # ================= Critic 更新 =================
                with torch.no_grad():
                    # ★ 目标：y = r + γ(1-done)·Q_target(s', μ_target(s'))
                    #   注意没有 max——确定性策略直接给出“目标动作”，连续动作无需枚举
                    a2 = actor_t(bs2)
                    y = br + GAMMA * (1.0 - bd) * critic_t(bs2, a2)
                q = critic(bs, ba)
                loss_c = nn.functional.mse_loss(q, y)
                optim_c.zero_grad(); loss_c.backward(); optim_c.step()

                # ================= Actor 更新 =================
                # ★ 确定性策略梯度：沿 ∇a Q(s,a)|_{a=μ(s)} · ∇θ μ(s) 方向上升（原文档 3.6）
                #   实现上直接把 -Q(s, μ(s)) 当损失，链式法则自动完成“两者相乘”。
                #   临时冻结 Critic：梯度只回传到 Actor，不污染评价器
                critic.requires_grad_(False)
                loss_a = -critic(bs, actor(bs)).mean()
                optim_a.zero_grad(); loss_a.backward(); optim_a.step()
                critic.requires_grad_(True)

                # ================= 目标网络软更新 =================
                soft_update(actor_t, actor, TAU)
                soft_update(critic_t, critic, TAU)

        returns.append(total_r)
        sigma = max(NOISE_END, sigma * 0.995)      # 探索噪声逐回合衰减

    return actor, returns


if __name__ == "__main__":
    env = BallEnv(seed=1)                          # 训练环境（随机初值）
    actor, returns = train_ddpg(env)

    print("[3.1 DDPG] episodes =", EPISODES)
    print("  avg return  first 30 episodes:", round(float(np.mean(returns[:30])), 1))
    print("  avg return   last 30 episodes:", round(float(np.mean(returns[-30:])), 1))

    # 部署：噪声已衰减至零，直接用确定性策略评测
    avg_ret, avg_dist = evaluate_ball(
        lambda obs: float(actor(torch.as_tensor(obs)).detach()), n_episodes=20)
    print("  eval (20 fixed episodes): avg return =", round(avg_ret, 1),
          "| avg final distance =", round(avg_dist, 3))
```

**运行观察**：

- 回合回报从 −1100 量级逐步升到 −220 上下（训练前期的探索噪声掉分较重，后期缓慢改善——DDPG 的典型形态）；
- 评测（20 个固定初值）：平均回报约 −187、平均最终距离约 0.44（“乱打”基准约 −710 / 2.1）——回报提升约 4 倍、距离压缩到约 1/5，说明小球学会了“奔赴目标并停在附近”。

**备注**

- 确定性策略梯度就在 Actor 更新那几行：`-Q(s, μ(s))` 对 Actor 参数求导 = \(\nabla_a Q \cdot \nabla_\theta \mu\)——Critic 告诉“动作往哪调”，Actor 负责“把参数改过去”。
- 软更新 vs DQN 的硬复制（原文档 5.2）：DQN 每 N 步整体拷贝，DDPG 每步按 τ 掺一点——目标网络“平滑跟随”，更适合连续控制。
- 探索噪声：本示例用最简单的高斯白噪声；工程里用的是 OU 噪声（噪声之间有时间相关性，探索更平滑、更适合物理系统）——最简单的替代方案是先记结论：作用相同、实现更简。
- 遗留问题（引出 TD3/SAC）：Critic 自举 + 确定性策略使 Q 容易过估计、训练后期可能崩溃（原文档 3.6(5) 与 5.4）。

## 3.2 TD3

**对应原文档 3.7。** 一句话：针对 DDPG 的三大痛点逐一打补丁（Twin Delayed DDPG）：

| 痛点 | TD3 补丁 | 代码位置 |
| --- | --- | --- |
| Q 过估计（max/自举的系统性正偏） | **双 Critic 取 min**：“两个裁判都打分，取低的那个” | ★ 补丁 1 |
| Actor/Critic 更新频率耦合震荡 | **延迟策略更新**：Critic 更新 2 次才更新 Actor 1 次 | ★ 补丁 2 |
| 策略对 Q 峰值过拟合 | **目标策略平滑**：目标动作上加截断噪声 | ★ 补丁 3 |

```python
# 文件名：3_2_td3.py
# ============================================================================
# 3.2 TD3 —— 给 DDPG 打三个补丁（对应原文档 3.7，Twin Delayed DDPG）
#   补丁 1：双 Critic 取 min（抑制 Q 过估计）
#   补丁 2：延迟策略更新（Critic 先练熟，再指导 Actor）
#   补丁 3：目标策略平滑（目标动作上加截断噪声）
# 运行：python 3_2_td3.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import BallEnv, ReplayBuffer, evaluate_ball, set_seed, soft_update

# ------------------------------- 超参数 -------------------------------------
EPISODES = 300
GAMMA = 0.95
LR_ACTOR = 1e-3
LR_CRITIC = 1e-3
BATCH_SIZE = 64
CAPACITY = 50000
WARMUP = 1000
TAU = 0.005
POLICY_DELAY = 2           # ★ 补丁 2：每 2 次 Critic 更新才更新 1 次 Actor
TARGET_NOISE = 0.2         # ★ 补丁 3：目标平滑噪声标准差
NOISE_CLIP = 0.5           # ★ 补丁 3：噪声裁剪范围
NOISE_START, NOISE_END = 0.2, 0.05   # 探索噪声（与 DDPG 相同）
HIDDEN = 64
SEED = 0


class Actor(nn.Module):
    """确定性策略 μ(s)：输出 1 维动作，tanh 压缩到 [-1,1]（与 DDPG 相同）。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, s):
        return torch.tanh(self.net(s))


class Critic(nn.Module):
    """动作价值 Q(s,a)（与 DDPG 相同；TD3 会实例化两个）。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


def train_td3(env):
    set_seed(SEED)
    actor = Actor()
    critic1, critic2 = Critic(), Critic()          # ★ 双 Critic（互相独立初始化）
    actor_t = Actor()
    critic1_t, critic2_t = Critic(), Critic()      # 对应的三个目标网络
    for t, o in [(actor_t, actor), (critic1_t, critic1), (critic2_t, critic2)]:
        t.load_state_dict(o.state_dict())          # 初始完全一致
    optim_a = torch.optim.Adam(actor.parameters(), lr=LR_ACTOR)
    optim_c1 = torch.optim.Adam(critic1.parameters(), lr=LR_CRITIC)
    optim_c2 = torch.optim.Adam(critic2.parameters(), lr=LR_CRITIC)
    buffer = ReplayBuffer(CAPACITY)

    returns, sigma, update_count = [], NOISE_START, 0
    for ep in range(EPISODES):
        s = env.reset()
        done, total_r = False, 0.0
        while not done:
            with torch.no_grad():
                a = float(actor(torch.as_tensor(s))) + np.random.normal(0.0, sigma)
            a = float(np.clip(a, -1.0, 1.0))
            s2, r, done = env.step(a)
            buffer.push(s, a, r, s2, float(done))
            s = s2
            total_r += r

            if len(buffer) >= WARMUP:
                bs, ba, br, bs2, bd = buffer.sample(BATCH_SIZE)
                bs = torch.as_tensor(bs); ba = torch.as_tensor(ba)
                br = torch.as_tensor(br); bs2 = torch.as_tensor(bs2)
                bd = torch.as_tensor(bd)

                # ================= 双 Critic 更新 =================
                with torch.no_grad():
                    # ★ 补丁 3：目标策略平滑——“别把动作死死贴在 Q 曲面的窄峰上”
                    noise = (torch.randn_like(ba) * TARGET_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
                    a2 = (actor_t(bs2) + noise).clamp(-1.0, 1.0)
                    # ★ 补丁 1：双 Critic 取 min——“宁可低估也不高估”
                    q1_next = critic1_t(bs2, a2)
                    q2_next = critic2_t(bs2, a2)
                    y = br + GAMMA * (1.0 - bd) * torch.min(q1_next, q2_next)
                loss_c1 = nn.functional.mse_loss(critic1(bs, ba), y)
                optim_c1.zero_grad(); loss_c1.backward(); optim_c1.step()
                loss_c2 = nn.functional.mse_loss(critic2(bs, ba), y)
                optim_c2.zero_grad(); loss_c2.backward(); optim_c2.step()

                # ================= ★ 补丁 2：延迟策略更新 =================
                #   “裁判先练熟，再指导演员”：用更准的 Q 去调策略，减少震荡
                update_count += 1
                if update_count % POLICY_DELAY == 0:
                    critic1.requires_grad_(False)
                    critic2.requires_grad_(False)
                    loss_a = -critic1(bs, actor(bs)).mean()   # 任选一个 Critic 提供梯度即可
                    optim_a.zero_grad(); loss_a.backward(); optim_a.step()
                    critic1.requires_grad_(True)
                    critic2.requires_grad_(True)
                    # 三个目标网络一起软更新（Actor 延迟，目标也同步延迟）
                    soft_update(actor_t, actor, TAU)
                    soft_update(critic1_t, critic1, TAU)
                    soft_update(critic2_t, critic2, TAU)

        returns.append(total_r)
        sigma = max(NOISE_END, sigma * 0.995)

    return actor, returns


if __name__ == "__main__":
    env = BallEnv(seed=1)
    actor, returns = train_td3(env)

    print("[3.2 TD3] episodes =", EPISODES)
    print("  avg return  first 30 episodes:", round(float(np.mean(returns[:30])), 1))
    print("  avg return   last 30 episodes:", round(float(np.mean(returns[-30:])), 1))

    avg_ret, avg_dist = evaluate_ball(
        lambda obs: float(actor(torch.as_tensor(obs)).detach()), n_episodes=20)
    print("  eval (20 fixed episodes): avg return =", round(avg_ret, 1),
          "| avg final distance =", round(avg_dist, 3))
```

**运行观察**：

- 与 3.1 DDPG 对比（实测评测）：回报略好（−167 vs −187）、最终距离同档（0.56 vs 0.44），但**训练过程更稳**（回合回报曲线抖动更小）；
- 可以故意把代码回退成单 Critic 版（删掉 critic2）感受差异：短训练下两者可能差不多，长训练下 TD3 的稳定性优势更明显。

**备注**

- 三个补丁的直觉（原文档 3.7 的表）：DDPG 像一个只听一位**爱吹捧的裁判**（过估计）的演员；TD3 请两位裁判取保守分、还故意把“完美动作”扣一点分，训练稳得多。
- 代价：网络数量翻倍（1 个 Actor + 2 个 Critic + 3 个目标网络 = 6 套网络）、多了 3 个调参项（delay、noise、clip）——工程上“稳定”是要花钱买的。
- 选型口诀（原文档 3.7 末尾）：连续动作任务若 DDPG 训不动/后期崩，第一个该换的就是 TD3。

## 3.3 SAC

**对应原文档 3.8。** 一句话：把“熵”写进目标函数的 off-policy 演员—评论家算法：普通 RL 只求回报最大，SAC 同时要求“**回报大 × 行为别太确定**”。

最大熵目标：\(J = \mathbb{E}\big[\sum_t \gamma^t\big(r_t + \alpha\,\mathcal{H}(\pi(\cdot|s_t))\big)\big]\)，其中 \(\mathcal{H}\) 是策略熵，\(\alpha\)（温度）可自动调节。

```text
两条路都能到家（回报相同）：普通算法收敛到其中一条；
SAC 保持两条路都在选——好处一：环境突变时还有备选（鲁棒）；
好处二：不会过早锁死在次优动作上（持续探索）。
```

**本实现包含 SAC 的三个关键工程点**：

1. **重参数化采样** \(a=\tanh(\mu+\sigma\varepsilon)\)：让梯度能穿过“随机采样”这一操作；
2. **tanh 换元修正**：算 log 概率时必须减去 Jacobian 项，否则熵算错；
3. **双 Q 取 min + 温度 α 自动调节**：与 TD3 同源的稳定器，外加“让 α 自己找平衡”。

```python
# 文件名：3_3_sac.py
# ============================================================================
# 3.3 SAC —— 最大熵 Actor-Critic（对应原文档 3.8，Soft Actor-Critic）
#   组件：随机策略（高斯 + tanh）+ 双 Q + 目标 Q + 温度 α 自动调节
# 运行：python 3_3_sac.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import BallEnv, ReplayBuffer, evaluate_ball, set_seed, soft_update

# ------------------------------- 超参数 -------------------------------------
EPISODES = 300
GAMMA = 0.95
LR = 3e-4                  # 网络学习率（SAC 常用 3e-4）
LR_ALPHA = 3e-4            # 温度 α 的学习率
BATCH_SIZE = 64
CAPACITY = 50000
WARMUP = 1000
TAU = 0.005
HIDDEN = 64
SEED = 0


class SquashedGaussianActor(nn.Module):
    """随机策略 π(a|s)：输出高斯分布的 μ 与 logσ，采样后 tanh 压缩到 (-1,1)。

    重参数化技巧：a = tanh(μ + σ·ε)，ε ~ N(0,1)。
    采样自带随机性（这就是内生的探索），而且梯度可以穿过采样回传到 μ、σ。
    """

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN,
                 log_std_min=-20, log_std_max=2):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu_layer = nn.Linear(hidden, act_dim)          # 均值 μ
        self.log_std_layer = nn.Linear(hidden, act_dim)     # 标准差的对数 logσ
        self.log_std_min, self.log_std_max = log_std_min, log_std_max

    def forward(self, s, deterministic=False):
        h = self.trunk(s)
        mu = self.mu_layer(h)
        log_std = self.log_std_layer(h).clamp(self.log_std_min, self.log_std_max)
        std = log_std.exp()
        if deterministic:
            return torch.tanh(mu)                            # 部署：用均值，去掉随机性
        eps = torch.randn_like(mu)
        x = mu + std * eps                                   # 重参数化采样
        a = torch.tanh(x)                                    # 压缩到 (-1,1)
        # ★ log π(a|s) = logN(x; μ,σ) − Σ log(1 − tanh²(x))（tanh 换元修正）
        var = std * std
        log_prob = -0.5 * ((x - mu) ** 2 / var + 2 * log_std + np.log(2 * np.pi))
        log_prob = log_prob.sum(dim=-1)
        log_prob -= torch.log(1 - a ** 2 + 1e-6).sum(dim=-1)
        return a, log_prob


class Critic(nn.Module):
    """Q(s,a)：SAC 同样实例化两个，走“双 Q 取 min”（与 TD3 同源）。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


def train_sac(env):
    set_seed(SEED)
    actor = SquashedGaussianActor()
    critic1, critic2 = Critic(), Critic()
    critic1_t, critic2_t = Critic(), Critic()
    critic1_t.load_state_dict(critic1.state_dict())
    critic2_t.load_state_dict(critic2.state_dict())
    optim_a = torch.optim.Adam(actor.parameters(), lr=LR)
    optim_c1 = torch.optim.Adam(critic1.parameters(), lr=LR)
    optim_c2 = torch.optim.Adam(critic2.parameters(), lr=LR)

    # ★ 温度 α 自动调节：log α 作为可学习参数（α = exp(log_alpha)）
    log_alpha = torch.tensor([0.0], requires_grad=True)     # α 从 1.0 起步
    optim_alpha = torch.optim.Adam([log_alpha], lr=LR_ALPHA)
    target_entropy = -1.0               # 目标熵的常用启发式 = −动作维度

    buffer = ReplayBuffer(CAPACITY)
    returns = []
    for ep in range(EPISODES):
        s = env.reset()
        done, total_r = False, 0.0
        while not done:
            # ---- 选动作：从当前策略直接采样（内生探索，熵正则也在鼓励它）---
            with torch.no_grad():
                a, _ = actor(torch.as_tensor(s))
            s2, r, done = env.step(float(a))
            buffer.push(s, float(a), r, s2, float(done))
            s = s2
            total_r += r

            if len(buffer) >= WARMUP:
                bs, ba, br, bs2, bd = buffer.sample(BATCH_SIZE)
                bs = torch.as_tensor(bs); ba = torch.as_tensor(ba)
                br = torch.as_tensor(br); bs2 = torch.as_tensor(bs2)
                bd = torch.as_tensor(bd)
                alpha = log_alpha.exp().detach()             # 当前温度（当常数用）

                # ================= 双 Q 更新 =================
                with torch.no_grad():
                    # ★ 目标：y = r + γ(1-done)·[ min(Q1',Q2') − α·logπ(a'|s') ]
                    #   “减 α·logπ”就是把熵奖励塞进自举目标（原文档 3.8 的最大熵目标）
                    a2, logp2 = actor(bs2)
                    q1n = critic1_t(bs2, a2)
                    q2n = critic2_t(bs2, a2)
                    y = br + GAMMA * (1.0 - bd) * (torch.min(q1n, q2n) - alpha * logp2)
                loss_c1 = nn.functional.mse_loss(critic1(bs, ba), y)
                optim_c1.zero_grad(); loss_c1.backward(); optim_c1.step()
                loss_c2 = nn.functional.mse_loss(critic2(bs, ba), y)
                optim_c2.zero_grad(); loss_c2.backward(); optim_c2.step()

                # ================= Actor 更新 =================
                # ★ 最大化 (Q − α·logπ) → 写成最小化 (α·logπ − Q)
                #   重参数化采样保证 logp 对 μ、σ 可导；Critic 临时冻结只提供梯度
                critic1.requires_grad_(False)
                critic2.requires_grad_(False)
                a_new, logp = actor(bs)
                q_new = torch.min(critic1(bs, a_new), critic2(bs, a_new))
                loss_a = (alpha * logp - q_new).mean()
                optim_a.zero_grad(); loss_a.backward(); optim_a.step()
                critic1.requires_grad_(True)
                critic2.requires_grad_(True)

                # ================= 温度 α 自动调节 =================
                #   α 的损失 = −logα·(logπ + 目标熵)：策略熵低于目标就调大 α，反之调小
                loss_alpha = -(log_alpha * (logp.detach() + target_entropy)).mean()
                optim_alpha.zero_grad(); loss_alpha.backward(); optim_alpha.step()

                # 目标网络软更新
                soft_update(critic1_t, critic1, TAU)
                soft_update(critic2_t, critic2, TAU)

        returns.append(total_r)

    return actor, returns


if __name__ == "__main__":
    env = BallEnv(seed=1)
    actor, returns = train_sac(env)

    print("[3.3 SAC] episodes =", EPISODES)
    print("  avg return  first 30 episodes:", round(float(np.mean(returns[:30])), 1))
    print("  avg return   last 30 episodes:", round(float(np.mean(returns[-30:])), 1))

    # 部署：随机策略取均值（deterministic=True）转成确定性控制律
    avg_ret, avg_dist = evaluate_ball(
        lambda obs: float(actor(torch.as_tensor(obs), deterministic=True).detach()), n_episodes=20)
    print("  eval (20 fixed episodes): avg return =", round(avg_ret, 1),
          "| avg final distance =", round(avg_dist, 3))
```

**运行观察**：

- 学习过程比 DDPG/TD3 更“佛系”但持续上升，后期波动小（随机策略对 Critic 误差不敏感）；
- 评测（20 个固定初值）：平均回报约 −152、平均最终距离约 0.58——与 DDPG（−187 / 0.44）、TD3（−167 / 0.56）同档；
- 想把“熵”的作用看得更清楚：把 `target_entropy` 改成 −3（要求更随机）再跑，训练后期小球仍能达标，但动作会“抖”得更厉害——部署时再去掉随机性。

**备注**

- 最大熵的直观好处（原文档 3.8）：两条路都能到家时，SAC 不会把概率全压在其中一条上——环境一变（某条路“修路”），另一条立刻可用，鲁棒性就是从这里来的。
- 三个“坑”都在代码里标了：重参数化（不重参数化梯度传不回去）、tanh 换元修正（漏掉 Jacobian 项 log 概率就错了）、双 Q 取 min（沿用 TD3 的防过估计）。
- 工程上 SAC 常是连续控制的“不折腾首选”（原文档 4.3 场景速查表）；代价是实现比 DDPG/TD3 更复杂（4 个网络 + 温度参数）。
- 与工程的联系：本工程选了 DDPG（简单、教学优先）+ 约束层保安全；若把 DDPG 换成 SAC，约束强制块的模式完全不变——安全层的设计是与算法解耦的。

## 3.4 MBPO

**对应原文档 3.11。** 一句话：先学一个**环境模型**，用它生成大量“虚拟经验”加速任意 off-policy 智能体（本示例的底层智能体就用 3.3 的 SAC）。

```text
真实交互 (s,a,r,s') ──► 训练环境模型 M(s,a)→(ŝ,r̂)
                             │
                             ▼  用 M 做 k=3 步短 rollout 生成虚拟经验
                    (ŝ,â,r̂,ŝ') ──► 与真实经验混合存入回放池
                             │
                             ▼
                    训练底层智能体（本示例：SAC）
```

**为什么只用模型做短 rollout**（原文档 3.11）：模型误差随预测步数**指数积累**，长程想象不可靠；
短程（1～5 步）的虚拟经验既便宜又够准——本示例取 k=3。

> 类比：驾校模拟器练车（虚拟经验便宜可量产）+ 真车路考（真实经验纠偏）。

```python
# 文件名：3_4_mbpo.py
# ============================================================================
# 3.4 MBPO —— 学环境模型生成虚拟经验，再喂给 SAC（对应原文档 3.11）
#   真实交互（每个大循环 1 个回合）→ 训练模型 → 生成虚拟经验 → SAC 更新
# 运行：python 3_4_mbpo.py
# ============================================================================
import numpy as np
import torch
import torch.nn as nn

from base_env import BallEnv, ReplayBuffer, evaluate_ball, set_seed, soft_update

# ------------------------------- 超参数 -------------------------------------
CYCLES = 100                # 大循环轮数（每轮 = 1 个真实回合 + 训练/生成/更新）
SAC_UPDATES_PER_CYCLE = 400 # 每轮 SAC 梯度更新次数（用混合数据）
MODEL_STEPS_PER_CYCLE = 200 # 每轮环境模型训练梯度步数
ROLLOUTS = 160              # 每轮从真实状态出发做多少个虚拟短 rollout
ROLLOUT_LEN = 3             # 短 rollout 长度 k（误差随步数指数积累，取小值）
GAMMA = 0.95
LR = 3e-4                   # SAC 学习率
LR_MODEL = 1e-3             # 环境模型学习率
BATCH_SIZE = 64
WARMUP = 1000
TAU = 0.005
HIDDEN = 64
SEED = 0
REWARD_SCALE = 10.0         # 奖励缩放：环境奖励大致到 −60，除 10 后与观测同量级，模型更好学


class DynamicsModel(nn.Module):
    """环境模型 M(s,a) → (ŝ', r̂)：先学“世界如何运转”，再用它造数据。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, obs_dim + 1),      # 输出：3 维下一观测 + 1 维奖励
        )

    def forward(self, s, a):
        out = self.net(torch.cat([s, a], dim=-1))
        return out[:, :-1], out[:, -1]           # (ŝ', r̂)


class SquashedGaussianActor(nn.Module):
    """SAC 的随机策略（与 3.3 完全相同的实现，直接复用）。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN,
                 log_std_min=-20, log_std_max=2):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu_layer = nn.Linear(hidden, act_dim)
        self.log_std_layer = nn.Linear(hidden, act_dim)
        self.log_std_min, self.log_std_max = log_std_min, log_std_max

    def forward(self, s, deterministic=False):
        h = self.trunk(s)
        mu = self.mu_layer(h)
        log_std = self.log_std_layer(h).clamp(self.log_std_min, self.log_std_max)
        std = log_std.exp()
        if deterministic:
            return torch.tanh(mu)
        eps = torch.randn_like(mu)
        x = mu + std * eps
        a = torch.tanh(x)
        var = std * std
        log_prob = -0.5 * ((x - mu) ** 2 / var + 2 * log_std + np.log(2 * np.pi))
        log_prob = log_prob.sum(dim=-1)
        log_prob -= torch.log(1 - a ** 2 + 1e-6).sum(dim=-1)
        return a, log_prob


class Critic(nn.Module):
    """SAC 的双 Q（与 3.3 相同）。"""

    def __init__(self, obs_dim=3, act_dim=1, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


def train_mbpo(env):
    set_seed(SEED)

    # ---- 环境模型 + 两个数据集：real（真实经验，训练模型）+ mix（混合经验，训练 SAC）
    model = DynamicsModel()
    optim_m = torch.optim.Adam(model.parameters(), lr=LR_MODEL)
    real_buf = ReplayBuffer(100000)
    mix_buf = ReplayBuffer(100000)

    # ---- 底层智能体：SAC 五件套（与 3.3 相同） --------------------------
    actor = SquashedGaussianActor()
    critic1, critic2 = Critic(), Critic()
    critic1_t, critic2_t = Critic(), Critic()
    critic1_t.load_state_dict(critic1.state_dict())
    critic2_t.load_state_dict(critic2.state_dict())
    optim_a = torch.optim.Adam(actor.parameters(), lr=LR)
    optim_c1 = torch.optim.Adam(critic1.parameters(), lr=LR)
    optim_c2 = torch.optim.Adam(critic2.parameters(), lr=LR)
    log_alpha = torch.tensor([0.0], requires_grad=True)
    optim_alpha = torch.optim.Adam([log_alpha], lr=LR)
    target_entropy = -1.0

    def train_model(steps):
        """用真实经验训练环境模型（回归任务：预测下一观测与缩放后的奖励）。"""
        for _ in range(steps):
            bs, ba, br, bs2, _ = real_buf.sample(BATCH_SIZE)
            bs = torch.as_tensor(bs); ba = torch.as_tensor(ba)
            bs2 = torch.as_tensor(bs2); br = torch.as_tensor(br) / REWARD_SCALE
            pred_s2, pred_r = model(bs, ba)
            loss = ((pred_s2 - bs2) ** 2).mean() + ((pred_r - br) ** 2).mean()
            optim_m.zero_grad(); loss.backward(); optim_m.step()

    def generate_virtual():
        """从真实经验随机抽起点，用当前策略 + 学到的模型做 k 步短 rollout。"""
        s, _, _, _, _ = real_buf.sample(ROLLOUTS)     # 起始观测（真实状态）
        s = torch.as_tensor(s)
        for _ in range(ROLLOUT_LEN):
            with torch.no_grad():
                a, _ = actor(s)                        # 用当前策略采样动作（自然的探索）
                s2_pred, r_pred = model(s, a)          # 模型预测下一步
                r_pred = r_pred * REWARD_SCALE         # 还原奖励尺度
            for i in range(ROLLOUTS):
                # done 恒为 False：短 rollout 不做终止判断（回合边界交给真实环境）
                mix_buf.push(s[i].numpy(), a[i].numpy(), float(r_pred[i]),
                             s2_pred[i].numpy(), False)
            s = s2_pred                                # 继续向前想象 k 步

    def sac_update():
        """一次 SAC 梯度更新（数据来自混合回放池）——与 3.3 相同，只是数据集不同。"""
        bs, ba, br, bs2, bd = mix_buf.sample(BATCH_SIZE)
        bs = torch.as_tensor(bs); ba = torch.as_tensor(ba)
        br = torch.as_tensor(br); bs2 = torch.as_tensor(bs2)
        bd = torch.as_tensor(bd)
        alpha = log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = actor(bs2)
            y = br + GAMMA * (1.0 - bd) * (torch.min(critic1_t(bs2, a2),
                                                    critic2_t(bs2, a2)) - alpha * logp2)
        loss_c1 = nn.functional.mse_loss(critic1(bs, ba), y)
        optim_c1.zero_grad(); loss_c1.backward(); optim_c1.step()
        loss_c2 = nn.functional.mse_loss(critic2(bs, ba), y)
        optim_c2.zero_grad(); loss_c2.backward(); optim_c2.step()

        critic1.requires_grad_(False); critic2.requires_grad_(False)
        a_new, logp = actor(bs)
        loss_a = (alpha * logp - torch.min(critic1(bs, a_new), critic2(bs, a_new))).mean()
        optim_a.zero_grad(); loss_a.backward(); optim_a.step()
        critic1.requires_grad_(True); critic2.requires_grad_(True)

        loss_alpha = -(log_alpha * (logp.detach() + target_entropy)).mean()
        optim_alpha.zero_grad(); loss_alpha.backward(); optim_alpha.step()

        soft_update(critic1_t, critic1, TAU)
        soft_update(critic2_t, critic2, TAU)

    returns = []
    sac_updates = 0          # 统计 SAC 侧梯度更新总次数（真实交互之外的“学习量”）
    for cycle in range(CYCLES):
        # ---- 1) 真实交互：跑 1 个真实回合（真实经验同时进两个池子）--------- 
        s = env.reset()
        done, total_r = False, 0.0
        while not done:
            with torch.no_grad():
                a, _ = actor(torch.as_tensor(s))
            s2, r, done = env.step(float(a))
            real_buf.push(s, float(a), r, s2, float(done))
            mix_buf.push(s, float(a), r, s2, float(done))
            s = s2
            total_r += r
        returns.append(total_r)

        # ---- 2) 用真实经验训练环境模型 -------------------------------------
        if len(real_buf) >= 500:
            train_model(MODEL_STEPS_PER_CYCLE)

        # ---- 3) 生成虚拟经验（短 rollout k=3 步）并存入混合池 ----------------
        if len(real_buf) >= 500:
            generate_virtual()

        # ---- 4) 用混合数据更新 SAC -----------------------------------------
        if len(mix_buf) >= WARMUP:
            sac_updates += SAC_UPDATES_PER_CYCLE
            for _ in range(SAC_UPDATES_PER_CYCLE):
                sac_update()

    return actor, real_buf, sac_updates, returns


if __name__ == "__main__":
    env = BallEnv(seed=1)
    actor, real_buf, sac_updates, returns = train_mbpo(env)

    print("[3.4 MBPO] cycles =", CYCLES,
          "| total REAL env steps =", len(real_buf),
          "| SAC gradient updates =", sac_updates)
    print("  avg return  first 10 cycles:", round(float(np.mean(returns[:10])), 1))
    print("  avg return   last 10 cycles:", round(float(np.mean(returns[-10:])), 1))

    avg_ret, avg_dist = evaluate_ball(
        lambda obs: float(actor(torch.as_tensor(obs), deterministic=True).detach()), n_episodes=20)
    print("  eval (20 fixed episodes): avg return =", round(avg_ret, 1),
          "| avg final distance =", round(avg_dist, 3))
```

**运行观察**：

- 注意打印的第一行：**真实交互只有 1 万步**（100 轮 × 100 步），而 SAC 梯度更新总计 3.8 万次（每轮 400 次、约 95 轮）——学习量是真实交互量的近 4 倍，多出来的部分主要由虚拟经验提供；
- 最终评测（20 个固定回合）：平均回报约 −137、平均最终距离约 0.45——与 3.3 节纯 SAC（−152 / 0.58）同档甚至略好，而真实交互只有纯 SAC 的约 1/3（SAC：300 回合 × 100 步 = 3 万步；MBPO：1 万步）；
- 可以把 `ROLLOUT_LEN` 从 3 改到 20 再跑：虚拟数据变多但质量下降，表现反而可能变差——亲手验证“误差指数积累”为什么限制 rollout 长度。

**备注**

- MBPO 的“模型”与前面算法完全不同：它学的是**环境动力学** \((s,a)\to(s',r)\)，而非策略或价值；模型只是“数据工厂”，最终决策仍由 SAC 负责（原文档 3.11 工作流）。
- 为什么短 rollout：模型误差每多预测一步就被放大一次（指数积累）；k=1～5 是“便宜”与“可信”的平衡点。
- 适用场景（原文档 4.3）：真机训练、化学实验等“**真实交互极贵、算力便宜**”的场合——用 GPU 时间换交互次数。
- 与本工程的深刻联系（原文档 3.11 末尾）：本工程“先学约束网络 h(x) 再用它指导 DDPG”，与 MBPO 同属“模型辅助 model-free RL”——只是学到的模型用途不同（MBPO 造数据，本工程造安全约束）。

# 第四部分：总结与速查

## 4.1 十一句话速记（每个算法“一句话实现”）

回头看，11 种算法在代码层面其实就是“几行核心更新”的差异：

| 算法 | 一句话实现 | 最核心的几行 | “数据集” |
| --- | --- | --- | --- |
| Q-Learning | 查表 + max 自举 | `Q[s,a] += α·(r + γ·max Q[s2] − Q[s,a])` | Q 表 |
| SARSA | 同上，max 换成实际动作 | `Q[s,a] += α·(r + γ·Q[s2,a2] − Q[s,a])` | Q 表 |
| DQN | 查表换网络 + 回放 + 目标网络 | `loss = MSE(Q(s,a), r + γ·max Q'(s',·))` | 回放池 |
| PG | 学策略分布，回报加权 log 概率 | `loss = −(logπ(a|s) · G)` | 轨迹 |
| AC | Critic 网络当基线（活的 V(s)） | `loss_a = −(G−V(s))·logπ； loss_c = (V(s)−G)²` | 轨迹 |
| DDPG | 确定性 Actor + Q 提供梯度 | `loss_a = −Q(s, μ(s))` | 回放池 |
| TD3 | DDPG + 双 Q min/延迟/平滑 | `y = r + γ·min(Q1', Q2')(s', ã)` | 回放池 |
| SAC | 目标加熵 + 双 Q + 自动 α | `y = r + γ·(min Q' − α·logπ)` | 回放池 |
| PPO | 裁剪重要性采样比 | `loss = −min(r·A, clip(r)·A)` | 一批轨迹 |
| TRPO | KL 硬约束（二阶优化） | `x ≈ H⁻¹g + 回溯线搜索` | 一批轨迹 |
| MBPO | 模型造虚拟数据喂 SAC | `训练 M → rollout k 步 → sac_update()` | 混合池 |

> 对照原文档 4.2 决策图：本表自上而下就是“由简到繁”的升级路线——遇到任务先选够用的最简算法，
> 不够再往下换（DDPG → TD3/SAC → MBPO），而不是一上来就上最复杂的。

## 4.2 验证与复现说明

- 本文档全部 11 段代码 + 公共基座均已实际运行验证过（Windows / Python 3.13 / numpy 2.4 / torch 2.9，CPU）；
  你机器上的数值会有微小差异（随机种子、torch 版本），但“是否学到、学到什么水平”的结论稳定；
- 建议运行顺序：先 `base_env.py` 自检，再按 2.1 → 3.4 的顺序逐个跑，边跑边对照本文“运行观察”与
  《强化学习背景与进阶知识-中文参考文档.md》对应章节；
- 每个脚本都打印“前段平均回报 / 后段平均回报”，这是最简单的学习曲线代理指标；连续动作算法还会
  用同一套固定种子评测集报告**平均最终距离**，可以直接横向对比算法好坏。

## 4.3 动手实验清单（改动一行，体会一个知识点）

| 章节 | 改什么 | 预期观察 |
| --- | --- | --- |
| 2.1 Q-Learning | `ALPHA` 0.5 → 0.1 | 学得慢但更平滑（学习率的两难） |
| 2.2 SARSA | `EPSILON` 0.1 → 0.3 | 路线更趋保守（探索风险被算进价值） |
| 2.3 DQN | 删掉目标网络（TD 目标用 online 算） | 训练明显变抖甚至发散（稳定性支柱） |
| 2.4 PG | 删掉基线那一行（`G` 减去近 50 回合平均值） | 方差变大、学得更慢，实测会锁死在贴墙路线（基线技巧） |
| 2.5 AC | `LR_CRITIC` 调大/调小 | Critic 太差会“乱点评”，Actor 跟着学坏 |
| 2.6 PPO | `TRAIN_EPOCHS` 6 → 30 | 后期容易训崩（裁剪只是兜底，不是万能） |
| 2.7 TRPO | `DELTA` 0.03 → 0.005 / 0.1 | 太小步子太慢；太大更新过猛、策略容易饱和（信赖域尺寸） |
| 3.1 DDPG | 探索噪声 σ → 0 | 确定性策略“不探索”，容易卡在次优（探索必要性） |
| 3.2 TD3 | `POLICY_DELAY` → 1 | 退化为 DDPG 风格，稳定性优势减弱 |
| 3.3 SAC | `target_entropy` → −3 | 策略更随机（熵正则的直观体验） |
| 3.4 MBPO | `ROLLOUT_LEN` 3 → 20 | 虚拟数据变多但质量下降（误差指数积累） |

---

> **配套阅读**：《强化学习背景与进阶知识-中文参考文档.md》第三部分（每个算法的原理、公式、优缺点）、
> 第四部分（选型指南）、第五部分（进阶专题：致命三要素、目标网络、过估计、安全 RL……）。
> 建议读法：先看原文档的原理 → 再看本代码的 ★ 核心行 → 动手改一个超参数 → 回看现象。
> 完成这四步，你就真正“拥有”了这 11 种智能体算法。

