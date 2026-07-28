# 意图持久性分型（弹性偏移 vs 塑性迁移）对照实验
#
# 验证痛点：ITMPRec 只追踪意图向目标移动了多远，从不追问这个移动能维持多久。
# 系统在弹性偏移上过早兑现目标（推荐被拒、损害信任），在塑性偏移上过度保守（浪费轮数）。
#
# 验证方案：基于意图轨迹的回弹模式对偏移做持久性分型，
# 弹性偏移先巩固再兑现，塑性偏移立即兑现。
#
# 对比：baseline（ITMPRec 式，达到阈值即兑现） vs typed（分型策略）
# 指标：目标接受率、平均轮数、过早兑现失败率


import json
import os
import random
import sys


_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)  # itmprec_prototype
_parent_root = os.path.dirname(_project_root)  # wangyutong
for _p in (_project_root, _parent_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from itmprec_prototype.core.intent import IntentTracker
except Exception:
    from core.intent import IntentTracker


NUM_EPISODES = 300          # 每组实验的episode数
MAX_TURNS = 14              # 最大对话轮数
CASH_IN_THRESHOLD = 0.80    # 意图进度达到该值，系统判定可以兑现目标
PULL_GAIN = 0.30            # 每轮有效牵引带来的意图推进基准值
ASK_GAIN = 0.15             # 首轮ask获得的初始意图信息
ELASTIC_DECAY = 0.15        # 弹性用户在非牵引轮的意图回弹基准值
PLASTIC_DECAY = 0.0         # 塑性用户不回弹
CLARIFY_PROB = 0.70         # 牵引一轮后进入澄清轮（非牵引）的概率
ACCEPT_BAR = 0.78           # 用户接受目标推荐所需的实时意图下限
PREMATURE_BAR = 0.68        # 兑现被拒时意图低于该值，记为过早兑现失败
SEED = 42


class SimUser:
    '''模拟用户。kind 为 elastic 或 plastic。
    意图进度 pos 取值 0 到 1，0 表示远离目标，1 表示完全到达目标。'''

    def __init__(self, kind, rng):
        self.kind = kind
        self.rng = rng
        self.pos = 0.0

    def on_ask(self):
        # ask 轮：用户回答问题，系统获得初始偏好信息，无回弹
        self.pos = min(1.0, self.pos + ASK_GAIN * self.rng.uniform(0.8, 1.2))

    def on_pull(self):
        # 牵引轮：系统推荐中间物品，意图向目标推进
        self.pos = min(1.0, self.pos + PULL_GAIN * self.rng.uniform(0.8, 1.2))

    def on_idle(self):
        # 非牵引轮（澄清轮或兑现间隙轮）：弹性用户回弹，塑性用户保持
        if self.kind == "elastic":
            decay = ELASTIC_DECAY * self.rng.uniform(0.7, 1.3)
        else:
            decay = PLASTIC_DECAY
        self.pos = max(0.0, self.pos - decay)

    def accept_target(self):
        # 是否接受目标推荐，取决于兑现那一刻的实时意图
        return self.pos >= ACCEPT_BAR


def run_episode(user, policy):
    '''跑一段完整对话，返回 (是否命中, 轮数, 是否过早兑现失败)'''
    tracker = IntentTracker()
    tracker.initialize(0, "sim user", [])
    state = tracker.states[0]

    # 第1轮：ask 澄清初始偏好
    user.on_ask()
    state.progress_trace.append(user.pos)
    turns = 1

    while turns < MAX_TURNS:
        if user.pos >= CASH_IN_THRESHOLD:
            # 系统判定可以兑现目标
            if policy == "typed" and tracker.classify_shift(0) == "elastic":
                # 分型策略：轨迹显示该用户有回弹记录，先巩固再兑现
                turns += 1
                user.on_pull()  # 巩固轮：再牵引一次把意图顶回高位
                state.progress_trace.append(user.pos)
            else:
                # baseline 或分型判定为塑性：间隙轮后直接兑现
                turns += 1
                user.on_idle()  # 间隙轮：组织推荐语言的一轮，弹性用户在此回弹
                state.progress_trace.append(user.pos)
            accepted = user.accept_target()
            premature = (not accepted) and user.pos <= PREMATURE_BAR
            return accepted, turns, premature

        # 意图未达阈值，继续推进：牵引轮与澄清轮交替
        turns += 1
        user.on_pull()
        state.progress_trace.append(user.pos)
        if turns >= MAX_TURNS:
            break
        if user.rng.random() < CLARIFY_PROB:
            turns += 1
            user.on_idle()
            state.progress_trace.append(user.pos)

    # 超过最大轮数仍未兑现，记为失败
    return False, turns, False


def run_group(kind, policy, n=NUM_EPISODES, seed=SEED):
    rng = random.Random(seed)
    hits, turn_list, premature = 0, [], 0
    for i in range(n):
        user = SimUser(kind, rng)
        accepted, turns, pre = run_episode(user, policy)
        if accepted:
            hits += 1
            turn_list.append(turns)
        if pre:
            premature += 1
        # 每 50 个 episode 输出一次进度，便于观察是否真卡住
        if (i + 1) % 50 == 0:
            print(f"  [{kind}/{policy}] 已完成 {i + 1}/{n} episodes", flush=True)
    avg_turns = sum(turn_list) / len(turn_list) if turn_list else 0.0
    return {
        "user_type": kind,
        "policy": policy,
        "episodes": n,
        "accept_rate": hits / n,
        "avg_turns": round(avg_turns, 2),
        "premature_fail_rate": premature / n,
    }


def main():
    print("=" * 78, flush=True)
    print("意图持久性分型对照实验启动", flush=True)
    print(f"参数: episodes={NUM_EPISODES}, max_turns={MAX_TURNS}, seed={SEED}", flush=True)
    print("=" * 78, flush=True)

    results = []
    for kind in ("elastic", "plastic"):
        for policy in ("baseline", "typed"):
            print(f"\n[开始] {kind} 用户 + {policy} 策略", flush=True)
            results.append(run_group(kind, policy))
            print(f"[完成] {kind} 用户 + {policy} 策略", flush=True)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "elasticity_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 打印对比表
    print("=" * 78)
    print("意图持久性分型对照实验结果")
    print("=" * 78)
    header = f"{'用户类型':<10}{'策略':<12}{'目标接受率':<12}{'平均轮数':<10}{'过早兑现失败率':<14}"
    print(header)
    print("-" * 78)
    name_map = {"elastic": "弹性用户", "plastic": "塑性用户",
                "baseline": "baseline", "typed": "分型策略"}
    for r in results:
        print(f"{name_map[r['user_type']]:<10}{name_map[r['policy']]:<12}"
              f"{r['accept_rate']:<12.2%}{r['avg_turns']:<10}{r['premature_fail_rate']:<14.2%}")
    print("-" * 78)
    print(f"结果已保存: {out_path}")

    # 打印结论提示
    e_base = next(r for r in results if r["user_type"] == "elastic" and r["policy"] == "baseline")
    e_typed = next(r for r in results if r["user_type"] == "elastic" and r["policy"] == "typed")
    print()
    print("关键对比（弹性用户组）：")
    print(f"  过早兑现失败率: baseline {e_base['premature_fail_rate']:.2%} -> 分型策略 {e_typed['premature_fail_rate']:.2%}")
    print(f"  目标接受率:     baseline {e_base['accept_rate']:.2%} -> 分型策略 {e_typed['accept_rate']:.2%}")


if __name__ == "__main__":
    main()
