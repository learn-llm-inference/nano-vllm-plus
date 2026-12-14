from dataclasses import dataclass  # 用不可变数据类保存每步快照。
from math import ceil  # nearest-rank 分位数的秩向上取整。


@dataclass(frozen=True, slots=True)  # 冻结观测记录，防止后续步骤改写。
class StepStats:  # 一次同步推理的观测快照，供离线汇总。

    phase: str  # 取 prefill 或 decode，决定记入哪个阶段。
    start_ns: int  # 调度开始前的单调时钟时间，单位 ns。
    end_ns: int  # 后处理结束时的单调时钟时间，单位 ns。
    query_tokens: int  # 模型实际执行的有效输入行数。
    committed_ids: tuple[int, ...] = ()  # 每项对应一次正式输出，未提交时为空。
    prefix_hit_tokens: int = 0  # 新请求首次分配 KV 时，复用缓存而跳过计算的完整前缀 token 数。
    resume_hit_tokens: int = 0  # 被抢占的请求重新分配 KV 时，匹配到仍可用的完整前缀块而跳过计算的 token 数。
    preemptions: int = 0  # 本步实际发生的抢占次数。
    waiting: int = 0  # 提交后等待队列的长度。
    running: int = 0  # 提交后运行队列的长度。
    used_blocks: int = 0  # 已被活跃请求引用的物理块数，在调度完成后取样以覆盖本步新增块，在释放前取样以保留刚结束请求的占用。
    capacity_blocks: int = 0  # 调度器可用的块上限，用来判断占用离满载还有多远。它可以小于 GPU 上预分配的块数。


def _percentiles_ms(samples_ns: list[int]) -> dict[str, int | float | None]:  # 返回毫秒分位数与样本数，空样本的分位数为 None。
    ordered = sorted(samples_ns)  # 先排序，再按 nearest-rank 取值。
    return {  # 构建包含本次数据的输出字典。
        "samples": len(ordered),  # 保留样本量，避免把空分布看作 0 ms。
        **{  # 将各百分位的键值合并进统计结果。
            f"p{p}": ordered[ceil(p * len(ordered) / 100) - 1] / 1e6 if ordered else None  # 分位数秩从 1 起，取值后把 ns 换算为 ms。
            for p in (50, 95, 99)  # 同一口径返回 p50、p95 和 p99。
        },
    }


def summarize(  # 测量结束后，把步记录和请求时间汇总成指标。
    steps: list[StepStats],  # 已完成步骤，按运行顺序排列。
    arrivals_ns: dict[int, int],  # 序列 ID 到引擎接纳时刻的映射，单位 ns。
    finished_ns: dict[int, int],  # 序列 ID 到终态时刻的映射，单位 ns。
    start_ns: int,  # 测量窗口起点，包含接纳请求。
    end_ns: int,  # 测量窗口终点，包含所有步骤的间隔。
    prompt_tokens: int,  # 该轮接纳的 prompt 总长度，用作首轮命中率分母。
) -> dict:  # 返回可 JSON 序列化的汇总字典。
    prefill_ns = decode_ns = prefill_tokens = decode_tokens = 0  # 分别累积分阶段时间和工作量。
    commits: dict[int, list[int]] = {}  # 按序列 ID 保留各次实际输出的提交时间。
    for step in steps:  # 按执行顺序遍历步事件。
        elapsed = step.end_ns - step.start_ns  # 计算当步经过时间，单位 ns。
        if step.phase == "prefill":  # 本阶段按实际输入行计吞吐。
            prefill_ns += elapsed  # 只累计 Prefill 步的时间。
            prefill_tokens += step.query_tokens  # 只计模型实际执行的行，避免热缓存把 Prefill 计算吞吐虚增。
        else:  # 当前同步调度中，其余步骤均为 Decode。
            decode_ns += elapsed  # 只累计 Decode 步的时间。
            decode_tokens += len(step.committed_ids)  # Decode 吞吐按实际提交计，不计 Prefill 首 token。
        for seq_id in step.committed_ids:  # 只处理已提交的请求，跳过部分 Prefill 的候选。
            commits.setdefault(seq_id, []).append(step.end_ns)  # 同步引擎以步骤结束时刻代表可见提交时间。

    output_tokens = sum(map(len, commits.values()))  # 算上 Prefill 首 token 和所有 Decode 输出。
    hits = sum(step.prefix_hit_tokens for step in steps)  # 首轮命中率只统计新请求首次分配 KV 时跳过的 token。
    wall_ns = end_ns - start_ns  # 全程速率包含接纳和相邻步骤间的时间。
    return {  # 构建包含本次数据的输出字典。
        "prefill_query_tokens": prefill_tokens,  # 报告实际执行的 Prefill 输入行数。
        "decode_output_tokens": decode_tokens,  # 报告 Decode 阶段产出的 token 数。
        "total_output_tokens": output_tokens,  # 报告整个窗口提交的输出 token 数。
        "prefill_tok_s": prefill_tokens * 1e9 / prefill_ns if prefill_ns else None,  # 纳秒换成秒，无 Prefill 运行则留空。
        "decode_tok_s": decode_tokens * 1e9 / decode_ns if decode_ns else None,  # 只以 Decode 步耗时为分母。
        "output_tok_s": output_tokens * 1e9 / wall_ns if wall_ns else None,  # 以完整测量窗口为分母。
        "ttft_ms": _percentiles_ms([times[0] - arrivals_ns[key] for key, times in commits.items()]),  # 首次输出减入队时刻。
        "itl_ms": _percentiles_ms([  # 收集同一请求相邻输出的间隔。
            later - earlier for times in commits.values() for earlier, later in zip(times, times[1:])  # 只输出一次的请求不会产生 ITL 样本。
        ]),
        "e2e_ms": _percentiles_ms([end - arrivals_ns[key] for key, end in finished_ns.items()]),  # 终态减入队时刻。
        "prefix_hit_tokens": hits,  # 累计首次分配命中的 token 数。
        "prefix_hit_ratio": hits / prompt_tokens if prompt_tokens else None,  # 以接纳的原始 token 数计首轮复用比例。
        "resume_hit_tokens": sum(step.resume_hit_tokens for step in steps),  # 单独报告被抢占请求重新调度时省下的前向量，不纳入新请求的首轮命中率。
        "preemptions": sum(step.preemptions for step in steps),  # 用于解释 KV 紧张是否已经打断请求。高块占用本身只说明余量小。
        "peak_waiting": max((step.waiting for step in steps), default=0),  # 取各步提交后等待数的峰值。
        "peak_running": max((step.running for step in steps), default=0),  # 取各步提交后运行数的峰值。
        "peak_kv_blocks": max((step.used_blocks for step in steps), default=0),  # 取各步执行前的最高占用，结合容量和抢占次数判断是否受 KV 块限制。多个请求引用同一物理块时只计一块。
        "kv_capacity_blocks": steps[0].capacity_blocks if steps else 0,  # 提供峰值的对照上限，让不同容量下的相同块数可解释。无步骤时用 0。
    }
