import argparse  # 提供可复跑的命令行参数。
from dataclasses import asdict  # 将步记录转成 JSON 可序列化的字典。
import hashlib  # 为模型和 tokenizer 文件计算摘要。
import importlib.metadata  # 记录实际安装的推理依赖版本。
import json  # 读写固定请求清单和测量结果。
from math import ceil  # 用于分位数秩或 KV 所需块数向上取整。
from pathlib import Path  # 解析模型、请求清单与结果的本地路径。
import platform  # 记录操作系统与 Python 版本。
from random import Random  # 隔离负载生成的随机流。
from time import perf_counter_ns  # 用单调时钟记录请求与步骤的经过时间。

import torch  # 设置采样种子、读取 GPU 信息及保存 logits。

from nanovllm import LLM, SamplingParams
from nanovllm.benchmark_stats import summarize  # 测量完成后再集中计算吞吐和延迟。
from nanovllm.engine.block_manager import BlockManager  # 每轮重建块索引以隔离前缀状态。


def read_args():  # 解析实验参数并在启动模型前拒绝错误组合。
    parser = argparse.ArgumentParser(description="Nano-vLLM 同步推理基准")  # 创建基准的命令行入口。
    parser.add_argument("model", type=Path)  # 读取必需的本地权重目录。
    parser.add_argument("--output", type=Path, default=Path("benchmark-output"))  # 指定清单和结果的写入目录。
    parser.add_argument("--scenario", choices=("cold", "warm", "mixed", "pressure"), default="mixed")  # 选择要测的缓存、混合或压力条件。
    parser.add_argument("--workload", type=Path, help="读取以前保存的请求清单")  # 复用原始请求以做公平对照。
    parser.add_argument("--seed", type=int, default=0)  # 给请求生成和采样可复现的起点。
    parser.add_argument("--repeats", type=int, default=3)  # 独立重复测量以观察波动。
    parser.add_argument("--tp", type=int, default=1)  # 设置模型使用的张量并行度。
    parser.add_argument("--eager", action="store_true")  # 开启时关闭 CUDA Graph。
    parser.add_argument("--probe", action="store_true", help="保存采样前 logits，跳过性能测量")  # 选择单独运行数值对照。
    parser.add_argument("--compare-probe", type=Path, help="对照另一次保存的 logits.pt")  # 指定另一种配置导出的参考张量。
    parser.add_argument("--atol", type=float, default=0.1)  # 允许与数值大小无关的绝对误差。
    parser.add_argument("--rtol", type=float, default=0.01)  # 允许按参考值大小缩放的相对误差。
    args = parser.parse_args()  # 把 CLI 参数解析成配置对象。
    if args.repeats < 1 or not 1 <= args.tp <= 8:  # 限制轮次数和当前引擎支持的 TP 范围。
        parser.error("repeats 必须 ≥ 1，tp 必须在 [1, 8]")  # 避免传入无效配置后才启动昂贵的模型。
    if args.compare_probe and not args.probe:  # 基准吞吐模式不读 logits 文件。
        parser.error("--compare-probe 需要 --probe")  # 提示缺少用于生成对照数据的探针模式。
    if args.atol < 0 or args.rtol < 0:  # 容差必须为非负值。
        parser.error("容差必须非负")  # 在启动前单独报告容差错误。
    return args  # 把通过检查的配置交给主程序。


def checksum(path: Path) -> str:  # 对单个可读文件计算 SHA-256，便于识别权重版本。
    digest = hashlib.sha256()  # 初始化摘要计算器。
    with path.open("rb") as file:  # 按原始字节读取，离开代码块时关闭。
        while chunk := file.read(4 * 1024 * 1024):  # 每次最多读 4 MiB，避免整份权重进入内存。
            digest.update(chunk)  # 把本批字节累加到摘要。
    return digest.hexdigest()  # 返回可写进 JSON 的十六进制串。


def write_json(path: Path, data) -> None:  # 将配置、清单或指标保存成易读的 UTF-8 JSON。
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 覆盖目标文件并保留中文和末尾换行。


def model_metadata(llm: LLM, args) -> dict:  # 结合实测引擎配置和命令行参数生成实验清单。
    config = llm.model_runner.config  # 读取实际模型与容量配置。
    files = sorted(  # 按稳定顺序收集影响推理结果的文件。
        file for file in args.model.iterdir()  # 扫描所选本地模型目录。
        if file.is_file() and file.suffix in {".json", ".safetensors", ".model", ".txt"}  # 只摘要模型、配置与 tokenizer 相关文件。
    )
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "flash-attn")}  # 记录当前安装的主要推理依赖版本。
    return {  # 构建包含本次数据的输出字典。
        "model": str(args.model.resolve()),  # 保留权重的本地来源。
        "model_file_sha256": {file.name: checksum(file) for file in files},  # 按文件记录内容摘要，区分同名但内容不同的权重。
        "platform": platform.platform(),  # 记录宿主系统信息。
        "python": platform.python_version(),  # 标记执行 Python 的版本。
        "dependencies": versions,  # 保存推理依赖版本。
        "torch_cuda": torch.version.cuda,  # 记录 PyTorch 构建对应的 CUDA 版本。
        "gpus": [torch.cuda.get_device_name(rank) for rank in range(args.tp)],  # 保存每个 TP rank 的设备名称。
        "dtype": str(config.hf_config.dtype),  # 记录影响内存占用和数值误差的模型类型。
        "tp": args.tp,  # 标记张量并行度。
        "eager": args.eager,  # 记录是否强制走 eager。
        "block_size": config.kvcache_block_size,  # 记录每个 KV 块能保存多少 token。
        "allocated_kv_blocks": config.num_kvcache_blocks,  # 记录物理预分配容量。
        "max_model_len": config.max_model_len,  # 记录本次可接纳的最大上下文长度。
        "max_batch_tokens": config.max_num_batched_tokens,  # 记录单步的 token 预算。
        "max_num_seqs": config.max_num_seqs,  # 记录批次序列数上限。
        "seed": args.seed,  # 保存负载与采样复现所需的种子。
        "scenario": args.scenario,  # 区分本次负载的验证目标。
    }


def make_workload(args, block_size: int, vocab_size: int) -> list[dict]:  # 从场景或文件构建固定请求，每项含 tokens 和 max_tokens。
    if args.workload:  # 指定请求文件时直接用历史清单。
        return json.loads(args.workload.read_text(encoding="utf-8"))  # 保持原有 token ID、生成长度和请求顺序。

    generator = Random(args.seed)  # 用单独的随机流生成固定输入。
    if args.scenario == "pressure":  # 构造两条都需要跨块 Decode 的请求。
        return [{"tokens": [token] * block_size, "max_tokens": 2} for token in (1, 2)]  # 两条不同的一块 prompt，第 2 个输出前都需追加块。

    rows = []  # 按提交顺序收集请求。
    for index in range(16):  # 生成固定数量的离线请求。
        if args.scenario in {"cold", "warm"}:  # 两组共享相同清单，隔离缓存是否已预填这一变量。
            tokens = [index % vocab_size] + [  # 首 token 区分请求的前缀块。
                generator.randrange(vocab_size) for _ in range(block_size + 64)  # 填满一个前缀块并留下待计算的后缀。
            ]
        else:  # 每隔一条切换长短请求，让两类输入竞争同一调度队列。
            length = 64 if index % 2 == 0 else 1536  # 交错短、长输入，长输入超过单步预算。
            tokens = [generator.randrange(vocab_size) for _ in range(length)]  # 从合法词表范围内构造固定 token。
        rows.append({"tokens": tokens, "max_tokens": 16 if index % 2 == 0 else 64})  # 同时让输出预算分长短两组。
    return rows  # 按生成顺序返回完整请求清单。


def validate_workload(rows: list[dict], vocab_size: int, max_len: int, blocks: int, block_size: int) -> None:  # 提前检查词表、上下文和单个请求的 KV 容量。
    if not rows:  # 空清单无法形成可测的请求窗口。
        raise ValueError("负载至少需要一个请求")  # 在调度前报告无请求。
    for index, row in enumerate(rows):  # 对每个请求独立检查并保留错误索引。
        tokens = row["tokens"]  # 使用清单中已经分词的输入。
        budget = row["max_tokens"]  # 生成上限用于检查上下文和 KV 占用。
        if not tokens or any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):  # 拒绝空输入、非整数 token 与越界 ID。
            raise ValueError(f"请求 {index} 的 token 列表无效")  # 指出违反输入约束的请求。
        if type(budget) is not int or budget < 1 or len(tokens) + budget > max_len:  # 必须允许至少生成一个 token，且总长度不得超限。
            raise ValueError(f"请求 {index} 超出生成或上下文预算")  # 防止不合法样本卡住调度。
        if ceil((len(tokens) + budget - 1) / block_size) > blocks:  # 最后一个输出无需再次前向，KV 只需容纳此前的位置。
            raise ValueError(f"请求 {index} 无法在当前 KV 容量内单独完成")  # 拒绝独占所有块也跑不完的请求。


def drain(llm: LLM) -> None:  # 驱动已入队的预热请求至完成，保留下次可命中的前缀索引。
    while not llm.is_finished():  # 队列和运行序列都清空才退出。
        llm.step()  # 推进一个同步批次，丢弃预热输出。


def run_trial(llm: LLM, rows: list[dict], args, capacity: int, trial: int) -> dict:  # 隔离一轮负载并返回汇总，JSONL 名中包含 trial。
    scheduler = llm.scheduler  # 取得本轮使用的调度器，便于重建块索引。
    assert scheduler.is_finished()  # 只有没有活跃请求时才能替换块分配器。
    scheduler.block_manager = BlockManager(capacity, scheduler.block_size)  # 仅重建块索引，模型持有的 KV 张量保持原地址。

    if args.scenario == "warm":  # 在正式计时前先发布目标前缀。
        prefix_len = scheduler.block_size  # 每条预热请求准备一个完整前缀块。
        if any(len(row["tokens"]) <= prefix_len for row in rows):  # 至少要有一个后续 token 供真实前向使用。
            raise ValueError("热前缀场景的请求必须有完整前缀块和至少一个后续 token")  # 避免把完全命中误当作可执行的基准。
        for row in rows:  # 按固定顺序接纳清单中的请求或对应预热片段。
            llm.add_request(  # 向已有引擎提交用于填充前缀的请求。
                row["tokens"][:prefix_len + 1], SamplingParams(max_tokens=1, ignore_eos=True)  # 计算完整前缀加一行，完成后保留块哈希。
            )
            drain(llm)  # 让请求执行完成并归还引用。

    torch.manual_seed(args.seed)  # 预填后重置采样种子，使不同轮次使用同一初值。
    steps = []  # 用列表按序收集步快照。
    arrivals, finished = {}, {}  # 分别记录每条序列的到达和完成时间。
    output_tokens = 0  # 独立从最终结果计数，供核对步记录。
    start_ns = perf_counter_ns()  # 在正式接纳第一条请求前打开计时窗口。
    llm.step_observer = steps.append  # 让已完成每步把快照交给当前轮次。
    try:  # 执行操作，并确保退出时清理临时状态。
        for row in rows:  # 按固定顺序接纳清单中的请求或对应预热片段。
            arrival = perf_counter_ns()  # 在接纳当前请求前采样时钟。
            seq_id = llm.add_request(  # 记录可用于关联到达与输出的引擎 ID。
                row["tokens"], SamplingParams(max_tokens=row["max_tokens"], ignore_eos=True)  # 固定输入及生成上限，EOS 不改变基准长度。
            )
            arrivals[seq_id] = arrival  # 保存该请求排队时间。
        while not llm.is_finished():  # 队列和运行序列都清空才退出。
            outputs, _ = llm.step()  # 执行一步，终态结果用于更新完成表。
            for seq_id, tokens in outputs:  # 只处理本步真正完成的请求。
                finished[seq_id] = steps[-1].end_ns  # 同步步骤已通知观察器，直接取对应提交时间。
                output_tokens += len(tokens)  # 统计真实输出，无需根据 max_tokens 猜测。
        end_ns = perf_counter_ns()  # 最后一个请求完成后关闭窗口。
    finally:  # 确保成功和异常路径都会执行清理。
        llm.step_observer = None  # 结束或报错时解除绑定，避免后续运行写进旧轮次。

    summary = summarize(  # 在测量窗口外计算吞吐、延迟和缓存指标。
        steps, arrivals, finished, start_ns, end_ns,  # 同时传递按步记录与请求级时间。
        prompt_tokens=sum(len(row["tokens"]) for row in rows),  # 以本轮接纳的原始 prompt 总量计算命中率。
    )
    assert set(finished) == set(arrivals)  # 核对全部接纳请求都收到且仅记录其终态。
    assert summary["total_output_tokens"] == output_tokens  # 对照步内提交数和最终返回的 token 数。
    assert not scheduler.block_manager.used_block_ids  # 整轮排空后确认没有活跃块引用。

    with (args.output / f"steps-{trial}.jsonl").open("w", encoding="utf-8") as file:  # 在停表以后保存各步原始记录。
        for step in steps:  # 按执行顺序遍历步事件。
            file.write(json.dumps(asdict(step)) + "\n")  # 每个步骤写一行 JSON，便于重算。
    write_json(args.output / f"timing-{trial}.json", {  # 保存重算请求延迟与全程吞吐的输入。
        "start_ns": start_ns,  # 本轮接纳第一条请求前的时刻。
        "end_ns": end_ns,  # 本轮处理完所有请求后的时刻。
        "arrivals_ns": arrivals,  # 序列 ID 到接纳时刻的映射。
        "finished_ns": finished,  # 序列 ID 到最终提交时刻的映射。
    })
    return summary  # 把本轮聚合结果传回主程序。


def run_probe(llm: LLM, args, vocab_size: int, metadata: dict) -> None:  # 在固定 token 路径上比较采样前 logits。
    generator = Random(args.seed)  # 用单独的随机流生成固定输入。
    prompts = [[generator.randrange(vocab_size) for _ in range(12)] for _ in range(3)]  # 构造 3 条同长度输入，Decode 图使用有补齐的小桶。
    for tokens in prompts:  # 按固定顺序提交同一批探针请求。
        llm.add_request(tokens, SamplingParams(max_tokens=3, ignore_eos=True))  # 固定生成步数，不让早停改变对照路径。

    phases, logits = [], []  # 保存每步阶段及有效 logits。
    while not llm.is_finished():  # 队列和运行序列都清空才退出。
        seqs, is_prefill = llm.scheduler.schedule()  # 让正常调度器为本步保留 KV 和确定行序。
        logits.append(llm.model_runner.call("inspect_logits", seqs, is_prefill))  # 所有 TP rank 运行前向，rank 0 返回 CPU float32 的 [R, V]。
        phases.append(is_prefill)  # 保留对应步骤是 Prefill 还是 Decode。
        llm.scheduler.postprocess(seqs, [1] * len(seqs), is_prefill)  # 固定追加 token 1，避免采样差异改变下步上下文。

    payload = {  # 将模型和输入身份与探针结果绑定。
        "prompts": prompts,  # 保留原始 prompt 用于逐项核对。
        "phases": phases,  # 确保对照的是同一路径的对应阶段。
        "logits": logits,  # 每项是对应步骤的有效请求行与全词表。
        "model_file_sha256": metadata["model_file_sha256"],  # 确认两次运行加载相同版本的权重。
    }
    torch.save(payload, args.output / "logits.pt")  # 保存探针文件，供其他配置读取。
    if args.compare_probe:  # 只在指定参考文件时比较。
        reference = torch.load(args.compare_probe, map_location="cpu", weights_only=True)  # 在 CPU 加载参考张量和基本元数据。
        for key in ("prompts", "phases", "model_file_sha256"):  # 先对齐输入、步骤及模型，再比较浮点值。
            assert payload[key] == reference[key], f"探针对照的 {key} 不一致"  # 发现语义不同的运行就停止比较。
        errors = []  # 收集每步最大的误差及位置。
        for index, (value, expected) in enumerate(zip(logits, reference["logits"], strict=True)):  # 按步对齐，并检查两边步数相等。
            assert value.shape == expected.shape, f"探针第 {index} 步 logits 形状不一致"  # 拒绝广播不同的形状。
            error = (value - expected).abs()  # 逐请求、逐词表项计算绝对误差。
            largest = int(error.argmax())  # 取最大误差对应的展平索引。
            errors.append({  # 保留能复现误差的位置。
                "step": index,  # 标记出现偏差的步骤。
                "max_abs_error": float(error.flatten()[largest]),  # 读取该位置的误差值。
                "row": largest // error.shape[1],  # 以词表大小整除，得到有效请求行。
                "token_id": largest % error.shape[1],  # 以词表大小取余，得到词表 ID。
            })
        write_json(args.output / "logits-compare.json", errors)  # 先写定位信息，再用容差决定是否通过。
        for value, expected in zip(logits, reference["logits"], strict=True):  # 对每一步的同形张量做最终比较。
            torch.testing.assert_close(value, expected, atol=args.atol, rtol=args.rtol)  # 逐元素按绝对与相对容差验收。


def main() -> None:  # 初始化一次引擎，再选择计时模式或数值探针。
    args = read_args()  # 先解析参数并检查模式组合。
    args.output.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在。
    llm = LLM(  # 启动离线推理与配置所需的 TP worker。
        str(args.model),  # 交给正常模型加载路径。
        enforce_eager=args.eager,  # 按配置选择 eager 或 CUDA Graph。
        tensor_parallel_size=args.tp,  # 选择模型切分和设备进程数。
        max_num_batched_tokens=1024,  # 设置单步 token 预算，使长请求需要分块。
        max_num_seqs=32,  # 限制单批序列与图捕获的最大行数。
        max_model_len=2048,  # 限制本基准请求的上下文长度。
    )
    config = llm.model_runner.config  # 读取实际模型与容量配置。
    metadata = model_metadata(llm, args)  # 在计时外采集实际配置与模型摘要。
    write_json(args.output / "manifest.json", metadata)  # 保存比对性能或 logits 所需的配置。
    if args.probe:  # 独立执行正确性探针，不把 CPU 拷贝计入吞吐。
        run_probe(llm, args, config.hf_config.vocab_size, metadata)  # 在固定上下文中比较执行模式。
        return  # 跳过性能场景与性能计时路径。

    rows = make_workload(args, llm.scheduler.block_size, config.hf_config.vocab_size)  # 构造或者读取本轮固定输入。
    capacity = min(3, config.num_kvcache_blocks) if args.scenario == "pressure" else config.num_kvcache_blocks  # 压缩调度器可用块数以稳定触发抢占，保持模型及 CUDA Graph 配置相同，便于归因到 KV 容量。
    validate_workload(rows, config.hf_config.vocab_size, config.max_model_len, capacity, llm.scheduler.block_size)  # 在进队列前检查 token 与资源上界。
    write_json(args.output / "requests.json", rows)  # 保存实际输入 token 清单，供冷热场景与不同执行配置复跑。

    llm.add_request([1, 2, 3], SamplingParams(max_tokens=2, ignore_eos=True))  # 测量前至少运行一次真正的 Decode。
    drain(llm)  # 让请求执行完成并归还引用。
    results = [run_trial(llm, rows, args, capacity, trial) for trial in range(args.repeats)]  # 按固定清单重复独立测量。
    if args.workload is None:  # 内置清单具备下面三个可断言的特征。
        if args.scenario == "cold":  # 冷场景中前缀初始为空，各请求的前缀不同。
            assert all(row["prefix_hit_tokens"] == 0 for row in results)  # 确认测得的是冷命中条件。
        elif args.scenario == "warm":  # 预填同一清单的前缀块。
            assert all(row["prefix_hit_tokens"] > 0 for row in results), "块容量不足以保留热前缀"  # 真实命中才记作热实验。
        elif args.scenario == "pressure":  # 有限块内运行都要跨块的两条请求。
            assert all(row["preemptions"] > 0 for row in results)  # 确认真正触发了抢占。
    write_json(args.output / "summary.json", results)  # 保存所有轮次的聚合指标。
    print(json.dumps(results, ensure_ascii=False, indent=2))  # 在终端回显概要。


if __name__ == "__main__":
    main()
