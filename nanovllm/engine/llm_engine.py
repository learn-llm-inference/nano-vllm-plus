import atexit
from dataclasses import fields
from time import perf_counter, perf_counter_ns  # 保留原进度计时，另用纳秒时钟记录提交。
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.benchmark_stats import StepStats  # 引入引擎对外发送的步记录类型。
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, *, step_observer=None, **kwargs):  # 允许基准订阅完成步，默认沿用原推理路径。
        self.step_observer = step_observer  # 由引擎持有可选回调，测量时通常传列表 append。
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id  # 把生成的 ID 返回给基准关联到达与输出。

    def step(self):
        observer = self.step_observer  # 取本步的回调引用，下一步可换成其他观察器。
        if observer is not None:  # 只在观测开启时采集附加数据。
            start_ns = perf_counter_ns()  # 把调度、模型执行和结果提交都算进步耗时，便于用实际步延迟衡量引擎吞吐。
            prefix_before = self.scheduler.prefix_hit_tokens  # 调度器跨步累计命中量，先存起点才能隔离本步命中与预热历史。
            resume_before = self.scheduler.resume_hit_tokens  # 抢占后的请求可能在本步重新入队并命中，比较调度前后才能量出本步省下的重算。
            preemptions_before = self.scheduler.preemptions  # 抢占发生在 schedule 内，以步前后的差值衡量本步资源不足造成的抢占。

        seqs, is_prefill = self.scheduler.schedule()
        query_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else len(seqs)  # 后处理会清零计划长度，先保存实际计算的输入行数，供 Prefill 吞吐作分子。Decode 每个请求输入一行。
        num_tokens = query_tokens if is_prefill else -query_tokens  # 维持旧接口的符号约定。
        if observer is not None:  # 只在观测开启时采集附加数据。
            before = [seq.num_completion_tokens for seq in seqs]  # 中间 Prefill chunk 也可能返回候选，比较前后生成长度才能确认引擎实际提交了哪些输出。
            used_after_schedule = len(self.scheduler.block_manager.used_block_ids)  # 判断执行批次时离 KV 容量上限还有多少余量。调度已保留本步用块，后处理会释放刚结束的请求，回收后再数会漏掉这些执行时仍需要的块。

        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        if observer is not None:  # 只在观测开启时采集附加数据。
            end_ns = perf_counter_ns()  # 首 token 和相邻 token 的延迟以引擎提交为准，拿到模型候选时它还可能被后处理丢弃。
            scheduler = self.scheduler  # 从本引擎调度器获取缓存指标和队列状态。
            manager = scheduler.block_manager  # 读取本轮实际允许调度的物理块容量。
            observer(StepStats(  # 提交快照，观测完成后仍返回原 step 结果。
                phase="prefill" if is_prefill else "decode",  # 把布尔阶段转成记录使用的固定标记。
                start_ns=start_ns,  # 带上调度前的起点。
                end_ns=end_ns,  # 带上状态提交后的时刻。
                query_tokens=query_tokens,  # 转交后处理尚未清零时取出的实际前向行数。
                committed_ids=tuple(  # 只收集实际增加生成长度的请求 ID。
                    seq.seq_id for seq, count in zip(seqs, before, strict=True)  # 按当前批次的原始顺序逐请求对照。
                    if seq.num_completion_tokens > count  # 只有生成长度增加才产出可见 token，以免中间 Prefill chunk 虚增吞吐或提前记录 TTFT。
                ),
                prefix_hit_tokens=scheduler.prefix_hit_tokens - prefix_before,  # 预热累计量被前后差值消除。
                resume_hit_tokens=scheduler.resume_hit_tokens - resume_before,  # 用步前后的差值统计本步被抢占请求复用的前缀 token。
                preemptions=scheduler.preemptions - preemptions_before,  # 统计本次计划中实际驱逐的请求。
                waiting=len(scheduler.waiting),  # 提交后仍等待的请求数反映本步未消化的排队压力。
                running=len(scheduler.running),  # 只保留还要继续执行的请求，用于解释后续 Decode 的并发量。
                used_blocks=used_after_schedule,  # 沿用本步执行前快照，保留完成请求在释放之前对 KV 容量的占用。
                capacity_blocks=len(manager.blocks),  # 与 used_blocks 对照衡量容量余量。压力场景限制调度器能用的块数，GPU 张量仍按原大小预分配。
            ))
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
