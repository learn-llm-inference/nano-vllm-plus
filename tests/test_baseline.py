import unittest  # 使用标准库的测试框架和断言。
from types import SimpleNamespace  # 只构造 CPU 调度所需的配置字段。
from unittest.mock import patch  # 临时改变测试块大小并自动恢复。

from nanovllm.benchmark_stats import StepStats, summarize  # 分别构造输入步记录和检验聚合结果。
from nanovllm.engine.llm_engine import LLMEngine  # 让 CPU 用例覆盖正常引擎步进。
from nanovllm.engine.scheduler import Scheduler  # 用真实调度器验证等待、执行和抢占。
from nanovllm.engine.sequence import Sequence  # 用真实序列类型核对块表与 token 提交。
from nanovllm.sampling_params import SamplingParams  # 固定各用例的生成上限和 EOS 规则。


class FakeRunner:  # 用固定候选替代 GPU 前向。

    def __init__(self, token: int):  # 指定每步使用的候选 ID，可用普通 token 或 EOS。
        self.token = token  # 为后续每个请求保留固定候选。

    def call(self, method: str, seqs: list[Sequence], is_prefill: bool) -> list[int]:  # 模拟 runner 的 run 调用，两个阶段返回相同候选。
        assert method == "run"  # 测试只支持引擎调用模型的路径。
        return [self.token] * len(seqs)  # 每条已调度序列在原顺序上得到一个候选。


class BaselineTests(unittest.TestCase):  # 在 CPU 上验证真实调度、回收和统计。

    def make_engine(self, blocks: int, token_budget: int, token: int = 30):  # 返回可步进的小引擎和收到的步记录列表。
        block_size = patch.object(Sequence, "block_size", 2)  # 用两 token 一块的小样例便于核对边界。
        block_size.start()  # 在用例构建序列前统一类级块大小。
        self.addCleanup(block_size.stop)  # 即使断言失败也恢复正常参数。
        engine = LLMEngine.__new__(LLMEngine)  # 复用真实步进代码，跳过 GPU 与通信初始化。
        engine.scheduler = Scheduler(SimpleNamespace(  # 给真实调度器注入最小 CPU 配置。
            max_num_seqs=2, max_num_batched_tokens=token_budget, eos=99,  # 限制两条序列并指定该用例的步预算与 EOS。
            kvcache_block_size=2, num_kvcache_blocks=blocks,  # 让块管理器和序列使用同一个小块大小。
        ))
        engine.model_runner = FakeRunner(token)  # 保留正常调度和后处理，只替换模型输出。
        steps = []  # 用列表按序收集步快照。
        engine.step_observer = steps.append  # 收集每步的真实观测快照。
        return engine, steps  # 返回执行入口和待断言的观测记录。

    def test_split_and_prefix_hit(self):  # 验证部分 Prefill 与首次前缀复用的计数。
        engine, steps = self.make_engine(8, 3)  # 容量足够，三行步预算迫使五行 prompt 分块。
        first = engine.add_request([10, 11, 12, 13, 14], SamplingParams(max_tokens=1))  # 先完成 A 并发布前两个完整 KV 块。
        self.assertEqual(engine.step(), ([], 3))  # 第一步只有三行前向，没有完成请求。
        self.assertEqual(steps[0].committed_ids, ())  # 中间 chunk 的候选没有被提交。
        self.assertEqual(engine.step(), ([(first, [30])], 2))  # 补算两行后 A 得到首 token 即结束。
        self.assertEqual(steps[1].committed_ids, (first,))  # 只提交 A 的一个 token。
        second = engine.add_request([10, 11, 12, 13, 25], SamplingParams(max_tokens=1))  # B 共享前四个 token，末尾不同。
        self.assertEqual(engine.step(), ([(second, [30])], 1))  # B 只重算最后一个 prompt token。
        self.assertEqual(steps[2].prefix_hit_tokens, 4)  # 确实命中两个大小为二的完整块。
        self.assertFalse(engine.scheduler.block_manager.used_block_ids)  # 请求全部完成后没有块仍被引用。

    def test_preemption_and_resume(self):  # 在有限容量验证抢占与恢复命中分别入账。
        engine, steps = self.make_engine(3, 8)  # 只提供三个块，让两条请求争用最后一块。
        first = engine.add_request([10, 11], SamplingParams(max_tokens=2))  # A 的 prompt 正好填满一个块。
        second = engine.add_request([20, 21], SamplingParams(max_tokens=2))  # B 填满另一个块，且前缀与 A 不同。
        self.assertEqual(engine.step(), ([], 4))  # 同批完成两条 Prefill，生成长度都未达上限。
        self.assertEqual(steps[0].committed_ids, (first, second))  # 两个首 token 均提交并按调度顺序记账。
        self.assertEqual(engine.step(), ([(first, [30, 30])], -1))  # A 获得最后一个块并做单行 Decode。
        self.assertEqual(steps[1].preemptions, 1)  # B 缺块时只发生一次实际抢占。
        self.assertEqual(engine.step(), ([(second, [30, 30])], 1))  # B 重入 Prefill 后只补算一行并完成。
        self.assertEqual(steps[2].resume_hit_tokens, 2)  # B 被抢占后重新进队。原 prompt 的一个 2-token KV 块仍可用，所以只重算 1 行。
        self.assertTrue(engine.is_finished())  # 确认两条请求都已离开活动队列。
        self.assertFalse(engine.scheduler.block_manager.used_block_ids)  # 请求全部完成后没有块仍被引用。

    def test_eos_records_one_commit(self):  # 验证 EOS 只生成一次提交且没有 ITL。
        engine, steps = self.make_engine(3, 8, token=99)  # 让假模型首步产生配置中的 EOS。
        arrival = steps_start = 0  # 将相同逻辑起点传给请求与窗口统计。
        seq_id = engine.add_request([10, 11], SamplingParams(max_tokens=8))  # 最大八次输出，仍允许 EOS 提前结束。
        self.assertEqual(engine.step(), ([(seq_id, [99])], 2))  # 两行 Prefill 后直接提交 EOS 并完成。
        end = steps[0].end_ns  # 取该步的提交时间作为终态及窗口终点。
        result = summarize(steps, {seq_id: arrival}, {seq_id: end}, steps_start, end, 2)  # 用已知单请求事件计算各项指标。
        self.assertEqual(result["total_output_tokens"], 1)  # 记录实际一个 token，而非生成上限八个。
        self.assertEqual(result["itl_ms"], {"samples": 0, "p50": None, "p95": None, "p99": None})  # 单 token 请求没有相邻输出间隔。
        self.assertIsNone(result["decode_tok_s"])  # 没有 Decode 步，所以此项无分母。

    def test_known_timeline(self):  # 用手算时间线验证阶段分母和延迟分位数。
        ms = 1_000_000  # 毫秒换算为纳秒。
        steps = [  # 构造已知的四个步骤，分别覆盖 Prefill 和 Decode。
            StepStats("prefill", 0, 4 * ms, 4),  # 第一步四行输入，无正式输出。
            StepStats("prefill", 4 * ms, 8 * ms, 4, (1, 2), 4),  # 第二步四行输入、命中四个 token，两条请求出首 token。
            StepStats("decode", 8 * ms, 11 * ms, 2, (1, 2)),  # Decode 同批提交两条输出，请求 2 到终态。
            StepStats("decode", 11 * ms, 16 * ms, 1, (1,)),  # 最后只请求 1 再提交一次。
        ]
        result = summarize(steps, {1: 0, 2: 2 * ms}, {1: 16 * ms, 2: 11 * ms}, 0, 16 * ms, 12)  # 分开给予到达、终态、测量窗和 prompt 总量。
        self.assertEqual(result["prefill_tok_s"], 1000)  # 8 行除以 8 ms。
        self.assertEqual(result["decode_tok_s"], 375)  # 3 次 Decode 提交除以 8 ms。
        self.assertEqual(result["output_tok_s"], 312.5)  # 5 次总提交除以 16 ms。
        self.assertEqual(result["ttft_ms"], {"samples": 2, "p50": 6, "p95": 8, "p99": 8})  # 两条请求各取首次提交减到达。
        self.assertEqual(result["itl_ms"], {"samples": 3, "p50": 3, "p95": 5, "p99": 5})  # 合并请求内间隔 [3, 5] 与 [3]。
        self.assertEqual(result["e2e_ms"], {"samples": 2, "p50": 9, "p95": 16, "p99": 16})  # 两次终态分别在到达后 9 ms 和 16 ms。


if __name__ == "__main__":  # 直接执行该文件时进入独立入口。
    unittest.main()  # 运行此文件的全部基线用例。
