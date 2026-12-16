# 推理引擎已死：把任意 PyTorch 模型自动变成高速推理系统

今天，推理引擎死了。也许是昨天。我不知道。

我们刚把 InferGen 挂上了 arXiv（*No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*，[arXiv:2612.18018](https://arxiv.org/abs/2612.18018)）。拿一份未修改的 PyTorch 模型和权重，不改源码，不用等任何引擎适配，30 秒就能编译出原生速度的推理实现。

听着像魔法一样的东西成为了现实。

这个项目说来话长。

几个月前我加入了宽德，在做训练之余兼职做点确定性评测。当时，曲哲提了个需求，问新架构一出来系统能不能自动支持上，把评测正确跑通。我跟广荣当时觉得不太现实，因为 KV cache 和新算子似乎没法自动适配。纯给 agent 许愿，实现错了谁能知道呢？如果 inference support 写错了，那评测是要出大问题的。想了想，那不如把 recompute 当作 baseline 来校对 agents 写的推理支持吧，慢是慢了“点”，但它能保证正确性啊。于是事情就这么搁置了。

我的习惯是经常同时思考各种问题。

其中一个问题是，预训练模型的 loss 和下游表现是什么关系呢，怎么预测呢？这个问题并非没有人研究，但我感觉大家往往看的是换数据或训练阶段的影响，很少尝试换各种模型架构，于是我拿社区的 Modded-NanoGPT 自己训了一堆变体，里面不少架构 loss 降得飞快，但感觉下游表现未必能有多好。那测测下游表现吧，欸，不好意思，纯 recompute 慢得测不动，您还就得写 inference support，老老实实地实现 decode。当年射出的子弹正中眉心。

于是，当时我思考的另一个问题是，怎么保证 agents 写出来的 kernel 是正确的呢？之前虽然已经有 Volta、RESOLVE 这类工作，但我觉得离真正能用还差得远，于是自己开始研究。结果正当我研究着呢，突然，CMU Catalyst 组发布了 SentryWard，随后 TensorRace、TensorLean 等针对生产级 GPU kernel 的形式化验证工作接连冒出来，把这个领域一点点 solve，当然，我个人认为这个领域至今还没有彻底 solved。

瞌睡给了个枕头，那就写 inference support 吧。可惜仍然有 gap：怎么自动识别 prefix cache 呢？还是有 gap 啊，做懒人实在太难了。

所以，某个周末，我独自躺在陆家嘴办公室的椅子上，对着窗外的环球金融中心（奇怪的是这个角度偏偏看不到东方明珠），开始继续思考这些有的没的问题了。

PyTorch forward 里到底在说什么，它的逻辑跟 prefill 有什么区别，prefill 跟 decode 的关系又是什么？

我醒悟到，哦，原来三者的核心逻辑是完全一样的，所以训推不一致才是一个应该被解决也可以被解决的问题。

OK，那既然是一样的逻辑，为什么有了训练代码里的 PyTorch forward，我们还需要 prefill 和 decode 呢？又为什么有了 prefill 还要写 decode 呢？

想想看，训练里面，哪怕有 Megatron 这种高度依赖手工优化的框架，Autograd 和 TorchTitan 仍然有一席之地。可推理呢，却连一个 TorchTitan 级别的 baseline 都没有，代价就是要评估一个新的 model arch，我们只能一样的逻辑写三遍。

这个世界不应该是这样的。推理不应该是这样的。Something must be wrong。

沿着这个想法我开始进一步思考：prefill 跟 forward 要计算的逻辑完全一样，decode 无非是多了个 KV cache，或者更通用地说是 state cache；所以，prefill 时其实也要额外吐出缓存，本质上是要识别出哪些能被缓存复用、哪些必须重算……

我有种 déjà vu，隐约觉得这种结构我肯定在哪见过，却死活叫不出名字。

当年玻恩盯着海森堡那套非交换乘法规则，反应过来这就是矩阵。我盯着这套逻辑，想着想着突然想通了：prefill 就是非流式的 decode，decode 就是流式的 prefill；forward 或者说 recompute 就是批处理，prefill 加 decode 就是流处理。

我们真正想做的，其实就是把批处理自动转换为流处理。

这一刻我知道问题已经解决了，因为我清楚地知道从批处理自动转换为流处理这背后是有完整的增量计算代数理论的。我想起了五年前看的那些流处理论文，包括 Noria、Timely Dataflow、Differential Dataflow，然后花了两个小时复习了一下，基本把整个项目想清楚了。

剩下的就是比较确定性的工程问题了。

先用 `torch.export` 把未修改的全序列 PyTorch `forward` 展平成底层 ATen 图。不管上层模型怎么魔改、Python 封装写得多绕，落到 ATen 里就只剩有限个纯函数式的基础 tensor op（matmul、slice、softmax、conv、cumsum 等），shape、time axis 和数据依赖全部摊开在图上，没有任何模型外壳。编译器压根不需要认识模型名字，沿图把算子分成三类就行：

* Token-local ops：只跑当前新 token；
* History reads（Attention、sliding window、short conv 等）：先做静态 prefix stability 证明（确认旧前缀不会被新 token 改写），再推导出最小 retention window 来做缓存复用；
* Recurrent / scan 类算子（linear attention、SSM 等）：用 SymPy 做 symbolic factorization，把原本 O(t) 的全历史扫描压成 O(1) 的 fixed-size recurrent state。

拿下面架构图里那 5 行玩具模型举个例子：

```python
# 输入：未修改的全序列 PyTorch forward()
def forward(self, X):
    Q, K, V = self.project(X)
    A = window_attn(Q, K, V, w)
    B = full_attn(Q, K, V)
    C = torch.cumsum(V, dim=0)
    return self.out_proj(A + B + C)
```

InferGen 会自动推导出对应的增量 `step()` 和持久化状态：

```python
# 输出：自动推导出的增量 step()（示意）
def step(self, x_t, state):
    q_t, k_t, v_t = self.project(x_t)               # token-local
    K, V = state.shared_kv_pool.append(k_t, v_t)    # 共享 producer -> 合并进同一份 KV pool
    A = window_attn(q_t, K[-w:], V[-w:])            # retention = w
    B = full_attn(q_t, K, V)                        # retention = 全前缀 -> 并集为全前缀
    state.carry = state.carry + v_t                 # SymPy O(t) -> O(1) 递推（savepoint COW）
    return self.out_proj(A + B + state.carry)
```

短短 5 行就把编译器各阶段全触发了一遍。再比如 linear attention 里常见的 `y_t = q_t @ (sum_{i<=t} k_i^T v_i)`，全序列 `forward` 写的是对历史做 `cumsum`，每步 O(t)。ATen 图里抓出来之后，SymPy 把跟当前步 `q_t` 无关的 `S_t = S_{t-1} + k_t^T v_t` 提出来，输出变成 `q_t @ S_t`，直接就成了 O(1) 的状态递推。

解决了单步增量，接下来是系统层的 state management。编译器先识别出共享同一个 producer 的不同分支，把它们的 KV 缓存合并到同一份 paged KV pool 里，再把整网所有异构状态的 recoverability 集合取交集，算出精确的 prefix recovery 边界。Attention 的 KV cache 是可逆的，prefix 回退只要把多出来的 token 直接 truncate 掉就行；但 SSM 或 linear attention 的状态把整段历史揉进了一个固定矩阵，没法从中间切回去，所以只能在 savepoint 上做 COW。

热点子图按图结构匹配，过 equivalence certification 才替换成 fused kernel，过不了就 fail-closed 回退，最后生成接入 Native、vLLM、SGLang 和 HF Transformers 的 stateful execution plan。这套边界跟 PyTorch Autograd 是一样的，用标准 PyTorch op 拼的新模型不用加任何新 rule，只有遇到看不穿的 opaque custom op，或者想给新 primitive 绑 fused kernel 时，按 op 级补一次就行。一开始想过把自动调参、kernel agent 也塞进去，后来整块砍了，那些是通用问题，没必要重复造轮子。

![InferGen 三阶段架构总览](/assets/infergen/overview.png)

后面又把 HF 上全部 183 个 causal 架构族都扫通了，顺手把编译耗时压了下来，接入了 vLLM、SGLang 和 Transformers 后端。跑完评测，在没有原生引擎支持的新模型上，相比编译后的全序列重算，吞吐最高提升了 789.1 倍（相比手写串行增量 decoder 最高也快了 78.0 倍）；在已有支持的成熟模型上，自动推导出的执行计划不仅直接 1:1 打平了手写 vLLM（几何平均 1.00x），在 LFM2-2.6B 这种混合架构上甚至反超了原生 SGLang 9%～18%。上面这些还只是论文里的数字，写完论文之后我又给原生后端补上了 Rust single-table scheduler、single packed pinned H2D，以及基于 Rust Radix Cache 的 on-GPU prefix snapshot pool 和 COW，整个后端跑得又快了不少。

![无原生引擎支持的新模型端到端吞吐对比](/assets/infergen/e2e_new.png)

![6 个异构成熟大模型上 InferGen 与原生 vLLM 吞吐对比](/assets/infergen/e2e_native.png)

系统跑通后开始打磨论文。苗旭鹏老师（[@Hsword](https://zhuanlan.zhihu.com/people/miao-xu-peng)）在编译和推理系统上经验丰富，确保整篇文章始终“风筝不断线”；刘俊林老师深度参与了整篇写作，写出来的 Introduction、Background 和 Motivation 完全是艺术品；邱怡轩老师则反复通读全文，抠出了各种藏得很深的问题。

在这个过程里，我们也渐渐理清了背后的矛盾，发现推理在模型研发中日益重要。预训练探索期，人和 agents 每天都在训魔改新变体，训完马上要跑生成式评测；到了 RL 后训练，推理直接卡在训练循环里采 rollout，没推理支持连后训练都启动不了；再到发布侧，除了大厂旗舰能靠提前几周联调拿到 Day-0 支持，像 Differential Transformer、Looped Transformer 这类新架构根本排不上队，甚至 Ouro 这种曾被支持过的模型也会因为维护成本被引擎主线删掉。

我们把这种“拿到一份新模型代码和权重，手头没有现成引擎适配，但立刻就要跑起正确高效推理”的刚需，定义成了 ad hoc inference。名字的灵感来自我本科时学的 ad hoc network 以及四年前读过的 ad hoc transaction。

我渐渐领会到，推理世界似乎分成阴阳两极：一头是 DeepInfer 这种极致特化引擎，把主流模型优化到极致，将所有人拖入了 benchmark war 里；另一头就是 ad hoc inference，负责稳住全局的长尾架构与日常探索，让模型能有基本的推理能力。过去 vLLM 和 SGLang 想靠人力同时扛住这两头，结果一直被这两种相反的张力来回撕扯，为了腾出精力应付主流模型，既无法支持所有模型，也对冷门模型的 PR 漠不关心，还不断从支持列表里删除 Ouro 等“小众”模型。

更重要的是，ad hoc inference 也恰恰是通向“极致特化”那一极的起点。就算你要派 kernel agent 或者工程团队去死磕某个新架构、压榨出类似 DeepInfer 的极限性能，第一步也必须有一个数学上保证正确的状态化推理 baseline，用来做等价验算、对齐和性能起步对比。否则连 decode 状态流都没拆出来，kernel agent 拿什么去优化，又拿什么去证明自己没写错？

退一步说，即便未来这套能力像很多 agent harness 一样被直接训进更强的基座模型里，它在这之前帮社区立住一套干净的抽象和验证基准，也就值了。

进一步想，推理引擎拆到最底无非就是数据侧和计算侧。现在各种 kernel agents 都在尝试解决计算侧，底层算子的正确性再交给形式化 verifier 证明。但从 kernel agent 到一个完整的推理引擎，中间其实还隔着一道巨大的 gap：数据侧那些 KV cache 和 state management 谁来管？

某种意义上，InferGen 正是从 kernel agent 通往推理引擎的那个 missing piece。把这两块拼到一起，似乎直接就能凑出一个完整的推理引擎了。

当计算侧和数据侧都在走向自动化，说“推理引擎死了”固然带点玩梗，可手写模型适配成为历史，这何尝不是正在发生的现实？

调度和生态不会消失，但那个旧时代已经到头了。今天，也许是昨天，它确实死了。

## References

1. Ting Sun et al., *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*: [https://arxiv.org/abs/2612.18018](https://arxiv.org/abs/2612.18018)
2. Benjamin Driscoll et al., *Equivalence Checking of ML GPU Kernels*（Volta）: [https://arxiv.org/abs/2511.12638](https://arxiv.org/abs/2511.12638)
3. Sebastian Burckhardt et al., *RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof*: [https://arxiv.org/abs/2610.05683](https://arxiv.org/abs/2610.05683)
4. Mengdi Wu et al., *SentryWard: Formal Verification of Warp-Specialized GPU Kernels*: [https://arxiv.org/abs/2611.33817](https://arxiv.org/abs/2611.33817)
5. Ganxiang Yang et al., *TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels*: [https://arxiv.org/abs/2612.03145](https://arxiv.org/abs/2612.03145)
6. Wei Qiang et al., *TensorLean: Formal Verification of Production GPU Kernels*: [https://arxiv.org/abs/2612.05654](https://arxiv.org/abs/2612.05654)
7. Keller Jordan et al., *modded-nanogpt: Speedrunning the NanoGPT Baseline*: [https://github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
8. Wanchao Liang et al., *TorchTitan: One-Stop PyTorch Native Solution for Production Ready LLM Pretraining*（ICLR 2025）: [https://arxiv.org/abs/2410.06511](https://arxiv.org/abs/2410.06511)
9. Mohammad Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*: [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
10. Jon Gjengset et al., *Noria: dynamic, partially-stateful data-flow for high-performance web applications*（OSDI 2018）: [https://www.usenix.org/conference/osdi18/presentation/gjengset](https://www.usenix.org/conference/osdi18/presentation/gjengset)
11. Derek G. Murray et al., *Naiad: A Timely Dataflow System*（SOSP 2013）: [https://doi.org/10.1145/2517349.2522738](https://doi.org/10.1145/2517349.2522738)
12. Frank McSherry et al., *Differential Dataflow*（CIDR 2013）: [https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf)
13. Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*（ASPLOS 2024）: [https://doi.org/10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)
14. Aaron Meurer et al., *SymPy: Symbolic Computing in Python*（PeerJ Computer Science 2017）: [https://doi.org/10.7717/peerj-cs.103](https://doi.org/10.7717/peerj-cs.103)
15. Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM，SOSP 2023）: [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
16. Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*（NeurIPS 2024）: [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
17. Liquid AI, *LFM2 Technical Report*: [https://arxiv.org/abs/2511.23404](https://arxiv.org/abs/2511.23404)
18. Rui-Jie Zhu et al., *Scaling Latent Reasoning via Looped Language Models*（Ouro 及 vLLM 移除 PR #49786）: [https://arxiv.org/abs/2510.25741](https://arxiv.org/abs/2510.25741) , [https://github.com/vllm-project/vllm/pull/49786](https://github.com/vllm-project/vllm/pull/49786)
19. Tianzhu Ye et al., *Differential Transformer*（ICLR 2025）: [https://arxiv.org/abs/2410.05258](https://arxiv.org/abs/2410.05258)
20. Chuzhe Tang et al., *Ad Hoc Transactions in Web Applications: The Good, the Bad, and the Ugly*（SIGMOD 2022）: [https://doi.org/10.1145/3514221.3526120](https://doi.org/10.1145/3514221.3526120)
21. DeepSeek-AI, *DeepInfer: High-Performance, Large-Scale Inference Framework for DeepSeek Models*: [https://github.com/deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)
