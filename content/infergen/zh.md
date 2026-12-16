# 我们把任意 PyTorch 模型自动变成了高速推理系统

今天，推理引擎死了。也许是昨天。我不知道。

我们刚把 InferGen 挂上了 arXiv（*No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*，[arXiv:2612.18018](https://arxiv.org/abs/2612.18018)）。拿一份未修改的 PyTorch 模型和权重，不改源码，不用等任何引擎适配，30 秒就能编译出原生速度的推理实现。

几个月前我兼职做确定性评测，曲哲提了个需求，问新架构一出来系统能不能自动接上，把评测正确跑通。我和广荣当时都觉得不太现实：谁来给各种实验架构写 decode、适配 KV cache 和自定义算子？agent 写的 kernel 出了隐蔽 bug 又靠谁兜底？最后还是拿“没人写 decode”挡了回去。

我本来也看了一阵 GPU kernel 验证，直到 SentryWard、TensorLean、TensorRace、Volta、RESOLVE 这些形式化验证工作接连冒出来，才意识到计算侧已经很卷了，推理真正还空着的是数据侧。

我的习惯是经常同时思考不同的问题，那段时间我思考的其中一个问题就是：预训练 loss 和下游表现到底是什么关系。这方面并非没有人研究，但感觉大家更多的是看换数据或训练阶段的影响，很少看换架构的影响。于是我拿 Keller Jordan 的 Modded-NanoGPT 自己训了一堆变体，里面不少架构 loss 降得飞快，下游表现却未必好。

结果训完测下游时，几个月前挡回去的话立刻砸回了自己脸上。给每个魔改变体手写 decode support 太折磨人了。纯给 agent 许愿，实现错了谁能知道呢？如果 inference support 写错了，那评测就要出大问题。可纯 recompute 又慢得测不动。真得自己跨到算法侧跑一遍端到端，才体会得到这有多痛。

某个周末，我一个人待在陆家嘴办公室里，窗外正对着上海环球金融中心（奇怪的是这个角度偏偏看不到东方明珠）。往椅子上一躺想了很久。

PyTorch forward 里已经指定了所有处理逻辑，但推理时却要分别实现 prefill 和 decode。训练侧早就有 Autograd 和 TorchTitan，写完前向就能自动反向、自动分布式，那为什么推理还要分别写 prefill 和 decode？完全一样的逻辑，为什么要写两遍？训练侧哪怕有 Megatron 卷极限性能，TorchTitan 仍然有它的容身之地。可推理连一个 TorchTitan 级别的 baseline 都没有。

这个世界不应该是这样的。推理不应该是这样的。

Prefill 跟 forward 的做法完全一样，decode 无非是多了个 KV cache，不对，更通用地说，是 state cache；也不对，prefill 时其实也要额外吐出缓存，本质上是要识别出哪些能被缓存复用、哪些必须重算……

我有种 déjà vu，隐约觉得这种结构我肯定在哪见过，却死活叫不出名字。

当年玻恩盯着海森堡那套非交换乘法规则，反应过来这就是矩阵。我盯着这套逻辑，想着想着突然想通了：prefill 就是非流式的 decode，decode 就是流式的 prefill；forward 或者说 recompute 就是批处理，prefill 加 decode 就是流处理。

我们真正想做的，其实就是把批处理自动转换为流处理啊。

这一刻我知道问题已经解决了，因为从批处理自动转换为流处理背后有完整的增量计算理论（IVM、DBSP），工程上也早有 Noria、Timely Dataflow、Differential Dataflow 这些经典流处理系统打底。我花了两个小时把五年前看过的相关论文复习了一遍，基本把整个项目想清楚了。

剩下的就是比较确定性的工程问题了。先用 `torch.export` 把未修改的全序列 PyTorch `forward` 展平成底层 ATen 图。不管上层模型怎么魔改、Python 封装写得多绕，落到 ATen 里就只剩有限个纯函数式的基础 tensor op（matmul、slice、softmax、conv、cumsum 等），shape、time axis 和数据依赖全部摊开在图上，没有任何模型外壳。编译器压根不需要认识模型名字，沿图把算子分成三类就行：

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

单步增量解决之后，系统层的 state management 也能直接从同一张图里推出来。上面例子里 `window_attn` 和 `full_attn` 共享同一个 producer `self.project(X)`，编译器会把它们的 KV 缓存合并到同一份 paged KV pool 里（取各自 retention window 的并集），从而省掉重复存储；至于混合架构的 prefix caching，编译器会再把整网所有异构状态的 recoverability 集合取交集，算出精确的 prefix recovery 边界。Attention 的 KV cache 是可逆的，prefix 回退只要把多出来的 token 直接 truncate 掉就行；但 SSM 或 linear attention 的状态把整段历史揉进了一个固定矩阵，没法从中间切回去，所以只能在 savepoint 上做 COW。

热点子图按图结构匹配，过 equivalence certification 才替换成 fused kernel，过不了就 fail-closed 回退，最后生成接入 Native、vLLM、SGLang 和 HF Transformers 的 stateful execution plan。这套扩展边界跟 PyTorch Autograd 是一样的，用标准 PyTorch op 拼的新模型不用加任何新 rule，只有遇到看不穿的 opaque custom op，或者想给新 primitive 绑 fused kernel 时，按 op 级补一次规则就行。一开始想过把自动调参、kernel agent 也塞进去，后来整块砍了，那些都属于正交问题。

![InferGen 三阶段架构总览](/assets/infergen/overview.png)

为了老老实实测一遍通用性，我们在 HuggingFace Transformers 5.22.2 上不按模型名派发、纯走 ATen FP32 把全部 186 个架构族扫了一遍。InferGen 保守拒掉了其中 3 个非 causal 族，剩下的 183 个 causal 族全部在 1e-4 相对误差内逐 token 通过：InferGen 为其中 149 个直接推导出了增量执行计划（中位相对误差 1.19e-7），其余 34 个干净地 fail-closed 到安全回退路径（31 个走 `Replay`，覆盖 24 个复杂递推模型和 7 个动态控制流模型，外加 3 个 closed-block 或重算模型）。

我们在 9 个不同架构的模型上测了端到端性能，vLLM 后端冷编译耗时 3.8 到 26.2 秒。在 6 个已有原生支持的异构成熟模型（dense、MoE、SSM / 混合架构）上，不写一行模型代码自动推导出的计划直接 1:1 打平了手写 vLLM（几何平均 1.00x），在 LFM2-2.6B 这种混合架构上甚至反超了原生 SGLang 9%～18%。在没有原生引擎支持的新模型上，比如 Ouro-2.6B，以及相隔 44 个迭代版本的两个 Modded-NanoGPT 变体（#41 和 #85），InferGen 相比手写串行增量 decoder 最高快了 78.0 倍，相比编译后的全序列重算，吞吐最高提升了 789.1 倍。上面这些还只是论文里的数字，写完论文之后我们又给原生后端补上了 Rust single-table scheduler、single packed pinned H2D，以及基于 Rust Radix Cache 的 on-GPU prefix snapshot pool 和 COW，整个后端跑得又快了不少。

![无原生引擎支持的新模型端到端吞吐对比](/assets/infergen/e2e_new.png)

![6 个异构成熟大模型上 InferGen 与原生 vLLM 吞吐对比](/assets/infergen/e2e_native.png)

恺明说过，做研究大概只有 5% 的时间会比较开心，我想 LLM 把剩下那 95% 痛苦枯燥的试错大大压缩了。

系统跑通后我们开始一起打磨论文，在这个过程里越来越看清背后的矛盾：以前推理只是模型发完之后的部署环节，现在已经嵌进了模型研发的日常循环里。预训练探索期，人和 agents 每天都在训魔改新变体，训完马上要跑生成式评测；到了 RL 后训练，像 verl、SkyRL 这类框架直接把推理嵌在每一步训练循环里采 rollout，没推理支持连后训练都启动不了；再到发布侧，除了大厂旗舰能靠提前几周联调拿到 Day-0 支持，像 Differential Transformer、Looped Transformer 这类新架构根本排不上队，甚至 Ouro 这种曾被支持过的模型也会因为维护成本过高被引擎主线删掉。

我们把这种“拿到一份新模型代码和权重，手头没有现成引擎适配，但立刻就要跑起正确高效推理”的刚需，定义成了 ad hoc inference。取名时，我想到了本科时学的 ad hoc network，以及五年前读过的 ad hoc transaction。

推理世界其实分成阴阳两极：一头是 DeepInfer 这种极致特化引擎，死磕单一旗舰家族，负责冲高冲远；另一头就是 ad hoc inference，负责稳住全局的长尾架构与日常探索。过去 vLLM 和 SGLang 想靠人力同时扛住这两头，结果一直被这两种相反的张力来回撕扯。我们统计过 vLLM 的模型适配 PR，单模型动辄改动 700 到 2,900 行代码（DeepSeek V4 和 V4.1-Flash 级别甚至超过 13,000 行），其中 75% 全是模型接线和状态管理胶水，包袱越来越重。Enough is enough。

更重要的是，ad hoc inference 恰恰也是通向“极致特化”那一极的起点。就算你要派 kernel agent 或者工程团队去死磕某个新架构、压榨出类似 DeepInfer 的极限性能，第一步也必须有一个数学上保证正确的状态化推理 baseline，用来做等价验算、对齐和性能起步对比。否则连 decode 状态流都没拆出来，kernel agent 拿什么去优化，又拿什么去证明自己没写错？退一步说，即便未来这套能力像很多 agent harness 一样被直接训进更强的基座模型里，它在这之前帮社区立住一套干净的抽象和验证基准，也就值了。

推理引擎拆到最底无非两件事，数据侧和计算侧。现在各种 kernel agents 都在尝试解决计算侧，底层算子的正确性再交给形式化 verifier 证明。但从 kernel agent 到一个完整的推理引擎，中间其实还隔着一道巨大的 gap：数据侧那些 KV cache 和 state management 谁来管？某种意义上，InferGen 正是从 kernel agent 通往推理引擎的那个 missing piece。把这两块拼到一起，似乎直接就能凑出一个完整的推理引擎了。

vLLM 和 SGLang 在大规模线上调度、容错和生态上的积累短期内替代不了。真正撑不住的，是过去那种每出一个新架构就靠人手写一遍 decode 和 state management 的做法。如果增量推导能像 Autograd 一样变成默认基础设施，以后大概不会再有人愿意手写 decode 了。

## References

1. Ting Sun et al., *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*: [https://arxiv.org/abs/2612.18018](https://arxiv.org/abs/2612.18018)
2. Mengdi Wu et al., *SentryWard: Formal Verification of Warp-Specialized GPU Kernels*: [https://arxiv.org/abs/2611.33817](https://arxiv.org/abs/2611.33817)
3. Wei Qiang et al., *TensorLean: Formal Verification of Production GPU Kernels*: [https://arxiv.org/abs/2612.05654](https://arxiv.org/abs/2612.05654)
4. Ganxiang Yang et al., *TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels*: [https://arxiv.org/abs/2612.03145](https://arxiv.org/abs/2612.03145)
5. Benjamin Driscoll et al., *Equivalence Checking of ML GPU Kernels*（Volta）: [https://arxiv.org/abs/2511.12638](https://arxiv.org/abs/2511.12638)
6. Sebastian Burckhardt et al., *RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof*: [https://arxiv.org/abs/2610.05683](https://arxiv.org/abs/2610.05683)
7. Keller Jordan et al., *modded-nanogpt: Speedrunning the NanoGPT Baseline*: [https://github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
8. Wanchao Liang et al., *TorchTitan: One-Stop PyTorch Native Solution for Production Ready LLM Pretraining*（ICLR 2025）: [https://arxiv.org/abs/2410.06511](https://arxiv.org/abs/2410.06511)
9. Mohammad Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*: [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
10. Mihai Budiu et al., *DBSP: Automatic Incremental View Maintenance for Rich Query Languages*（VLDB 2023）: [https://arxiv.org/abs/2203.16684](https://arxiv.org/abs/2203.16684)
11. Jon Gjengset et al., *Noria: dynamic, partially-stateful data-flow for high-performance web applications*（OSDI 2018）: [https://www.usenix.org/conference/osdi18/presentation/gjengset](https://www.usenix.org/conference/osdi18/presentation/gjengset)
12. Derek G. Murray et al., *Naiad: A Timely Dataflow System*（SOSP 2013）: [https://doi.org/10.1145/2517349.2522738](https://doi.org/10.1145/2517349.2522738)
13. Frank McSherry et al., *Differential Dataflow*（CIDR 2013）: [https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf)
14. Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*（ASPLOS 2024）: [https://doi.org/10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)
15. Aaron Meurer et al., *SymPy: Symbolic Computing in Python*（PeerJ Computer Science 2017）: [https://doi.org/10.7717/peerj-cs.103](https://doi.org/10.7717/peerj-cs.103)
16. Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM，SOSP 2023）: [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
17. Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*（NeurIPS 2024）: [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
18. Liquid AI, *LFM2 Technical Report*: [https://arxiv.org/abs/2511.23404](https://arxiv.org/abs/2511.23404)
19. Rui-Jie Zhu et al., *Scaling Latent Reasoning via Looped Language Models*（Ouro 及 vLLM 移除 PR #49786）: [https://arxiv.org/abs/2510.25741](https://arxiv.org/abs/2510.25741) , [https://github.com/vllm-project/vllm/pull/49786](https://github.com/vllm-project/vllm/pull/49786)
20. Guangming Sheng et al., *HybridFlow: A Flexible and Efficient RLHF Framework*（verl，EuroSys 2025）: [https://arxiv.org/abs/2409.19256](https://arxiv.org/abs/2409.19256)
21. Shiyi Cao et al., *SkyRL-Agent: Efficient RL Training for Multi-Turn LLM Agent*: [https://arxiv.org/abs/2511.16108](https://arxiv.org/abs/2511.16108)
22. Tianzhu Ye et al., *Differential Transformer*（ICLR 2025）: [https://arxiv.org/abs/2410.05258](https://arxiv.org/abs/2410.05258)
23. Chuzhe Tang et al., *Ad Hoc Transactions in Web Applications: The Good, the Bad, and the Ugly*（SIGMOD 2022）: [https://doi.org/10.1145/3514221.3526120](https://doi.org/10.1145/3514221.3526120)
24. DeepSeek-AI, *DeepInfer: High-Performance, Large-Scale Inference Framework for DeepSeek Models*: [https://github.com/deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)
