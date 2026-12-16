# No More Handwritten Decode: Compiling Any PyTorch forward() into Fast LLM Inference

Adding a new model architecture to vLLM routinely takes 700 to 2,900 lines of code, and over 13,000 lines for models like DeepSeek V4 and V4.1-Flash. Roughly 75% of that code is model wiring, state management, and engine glue.

Training solved this years ago: you write `forward()` once, Autograd derives backward, and TorchTitan scales it across GPUs. Even with Megatron pushing peak speed, TorchTitan still has its place in training. Inference doesn't even have that baseline; nothing runs fast until someone rewrites the same model into separate prefill and decode paths.

We just put **InferGen** on arXiv (*No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*, [arXiv:2612.18018](https://arxiv.org/abs/2612.18018)). Hand it an unmodified PyTorch model and weights, change zero lines of model code, and in under 30 seconds it compiles a stateful incremental inference implementation that matches handwritten vLLM (1.00x geometric mean across six heterogeneous models), beats native SGLang by 9% to 18% on hybrid LFM2-2.6B, and outperforms handwritten serial decoders by up to 78.0x on architectures without native engine support.

A few months ago, Quzhe asked if our eval infra could automatically onboard new model architectures out of the box. Guangrong and I doubted it: who writes decode, KV caches, and custom kernels for experimental models, and who catches bugs in agent-generated kernels?

Earlier tools like Volta and RESOLVE still fell short for real production kernels, so I started looking into GPU kernel verification myself. Then CMU's Catalyst group released SentryWard, followed quickly by TensorRace and TensorLean. Compute verification was filling up fast, while the data side of inference remained untouched.

Around the same time, I got curious about how architecture changes affect the relationship between pre-training loss and downstream benchmark performance. Plenty of people study data mixtures or training stages, but far fewer study architecture sweeps. So I took Keller Jordan's Modded-NanoGPT and trained a pile of variants myself. Many of them drove pre-training loss down fast while behaving very differently downstream.

Then it came time to run downstream evals, and that exact problem hit me straight in the face. Handwriting decode support for every experimental variant is miserable. Asking a coding agent to write it is even scarier: if the generated decode code has a subtle KV or mask bug, your eval numbers are silently corrupted and nobody even knows. Full-prefix recomputation is mathematically safe but painfully slow. You really have to cross over to the modeling side and run an end-to-end loop yourself to feel how broken this is.

One weekend I was sitting alone in our Lujiazui office in Shanghai, staring out at the Shanghai World Financial Center (for some reason you still can't see the Oriental Pearl Tower from my angle), trying to figure out why inference felt so backward.

Prefill runs the exact same math as `forward()`. Decode looks different because it carries a KV cache (or, more generally, a state cache) across steps. Prefill also has to emit that initial state, which means the real problem is figuring out which intermediate values can be cached and reused across steps and which ones must be recomputed.

I had a strong sense of déjà vu, a bit like Max Born staring at Heisenberg's strange non-commutative multiplication tables before realizing they were just linear-algebra matrices. After I stared at prefill and decode long enough, it finally clicked: **prefill is non-streaming decode, and decode is streaming prefill. Full-sequence `forward()` is batch processing; prefill plus decode is stream processing.**

What we needed was automatic batch-to-stream compilation. That is a deeply studied problem with decades of incremental computation theory behind it (IVM, DBSP) and classic systems like Noria, Timely Dataflow, and Differential Dataflow whose papers I had read five years ago. I spent two hours revisiting those papers, and the compiler design became clear.

From there it became an engineering problem. First, `torch.export` lowers an unmodified full-sequence PyTorch `forward()` into a flat ATen graph. No matter how exotic the architecture or how tangled the Python wrappers are, ATen strips everything down to a small, functional set of core tensor ops (`matmul`, `slice`, `softmax`, `conv`, `cumsum`, and friends) with every shape, time axis, and data dependency completely exposed. The compiler never inspects model or class names. It partitions the graph into three categories:

* **Token-local ops**: run only on the newly arrived token.
* **History reads (attention, sliding windows, short convolutions)**: the compiler statically proves prefix stability (earlier prefix rows cannot change when new tokens arrive) and derives the minimal retention window to cache and reuse.
* **Recurrent / scan ops (linear attention, SSMs)**: the compiler applies symbolic factorization via SymPy to compress an O(t) full-history scan into an O(1) fixed-size recurrent state update.

Take the five-line toy model from our overview diagram below:

```python
# Input: unmodified full-sequence PyTorch forward()
def forward(self, X):
    Q, K, V = self.project(X)
    A = window_attn(Q, K, V, w)
    B = full_attn(Q, K, V)
    C = torch.cumsum(V, dim=0)
    return self.out_proj(A + B + C)
```

InferGen automatically derives the incremental step and its persistent state:

```python
# Output: auto-derived incremental step() (conceptual)
def step(self, x_t, state):
    q_t, k_t, v_t = self.project(x_t)                     # token-local
    K, V = state.shared_kv_pool.append(k_t, v_t)          # shared producer -> 1 KV pool
    A = window_attn(q_t, K[-w:], V[-w:])                  # retention = w
    B = full_attn(q_t, K, V)                              # retention = full prefix -> union = full
    state.carry = state.carry + v_t                       # SymPy O(t) -> O(1) carry (savepoint COW)
    return self.out_proj(A + B + state.carry)
```

In five lines, every piece of the compiler kicks in together. For linear-attention-style accumulations like `y_t = q_t @ (sum_{i<=t} k_i^T v_i)`, written as a `cumsum` in full-sequence `forward()`, SymPy factors out the history term independent of `q_t` into `S_t = S_{t-1} + k_t^T v_t` and rewrites the output as `q_t @ S_t`, turning O(t) history scans into O(1) fixed-size state updates automatically.

System-level state management comes directly from the same graph. In the toy model above, `window_attn` and `full_attn` read from the same producer `self.project(X)`. InferGen merges the KV caches of branches sharing a producer into one paged KV pool (taking the union of their retention bounds) to eliminate duplicate storage. For hybrid prefix caching, it intersects per-state recoverability across the entire model to compute the exact recoverable prefix boundary. Attention's paged KV cache is reversible, so rolling back a prefix simply truncates trailing tokens. By contrast, SSM or linear-attention states fold an entire prefix into a single fixed matrix that cannot be sliced backward, so InferGen enforces copy-on-write (COW) strictly at savepoints.

For execution speed, hot subgraphs are matched purely by graph structure and replaced with fused kernels only if they pass equivalence certification (failing closed otherwise); the resulting graph is lowered into stateful execution plans for our native runtime, vLLM, SGLang, and HuggingFace Transformers. The extensibility boundary matches PyTorch Autograd: any new model built from standard PyTorch ops needs zero new rules. You only add a one-time op-level rule if a model uses an opaque custom op that the compiler cannot inspect, or if you want to bind a specialized fused kernel to a brand-new primitive. Early on I considered pulling auto-tuning and kernel agents into the compiler too, then cut them out cleanly; those are orthogonal problems.

![InferGen three-stage architecture overview](/assets/infergen/overview.png)

To test generality honestly, we ran a pure-ATen FP32 sweep across all 186 architecture families in HuggingFace Transformers 5.22.2 with zero architecture-name dispatch. InferGen conservatively rejected the 3 non-causal families and passed all 183 causal families step-by-step within 1e-4 relative error: InferGen directly derived incremental plans for 149 of them (1.19e-7 median relative error), while the remaining 34 failed closed cleanly to safe fallback paths (31 `Replay` on 24 complex recurrent and 7 dynamic-flow models, plus 3 "closed-block" or recompute models).

Across nine diverse models, cold compilation finishes in 3.8 to 26.2 seconds on vLLM. On six mature heterogeneous models (dense, MoE, and SSM/hybrid), the auto-derived plans match handwritten native vLLM **1.00x** on geometric mean with zero model code, and beat native SGLang by **9% to 18%** on hybrid LFM2-2.6B. On models lacking native engine support, such as Ouro-2.6B and two Modded-NanoGPT variants (#41 and #85, 44 iterations apart), InferGen beats handwritten serial incremental decoders by up to **78.0x** and compiled full-prefix recomputation by up to **789.1x**. Those numbers are from the paper; since finishing the draft, we have also built a Rust single-table host scheduler, packed single-transfer pinned H2D, and an on-GPU prefix snapshot pool backed by a Rust Radix Cache with COW for our native runtime, pushing throughput further.

![Throughput on models without native engine support](/assets/infergen/e2e_new.png)

![Throughput parity against native vLLM across six heterogeneous models](/assets/infergen/e2e_native.png)

Once the system worked and we began writing the paper together, we kept seeing the same bottleneck everywhere. Inference now runs inside the inner loop of model development. Pre-training teams and coding agents spin up novel variants daily that need immediate generative evals. RL post-training frameworks like verl and SkyRL depend on live inference rollouts inside every training step. At release time, flagship labs can afford weeks of coordinated Day-0 integration, while architectures like Differential Transformer or Looped Transformer wait in line, and previously supported models like Ouro get pruned from engine mainlines because of maintenance drag.

We call this **ad hoc inference**: having a model definition and trained weights in hand with zero engine support, yet needing fast, correct inference right now. The name comes from ad hoc networks and the *Ad Hoc Transactions* paper.

General-purpose engines like vLLM and SGLang have been trying to carry two conflicting jobs manually: pushing flagship models to hardware limits (as specialized engines like DeepInfer do) while keeping up with a long tail of experimental architectures. Carrying both by hand means maintaining thousands of lines of per-model wiring and state glue that grows heavier with every release. Enough is enough.

Even when you do plan to point a kernel agent or a dedicated team at a flagship model for DeepInfer-level speed, step one is still having a mathematically verified stateful baseline for equivalence checking, alignment, and performance comparison. Without a decomposed decode state flow, what is a kernel agent optimizing, and how do you prove it did not silently break semantics? Even if future foundation models eventually absorb this layer directly the way models internalize agent harnesses, establishing a clean abstraction and verification baseline first is already worth it.

An inference engine splits into compute and data. Kernel agents paired with formal verifiers are automating compute. InferGen handles the data half: KV pools, recurrent state updates, and prefix recovery boundaries. It is the missing piece between a fast kernel agent and a working inference engine.

The production scheduling, fault tolerance, and ecosystem inside vLLM and SGLang aren't going anywhere. What has to stop is rewriting thousands of lines of decode and state-management glue every time someone tweaks an architecture. Once incremental derivation becomes a default primitive like Autograd, nobody is going back to handwriting `decode()`.

## References

1. Ting Sun et al., *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*: [https://arxiv.org/abs/2612.18018](https://arxiv.org/abs/2612.18018)
2. Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, SOSP 2023): [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
3. Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024): [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
4. Wanchao Liang et al., *TorchTitan: One-Stop PyTorch Native Solution for Production Ready LLM Pretraining* (ICLR 2025): [https://arxiv.org/abs/2410.06511](https://arxiv.org/abs/2410.06511)
5. Mohammad Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*: [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
6. Benjamin Driscoll et al., *Equivalence Checking of ML GPU Kernels* (Volta): [https://arxiv.org/abs/2511.12638](https://arxiv.org/abs/2511.12638)
7. Sebastian Burckhardt et al., *RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof*: [https://arxiv.org/abs/2610.05683](https://arxiv.org/abs/2610.05683)
8. Mengdi Wu et al., *SentryWard: Formal Verification of Warp-Specialized GPU Kernels*: [https://arxiv.org/abs/2611.33817](https://arxiv.org/abs/2611.33817)
9. Ganxiang Yang et al., *TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels*: [https://arxiv.org/abs/2612.03145](https://arxiv.org/abs/2612.03145)
10. Wei Qiang et al., *TensorLean: Formal Verification of Production GPU Kernels*: [https://arxiv.org/abs/2612.05654](https://arxiv.org/abs/2612.05654)
11. Keller Jordan et al., *modded-nanogpt: Speedrunning the NanoGPT Baseline*: [https://github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
12. Mihai Budiu et al., *DBSP: Automatic Incremental View Maintenance for Rich Query Languages* (VLDB 2023): [https://arxiv.org/abs/2203.16684](https://arxiv.org/abs/2203.16684)
13. Jon Gjengset et al., *Noria: dynamic, partially-stateful data-flow for high-performance web applications* (OSDI 2018): [https://www.usenix.org/conference/osdi18/presentation/gjengset](https://www.usenix.org/conference/osdi18/presentation/gjengset)
14. Derek G. Murray et al., *Naiad: A Timely Dataflow System* (SOSP 2013): [https://doi.org/10.1145/2517349.2522738](https://doi.org/10.1145/2517349.2522738)
15. Frank McSherry et al., *Differential Dataflow* (CIDR 2013): [https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf)
16. Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation* (ASPLOS 2024): [https://doi.org/10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)
17. Aaron Meurer et al., *SymPy: Symbolic Computing in Python* (PeerJ Computer Science 2017): [https://doi.org/10.7717/peerj-cs.103](https://doi.org/10.7717/peerj-cs.103)
18. Liquid AI, *LFM2 Technical Report*: [https://arxiv.org/abs/2511.23404](https://arxiv.org/abs/2511.23404)
19. Rui-Jie Zhu et al., *Scaling Latent Reasoning via Looped Language Models* (Ouro, plus vLLM removal PR #49786): [https://arxiv.org/abs/2510.25741](https://arxiv.org/abs/2510.25741) , [https://github.com/vllm-project/vllm/pull/49786](https://github.com/vllm-project/vllm/pull/49786)
20. Guangming Sheng et al., *HybridFlow: A Flexible and Efficient RLHF Framework* (verl, EuroSys 2025): [https://arxiv.org/abs/2409.19256](https://arxiv.org/abs/2409.19256)
21. Shiyi Cao et al., *SkyRL-Agent: Efficient RL Training for Multi-Turn LLM Agent*: [https://arxiv.org/abs/2511.16108](https://arxiv.org/abs/2511.16108)
22. Tianzhu Ye et al., *Differential Transformer* (ICLR 2025): [https://arxiv.org/abs/2410.05258](https://arxiv.org/abs/2410.05258)
23. Chuzhe Tang et al., *Ad Hoc Transactions in Web Applications: The Good, the Bad, and the Ugly* (SIGMOD 2022): [https://doi.org/10.1145/3514221.3526120](https://doi.org/10.1145/3514221.3526120)
24. DeepSeek-AI, *DeepInfer: High-Performance, Large-Scale Inference Framework for DeepSeek Models*: [https://github.com/deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)
