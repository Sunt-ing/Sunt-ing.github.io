# Inference Engines Are Dead: Turning Any PyTorch Model into a Fast Inference System

Today, inference engines died. Or maybe yesterday. I don't know.

We just put **InferGen** on arXiv (*No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*, [arXiv:2612.18018](https://arxiv.org/abs/2612.18018)). Hand it an unmodified PyTorch model and weights, change zero lines of code, wait for zero engine adapters, and in under 30 seconds it compiles a native-speed inference implementation.

Something that sounded like magic is now real.

It's a long story.

A few months ago, I joined WizardQuant, working on pre-training while helping out on deterministic evals on the side. Quzhe asked whether, whenever a new model architecture dropped, our eval system could onboard it automatically and run accurate evals out of the box. Guangrong and I both thought that sounded unrealistic. KV caches and new operators didn't seem auto-adaptable, and if you just toss the code at a coding agent and hope for the best, who knows when the implementation is subtly wrong? If inference support has a quiet bug, your evaluation results are ruined. After thinking it over, we figured: why not just use full-prefix recomputation as the baseline to verify agent-written inference support? Sure, it's a "little" slow, but at least it's guaranteed correct. So we shelved the whole thing.

I have a habit of chewing on several unrelated problems at the same time.

One of those questions was: what is the actual relationship between pre-training loss and downstream performance, and how do you predict it? Plenty of people have studied this, mostly by varying data mixtures or training stages, and far fewer by sweeping model architectures. So I took Keller Jordan's Modded-NanoGPT and trained a pile of variants myself. Many of them drove pre-training loss down fast, yet I suspected their downstream performance might not look nearly as good. Fine, let's run downstream evals. Turns out pure recomputation is way too slow to finish evals. You still have to write inference support and implement `decode()` by hand. The bullet I had fired months earlier came straight back and hit me right between the eyes.

Around the same time, the other question I was thinking about was how to guarantee that agent-written GPU kernels are actually correct. Earlier tools like Volta and RESOLVE already existed, yet I felt they were still far from usable on real production kernels, so I started digging into kernel verification myself. Right as I was in the middle of it, CMU's Catalyst group dropped SentryWard, followed quickly by TensorRace, TensorLean, and a wave of formal verification work targeting production GPU kernels, solving the problem bit by bit (though personally I still don't think that area is completely solved).

Talk about perfect timing. Great, time to write inference support then? Except there was still a gap staring right at me: how do you automatically identify prefix caching? Still a gap. Being lazy is way too hard.

So one weekend, I was leaning back in my chair alone in our Lujiazui office in Shanghai, staring out at the Shanghai World Financial Center (weirdly, you still can't see the Oriental Pearl Tower from that angle), mulling all of this over.

What is a PyTorch `forward()` actually saying? How does its logic differ from prefill, and how does prefill relate to decode?

It hit me: all three compute the exact same core logic. That is why training-inference mismatch is a problem that both should be solved and can be solved.

Okay, so if the logic is identical, why do we still need separate prefill and decode once we already have training's PyTorch `forward()`? And why do we still have to handwrite decode once we already have prefill?

Look at training: even with heavily hand-tuned frameworks like Megatron squeezing out peak performance, Autograd and TorchTitan still have their place. Inference doesn't even have a TorchTitan-level baseline, and the price we pay to evaluate a new model architecture is writing the exact same logic three times.

The world isn't supposed to work like this. Inference isn't supposed to work like this. Something must be wrong.

Following that thread further: prefill computes the exact same logic as `forward()`, and decode simply adds a KV cache (or more generally, a state cache), which means prefill also has to emit that state. The real problem is figuring out which intermediate values can be cached and reused across steps and which ones must be recomputed.

I had a strong sense of déjà vu, convinced I had seen this exact structure somewhere before, yet I couldn't put a name to it.

Max Born once stared at Heisenberg's strange non-commutative multiplication rules before realizing they were just linear-algebra matrices. After I stared at this logic long enough, it finally clicked: **prefill is non-streaming decode, and decode is streaming prefill. Full-sequence `forward()` (or recompute) is batch processing, and prefill plus decode is stream processing.**

What we actually wanted to do was automatically convert batch processing into stream processing.

At that exact moment, I knew the problem was solved. I knew automatic batch-to-stream conversion already has a complete incremental computation algebra behind it. I remembered the streaming systems papers I had read five years ago (Noria, Timely Dataflow, Differential Dataflow), spent two hours revisiting them, and had the entire project clear in my head.

Everything left was deterministic engineering.

First, `torch.export` lowers an unmodified full-sequence PyTorch `forward()` into a flat ATen graph. No matter how exotic the architecture or how tangled the Python wrappers are, ATen strips everything down to a small, functional set of core tensor ops (`matmul`, `slice`, `softmax`, `conv`, `cumsum`, and friends) with every shape, time axis, and data dependency completely exposed. The compiler never inspects model or class names. It partitions the graph into three categories:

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

In five lines, every stage of the compiler kicks in together. For linear-attention-style accumulations like `y_t = q_t @ (sum_{i<=t} k_i^T v_i)`, written as a `cumsum` in full-sequence `forward()`, SymPy factors out the history term independent of `q_t` into `S_t = S_{t-1} + k_t^T v_t` and rewrites the output as `q_t @ S_t`, turning O(t) history scans into O(1) fixed-size state updates automatically.

System-level state management comes straight out of the same graph. In the toy model above, `window_attn` and `full_attn` read from the same producer `self.project(X)`. InferGen merges the KV caches of branches sharing a producer into one paged KV pool (taking the union of their retention bounds) to eliminate duplicate storage. For hybrid prefix caching, it intersects per-state recoverability across the entire model to compute the exact recoverable prefix boundary. Attention's paged KV cache is reversible, so rolling back a prefix simply truncates trailing tokens. By contrast, SSM or linear-attention states fold an entire prefix into a single fixed matrix that cannot be sliced backward, so InferGen enforces copy-on-write (COW) strictly at savepoints.

For execution speed, hot subgraphs are matched purely by graph structure and replaced with fused kernels only if they pass equivalence certification (failing closed otherwise); the resulting graph is lowered into stateful execution plans for our native runtime, vLLM, SGLang, and HuggingFace Transformers. The extensibility boundary matches PyTorch Autograd: any new model built from standard PyTorch ops needs zero new rules. You only add a one-time op-level rule if a model uses an opaque custom op that the compiler cannot inspect, or if you want to bind a specialized fused kernel to a brand-new primitive. Early on I considered pulling auto-tuning and kernel agents into the compiler too, then cut them out cleanly; those are orthogonal problems, and there was no point reinventing the wheel.

![InferGen three-stage architecture overview](/assets/infergen/overview.png)

Next, we swept all 183 causal architecture families in HuggingFace Transformers, brought compilation time down, and plugged the compiler into the vLLM, SGLang, and Transformers backends. Across the evaluation, on new models without native engine support, throughput improves by up to 789.1x over compiled full-sequence recomputation (and up to 78.0x over handwritten serial incremental decoders). On mature models with existing engine support, the auto-derived execution plans match handwritten vLLM 1:1 (1.00x geometric mean) and even beat native SGLang by 9% to 18% on hybrid architectures like LFM2-2.6B. And those are only the numbers from the paper: since finishing the draft, I have also added a Rust single-table scheduler, single packed pinned H2D, and an on-GPU prefix snapshot pool backed by a Rust Radix Cache with COW to our native backend, making it noticeably faster still.

![Throughput on models without native engine support](/assets/infergen/e2e_new.png)

![Throughput parity against native vLLM across six heterogeneous models](/assets/infergen/e2e_native.png)

Once the system was running, we started polishing the paper together. Prof. Xupeng Miao knows compilers and serving systems inside out and kept the whole paper focused from start to finish. Prof. ChonLam Lao was deeply involved in the writing (his Introduction, Background, and Motivation read like pure art). And Prof. Yixuan Qiu read every line cover to cover, catching subtle issues buried in the text.

Working through the paper also clarified the tension underneath: inference now sits inside the inner loop of model development. During pre-training exploration, researchers and coding agents spin up novel variants daily that need immediate generative evals. RL post-training runs inference inside every training step to collect rollouts; without inference support, you cannot even start post-training. And at release time, flagship labs can afford weeks of coordinated Day-0 integration, while architectures like Differential Transformer or Looped Transformer wait in line, and previously supported models like Ouro even get pruned from engine mainlines because of maintenance drag.

We gave this immediate need a name: **ad hoc inference**. You have a model definition and weights in hand with zero engine support, yet you need fast, correct inference right now. The name came from the ad hoc networks I learned about as an undergrad and the *Ad Hoc Transactions* paper I read four years ago.

It gradually hit me that inference splits into two opposite poles, almost like yin and yang. On one end, specialized engines like DeepInfer push flagship models to the hardware limit and drag everyone into a benchmark war. On the other end, ad hoc inference covers the long tail of experimental architectures and daily exploration so new models can actually run. For years, vLLM and SGLang tried to hold both ends by hand, getting pulled in opposite directions. Trying to keep up with flagship models meant they could never cover every architecture, left PRs for smaller models sitting cold, and eventually deleted "niche" architectures like Ouro from their supported lists.

More importantly, ad hoc inference is also the starting line for the hyper-specialized pole. Even if you plan to point a kernel agent or a dedicated engineering team at a flagship model to chase DeepInfer-level speed, step one is still having a mathematically verified stateful baseline for equivalence checking, alignment, and performance comparison. Without a decomposed decode state flow, what is a kernel agent optimizing, and how do you prove it did not silently break semantics?

Taking a step back, even if future foundation models eventually absorb this layer directly the way models internalize agent harnesses, establishing a clean abstraction and verification baseline first is already worth it.

At the bottom, an inference engine is just compute and data. Kernel agents paired with formal verifiers are automating the compute side. Yet between a fast kernel agent and a real inference engine sits a big gap: who handles the data side, the KV pools and state management?

InferGen is the missing piece between a kernel agent and a working inference engine. Put the two halves together, and you practically have a full engine.

With both compute and data moving toward automation, saying "inference engines are dead" is half a meme, sure. Yet handwritten model adapters are already on their way out.

Production scheduling and ecosystems aren't going anywhere, but that old era is over. Today, or maybe yesterday, it really died.

## References

1. Ting Sun et al., *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference*: [https://arxiv.org/abs/2612.18018](https://arxiv.org/abs/2612.18018)
2. Benjamin Driscoll et al., *Equivalence Checking of ML GPU Kernels* (Volta): [https://arxiv.org/abs/2511.12638](https://arxiv.org/abs/2511.12638)
3. Sebastian Burckhardt et al., *RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof*: [https://arxiv.org/abs/2610.05683](https://arxiv.org/abs/2610.05683)
4. Mengdi Wu et al., *SentryWard: Formal Verification of Warp-Specialized GPU Kernels*: [https://arxiv.org/abs/2611.33817](https://arxiv.org/abs/2611.33817)
5. Ganxiang Yang et al., *TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels*: [https://arxiv.org/abs/2612.03145](https://arxiv.org/abs/2612.03145)
6. Wei Qiang et al., *TensorLean: Formal Verification of Production GPU Kernels*: [https://arxiv.org/abs/2612.05654](https://arxiv.org/abs/2612.05654)
7. Keller Jordan et al., *modded-nanogpt: Speedrunning the NanoGPT Baseline*: [https://github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
8. Wanchao Liang et al., *TorchTitan: One-Stop PyTorch Native Solution for Production Ready LLM Pretraining* (ICLR 2025): [https://arxiv.org/abs/2410.06511](https://arxiv.org/abs/2410.06511)
9. Mohammad Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*: [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)
10. Jon Gjengset et al., *Noria: dynamic, partially-stateful data-flow for high-performance web applications* (OSDI 2018): [https://www.usenix.org/conference/osdi18/presentation/gjengset](https://www.usenix.org/conference/osdi18/presentation/gjengset)
11. Derek G. Murray et al., *Naiad: A Timely Dataflow System* (SOSP 2013): [https://doi.org/10.1145/2517349.2522738](https://doi.org/10.1145/2517349.2522738)
12. Frank McSherry et al., *Differential Dataflow* (CIDR 2013): [https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf)
13. Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation* (ASPLOS 2024): [https://doi.org/10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)
14. Aaron Meurer et al., *SymPy: Symbolic Computing in Python* (PeerJ Computer Science 2017): [https://doi.org/10.7717/peerj-cs.103](https://doi.org/10.7717/peerj-cs.103)
15. Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, SOSP 2023): [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
16. Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024): [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
17. Liquid AI, *LFM2 Technical Report*: [https://arxiv.org/abs/2511.23404](https://arxiv.org/abs/2511.23404)
18. Rui-Jie Zhu et al., *Scaling Latent Reasoning via Looped Language Models* (Ouro & vLLM removal PR #49786): [https://arxiv.org/abs/2510.25741](https://arxiv.org/abs/2510.25741), [https://github.com/vllm-project/vllm/pull/49786](https://github.com/vllm-project/vllm/pull/49786)
19. Tianzhu Ye et al., *Differential Transformer* (ICLR 2025): [https://arxiv.org/abs/2410.05258](https://arxiv.org/abs/2410.05258)
20. Chuzhe Tang et al., *Ad Hoc Transactions in Web Applications: The Good, the Bad, and the Ugly* (SIGMOD 2022): [https://doi.org/10.1145/3514221.3526120](https://doi.org/10.1145/3514221.3526120)
21. DeepSeek-AI, *DeepInfer: High-Performance, Large-Scale Inference Framework for DeepSeek Models*: [https://github.com/deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)
