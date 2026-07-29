# Next sparky run: short-CoT distillation (planned 2026-07-26)

Context: sparky = nanochat d20 (0.5B, 2048 ctx). Champion so far:
chatrl_checkpoints/d20v4 step 933 (SFT v4 + RL), GSM8K 11.0% (200 problems, greedy).
Persona fixed in d20v4 (sparky / Sean M / DGX Spark).

## Goal
Distill math reasoning from big-model traces. HARD CONSTRAINT: 2048 context.
Do NOT use raw R1-style long traces (OpenR1/OpenThoughts/OpenMathReasoning average
5.6K-32K tokens; <=3B models learn worse from them — "small model learnability gap").

## Recipe
1. Download nvidia/OpenMathInstruct-2 (CC-BY-4.0; use 1M subset).
   Filter: solution+prompt <= ~1200 tokens (nanochat tokenizer), keep GSM8K/MATH-style.
   Save filtered JSONL (chat format, #### answer) to ~/.cache/nanochat/.
2. CONTEXT EXTENSION (folded into this run): load d20v4 with sequence_len=4096
   and NTK-scale RoPE base ~4x (gpt.py line 186, base=10000 -> ~40000; rotary
   cache already precomputes 10x seq len, no cache change needed). Train the SFT
   at 4096 so the model adapts to longer positions during fine-tuning. This lets
   <=4K thinking traces fit in later runs.
3. SFT off chatsft_checkpoints/d20v4 step 599 (NOT the RL checkpoint; RL is a
   polish step, distill from the SFT base) with mixture:
   OpenMathInstruct-2-filtered (bulk) + identity x3 (keep persona!) + 5K SmolTalk.
   ~1 epoch or ~3-4K steps, init_lr_frac ~0.05-0.1, device_batch_size=4, fp16.
   Save as new tag (e.g. d20v5). Watch for identity drift — probe persona after.
3. Eval GSM8K (200 problems, greedy, same protocol). Target: 35-50%.
4. Then RL v3 off the distilled SFT (train_rl_v2.sh pattern, --model_tag=d20v5).
5. Optional: sprinkle OpenR1-Math-220k easiest split, hard-filtered <=1.2K tokens.

## Bigger picture
- sparky as GenesisGeo aux-proposer: fine-tune 0.5B on GenesisGeo's 21.8M
  aux-construction dataset (~/imo_geo/REPORT.md) — route to "sparky-powered" IMO geo solve.
- When user gets thinking-trace datasets: re-filter to 2048 ctx before any SFT.
- Lean route: ~/imo_lean/README.md (Goedel-8B, 4 verified IMO proofs already).
