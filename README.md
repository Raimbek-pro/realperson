# RealPerson — Agentic World-Model AI Prototype

An experimental, local-first AI organism that replaces the usual *"prompt + RAG chatbot"* loop with a **PyTorch World Model**, **Active Inference multi-step planning**, **persistent procedural Thought Threads**, **temporal memory**, and a **real digital environment** — all runnable on a laptop at **\$0**, with an optional **Runpod QLoRA/DPO** pipeline when you're ready to train your own 7B voice weights.

---

## Architecture

Instead of letting an LLM be the entire brain, **RealPerson** separates cognition from speech:

```mermaid
flowchart TB
    U[User / Web UI] --> S[FastAPI Server + Live Dashboard<br/>app/server.py · static/index.html]
    S --> O[Organism Loop<br/>app/organism.py]

    subgraph BRAIN["Local Subconscious Brain (PyTorch, runs live on CPU)"]
        E["Sensory Encoder (R^56)<br/>text + time + threads + real vitals"]
        WM["Ensemble World Model (K=3)<br/>+ learned reward head"]
        P["3-Step EFE Planner<br/>+ Online A2C RL Policy + Dreamer Replay"]
        E --> WM --> P
    end

    subgraph WORLD["Memory & Real Digital Environment"]
        TH["Thought Threads<br/>open → researched → hypothesized → critiqued → resolved"]
        ENV["Real Environment<br/>local clock + journal.md + Wikipedia search"]
        MEM[("Temporal Memory Graph<br/>local_graph (SQLite) / getzep/graphiti")]
        DS[("Dataset Collector<br/>SFT / DPO JSONL")]
    end

    O <--> E
    P -->|chosen action| O
    O <--> TH
    O <--> ENV
    O <--> MEM
    O --> DS
    O -->|translates state & memory into speech| LLM[Any OpenAI-Compatible LLM<br/>Gemini / OpenRouter / Ollama / vLLM]
    DS -.->|offline fine-tuning| LORA[Runpod QLoRA / DPO Trainer<br/>training/train_qlora.py]
```

### Key Components

| Layer | File | What it actually does |
|---|---|---|
| **Sensory Encoder (`R^56`)** | `app/brain/encoder.py` | Encodes text via **real dense semantic embeddings** (`gemini-embedding-001` Johnson–Lindenstrauss projected to `R^32`, with offline hash fallback), cyclical local time, silence duration, semantic novelty, active Thought Thread stage (8 dims), and real vitals (token budget remaining, sleep debt, surprise/curiosity EMAs). |
| **Ensemble World Model (`K=3`)** | `app/brain/world_model.py` | Three residual MLPs predict `o_{t+1}` from `(o_t, action)` plus a learned reward head. Computes **real idea-level Surprise (MSE)** against what happened and **real Epistemic Uncertainty** (ensemble disagreement). Trains online via Adam on every turn and saves to `data/neural_mind.pt`. |
| **Active Inference + RL Policy** | `app/brain/policy.py` | Plans **3 steps ahead** (`a₁ → a₂ → a₃`) over 6 actions (`listen_wait`, `read_world`, `consolidate_memory`, `reach_out`, `deep_think`, `sleep_replay`). Discounts imagined steps by ensemble disagreement, truncates when unsure, performs **Dreamer imagination training** during sleep, and learns from **real human engagement feedback** (`Good (SFT)` / `Robotic (DPO)` / proactive replies). |
| **World-Model Health Metrics** | `app/brain/policy.py` | Honest functional checks instead of vibes: **Action Sensitivity**, **Sensitivity SNR**, **Imagined Gain**, **Real Gain (A/B vs. random probe ticks)**, and **Human RL** reward tracking. |
| **Thought Threads** | `app/threads.py` | Persistent open questions moving through explicit stages (`open → researched → hypothesized → critiqued → resolved`). Resolving a thread writes a conclusion to memory and can supersede older beliefs. |
| **Real Digital Environment** | `app/environment.py` | Grounds Nora in actual local time, uptime, `data/journal.md`, and real targeted Wikipedia search on her active question — forbidding hallucinated physical rooms or windows. |
| **Temporal Memory Graph** | `app/memory.py` | Supports **real [`getzep/graphiti`](https://github.com/getzep/graphiti) v1.0+** out of the box with embedded **`RelateDriver` (zero Docker, zero cloud)** or Neo4j AuraDB + Gemini LLM/Embeddings/Reranker, plus a zero-dependency `local_graph` SQLite fallback with dense cosine + 1-hop traversal. |
| **Smart DPO & Dataset Collector** | `app/dataset.py` | Clicking `Robotic → Fix (DPO)` immediately **distills a reusable Style Lesson** (applied on the very next reply + stored in memory), updates the RL policy negatively, AND saves the `(chosen, rejected)` pair for `data/training/dpo.jsonl`. |
| **Titans Fast-Weight Memory** | `app/brain/titans_memory.py` | Test-time neural long-term memory (`Titans`, NeurIPS 2025) that updates live via surprise-gradient + momentum ($S_t$) + adaptive forgetting ($\alpha_t$), paired with learnable persistent memory. |
| **WHAM + LHCA + GACA + FocalRL Credit** | `app/brain/credit.py` | Pearl's 3 causal rungs ($I_1$ Seeing, $I_2$ Causal Affordance $\mathrm{do}(A=a)$, $I_3$ Counterfactual), prioritized replay $p(t)$, sparse Bottleneck Critic ($V_\chi$), learned hindsight attribution ($\rho_t$), granularity-adaptive credit ($\lambda_t$), and FocalRL repair nodes. |
| **MAP-Elites / IDEAgent Thought Archive** | `app/threads.py` | 2D Quality-Diversity archive (`4 Niches × 2 Abstraction levels`), anti-echo lineage gate ($\cos < 0.78$), stepping-stone prompts, and `Yield` metric to eliminate repetitive philosophy loops. |
| **MACAA AGM Belief Revision & Foresight** | `app/agm.py` | Formal AGM *Expansion / Contraction / Revision* with `grounded | tentative | speculative` confidence tags, auditable ledger (`agm_audit.db`), and condensed semantic foresight + verbalized Q-values before key actions. |
| **Two-Timescale Psychology & Self-Monitor** | `app/psychology.py` | Orthogonal Big Five (`OCEAN`), Russell Valence–Arousal Ornstein–Uhlenbeck affect (`Feeling First` / `PMM`), **StableMind Rule B** bounded trait evolution, `Elder-Sim` stability index, and enforced post-generation self-monitoring (blocks robotic openers, echo tics, and hard sentence-limit violations). |
| **RepControl Steering & Runpod QLoRA** | `training/extract_steering.py`, `training/train_qlora.py` | Extract contrastive activation steering vectors from `dpo.jsonl` (~2 min on Runpod) + 4-bit QLoRA SFT/DPO trainer for `Qwen2.5-7B-Instruct`. |

---

## Quickstart (\$0 Local Mode)

Requirements: **Python 3.11+** (works smoothly on an 8 GB M1 Mac, zero Docker required).

```bash
git clone https://github.com/Raimbek-pro/realperson.git
cd realperson

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env
.venv/bin/uvicorn app.server:app --reload --port 8000
```

Open **http://localhost:8000**.

### Two Brain Modes

1. **`LLM_MODE=local_sim`** (default, zero API keys needed)
   Runs the full PyTorch World Model, Active Inference planner, Thought Threads, temporal memory, and DPO export using placeholder text replies.
2. **`LLM_MODE=openai_compat`** (connect a real LLM mouth)
   Works with **Gemini**, **OpenRouter**, **Groq**, **OpenAI**, **Ollama**, or a **Runpod vLLM** endpoint. Example `.env` for Gemini:
   ```env
   LLM_MODE=openai_compat
   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
   LLM_API_KEY=YOUR_API_KEY
   LLM_MODEL=gemini-3.5-flash-lite
   ```
   *(Never commit your `.env` file — it is already in `.gitignore`.)*

---

## Things to Try in the Dashboard

1. **Neural habituation:** Send the exact same message 3–4 times in a row, then send something completely unexpected — watch **Surprise (MSE)** drop and spike live.
2. **Thought Threads:** Click **Force `deep_think`** a couple of times and watch a question move through `open → hypothesized → critiqued` in the **Thought Threads** card.
3. **Multi-step planning:** Check under each `π(action)` bar to see her **3-step imagined trajectory** and model confidence.
4. **Dreamer sleep cycle:** Click **Sleep Replay & Export** to replay lived transitions, train the policy inside imagined futures (**Dream Updates**), and export `sft.jsonl` / `dpo.jsonl`.
5. **Temporal memory revision:** Send `I hate coffee`, then `Actually I love coffee now` — the old fact stays in history marked as superseded.

---

## Using Real `getzep/graphiti` (Zero Docker!)

`graphiti-core[google-genai,relate]` is included in `requirements.txt` and uses Graphiti's embedded **`RelateDriver`** (`data/graphiti_relate.db`) — real entity resolution, temporal edge invalidation, and vector + graph search locally with zero Docker:

```env
MEMORY_BACKEND=graphiti
GRAPHITI_DRIVER=relate
EMBEDDING_MODEL=gemini-embedding-001
```

To use **Neo4j / AuraDB Free** instead, set `GRAPHITI_DRIVER=neo4j`, `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD`.

## Training Your Own 7B Voice Adapter on Runpod (Optional)

Once you've collected 150–300+ clean examples via `Good (SFT)` and `Robotic → Fix (DPO)`:

```bash
# On a temporary 24 GB Runpod GPU Pod (e.g. RTX 3090 / 4090)
pip install torch transformers peft trl datasets bitsandbytes accelerate

python training/train_qlora.py --mode sft --data data/training/sft.jsonl --output-dir adapters/nora-sft-v1
python training/train_qlora.py --mode dpo --data data/training/dpo.jsonl --base-adapter adapters/nora-sft-v1 --output-dir adapters/nora-dpo-v1
```

Download the small LoRA adapter (~80 MB) and **terminate the Pod** immediately to keep GPU spend minimal.

---

## Tests

```bash
.venv/bin/pytest -v
```

Covers online World Model habituation & checkpoint archiving, 3-step uncertainty-discounted rollouts, Dreamer policy updates, emergent Action Sensitivity SNR, temporal graph invalidation, full Thought Thread lifecycle & belief revision, and SFT/DPO JSONL export.

## License

MIT
