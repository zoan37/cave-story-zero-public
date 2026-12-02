# Cave Story Zero — Zero-Human-Data Charter

## Core Project Requirement

The goal of **Cave Story Zero** is to beat Cave Story from scratch using an **end-to-end neural network / pure Transformer** with **ZERO human inputs, ZERO human playthroughs, and ZERO human strategies**.

### Non-Negotiable Rules

1. **Zero Human Input Data:**
   - Do **not** train on, warm-start from, splice, imitate, or reference any human gameplay recordings, human TASes, human speedruns (e.g., `h2_best_ending.txt`), or human-bootstrapped checkpoints.
   - All weights must be initialized from scratch (random initialization) and trained solely on trajectories generated autonomously by the agent / self-play exploration inside the live Cave Story engine.

2. **Allowed Primitives vs. Forbidden Human Strategies:**
   - **Allowed:** The Cave Story game engine and source code (raw game primitives such as stage/room transitions, physics, HP/max-HP, inventory/weapons, boss HP, and flags as training/exploration signals).
   - **Forbidden:** Human keystroke recordings, human playthroughs/walkthroughs, human TASes, or hand-coded human speedrunning tricks and routes.
   - Any exploration bonuses or archive scoring must be grounded in raw game primitives (e.g., novelty / visit counts, new rooms/flags discovered, new weapons/items/max-HP upgrades, boss damage/kills) rather than human play patterns.
   - The agent must self-discover its own movement, combat, item, and routing strategies — whether it rediscovers classic techniques or invents entirely new ones.

3. **Pure End-to-End Neural Policy at Inference:**
   - At inference / evaluation time, the policy must be an end-to-end neural network / pure Transformer mapping raw native `320×240` RGB frames (plus minimal controller held-button state) directly to 50 Hz game buttons — with **zero** access to emulator RAM, coordinates, hitboxes, flags, or scripted overrides.
   - Every milestone must be honestly verified from **Cold Frame 0** (un-cherry-picked greedy/live rollouts) with visually inspected stereo video proof.
