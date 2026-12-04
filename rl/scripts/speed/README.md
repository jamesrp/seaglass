# Speed measurements

Scripts behind [docs/speed-plan.md](../../../docs/speed-plan.md): where a training iteration's time
goes, by net size. Run them from the checkout root with `PYTHONPATH=rl:bots:rl/scripts/speed`.

| Script | Measures |
| :--- | :--- |
| `rollout_prof.py NET LOBBIES` | One worker's rollout (as `Player` runs it): time in the forward passes, the Rust encoder, the engine, the rule bots, and the batch sizes. `--opponents 1` puts one net in every opponent seat; `--d-model ...` a fresh net of that size; `--capture F.pkl` saves the learner's rows for the benches below. |
| `lockstep_sim.py NET LOBBIES` | How much bigger the forward batches would be if each lobby played its own turns instead of waiting for the slowest one. |
| `fwd_bench.py CAPTURE NET` | The forward pass per row by batch size and net size (1x, 4x, 16x), on the CPU. |
| `update_bench.py CAPTURE NET` | One PPO epoch on the CPU, split into forward, unpacking and backward. |
| `device_bench.py CAPTURE NET --device mps` | On a GPU: `ppo_update` as the trainer runs it against the floor (every minibatch already on the device), the same under float16/bfloat16 (`--amp`), and batched inference. |
| `run_mac.sh [NET]` | All of the above on the Mac mini, about 10 minutes, into `runs/speed/<time>/`. Needs the Mac otherwise idle. |
