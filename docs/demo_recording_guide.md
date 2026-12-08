# Project Demo Recording Guide

This guide is a practical plan for recording a short, honest demonstration of the repository. It does not include fabricated screenshots or results; capture the visuals from your own running environment.

## Recommended length: 2–3 minutes

### Scene 1 — Project overview (0:00–0:20)

Show the GitHub repository homepage and briefly state:

> This project studies adaptive network congestion control using reinforcement learning. It compares conventional and learning-based controllers in a Python fluid environment and an OMNeT++ packet-level environment.

### Scene 2 — Python dashboard (0:20–1:05)

From the repository root, activate the project's Python environment and run:

```bash
streamlit run src/evaluation/dashboard.py
```

In the browser:

1. Show the controller selection.
2. Choose a trained controller whose model file exists in `models/`.
3. Run a short episode using a changing-capacity scenario such as `markov` or `step`.
4. Show the sending-rate-versus-capacity chart.
5. Show the buffer/latency and throughput/loss charts.
6. If available, compare two controllers on the same episode.

Explain that these plots are generated from the environment's per-step measurements.

### Scene 3 — Code structure (1:05–1:35)

Show these files briefly:

- `src/config.py`: action set, simulation settings and reward weights.
- `src/envs/congestion_env.py`: Gymnasium environment and network dynamics.
- `src/agents/train_sb3.py`: DQN/PPO training configuration.
- `src/envs/omnet_env.py`: Python wrapper for the packet-level simulator.

Avoid scrolling through large amounts of code. Highlight only the key functions and settings.

### Scene 4 — OMNeT++ integration (1:35–2:10)

Only record this section if the OMNeT++ executable is already built and working in the same WSL environment as Python.

Example terminal command:

```bash
python scripts/omnet_watch.py --controller aimd --pattern markov --gui
```

Show the packet-level topology and explain the roles of RateSender, BottleneckQueue, Receiver and AgentBridge. If the graphical environment is unavailable, show the relevant source files and the existing cross-simulator results instead; do not imply that a live OMNeT++ run is occurring.

### Scene 5 — Results (2:10–2:45)

Show the actual repository figures:

- `results/figures/bars.png`
- `results/figures/generalization.png`
- `results/omnet/figures/python_vs_omnet_summary.png`

Explain the recorded findings accurately. In particular, distinguish Python-fluid results from OMNeT++ packet-level results; do not combine values from different evaluation runs.

## Recording tips

- Use 1080p resolution if possible.
- Increase terminal and browser zoom so labels are readable.
- Close unrelated windows and notifications.
- Keep the mouse movements deliberate.
- Use captions for the project title and key sections.
- Do not expose tokens, credentials, private paths or personal information.
- Do not describe a plot as a live run if it is a saved result.

## Short voice-over

> The project formulates sender-rate control as a reinforcement-learning problem. The Python Gymnasium environment provides a 40-value observation, seven rate-adjustment actions and a reward balancing utilisation, delay, loss and rate changes. We compare conventional baselines with Tabular Q-learning, Approximate Q-learning, DQN and PPO. The Python fluid simulator supports efficient experiments, while the OMNeT++ model provides packet-level evaluation through a local TCP bridge. We analyse return, utilisation, latency and loss, and test generalisation under changing network conditions.
