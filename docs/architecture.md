# Project Architecture

This document describes the implemented congestion-control workflow and the boundary between the two simulators.

## High-level architecture

```mermaid
flowchart TB
    CFG["Configuration\nRTT · capacity · buffer · noise"]
    CAP["Capacity generator\nconstant · step · sine · Markov · trace"]
    subgraph PY["Python fluid simulator (Gymnasium)"]
      ENV["CongestionEnv\nreset() / step(action)"]
      OBS["Observation\n8 history intervals × 5 features = 40 values"]
      REW["Reward\nutilisation − delay − loss − rate-change penalties"]
    end
    subgraph AGENTS["Controllers"]
      BASE["Baselines\nRandom · Fixed · AIMD"]
      RL["Learning agents\nTabular Q · Approx. Q · DQN · PPO"]
    end
    subgraph OM["OMNeT++ packet-level simulator"]
      S["RateSender\n1500-byte packets"]
      Q["BottleneckQueue\nfinite FIFO / drop-tail"]
      R["Receiver\nACK feedback"]
      S --> Q --> R
      R -. "ACK path" .-> S
      BR["AgentBridge"]
    end
    EVAL["Evaluation & generalisation\nreturn · utilisation · latency · loss"]
    OUT["CSV results · plots · Streamlit dashboard"]

    CFG --> CAP
    CAP --> ENV
    ENV --> OBS
    OBS --> BASE
    OBS --> RL
    BASE -->|"selected action"| ENV
    RL -->|"selected action"| ENV
    ENV --> REW
    REW -->|"next observation and reward"| OBS
    RL -. "trained/saved policy" .-> BR
    BR <-->|"local TCP: CONFIG / RATE / OBS"| OM
    BASE --> EVAL
    RL --> EVAL
    OM --> EVAL
    EVAL --> OUT
```

## Python fluid-simulator loop

1. `reset()` samples the episode configuration: capacity pattern, base RTT, buffer size, initial sending rate and latency-noise setting.
2. The environment returns a 40-value observation formed from the latest eight monitoring intervals and five features per interval.
3. A controller selects one of seven multiplicative rate actions: `0.5, 0.8, 0.95, 1.0, 1.05, 1.2, 1.5`.
4. `step(action)` updates the sending rate and simulates arrivals, service, queue growth, overflow, throughput, latency and loss.
5. The environment calculates the reward and returns the next observation, reward, termination flags and diagnostic information.
6. The loop repeats for up to 400 steps (20 seconds at 50 ms per step).

## Packet-level OMNeT++ path

The OMNeT++ model contains a sender, a finite bottleneck queue and a receiver. The sender emits discrete 1500-byte packets; the queue serves packets according to the configured link capacity and drops packets when its finite buffer cannot accept them. The receiver returns ACK messages, which provide RTT measurements.

Python and OMNeT++ run as separate processes. The wrapper and bridge exchange episode configuration, rate decisions and observations over a local TCP connection. The bridge is a control/measurement path; it is not an additional data-forwarding hop.

## Why two simulators?

- **Python fluid model:** efficient for repeated training and broad experiments; traffic is represented as continuous data volumes.
- **OMNeT++ packet model:** provides a complementary packet-level check with discrete packets, queue granularity, drops and ACK-derived feedback.

The two simulators are intentionally not assumed to be numerically identical. A policy's performance can change between them.

## Metrics

- **Episode return:** sum of rewards during an episode.
- **Utilisation:** delivered throughput relative to available capacity.
- **Average latency:** mean measured latency.
- **p95 latency:** 95th percentile, describing tail delay.
- **Loss rate:** dropped offered data relative to offered data.

See the [README](../README.md) for installation, commands and recorded results.
