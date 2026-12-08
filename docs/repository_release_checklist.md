# Repository Presentation and Release Checklist

Use this checklist before presenting the project publicly or creating a GitHub release.

## Repository homepage

- [ ] Set a concise repository description.
- [ ] Add relevant topics: `reinforcement-learning`, `network-congestion-control`, `deep-reinforcement-learning`, `gymnasium`, `dqn`, `ppo`, `omnetpp`, `network-simulation`.
- [ ] Upload a project social-preview image (GitHub recommends 1280 × 640).
- [ ] Add the architecture diagram and actual dashboard screenshots to the README.
- [ ] Add a real project-demo GIF or video after recording it from a working environment.

## Before tagging a release

- [ ] Run `python -m pytest -q`.
- [ ] Run the Python evaluation using documented seeds.
- [ ] If OMNeT++ is available, run the parity check and a short packet-level comparison.
- [ ] Confirm that the result tables and figures correspond to the same experiment and commit.
- [ ] Record Python, Gymnasium, Stable-Baselines3, PyTorch, OMNeT++ and INET versions.
- [ ] Add a release note describing what is included and known limitations.

## Licensing and citation

Do not add a licence until all project contributors agree on the licence and confirm that the repository's code and any third-party material can be distributed under it. A licence choice changes the permissions granted to others.

Before adding `CITATION.cff`, confirm the preferred author names, contributor order, project title, version and release date with all contributors. Do not infer authorship from GitHub usernames.

## Suggested release notes structure

- Project scope and supported simulators.
- Included controllers and trained model files.
- Commands to reproduce evaluation.
- Main recorded results, clearly separated by simulator.
- Known limitations, including the single-flow topology and fluid/packet-level performance gap.
- Dependency and simulator versions.
