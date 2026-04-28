# FlexShare

FlexShare: Flexible Task Scaling for Training-Inference Fusion Under Shared GPUs.

This repository contains the implementation and related components for the FlexShare paper. The codebase is shared as a research release, and the public README keeps the project description intentionally high-level.

## Overview

FlexShare focuses on scheduling and resource sharing for mixed training and inference workloads on shared GPUs. The repository includes the main scheduler, supporting AdaptDL components, example workloads, and Kubernetes manifests.

## Repository Layout

- `sched/`: scheduler and cluster-side components
- `adaptdl/`: AdaptDL-related runtime code
- `examples/`: example training workloads
- `workload/`: workload driver scripts and traces
- `tests/`: configuration examples

## Contact

If you need the source code details, deployment guidance, or collaboration information, please contact the author at 2510103046@mails.szu.edu.cn.
