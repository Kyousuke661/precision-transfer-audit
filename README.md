# Precision transfer in state tracking

How often does changing arithmetic break a previously correct prediction, and how often does it rescue an error? This repository provides an open, deterministic CPU benchmark and research implementations for studying those questions.

## Run the benchmark

Use a fresh Python 3.11 environment with a CPU build of PyTorch. From the repository root run

~~~sh
python3 -B -m pip install -r requirements.txt
python3 -B -m pytest -q -p no:cacheprovider test_public.py
python3 -B open_circuits.py --out results/full
~~~

For a quick check, add `--limit 2` and use a different output directory. Run the same command again to resume. The manifest fixes the inputs, source digests and runtime. Each circuit, update rule and arithmetic format gets its own independently validated checkpoint. Use separate directories for concurrent runs.

## What is measured

The generator draws finite state machines with a start state, a permutation per symbol and an input string. The released panel takes a fixed prefix from consecutive seeded blocks before scoring. Each step attends to the predicted history with a bias toward the latest position. A coordinatewise map either clips the amplified activation (C) or expands deviations around its fixed points (E). The current symbol permutes the coordinates. The symbolic oracle is used only to score predictions.

The unit is a complete input trajectory. Every step needs finite intermediates and a unique correct maximum. A failed trajectory stays in the denominator. The summary compares each execution format with FP64 on identical inputs. A lost trajectory succeeds only in FP64. A recovered trajectory succeeds only in the other format. Their sum measures gross turnover and their difference gives the signed change in correct trajectories. FP64 is a comparator. The symbolic state sequence determines correctness.

Operator inputs and outputs use the named PyTorch dtype. Accumulators inside kernels may use higher precision and behavior can differ across platforms. The two update rules share each input. Treat these as paired measurements. The newly generated panel has its own results and cannot inherit historical counts from unrelated private checkpoints.

## Research implementations

The original prospective generator and a controlled, single-boundary rounding experiment can also run without external inputs.

~~~sh
python3 -B studies/T30/prospective.py predict --seed 7ce12 --out results/predict
python3 -B studies/T30/prospective.py score --seed 7ce12 --predictions results/predict/predictions.json --out results/score
~~~

This second experiment keeps other arithmetic in FP64. Its registration describes that experiment only. The public CPU benchmark above changes arithmetic throughout the computation.

The remaining study directories provide methods for inspection and reuse. T01 and T02 cover replay and controlled attention. T03, T04, T06 and T07 cover paired analysis and interventions. T05 and T08 contain training and evaluation code. T09 and T10 cover trained weight transfer and untied decoders. These historical components require additional inputs such as study manifests, frozen checkpoints, sibling workspaces or GPU launch infrastructure. Machine-specific paths and host labels have been removed. Only the commands above are intended as standalone reproductions.

The MIT license covers the project code and documentation here. Dependencies retain their respective licenses. This distribution contains no third-party model weights, private checkpoints, remote launch credentials, research manuscripts or reviewer materials.
