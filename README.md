# FFQ-HIDMS-PSO

Fevzi Tugrul Varna and Phil Husbands. *HIDMS-PSO with Bio-inspired Fission-Fusion Behaviour and a Quorum Decision Mechanism*. 2021 IEEE Congress on Evolutionary Computation (CEC), pp. 1398–1405. [Read the article](https://doi.org/10.1109/CEC45853.2021.9504755).

## Quick start

Open the folder containing `FFQ_HIDMSPSO.m` in MATLAB. All algorithm helpers are in that file. Initialisation uses `unifrnd` from Statistics and Machine Learning Toolbox.

Paste these lines into the Command Window to minimise the ten-dimensional Sphere function with 40 particles over 250 iterations. The known minimum is zero.

```matlab
objective = @(X, fId) sum(X.^2, 1);
fmin = FFQ_HIDMSPSO(objective, 1, 40, 10, [-5, 5], 250);
fprintf('Best fitness = %.8g\n', fmin);
```

The arguments are `(fhd, fId, n, d, range, Tmax)`. Choose a positive swarm size `n` divisible by four, a positive dimension `d`, common bounds `[lower upper]` and an iteration count `Tmax`. The objective receives a `d`-by-`n` matrix with one particle per column and returns one real cost per particle as a row or column vector. The example ignores the objective identifier `fId`. For integer `Tmax`, the objective is called `1 + Tmax` times, evaluating `n * (1 + Tmax)` particle positions. The return value is the lowest personal-best cost recorded.

## Abstract

> In this study, we propose a new variant of the HIDMS-PSO algorithm with a bio-inspired fission-fusion behaviour and a quorum decision mechanism (FFQ-HIDMS-PSO). In the new algorithm, units are conceptualised as self-organising fission-fusion societies that determine and adopt a suitable behaviour using unit-based quorum decisions. The incorporation of the two bio-inspired mechanisms provide “diversity aware” self-organising units that react to stagnation of particles by adopting a suitable fission-fusion behaviour, leading to a more efficient algorithm capable of maintaining significantly better population diversity throughout the search. The performance of the proposed algorithm was verified with three distinct experiments conducted using CEC’17 and CEC’05 test suites at 30 and 50 dimensions, comparing against 12 state-of-the-art metaheuristics and 12 state-of-the-art PSO variants. The proposed algorithm showed superior performance in these experiments by outperforming all 24 algorithms in all three experiments at 30 and 50 dimensions. The empirical evidence suggests that the proposed method also maintains significantly superior population diversity in comparison to the original HIDMS-PSO.
