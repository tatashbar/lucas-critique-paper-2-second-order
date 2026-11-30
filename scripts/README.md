# Programs

Python 3.11; packages: sympy, numpy. Run in this folder. Every check is an `assert`: a failed
check stops the program with an error. Statement numbers are those of the paper. Saved outputs are in `outputs/`.
Seeds are fixed inside the programs.

| Command | What it checks | Expected last line | Time |
|---|---|---|---|
| `python -X utf8 check_benchmark.py` | Lemma 1 (first, second and third derivative of the equilibrium branch); 40 random polynomial instances, exact rational arithmetic | `ALL OK (40 instances)` | about 4 minutes |
| `python -X utf8 check_identification.py` | Lemma 2 (C1), Theorem 1 (C2, C3), Proposition 1 (C4), Theorem 2 (C5, C6), Theorem 3(ii) for single-shock designs (C7); experiments given as instrument paths and as shocks to a prevailing rule; exact | `ALL OK (path: 10, rule: 6)` | about 5 minutes |
| `python -X utf8 check_design.py` | Theorem 3 on random designs (part 1), Example 1 (part 2), Example 2 (part 3), Corollary 4 (a), (b) (part 4); exact | `ALL OK` | about 2 minutes |
| `python -X utf8 check_interval.py` | Lemma 4 and the passage from rows to matrices used after it; 300 instances, floating point | `ALL OK (300 instances)` | 1 s |
| `python -X utf8 check_bounds.py` | Theorem 4 (ii), (iii) with certified constants; 60 instances, floating point | `ALL OK (contraction: 30, local: 30)` | about 30 s |
| `python -X utf8 nk_example.py` | Example 3 (nonlinear New Keynesian economy, `nk_model.py`); writes `nk_example_output.txt` | a line starting ` share of the first-order wedge` | about 15 s to 2 minutes |

`lib.py` holds the exact power-series solution of the rule equation used by the first three programs.

Not checked by these programs: Theorem 4 (i) and (iv) and the constants of Corollary 4 (c), which are proved in the
paper (an independent reading checked them with a separate program that is not part of this package); Lemma 3; the
remainder term of Proposition 1. The exact checks verify formulas on random instances; the proofs are in the paper.
The New Keynesian example illustrates the statements and proves nothing; its numbers are one calibration.
