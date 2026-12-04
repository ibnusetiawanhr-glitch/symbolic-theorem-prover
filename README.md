# Symbolic Theorem Prover & Formal Verification Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](https://www.python.org/)

Zero-dependency symbolic theorem proving and formal logic verification engine in pure Python, developed at the **Department of Mathematics, Institut Teknologi Sepuluh Nopember (ITS)**.

Designed to bridge mathematical logic education and neuro-symbolic AI verification workflows where inspectable AST reductions, human-readable refutation traces, and explicit countermodels matter more than opaque C/C++ solver bindings.

## Key Capabilities

- **Expressive Logic AST**: Natural Python operator overloading (`~`, `&`, `|`, `^`, `>>`, `.iff()`) for propositional variables and grounded quantifier-free predicate atoms (`Predicate("Mortal", ("socrates",))`).
- **Linear-Size Tseitin CNF Encoding**: Structure-preserving definitional CNF conversion (`TseitinEncoder`) in $O(N)$ clauses and auxiliary variables—preventing the exponential clause blowup of naive distributive CNF on nested equivalences and parity chains—alongside classic equivalence-preserving distributive CNF (`CNFEncoder`).
- **CDCL & DPLL Solving Engines**:
  - **CDCL (`CDCLSolver`)**: Boolean Constraint Propagation with antecedent tracking, First-UIP (Unique Implication Point) conflict resolution, non-chronological backjumping, and VSIDS-style variable activity heuristics.
  - **DPLL**: Classic recursive unit propagation, pure literal elimination, and MOMS branching heuristic.
- **DIMACS Interoperability & Countermodel Extraction**: Import/export standard DIMACS CNF files (`to_dimacs`, `from_dimacs`) and automatically strip auxiliary Tseitin variables when reporting falsifying counterexamples.

## Quickstart

Requires **Python 3.8+** with zero external runtime dependencies.

```bash
# Run the built-in formal verification benchmark suite
python prover.py

# Run the automated unit & truth-table oracle test suite
python -m unittest test_prover.py -v
```

## Library Usage

```python
from prover import AutomatedTheoremProver, Var

P, Q, R = Var("P"), Var("Q"), Var("R")
prover = AutomatedTheoremProver(encoding="tseitin", engine="cdcl")

# 1. Prove Frege's Theorem: (P -> (Q -> R)) -> ((P -> Q) -> (P -> R))
frege = (P >> (Q >> R)) >> ((P >> Q) >> (P >> R))
res = prover.verify_theorem(frege)
print(res.is_valid_theorem)  # True

# 2. Detect logical fallacy & extract an explicit counterexample
fallacy = ((P >> Q) & Q) >> P
bad = prover.verify_theorem(fallacy)
print(bad.is_valid_theorem)  # False
print(bad.counterexample)    # {'P': False, 'Q': True}
```

## License & Author

Released under the [MIT License](LICENSE).

- **Muhammad Fadhil Dzaki Ibnu Pratama** — Department of Mathematics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.
