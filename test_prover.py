"""Unit and property tests for symbolic-theorem-prover."""

import itertools
import unittest

from prover import (
    AutomatedTheoremProver,
    CDCLSolver,
    Predicate,
    TseitinEncoder,
    Var,
    build_pigeonhole_formula,
    from_dimacs,
    to_dimacs,
)


def brute_force_tautology(formula) -> bool:
    names = sorted(formula.variables())
    for values in itertools.product([False, True], repeat=len(names)):
        assignment = dict(zip(names, values))
        if not formula.evaluate(assignment):
            return False
    return True


class TestSymbolicTheoremProver(unittest.TestCase):
    def setUp(self) -> None:
        self.P = Var("P")
        self.Q = Var("Q")
        self.R = Var("R")
        self.S = Var("S")

    def test_classical_tautologies_cdcl_and_dpll(self) -> None:
        P, Q, R, S = self.P, self.Q, self.R, self.S
        tautologies = [
            P | ~P,
            ((P >> Q) >> P) >> P,
            (~P >> ~Q) >> (Q >> P),
            (P >> (Q >> R)) >> ((P >> Q) >> (P >> R)),
            ((P >> Q) & (R >> S) & (P | R)) >> (Q | S),
            (~(P & Q)).iff(~P | ~Q),
            ((P ^ Q) ^ R).iff(P ^ (Q ^ R)),
        ]
        for encoding in ("tseitin", "distributive"):
            for engine in ("cdcl", "dpll"):
                prover = AutomatedTheoremProver(encoding=encoding, engine=engine)
                for thm in tautologies:
                    res = prover.verify_theorem(thm)
                    self.assertTrue(
                        res.is_valid_theorem,
                        f"Expected valid theorem for {thm} under {encoding}/{engine}",
                    )
                    self.assertIsNone(res.counterexample)

    def test_invalid_formulas_produce_sound_counterexamples(self) -> None:
        P, Q, R = self.P, self.Q, self.R
        fallacies = [
            ((P >> Q) & Q) >> P,  # Affirming the consequent
            ((P >> Q) & ~P) >> ~Q,  # Denying the antecedent
            (P | Q) >> (P & Q),
            (P >> Q) >> (Q >> P),
            (P ^ Q).iff(P | Q),
            (P >> R) >> ((P & Q) >> ~R),
        ]
        for encoding in ("tseitin", "distributive"):
            for engine in ("cdcl", "dpll"):
                prover = AutomatedTheoremProver(encoding=encoding, engine=engine)
                for formula in fallacies:
                    res = prover.verify_theorem(formula)
                    self.assertFalse(res.is_valid_theorem)
                    self.assertIsNotNone(res.counterexample)
                    assert res.counterexample is not None
                    self.assertFalse(
                        formula.evaluate(res.counterexample),
                        f"Counterexample {res.counterexample} failed to falsify {formula}",
                    )

    def test_tseitin_linear_clause_growth_on_iff_chain(self) -> None:
        vars_chain = [Var(f"X{i}") for i in range(1, 12)]
        expr = vars_chain[0]
        for v in vars_chain[1:]:
            expr = expr.iff(v)

        enc = TseitinEncoder()
        clauses = enc.encode(expr)
        # 10 Iff gates * 4 clauses + 1 root unit clause = 41 clauses (linear, not 2^10)
        self.assertEqual(len(clauses), 41)

    def test_cdcl_learns_clauses_on_pigeonhole_principle(self) -> None:
        php_4_3 = build_pigeonhole_formula(4, 3)
        prover = AutomatedTheoremProver(encoding="tseitin", engine="cdcl")
        is_sat, model, stats = prover.check_satisfiability(php_4_3)
        self.assertFalse(is_sat)
        self.assertIsNone(model)
        self.assertGreater(stats.conflicts, 0)

        # PHP(3, 3) IS satisfiable and must produce a valid assignment
        php_3_3 = build_pigeonhole_formula(3, 3)
        sat_ok, sat_model, _ = prover.check_satisfiability(php_3_3)
        self.assertTrue(sat_ok)
        assert sat_model is not None
        self.assertTrue(php_3_3.evaluate(sat_model))

    def test_predicate_assumptions_modus_ponens_chain(self) -> None:
        human = Predicate("Human", ("socrates",))
        mortal = Predicate("Mortal", ("socrates",))
        fallible = Predicate("Fallible", ("socrates",))

        prover = AutomatedTheoremProver(encoding="tseitin", engine="cdcl")
        res = prover.verify_theorem(
            theorem=fallible,
            assumptions=[human, human >> mortal, mortal >> fallible],
        )
        self.assertTrue(res.is_valid_theorem)

    def test_dimacs_serialization_roundtrip(self) -> None:
        P, Q = self.P, self.Q
        enc = TseitinEncoder()
        clauses = enc.encode((P >> Q) & P & ~Q)
        dimacs_str = to_dimacs(clauses)
        parsed = from_dimacs(dimacs_str)
        self.assertEqual(clauses, parsed)
        sat, _ = CDCLSolver(parsed, record_trace=False).solve()
        self.assertFalse(sat)

    def test_agreement_with_truth_table_oracle(self) -> None:
        P, Q, R = self.P, self.Q, self.R
        candidates = [
            (P >> Q) >> (~Q >> ~P),
            ((P >> Q) & (Q >> R)) >> (P >> R),
            (P & (Q | R)).iff((P & Q) | (P & R)),
            (P | (Q & R)) >> (P & Q),
            ~(P.iff(~P)),
        ]
        prover = AutomatedTheoremProver(encoding="tseitin", engine="cdcl")
        for cand in candidates:
            expected = brute_force_tautology(cand)
            actual = prover.verify_theorem(cand).is_valid_theorem
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
