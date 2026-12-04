"""
Symbolic Theorem Prover & Automated Formal Verification Engine
==============================================================
Implements a zero-dependency automated theorem prover for propositional and
quantifier-free predicate logic in pure Python:

1. Abstract Syntax Tree (AST) Canonicalization & Equivalence Reduction
2. Linear-Size Tseitin Definitional CNF Transformation & Distributive CNF
3. Conflict-Driven Clause Learning (CDCL) Solver with First-UIP Analysis,
   Non-Chronological Backjumping, VSIDS Activity Heuristics, and DPLL Mode
4. DIMACS CNF Serialization/Parsing, Proof Traces, & Countermodel Extraction

Author: Muhammad Fadhil Dzaki Ibnu Pratama
Affiliation: Department of Mathematics, Institut Teknologi Sepuluh Nopember (ITS)
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

Literal = int
Clause = FrozenSet[Literal]


class Formula:
    """Base AST class for formal logic expressions."""

    def __invert__(self) -> Formula:
        return Not(self)

    def __and__(self, other: Formula) -> Formula:
        return And(self, other)

    def __or__(self, other: Formula) -> Formula:
        return Or(self, other)

    def __xor__(self, other: Formula) -> Formula:
        return Xor(self, other)

    def __rshift__(self, other: Formula) -> Formula:
        return Implies(self, other)

    def iff(self, other: Formula) -> Formula:
        return Iff(self, other)

    def variables(self) -> Set[str]:
        raise NotImplementedError

    def evaluate(self, model: Dict[str, bool]) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class Var(Formula):
    name: str

    def __post_init__(self) -> None:
        if not self.name or self.name.startswith("_tseitin_"):
            raise ValueError(f"Invalid or reserved variable identifier: {self.name!r}")

    def __repr__(self) -> str:
        return self.name

    def variables(self) -> Set[str]:
        return {self.name}

    def evaluate(self, model: Dict[str, bool]) -> bool:
        if self.name not in model:
            raise KeyError(f"Missing truth assignment for variable {self.name!r}")
        return bool(model[self.name])


@dataclass(frozen=True)
class Predicate(Formula):
    """Quantifier-free predicate atom P(t1, t2, ...) grounded as a propositional symbol."""

    symbol: str
    terms: Tuple[str, ...] = ()

    def atom_key(self) -> str:
        if not self.terms:
            return self.symbol
        return f"{self.symbol}({','.join(self.terms)})"

    def __repr__(self) -> str:
        return self.atom_key()

    def variables(self) -> Set[str]:
        return {self.atom_key()}

    def evaluate(self, model: Dict[str, bool]) -> bool:
        key = self.atom_key()
        if key not in model:
            raise KeyError(f"Missing truth assignment for predicate atom {key!r}")
        return bool(model[key])


@dataclass(frozen=True)
class Not(Formula):
    operand: Formula

    def __repr__(self) -> str:
        return f"¬({self.operand})"

    def variables(self) -> Set[str]:
        return self.operand.variables()

    def evaluate(self, model: Dict[str, bool]) -> bool:
        return not self.operand.evaluate(model)


@dataclass(frozen=True)
class And(Formula):
    left: Formula
    right: Formula

    def __repr__(self) -> str:
        return f"({self.left} ∧ {self.right})"

    def variables(self) -> Set[str]:
        return self.left.variables() | self.right.variables()

    def evaluate(self, model: Dict[str, bool]) -> bool:
        return self.left.evaluate(model) and self.right.evaluate(model)


@dataclass(frozen=True)
class Or(Formula):
    left: Formula
    right: Formula

    def __repr__(self) -> str:
        return f"({self.left} ∨ {self.right})"

    def variables(self) -> Set[str]:
        return self.left.variables() | self.right.variables()

    def evaluate(self, model: Dict[str, bool]) -> bool:
        return self.left.evaluate(model) or self.right.evaluate(model)


@dataclass(frozen=True)
class Xor(Formula):
    left: Formula
    right: Formula

    def __repr__(self) -> str:
        return f"({self.left} ⊕ {self.right})"

    def variables(self) -> Set[str]:
        return self.left.variables() | self.right.variables()

    def evaluate(self, model: Dict[str, bool]) -> bool:
        return self.left.evaluate(model) != self.right.evaluate(model)


@dataclass(frozen=True)
class Implies(Formula):
    antecedent: Formula
    consequent: Formula

    def __repr__(self) -> str:
        return f"({self.antecedent} → {self.consequent})"

    def variables(self) -> Set[str]:
        return self.antecedent.variables() | self.consequent.variables()

    def evaluate(self, model: Dict[str, bool]) -> bool:
        return (not self.antecedent.evaluate(model)) or self.consequent.evaluate(model)


@dataclass(frozen=True)
class Iff(Formula):
    left: Formula
    right: Formula

    def __repr__(self) -> str:
        return f"({self.left} ↔ {self.right})"

    def variables(self) -> Set[str]:
        return self.left.variables() | self.right.variables()

    def evaluate(self, model: Dict[str, bool]) -> bool:
        return self.left.evaluate(model) == self.right.evaluate(model)


def Conjunction(formulas: Sequence[Formula]) -> Formula:
    if not formulas:
        raise ValueError("Conjunction requires at least one formula")
    acc = formulas[0]
    for item in formulas[1:]:
        acc = And(acc, item)
    return acc


def Disjunction(formulas: Sequence[Formula]) -> Formula:
    if not formulas:
        raise ValueError("Disjunction requires at least one formula")
    acc = formulas[0]
    for item in formulas[1:]:
        acc = Or(acc, item)
    return acc


def eliminate_implications(expr: Formula) -> Formula:
    if isinstance(expr, (Var, Predicate)):
        return expr
    if isinstance(expr, Not):
        return Not(eliminate_implications(expr.operand))
    if isinstance(expr, And):
        return And(eliminate_implications(expr.left), eliminate_implications(expr.right))
    if isinstance(expr, Or):
        return Or(eliminate_implications(expr.left), eliminate_implications(expr.right))
    if isinstance(expr, Implies):
        a = eliminate_implications(expr.antecedent)
        b = eliminate_implications(expr.consequent)
        return Or(Not(a), b)
    if isinstance(expr, Iff):
        a = eliminate_implications(expr.left)
        b = eliminate_implications(expr.right)
        return And(Or(Not(a), b), Or(Not(b), a))
    if isinstance(expr, Xor):
        a = eliminate_implications(expr.left)
        b = eliminate_implications(expr.right)
        return And(Or(a, b), Or(Not(a), Not(b)))
    raise TypeError(f"Unsupported formula node: {type(expr)}")


def to_nnf(expr: Formula) -> Formula:
    if isinstance(expr, (Var, Predicate)):
        return expr
    if isinstance(expr, Not):
        inner = expr.operand
        if isinstance(inner, (Var, Predicate)):
            return expr
        if isinstance(inner, Not):
            return to_nnf(inner.operand)
        if isinstance(inner, And):
            return Or(to_nnf(Not(inner.left)), to_nnf(Not(inner.right)))
        if isinstance(inner, Or):
            return And(to_nnf(Not(inner.left)), to_nnf(Not(inner.right)))
    if isinstance(expr, And):
        return And(to_nnf(expr.left), to_nnf(expr.right))
    if isinstance(expr, Or):
        return Or(to_nnf(expr.left), to_nnf(expr.right))
    raise ValueError(f"Formula must be implication-free before NNF: {expr}")


def distribute_or_over_and(a: Formula, b: Formula) -> Formula:
    if isinstance(a, And):
        return And(distribute_or_over_and(a.left, b), distribute_or_over_and(a.right, b))
    if isinstance(b, And):
        return And(distribute_or_over_and(a, b.left), distribute_or_over_and(a, b.right))
    return Or(a, b)


def to_cnf_ast(expr: Formula) -> Formula:
    nnf = to_nnf(eliminate_implications(expr))

    def _cnf(node: Formula) -> Formula:
        if isinstance(node, (Var, Predicate, Not)):
            return node
        if isinstance(node, And):
            return And(_cnf(node.left), _cnf(node.right))
        if isinstance(node, Or):
            return distribute_or_over_and(_cnf(node.left), _cnf(node.right))
        raise ValueError(f"Unexpected AST node in CNF conversion: {node}")

    return _cnf(nnf)


class CNFEncoder:
    """Distributive Equivalence-Preserving CNF Encoder."""

    def __init__(self) -> None:
        self.var_to_id: Dict[str, int] = {}
        self.id_to_var: Dict[int, str] = {}

    def get_id(self, name: str) -> int:
        if name not in self.var_to_id:
            idx = len(self.var_to_id) + 1
            self.var_to_id[name] = idx
            self.id_to_var[idx] = name
        return self.var_to_id[name]

    def encode(self, expr: Formula) -> List[Clause]:
        cnf_tree = to_cnf_ast(expr)
        clauses: List[Clause] = []

        def collect_conjuncts(node: Formula) -> None:
            if isinstance(node, And):
                collect_conjuncts(node.left)
                collect_conjuncts(node.right)
            else:
                lits: Set[int] = set()
                collect_disjuncts(node, lits)
                clauses.append(frozenset(lits))

        def collect_disjuncts(node: Formula, lits: Set[int]) -> None:
            if isinstance(node, Or):
                collect_disjuncts(node.left, lits)
                collect_disjuncts(node.right, lits)
            elif isinstance(node, Var):
                lits.add(self.get_id(node.name))
            elif isinstance(node, Predicate):
                lits.add(self.get_id(node.atom_key()))
            elif isinstance(node, Not) and isinstance(node.operand, Var):
                lits.add(-self.get_id(node.operand.name))
            elif isinstance(node, Not) and isinstance(node.operand, Predicate):
                lits.add(-self.get_id(node.operand.atom_key()))
            else:
                raise ValueError(f"Non-literal encountered in CNF tree: {node}")

        collect_conjuncts(cnf_tree)
        return clauses


class TseitinEncoder:
    """
    Linear-Size Tseitin Definitional CNF Encoder.
    Converts any arbitrary formula of size N into an equisatisfiable CNF formula
    with O(N) clauses and O(N) auxiliary variables, preventing exponential blowup
    on nested equivalences, parity chains, and circuit-like formulas.
    """

    def __init__(self) -> None:
        self.var_to_id: Dict[str, int] = {}
        self.id_to_var: Dict[int, str] = {}
        self.auxiliary_ids: Set[int] = set()
        self._subformula_cache: Dict[Formula, int] = {}

    def get_id(self, name: str, is_aux: bool = False) -> int:
        if name not in self.var_to_id:
            idx = len(self.var_to_id) + 1
            self.var_to_id[name] = idx
            self.id_to_var[idx] = name
            if is_aux:
                self.auxiliary_ids.add(idx)
        return self.var_to_id[name]

    def _fresh_aux(self) -> int:
        aux_name = f"_tseitin_{len(self.auxiliary_ids) + 1}"
        return self.get_id(aux_name, is_aux=True)

    def encode(self, expr: Formula) -> List[Clause]:
        clauses: List[Clause] = []

        def _encode_node(node: Formula) -> int:
            if isinstance(node, Var):
                return self.get_id(node.name)
            if isinstance(node, Predicate):
                return self.get_id(node.atom_key())
            if isinstance(node, Not):
                return -_encode_node(node.operand)
            if node in self._subformula_cache:
                return self._subformula_cache[node]

            gate = self._fresh_aux()
            if isinstance(node, And):
                a = _encode_node(node.left)
                b = _encode_node(node.right)
                # gate <-> (a & b)
                clauses.append(frozenset({-gate, a}))
                clauses.append(frozenset({-gate, b}))
                clauses.append(frozenset({gate, -a, -b}))
            elif isinstance(node, Or):
                a = _encode_node(node.left)
                b = _encode_node(node.right)
                # gate <-> (a | b)
                clauses.append(frozenset({gate, -a}))
                clauses.append(frozenset({gate, -b}))
                clauses.append(frozenset({-gate, a, b}))
            elif isinstance(node, Implies):
                a = _encode_node(node.antecedent)
                b = _encode_node(node.consequent)
                # gate <-> (~a | b)
                clauses.append(frozenset({gate, a}))
                clauses.append(frozenset({gate, -b}))
                clauses.append(frozenset({-gate, -a, b}))
            elif isinstance(node, Iff):
                a = _encode_node(node.left)
                b = _encode_node(node.right)
                # gate <-> (a <-> b)
                clauses.append(frozenset({-gate, -a, b}))
                clauses.append(frozenset({-gate, a, -b}))
                clauses.append(frozenset({gate, a, b}))
                clauses.append(frozenset({gate, -a, -b}))
            elif isinstance(node, Xor):
                a = _encode_node(node.left)
                b = _encode_node(node.right)
                # gate <-> (a ^ b)
                clauses.append(frozenset({-gate, a, b}))
                clauses.append(frozenset({-gate, -a, -b}))
                clauses.append(frozenset({gate, -a, b}))
                clauses.append(frozenset({gate, a, -b}))
            else:
                raise TypeError(f"Unsupported AST node in Tseitin encoding: {type(node)}")

            self._subformula_cache[node] = gate
            return gate

        root_lit = _encode_node(expr)
        clauses.append(frozenset({root_lit}))
        return clauses


def to_dimacs(clauses: Sequence[Clause], num_vars: Optional[int] = None) -> str:
    """Serialize a clause database into standard DIMACS CNF format."""
    inferred_vars = max((abs(lit) for c in clauses for lit in c), default=0)
    total_vars = max(inferred_vars, num_vars or 0)
    lines = [f"p cnf {total_vars} {len(clauses)}"]
    for clause in clauses:
        ordered = sorted(clause, key=lambda x: (abs(x), x < 0))
        lines.append(" ".join(str(lit) for lit in ordered) + " 0")
    return "\n".join(lines)


def from_dimacs(dimacs_text: str) -> List[Clause]:
    """Parse standard DIMACS CNF text into a list of clauses."""
    clauses: List[Clause] = []
    current_lits: Set[int] = set()
    for raw_line in dimacs_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c") or line.startswith("p"):
            continue
        for token in line.split():
            if token == "%":
                break
            val = int(token)
            if val == 0:
                clauses.append(frozenset(current_lits))
                current_lits = set()
            else:
                current_lits.add(val)
    if current_lits:
        clauses.append(frozenset(current_lits))
    return clauses


@dataclass
class SolverStats:
    decisions: int = 0
    propagations: int = 0
    conflicts: int = 0
    learned_clauses: int = 0


class CDCLSolver:
    """
    Conflict-Driven Clause Learning (CDCL) SAT Solver with:
    - Boolean Constraint Propagation (unit propagation with antecedent tracking)
    - First-UIP (Unique Implication Point) resolution conflict analysis
    - Non-chronological backjumping
    - VSIDS-style exponential variable activity bumping and decay
    """

    def __init__(
        self,
        clauses: Iterable[Clause],
        decay_factor: float = 0.95,
        record_trace: bool = True,
    ) -> None:
        self.clauses: List[Clause] = []
        self.variables: Set[int] = set()
        self._has_empty_clause = False
        for c in clauses:
            if len(c) == 0:
                self._has_empty_clause = True
            if any(-lit in c for lit in c):
                continue
            self.clauses.append(c)
            for lit in c:
                self.variables.add(abs(lit))

        self.activity: Dict[int, float] = {v: 0.0 for v in self.variables}
        for c in self.clauses:
            for lit in c:
                self.activity[abs(lit)] += 1.0
        self._var_inc: float = 1.0
        self._decay: float = decay_factor
        self.record_trace = record_trace

        self.val: Dict[int, bool] = {}
        self.level: Dict[int, int] = {}
        self.reason: Dict[int, Optional[Clause]] = {}
        self.trail: List[int] = []
        self.current_level: int = 0
        self.stats = SolverStats()
        self.trace: List[str] = []

    def _lit_value(self, lit: int) -> Optional[bool]:
        v = abs(lit)
        if v not in self.val:
            return None
        assigned = self.val[v]
        return assigned if lit > 0 else (not assigned)

    def _assign(self, lit: int, level: int, reason: Optional[Clause]) -> None:
        v = abs(lit)
        self.val[v] = lit > 0
        self.level[v] = level
        self.reason[v] = reason
        self.trail.append(lit)

    def _propagate(self) -> Optional[Clause]:
        while True:
            propagated = False
            for clause in self.clauses:
                satisfied = False
                unassigned_lit: Optional[int] = None
                unassigned_count = 0

                for lit in clause:
                    v = self._lit_value(lit)
                    if v is True:
                        satisfied = True
                        break
                    if v is None:
                        unassigned_lit = lit
                        unassigned_count += 1
                        if unassigned_count > 1:
                            break

                if satisfied:
                    continue
                if unassigned_count == 0:
                    return clause
                if unassigned_count == 1 and unassigned_lit is not None:
                    self.stats.propagations += 1
                    self._assign(unassigned_lit, self.current_level, clause)
                    if self.record_trace:
                        self.trace.append(
                            f"[L{self.current_level}] Unit propagation: {unassigned_lit}"
                        )
                    propagated = True
            if not propagated:
                return None

    def _analyze_conflict(self, conflict_clause: Clause) -> Tuple[Clause, int]:
        learned: Set[int] = set(conflict_clause)

        def count_current_level(lits: Set[int]) -> int:
            return sum(1 for x in lits if self.level.get(abs(x), -1) == self.current_level)

        trail_idx = len(self.trail) - 1
        while count_current_level(learned) > 1 and trail_idx >= 0:
            pivot_lit = self.trail[trail_idx]
            trail_idx -= 1
            pivot_var = abs(pivot_lit)
            if -pivot_lit in learned and self.level.get(pivot_var) == self.current_level:
                antecedent = self.reason.get(pivot_var)
                if antecedent is not None:
                    learned.discard(-pivot_lit)
                    for other in antecedent:
                        if other != pivot_lit:
                            learned.add(other)

        for lit in learned:
            v = abs(lit)
            self.activity[v] = self.activity.get(v, 0.0) + self._var_inc
        self._var_inc /= self._decay

        lower_levels = [
            self.level[abs(lit)]
            for lit in learned
            if self.level.get(abs(lit), 0) < self.current_level
        ]
        backjump_level = max(lower_levels) if lower_levels else 0
        return frozenset(learned), backjump_level

    def _backtrack(self, target_level: int) -> None:
        while self.trail and self.level[abs(self.trail[-1])] > target_level:
            lit = self.trail.pop()
            v = abs(lit)
            del self.val[v]
            del self.level[v]
            del self.reason[v]
        self.current_level = target_level

    def _pick_branch_literal(self) -> Optional[int]:
        unassigned = [v for v in self.variables if v not in self.val]
        if not unassigned:
            return None
        chosen_var = max(unassigned, key=lambda v: (self.activity.get(v, 0.0), -v))
        return chosen_var

    def solve(self) -> Tuple[bool, Dict[int, bool]]:
        if self._has_empty_clause:
            if self.record_trace:
                self.trace.append("Empty clause detected in input -> UNSAT")
            return False, {}

        while True:
            conflict = self._propagate()
            if conflict is not None:
                self.stats.conflicts += 1
                if self.current_level == 0:
                    if self.record_trace:
                        self.trace.append("Root-level conflict derived -> UNSAT")
                    return False, {}

                learned_clause, bt_level = self._analyze_conflict(conflict)
                self.clauses.append(learned_clause)
                self.stats.learned_clauses += 1
                if self.record_trace:
                    self.trace.append(
                        f"[L{self.current_level}->L{bt_level}] Learned clause {sorted(learned_clause)}"
                    )
                self._backtrack(bt_level)
            else:
                branch_lit = self._pick_branch_literal()
                if branch_lit is None:
                    for v in self.variables:
                        self.val.setdefault(v, False)
                    return True, dict(self.val)

                self.current_level += 1
                self.stats.decisions += 1
                if self.record_trace:
                    self.trace.append(
                        f"[L{self.current_level}] Decision: {branch_lit}"
                    )
                self._assign(branch_lit, self.current_level, None)


@dataclass
class ProofResult:
    is_valid_theorem: bool
    encoding: str
    engine: str
    num_clauses: int
    decision_steps: int
    unit_propagations: int
    conflicts: int
    learned_clauses: int
    elapsed_ms: float
    counterexample: Optional[Dict[str, bool]] = None
    proof_trace: List[str] = field(default_factory=list)


class AutomatedTheoremProver:
    """
    Refutation-based Automated Theorem Prover.
    To prove |= F, encodes ¬F into CNF (via linear-size Tseitin transformation
    by default, or distributive CNF) and checks unsatisfiability via CDCL or DPLL.
    """

    def __init__(self, encoding: str = "tseitin", engine: str = "cdcl") -> None:
        if encoding not in ("tseitin", "distributive"):
            raise ValueError("encoding must be 'tseitin' or 'distributive'")
        if engine not in ("cdcl", "dpll"):
            raise ValueError("engine must be 'cdcl' or 'dpll'")
        self.encoding = encoding
        self.engine = engine

    def _encode_formula(
        self, formula: Formula
    ) -> Tuple[List[Clause], Dict[int, str], Set[int]]:
        if self.encoding == "tseitin":
            enc = TseitinEncoder()
            clauses = enc.encode(formula)
            return clauses, enc.id_to_var, enc.auxiliary_ids
        enc_dist = CNFEncoder()
        clauses = enc_dist.encode(formula)
        return clauses, enc_dist.id_to_var, set()

    def _solve_dpll(
        self, clauses: List[Clause]
    ) -> Tuple[bool, Dict[int, bool], SolverStats, List[str]]:
        stats = SolverStats()
        trace: List[str] = []

        def simplify(cls: List[Clause], lit: int) -> Optional[List[Clause]]:
            reduced: List[Clause] = []
            neg = -lit
            for c in cls:
                if lit in c:
                    continue
                if neg in c:
                    nc = frozenset(x for x in c if x != neg)
                    if not nc:
                        return None
                    reduced.append(nc)
                else:
                    reduced.append(c)
            return reduced

        def dpll(
            cls: List[Clause], assign: Dict[int, bool]
        ) -> Tuple[bool, Dict[int, bool]]:
            cls = [c for c in cls if not any(-x in c for x in c)]
            if any(len(c) == 0 for c in cls):
                return False, assign
            if not cls:
                return True, assign

            cur = cls
            cur_assign = dict(assign)
            while True:
                units = [next(iter(c)) for c in cur if len(c) == 1]
                if not units:
                    break
                u = units[0]
                stats.propagations += 1
                cur_assign[abs(u)] = u > 0
                trace.append(f"Unit propagation: {u}")
                nxt = simplify(cur, u)
                if nxt is None:
                    stats.conflicts += 1
                    return False, cur_assign
                if not nxt:
                    return True, cur_assign
                cur = nxt

            all_lits = {x for c in cur for x in c}
            pures = [x for x in all_lits if -x not in all_lits]
            for p in pures:
                cur_assign[abs(p)] = p > 0
                nxt = simplify(cur, p)
                if nxt is None:
                    return False, cur_assign
                if not nxt:
                    return True, cur_assign
                cur = nxt

            min_len = min(len(c) for c in cur)
            counts: Dict[int, int] = {}
            for c in cur:
                if len(c) == min_len:
                    for x in c:
                        counts[x] = counts.get(x, 0) + 1
            chosen = max(counts, key=lambda k: counts[k])
            stats.decisions += 1

            for branch in (chosen, -chosen):
                branch_assign = dict(cur_assign)
                branch_assign[abs(branch)] = branch > 0
                reduced = simplify(cur, branch)
                if reduced is not None:
                    sat, final_assign = dpll(reduced, branch_assign)
                    if sat:
                        return True, final_assign
                else:
                    stats.conflicts += 1
            return False, cur_assign

        is_sat, model = dpll(clauses, {})
        return is_sat, model, stats, trace

    def check_satisfiability(
        self, formula: Formula
    ) -> Tuple[bool, Optional[Dict[str, bool]], SolverStats]:
        clauses, id_to_var, aux_ids = self._encode_formula(formula)
        if self.engine == "cdcl":
            solver = CDCLSolver(clauses, record_trace=False)
            is_sat, raw_model = solver.solve()
            stats = solver.stats
        else:
            is_sat, raw_model, stats, _ = self._solve_dpll(clauses)

        if not is_sat:
            return False, None, stats

        user_vars = formula.variables()
        clean_model: Dict[str, bool] = {}
        for var_id, truth_val in sorted(raw_model.items()):
            if var_id not in aux_ids and var_id in id_to_var:
                clean_model[id_to_var[var_id]] = truth_val
        for name in sorted(user_vars):
            clean_model.setdefault(name, False)
        return True, clean_model, stats

    def verify_theorem(
        self, theorem: Formula, assumptions: Optional[Sequence[Formula]] = None
    ) -> ProofResult:
        start_t = time.perf_counter()
        full_goal = (
            Implies(Conjunction(list(assumptions)), theorem)
            if assumptions
            else theorem
        )
        negated_goal = Not(full_goal)
        clauses, id_to_var, aux_ids = self._encode_formula(negated_goal)

        header_trace = [
            f"Conjecture: {full_goal}",
            f"Refutation target: {negated_goal}",
            f"Encoded into {len(clauses)} CNF clauses ({self.encoding})",
        ]

        if self.engine == "cdcl":
            solver = CDCLSolver(clauses, record_trace=True)
            is_sat, raw_model = solver.solve()
            stats = solver.stats
            engine_trace = solver.trace
        else:
            is_sat, raw_model, stats, engine_trace = self._solve_dpll(clauses)

        elapsed = (time.perf_counter() - start_t) * 1000.0

        if not is_sat:
            return ProofResult(
                is_valid_theorem=True,
                encoding=self.encoding,
                engine=self.engine,
                num_clauses=len(clauses),
                decision_steps=stats.decisions,
                unit_propagations=stats.propagations,
                conflicts=stats.conflicts,
                learned_clauses=stats.learned_clauses,
                elapsed_ms=elapsed,
                counterexample=None,
                proof_trace=header_trace + engine_trace,
            )

        counter: Dict[str, bool] = {}
        for var_id, val in sorted(raw_model.items()):
            if var_id not in aux_ids and var_id in id_to_var:
                counter[id_to_var[var_id]] = val
        for name in sorted(full_goal.variables()):
            counter.setdefault(name, False)

        return ProofResult(
            is_valid_theorem=False,
            encoding=self.encoding,
            engine=self.engine,
            num_clauses=len(clauses),
            decision_steps=stats.decisions,
            unit_propagations=stats.propagations,
            conflicts=stats.conflicts,
            learned_clauses=stats.learned_clauses,
            elapsed_ms=elapsed,
            counterexample=counter,
            proof_trace=header_trace + engine_trace,
        )


def build_pigeonhole_formula(pigeons: int, holes: int) -> Formula:
    """
    Constructs the Pigeonhole Principle formula PHP(pigeons, holes) as an
    unsatisfiable conjunction when pigeons > holes; its negation is a classic
    hard combinatorial tautology that exercises CDCL conflict clause learning.
    """
    p_vars = [
        [Predicate("InHole", (f"p{i}", f"h{j}")) for j in range(holes)]
        for i in range(pigeons)
    ]
    at_least_one_hole = [Disjunction(p_vars[i]) for i in range(pigeons)]
    no_shared_hole: List[Formula] = []
    for j in range(holes):
        for i1 in range(pigeons):
            for i2 in range(i1 + 1, pigeons):
                no_shared_hole.append(~(p_vars[i1][j] & p_vars[i2][j]))
    return Conjunction(at_least_one_hole + no_shared_hole)


def run_verification_suite() -> None:
    P, Q, R, S = Var("P"), Var("Q"), Var("R"), Var("S")
    prover = AutomatedTheoremProver(encoding="tseitin", engine="cdcl")

    theorems: List[Tuple[str, Formula]] = [
        ("Law of Excluded Middle", P | ~P),
        ("Peirce's Law", ((P >> Q) >> P) >> P),
        ("Lukasiewicz Axiom 3", (~P >> ~Q) >> (Q >> P)),
        ("Frege's Theorem", (P >> (Q >> R)) >> ((P >> Q) >> (P >> R))),
        ("Constructive Dilemma", ((P >> Q) & (R >> S) & (P | R)) >> (Q | S)),
        ("De Morgan's Equivalence", (~(P & Q)).iff(~P | ~Q)),
        (
            "Biconditional Associativity (Tseitin Stress)",
            ((P.iff(Q)).iff(R)).iff(P.iff(Q.iff(R))),
        ),
        ("Pigeonhole Principle Negation ~PHP(4,3)", ~build_pigeonhole_formula(4, 3)),
        ("Invalid Fallacy (Affirming the Consequent)", ((P >> Q) & Q) >> P),
    ]

    print("Symbolic Theorem Prover — Tseitin CNF + CDCL Verification Suite")
    print("=" * 72)
    for name, formula in theorems:
        res = prover.verify_theorem(formula)
        status = "VALID (PROVED)" if res.is_valid_theorem else "INVALID (COUNTERMODEL)"
        detail = (
            f"clauses={res.num_clauses}, conflicts={res.conflicts}, learned={res.learned_clauses}"
            if res.is_valid_theorem
            else f"countermodel={res.counterexample}"
        )
        print(f"[*] {name}: {status} [{detail}] ({res.elapsed_ms:.3f} ms)")


if __name__ == "__main__":
    run_verification_suite()
