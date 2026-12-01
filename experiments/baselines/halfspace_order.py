"""Unit-weight, unit-cost specialization of Ghuge et al. Algorithms 1 and 3.

Primary source: https://arxiv.org/pdf/2111.05687v2, Sections 2, 3, and 5.
The source objective is expected explainable evaluation cost. The returned order
also supports measurement at a hard budget. Its source guarantee concerns
unrestricted physical items and its declared independent primitive distribution.
"""

from fractions import Fraction

from branchcert import Cell, ExactPlanner


def expansion_constant(halfspaces: int) -> tuple[Fraction, Fraction]:
    """Choose epsilon=0.15/d and an explicit sufficient source constant C.

    With m=ceil(log2(2/epsilon)), mu=4m and C=1+2mu/epsilon,
    Lemma 3.6 requires exp(1-mu)*mu <= epsilon. For m >= 4,
    mu*exp(1-mu) <= 2**(1-m) <= epsilon. This choice fixes
    the asymptotic constant before outcome inspection.
    """
    if type(halfspaces) is not int or halfspaces < 1:
        raise ValueError("halfspaces requires a positive integer")
    epsilon = Fraction(3, 20 * halfspaces)
    m = 0
    while 2**m < 2 / epsilon:
        m += 1
    return epsilon, 1 + 8 * m / epsilon


def unit_stoch_knap(items, rewards, budget: int, epsilon: Fraction, expansion: Fraction):
    """Run the source AKS selection on Bernoulli rewards in {0, 1}.

    Every scale divides each positive expected reward by the same number.
    The density order and the rounded AKS set therefore stay fixed across
    scales. Return the first poor scale as a checkable algorithm trace.
    Zero-reward items retain their deterministic physical-index tie order.
    """
    ordered = sorted(items, key=lambda i: (-rewards[i], i))
    capacity = expansion * budget
    take = min(len(ordered), (capacity.numerator + capacity.denominator - 1) // capacity.denominator)
    selected = tuple(ordered[:take])
    derivative = rewards[selected[-1]] if selected and capacity <= len(ordered) else Fraction()
    scale = 1
    while derivative / scale > epsilon / budget:
        scale *= 2
    return selected, scale


def halfspace_order(policy: ExactPlanner) -> tuple[Cell, ...]:
    """Build Algorithm 3's deduplicated static physical-item sequence.

    The binary transformation Z=1-z gives each candidate-target halfspace
    unit weights on its child items and shared incumbent items. Each phase
    fixes its remaining set before all halfspace and polarity knapsack calls.
    Repeated list entries refer to one already observed physical item.
    """
    cells = tuple((k, q, i) for (k, q), row in zip(policy.rows, policy.probabilities, strict=True)
                  for i in range(len(row)))
    probabilities = tuple(p if k is not None else 1 - p
                          for (k, _), row in zip(policy.rows, policy.probabilities, strict=True)
                          for p in row)
    halfspaces = tuple((k, q) for k in policy.candidates for q in policy.thresholds)
    if not halfspaces:
        return cells
    epsilon, expansion = expansion_constant(len(halfspaces))
    order, used, budget = [], set(), 1
    while len(used) < len(cells):
        remaining = tuple(i for i in range(len(cells)) if i not in used)
        for child, target in halfspaces:
            for polarity in (0, 1):
                rewards = tuple(
                    (p if polarity else 1 - p) if q == target and k in (None, child)
                    else Fraction()
                    for (k, q, _), p in zip(cells, probabilities, strict=True)
                )
                selected, _ = unit_stoch_knap(remaining, rewards, budget, epsilon, expansion)
                for i in selected:
                    if i not in used:
                        used.add(i)
                        order.append(cells[i])
        budget *= 2
    return tuple(order)
