from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, Tuple

from chinese_chess.training.training_data import TrainingSample, position_key


def audit_label_consistency(
    samples: Iterable[TrainingSample],
) -> dict:
    outcomes: Dict[Tuple[Tuple[int, ...], int], Counter] = {}
    occurrences = 0
    for sample in samples:
        key = position_key(sample)
        counts = outcomes.setdefault(key, Counter())
        counts[sample.outcome] += 1
        occurrences += 1

    repeated_positions = 0
    consistent_repeated = 0
    conflicting_positions = 0
    conflicting_occurrences = 0
    agreement_numerator = 0
    agreement_denominator = 0
    for counts in outcomes.values():
        total = sum(counts.values())
        if total < 2:
            continue
        repeated_positions += 1
        agreement_numerator += max(counts.values())
        agreement_denominator += total
        if len(counts) == 1:
            consistent_repeated += 1
        else:
            conflicting_positions += 1
            conflicting_occurrences += total

    return {
        "occurrences": occurrences,
        "unique_positions": len(outcomes),
        "repeated_positions": repeated_positions,
        "repeated_occurrences": agreement_denominator,
        "consistent_repeated_positions": consistent_repeated,
        "conflicting_positions": conflicting_positions,
        "conflicting_occurrences": conflicting_occurrences,
        "conflicting_occurrence_fraction": (
            conflicting_occurrences / occurrences if occurrences else 0.0
        ),
        "majority_label_agreement": (
            agreement_numerator / agreement_denominator
            if agreement_denominator
            else None
        ),
        "duplicate_removed_after_audit": max(
            occurrences - len(outcomes),
            0,
        ),
    }
