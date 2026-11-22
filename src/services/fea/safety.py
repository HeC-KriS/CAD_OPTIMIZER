"""Factor of Safety calculation and structural safety verdict engine."""
from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

from .config import FailureCriterion, MaterialConfig, SafetyCriteria
from .models import SafetyResult, SafetyStatus, StressResult

logger = logging.getLogger(__name__)


class SafetyCalculator:
    """Evaluates Factor of Safety and assigns PASS / WARNING / FAIL verdicts."""

    def __init__(self, criteria: SafetyCriteria, material: MaterialConfig) -> None:
        self.criteria = criteria
        self.material = material

    def calculate(
        self,
        stress: StressResult,
        solver_succeeded: bool = True,
    ) -> SafetyResult:
        """Compute FOS, margin, and safety status.

        Args:
            stress: StressResult containing extracted stresses.
            solver_succeeded: True if solver completed successfully.

        Returns:
            SafetyResult with FOS, margin, status, and warnings.
        """
        required = self.criteria.required_safety_factor
        res = SafetyResult(
            required_safety_factor=required,
            critical_location_mm=stress.max_location_mm,
        )

        if not solver_succeeded:
            res.status = SafetyStatus.INCONCLUSIVE
            res.warnings.append("Solver failed or did not run; FOS cannot be evaluated.")
            return res

        # Select criterion
        crit = self.criteria.failure_criterion
        if crit == FailureCriterion.VON_MISES_YIELD and not self.material.is_ductile:
            crit = FailureCriterion.MAX_PRINCIPAL_STRESS
            res.warnings.append("Material is brittle; automatically switched failure criterion to MAX_PRINCIPAL_STRESS.")

        res.failure_criterion_used = crit.value

        # Calculate FOS
        if crit == FailureCriterion.VON_MISES_YIELD:
            max_stress = stress.max_von_mises_mpa
            ref_strength = self.material.yield_strength
            res.max_stress_mpa = max_stress
            res.reference_strength_mpa = ref_strength

            if max_stress is None or not math.isfinite(max_stress) or max_stress <= 0:
                res.status = SafetyStatus.INCONCLUSIVE
                res.warnings.append(f"Invalid or non-positive max von Mises stress: {max_stress}.")
                return res

            fos = ref_strength / max_stress

        else:  # MAX_PRINCIPAL_STRESS
            max_stress = stress.max_principal_stress_mpa
            ref_strength = self.material.ultimate_tensile_strength
            res.max_stress_mpa = max_stress
            res.reference_strength_mpa = ref_strength

            if max_stress is None or not math.isfinite(max_stress) or max_stress <= 0:
                # If all principal stresses are compressive (<= 0), tensile failure does not occur
                fos = float("inf")
            else:
                fos = ref_strength / max_stress

        res.factor_of_safety = round(float(fos), 3)
        res.margin = round(float(fos - required), 3)

        # Assign verdict
        if not math.isfinite(fos) or fos <= 0:
            res.status = SafetyStatus.FAIL
            res.warnings.append("Calculated FOS is non-finite or negative.")
        elif fos < required:
            res.status = SafetyStatus.FAIL
            res.warnings.append(f"FOS {fos:.2f} is below the required threshold of {required:.2f}.")
        elif fos < required * 1.10:  # Within 10% margin -> WARNING
            res.status = SafetyStatus.WARNING
            res.warnings.append(
                f"FOS {fos:.2f} is within 10% of the minimum required {required:.2f}. "
                "Consider increasing section thickness or lightweighting margin."
            )
        else:
            res.status = SafetyStatus.PASS

        # Stress concentration check
        if stress.avg_von_mises_mpa and stress.avg_von_mises_mpa > 0 and stress.max_von_mises_mpa:
            ratio = stress.max_von_mises_mpa / stress.avg_von_mises_mpa
            res.stress_concentration_ratio = round(float(ratio), 2)
            threshold = self.criteria.warn_if_stress_concentration_ratio_exceeds
            if ratio > threshold:
                res.warnings.append(
                    f"Stress concentration ratio max/avg = {ratio:.1f} exceeds threshold ({threshold:.1f}). "
                    "Geometric notch or load singularity detected."
                )
                if res.status == SafetyStatus.PASS:
                    res.status = SafetyStatus.WARNING

        logger.info(
            "Safety evaluation: status=%s, FOS=%.2f (required=%.2f, margin=%+.2f)",
            res.status.value, res.factor_of_safety, required, res.margin
        )
        return res
