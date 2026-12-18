"""xasset-mm: Cross-asset lead-lag market making and cross-hedging lab."""

from xasset_mm.accounting import MultiAssetLedger
from xasset_mm.kalman import OnlineCrossAssetKalman
from xasset_mm.policies import POLICY_NAMES, make_policy
from xasset_mm.simulator import simulate_path
from xasset_mm.types import (
    CalibrationResult,
    MarketParams,
    Observation,
    PathSummary,
    PolicyConfig,
    Quote,
)

__all__ = [
    "CalibrationResult",
    "MarketParams",
    "MultiAssetLedger",
    "Observation",
    "OnlineCrossAssetKalman",
    "POLICY_NAMES",
    "PathSummary",
    "PolicyConfig",
    "Quote",
    "make_policy",
    "simulate_path",
]
