// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional workload-calibrated L3 restore fee, expressed in equivalent prefill tokens.

#[derive(Clone, Copy, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct L3RestoreCost {
    pub(super) ms_per_q_token: f64,
    pub(super) intercept_ms: f64,
    pub(super) slope_ms_per_token: f64,
    pub(super) min_tokens: u32,
    pub(super) max_tokens: u32,
}

impl L3RestoreCost {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !self.ms_per_q_token.is_finite() || self.ms_per_q_token <= 0.0 {
            return Err("l3_restore_cost.ms_per_q_token must be finite and positive".into());
        }
        for (name, value) in [
            ("intercept_ms", self.intercept_ms),
            ("slope_ms_per_token", self.slope_ms_per_token),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "l3_restore_cost.{name} must be finite and non-negative"
                ));
            }
        }
        if self.min_tokens == 0 || self.max_tokens < self.min_tokens {
            return Err("l3_restore_cost requires 0 < min_tokens <= max_tokens".into());
        }
        let maximum_fee = (self.intercept_ms
            + self.slope_ms_per_token * f64::from(self.max_tokens))
            / self.ms_per_q_token;
        if !maximum_fee.is_finite() {
            return Err("l3_restore_cost must produce a finite equivalent token fee".into());
        }
        Ok(())
    }

    pub(super) fn prepare(self, tail_credit: f64) -> PreparedL3RestoreCost {
        let fee_intercept = self.intercept_ms / self.ms_per_q_token;
        let fee_slope = self.slope_ms_per_token / self.ms_per_q_token;
        let min_tokens = f64::from(self.min_tokens);
        let max_tokens = f64::from(self.max_tokens);
        PreparedL3RestoreCost {
            fee_intercept,
            fee_slope,
            min_tokens,
            max_tokens,
            minimum_fee: fee_intercept + fee_slope * min_tokens,
            maximum_credit: max_tokens - fee_intercept - fee_slope * max_tokens,
            tail_credit,
        }
    }
}

/// All time-to-token conversions happen at policy construction, not per candidate.
pub(super) struct PreparedL3RestoreCost {
    fee_intercept: f64,
    fee_slope: f64,
    min_tokens: f64,
    max_tokens: f64,
    minimum_fee: f64,
    maximum_credit: f64,
    tail_credit: f64,
}

impl PreparedL3RestoreCost {
    pub(super) fn net_credit(&self, tokens: f64) -> f64 {
        if tokens == 0.0 {
            // No restore operation, hence no fixed initiation fee.
            0.0
        } else if tokens < self.min_tokens {
            // Unmeasured short restores conservatively pay the smallest measured fee.
            tokens - self.minimum_fee
        } else if tokens <= self.max_tokens {
            tokens - self.fee_intercept - self.fee_slope * tokens
        } else {
            // Retain legacy marginal credit outside support without dropping the credit
            // already earned at the measured boundary.
            self.maximum_credit + self.tail_credit * (tokens - self.max_tokens)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> L3RestoreCost {
        L3RestoreCost {
            ms_per_q_token: 0.05896678305905126,
            intercept_ms: 381.15862558129953,
            slope_ms_per_token: 0.004546336639186106,
            min_tokens: 3200,
            max_tokens: 684800,
        }
    }

    #[test]
    fn matches_frozen_restore_fee_and_preserves_negative_credit() {
        let config = profile();
        let model = config.prepare(0.25);
        assert_eq!(model.net_credit(0.0), 0.0);
        for e in (3200..=684800).step_by(3200) {
            let e = f64::from(e);
            let expected =
                e - (config.intercept_ms + config.slope_ms_per_token * e) / config.ms_per_q_token;
            assert!((model.net_credit(e) - expected).abs() < 1e-9);
        }
        assert!(model.net_credit(3200.0) < 0.0);
    }

    #[test]
    fn unsupported_lengths_are_continuous_at_both_support_boundaries() {
        let model = profile().prepare(0.25);
        assert!((model.net_credit(3200.0) - model.net_credit(3199.0) - 1.0).abs() < 1e-9);
        assert!((model.net_credit(684801.0) - model.net_credit(684800.0) - 0.25).abs() < 1e-9);
        assert!((model.net_credit(688000.0) - model.net_credit(684800.0) - 800.0).abs() < 1e-9);
    }

    #[test]
    fn alpha_changes_only_the_equivalent_restore_fee() {
        let config = profile();
        let model = config.prepare(0.25);
        let faster_compute = L3RestoreCost {
            ms_per_q_token: config.ms_per_q_token / 2.0,
            ..config
        }
        .prepare(0.25);
        let e = 60800.0;
        assert!((e - faster_compute.net_credit(e) - 2.0 * (e - model.net_credit(e))).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_units_ranges_and_overflow() {
        for config in [
            L3RestoreCost {
                ms_per_q_token: 0.0,
                ..profile()
            },
            L3RestoreCost {
                ms_per_q_token: f64::NAN,
                ..profile()
            },
            L3RestoreCost {
                intercept_ms: -1.0,
                ..profile()
            },
            L3RestoreCost {
                slope_ms_per_token: f64::INFINITY,
                ..profile()
            },
            L3RestoreCost {
                min_tokens: 0,
                ..profile()
            },
            L3RestoreCost {
                max_tokens: 3199,
                ..profile()
            },
            L3RestoreCost {
                ms_per_q_token: f64::MIN_POSITIVE,
                intercept_ms: f64::MAX,
                ..profile()
            },
        ] {
            assert!(config.validate().is_err());
        }
        assert!(profile().validate().is_ok());
    }
}
