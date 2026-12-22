// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retain a GPU prefix when the predicted advantage of restoring shared KV is small.

use super::{parameters::PolicyParameters, picker::DefaultPicker};
use dynamo_kv_router::plugins::worker_selection::*;

pub(super) struct GpuPreservationPicker {
    default: DefaultPicker,
    margin_tokens: f64,
    prefill_load_scale: f64,
}

impl GpuPreservationPicker {
    pub(super) fn new(default: DefaultPicker, parameters: &PolicyParameters) -> Self {
        let model = parameters
            .l3_restore_cost
            .expect("GPU preservation requires L3 pricing");
        Self {
            default,
            margin_tokens: parameters.l3_gpu_preservation_margin_ms / model.ms_per_q_token,
            prefill_load_scale: parameters.prefill_load_scale,
        }
    }
}

impl WorkerPicker for GpuPreservationPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let original = self.default.pick(request, input)?;
        if request.info().pinned_worker().is_some() || !request.tracks_prefill_tokens() {
            return Ok(original);
        }
        let Some(cache) = input.cache() else {
            return Ok(original);
        };
        let selected_cache = cache
            .get(original)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("selected cache row unavailable"))?;
        let (estimate, _) = selected_cache.accounting_cache_estimate();
        let device = if selected_cache.has_tier_matches() {
            selected_cache.device_overlap_blocks()
        } else {
            estimate
        };
        let local =
            device + selected_cache.host_overlap_blocks() + selected_cache.disk_overlap_blocks();
        let shared = selected_cache.shared_hits().map_or(0, |hits| {
            hits.loadable_beyond(local.round().max(0.0) as u32)
        });
        if shared == 0 {
            return Ok(original);
        }
        let candidates = input.candidates();
        let gpu = candidates
            .iter()
            .enumerate()
            .filter(|(row, _)| {
                cache.get(*row).is_some_and(|cache| {
                    cache.has_tier_matches()
                        && cache.device_overlap_blocks() > 0.0
                        && cache.host_overlap_blocks() == 0.0
                        && cache.disk_overlap_blocks() == 0.0
                        && cache.shared_hits().is_some_and(|hits| {
                            hits.loadable_beyond(
                                cache.device_overlap_blocks().round().max(0.0) as u32
                            ) == 0
                        })
                })
            })
            .min_by(|(_, left), (_, right)| {
                left.cost().total_cmp(&right.cost()).then_with(|| {
                    let left = left.worker();
                    let right = right.worker();
                    (left.worker_id, left.dp_rank).cmp(&(right.worker_id, right.dp_rank))
                })
            });
        let Some((gpu_row, gpu)) = gpu else {
            return Ok(original);
        };
        let original_candidate = &candidates[original];
        let margin = self.margin_tokens / f64::from(request.block_size());
        let advantage = (gpu.cost() - original_candidate.cost()) / self.prefill_load_scale;
        let preserved = advantage <= margin;
        let final_row = if preserved { gpu_row } else { original };
        tracing::trace!(
            target: "dynamo_l3_gpu_preservation",
            request_id = request.info().request_id(),
            original_worker = ?original_candidate.worker(),
            original_cost = original_candidate.cost(),
            gpu_worker = ?gpu.worker(),
            gpu_cost = gpu.cost(),
            margin,
            advantage,
            prefill_load_scale = self.prefill_load_scale,
            shared_blocks = shared,
            preserved,
            final_worker = ?candidates[final_row].worker(),
            final_cost = candidates[final_row].cost(),
            "Native GPU preservation decision"
        );
        Ok(final_row)
    }
}
