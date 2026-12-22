// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_scheduler::host::{SchedulingRequest, WorkerSelector};
use serde_json::json;
use std::collections::HashMap;
use support::*;

fn profile() -> serde_json::Value {
    json!({"ms_per_q_token": 1.0, "intercept_ms": 100.0, "slope_ms_per_token": 0.0,
           "min_tokens": 100, "max_tokens": 10000})
}

fn policy(parameters: serde_json::Value, role: WorkerType) -> WorkerSelectionPolicy {
    let file = tempfile::NamedTempFile::new().unwrap();
    let entry = json!({"type": "dynamo-default-cost-fn", "parameters": parameters});
    std::fs::write(
        file.path(),
        json!({"worker_selection": {
            "prefill": entry, "decode": entry
        }})
        .to_string(),
    )
    .unwrap();
    let config = KvRouterConfig {
        overlap_score_credit_decay: 0.0,
        router_temperature: 0.0,
        router_policy_config: Some(file.path().display().to_string()),
        ..Default::default()
    };
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let factory = registry.resolve(&config).unwrap().unwrap();
    factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        role,
        RoutingPartitionRef::new("model", "default"),
    ))
}

fn parameters(margin: f64) -> serde_json::Value {
    json!({"l3_restore_cost": profile(), "l3_gpu_preservation_margin_ms": margin,
           "overlap_score_credit": 1.0, "host_cache_hit_weight": 0.0,
           "disk_cache_hit_weight": 0.0, "decode_active_request_weight": 0.0})
}

fn scenario() -> (HashMap<u64, TestWorker>, SchedulingRequest) {
    let (workers, mut request) = fixture(2, 1100);
    request.overlap = Default::default();
    request.shared_cache_hits = Some(SharedCacheHits::from_ranges(
        std::iter::once(0..10).collect(),
    ));
    for (worker, load) in &mut request.worker_loads {
        *load = Default::default();
        load.active_prefill_tokens = if worker.worker_id == 0 { 600 } else { 0 }
            + if worker.dp_rank == 1 { 100000 } else { 0 };
        let device = if worker.worker_id == 0 { 10 } else { 0 };
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, device);
        request
            .overlap
            .effective_overlap_blocks
            .insert(*worker, device as f64);
        request
            .overlap
            .effective_cached_tokens
            .insert(*worker, device * 100);
    }
    (workers, request)
}

#[test]
fn exact_margin_retains_gpu_and_books_only_the_selected_work() {
    let (workers, request) = scenario();
    for (margin, expected, work) in [(0.0, 1, 200), (499.0, 1, 200), (500.0, 0, 100)] {
        let policy = policy(parameters(margin), WorkerType::Prefill);
        let selected = policy
            .select_worker(selection_input(&workers, &request, 100))
            .unwrap();
        assert_eq!(selected.worker, WorkerWithDpRank::new(expected, 0));
        assert_eq!(selected.prefill_load_tokens, Some(work));
        assert_eq!(selected.cached_tokens, if expected == 0 { 1000 } else { 0 });
    }
    let mut scaled = parameters(500.0);
    scaled["prefill_load_scale"] = json!(2.0);
    let selected = policy(scaled, WorkerType::Prefill)
        .select_worker(selection_input(&workers, &request, 100))
        .unwrap();
    assert_eq!(selected.worker.worker_id, 0);
    assert_eq!(selected.prefill_load_tokens, Some(100));
}

#[test]
fn large_advantage_and_absent_gpu_reference_keep_the_original_choice() {
    let policy = policy(parameters(500.0), WorkerType::Prefill);
    for case in 0..5 {
        let (workers, mut request) = scenario();
        match case {
            0 => {
                for (worker, load) in &mut request.worker_loads {
                    if worker.worker_id == 0 {
                        load.active_prefill_tokens += 1000;
                    }
                }
            }
            1 => request.overlap.tier_overlap_blocks = Default::default(),
            2 => {
                for worker in request
                    .worker_loads
                    .keys()
                    .filter(|worker| worker.worker_id == 0)
                {
                    request
                        .overlap
                        .tier_overlap_blocks
                        .host_pinned
                        .insert(*worker, 1);
                }
            }
            3 => {
                for worker in request
                    .worker_loads
                    .keys()
                    .filter(|worker| worker.worker_id == 0)
                {
                    request
                        .overlap
                        .tier_overlap_blocks
                        .device
                        .insert(*worker, 5);
                }
            }
            4 => request.allowed_worker_ids = Some([1].into_iter().collect()),
            _ => unreachable!(),
        }
        let selected = policy
            .select_worker(selection_input(&workers, &request, 100))
            .unwrap();
        assert_eq!(selected.worker.worker_id, 1, "case {case}");
        assert_eq!(selected.prefill_load_tokens, Some(200));
    }
}

#[test]
fn pinned_non_prefill_and_non_loadable_shared_ranges_bypass_preservation() {
    let original = policy(parameters(0.0), WorkerType::Prefill);
    let policy = policy(parameters(500.0), WorkerType::Prefill);
    for case in 0..4 {
        let (workers, mut request) = scenario();
        match case {
            0 => request.pinned_worker = Some(WorkerWithDpRank::new(1, 0)),
            1 => {
                request.track_prefill_tokens = false;
                // Make the legacy minimum unique; two independent unseeded
                // pickers may legitimately choose different equal-cost rows.
                for (worker, load) in &mut request.worker_loads {
                    load.active_decode_blocks =
                        (worker.worker_id * 2 + u64::from(worker.dp_rank)) as usize;
                }
            }
            2 => request.shared_cache_hits = None,
            3 => {
                request.shared_cache_hits = Some(SharedCacheHits::from_ranges(
                    std::iter::once(11..20).collect(),
                ))
            }
            _ => unreachable!(),
        }
        let selected = policy
            .select_worker(selection_input(&workers, &request, 100))
            .unwrap();
        let reference = original
            .select_worker(selection_input(&workers, &request, 100))
            .unwrap();
        assert_eq!(selected.worker, reference.worker, "case {case}");
        assert_eq!(selected.prefill_load_tokens, reference.prefill_load_tokens);
    }
}

#[test]
fn runtime_margin_update_and_reset_rebuild_the_picker_without_changing_scores() {
    let (workers, request) = scenario();
    let mut policy = policy(parameters(0.0), WorkerType::Prefill);
    let before = policy
        .select_worker(selection_input(&workers, &request, 100))
        .unwrap();
    policy
        .update_runtime_config(RuntimePolicyUpdate::patch(
            0,
            json!({"l3_gpu_preservation_margin_ms": 500.0})
                .as_object()
                .unwrap()
                .clone(),
        ))
        .unwrap();
    assert_eq!(
        policy
            .select_worker(selection_input(&workers, &request, 100))
            .unwrap()
            .worker
            .worker_id,
        0
    );
    policy
        .update_runtime_config(RuntimePolicyUpdate::reset(1))
        .unwrap();
    let reset = policy
        .select_worker(selection_input(&workers, &request, 100))
        .unwrap();
    assert_eq!(reset.worker, before.worker);
    assert_eq!(
        reset.log_fields.unwrap().logit,
        before.log_fields.unwrap().logit
    );
    for values in [
        json!({"l3_gpu_preservation_margin_ms": -1.0}),
        json!({"l3_gpu_preservation_margin_ms": 1e308, "l3_restore_cost": {
            "ms_per_q_token": 0.01, "intercept_ms": 1.0, "slope_ms_per_token": 0.0,
            "min_tokens": 100, "max_tokens": 10000}}),
    ] {
        assert!(
            policy
                .update_runtime_config(RuntimePolicyUpdate::patch(
                    2,
                    values.as_object().unwrap().clone(),
                ))
                .is_err()
        );
    }
}

#[test]
fn startup_requires_a_profile_and_plain_decode_does_not_request_cache() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    for values in [
        json!({"l3_gpu_preservation_margin_ms": 500.0}),
        json!({"l3_gpu_preservation_margin_ms": -1.0, "l3_restore_cost": profile()}),
        json!({"l3_gpu_preservation_margin_ms": 1e308, "l3_restore_cost": {
            "ms_per_q_token": 0.01, "intercept_ms": 1.0, "slope_ms_per_token": 0.0,
            "min_tokens": 100, "max_tokens": 10000}}),
    ] {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            json!({"worker_selection": {"prefill": {
                "type": "dynamo-default-cost-fn", "parameters": values
            }}})
            .to_string(),
        )
        .unwrap();
        assert!(
            registry
                .resolve(&KvRouterConfig {
                    router_policy_config: Some(file.path().display().to_string()),
                    ..Default::default()
                })
                .is_err()
        );
    }
    let decode = policy(parameters(500.0), WorkerType::Decode);
    assert_eq!(
        decode.runtime_config().unwrap().parameters()["l3_gpu_preservation_margin_ms"],
        0.0
    );
    assert!(
        !<WorkerSelectionPolicy as WorkerSelector<TestWorker>>::required_worker_inputs(&decode)
            .contains(WorkerInputs::CACHE)
    );
}
