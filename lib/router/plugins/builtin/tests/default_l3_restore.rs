// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_scheduler::host::WorkerSelector;
use serde_json::json;
use support::*;

fn profile() -> serde_json::Value {
    json!({
        "ms_per_q_token": 0.05896678305905126,
        "intercept_ms": 381.15862558129953,
        "slope_ms_per_token": 0.004546336639186106,
        "min_tokens": 3200,
        "max_tokens": 684800
    })
}

#[test]
fn calibrated_credit_changes_only_the_shared_restore_tradeoff() {
    for (e, gpu_load, old_worker, calibrated_worker) in [
        (60800, 20000, 0, 1), // A cheaper restore justifies leaving the busy GPU.
        (3200, 5000, 1, 0),   // Fixed restore overhead prevents a small-prefix drift.
    ] {
        let (workers, mut request) = fixture(2, e + 6400);
        request.overlap = Default::default();
        request.shared_cache_hits = Some(SharedCacheHits::from_ranges(
            std::iter::once(0..(e / 3200) as u32).collect(),
        ));
        for (worker, load) in &mut request.worker_loads {
            *load = Default::default();
            let device = if worker.worker_id == 0 { e / 3200 } else { 0 };
            load.active_prefill_tokens = if worker.worker_id == 0 { gpu_load } else { 0 };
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
                .insert(*worker, device * 3200);
        }
        let config = KvRouterConfig {
            overlap_score_credit: 1.0,
            host_cache_hit_weight: 0.0,
            disk_cache_hit_weight: 0.0,
            shared_cache_multiplier: Some(0.25),
            router_temperature: 0.0,
            ..Default::default()
        };
        let old_policy =
            dynamo_router_policies::default_policy(SelectionConfig::from(&config), "prefill");
        let select = |policy: &WorkerSelectionPolicy| {
            policy
                .select_worker(selection_input(&workers, &request, 3200))
                .unwrap()
                .worker
                .worker_id
        };
        assert_eq!(select(&old_policy), old_worker);
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            json!({"worker_selection": {"prefill": {
                "type": "dynamo-default-cost-fn", "parameters": {
                    "shared_cache_multiplier": 0.25, "l3_restore_cost": profile()
                }
            }}})
            .to_string(),
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            ..config
        };
        let mut registry = dynamo_router_policies::default_registry();
        dynamo_router_policies::register(&mut registry).unwrap();
        let factory = registry.resolve(&config).unwrap().unwrap();
        let mut policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Prefill,
            RoutingPartitionRef::new("model", "default"),
        ));
        assert_eq!(select(&policy), calibrated_worker);
        let selected = policy
            .select_worker(selection_input(&workers, &request, 3200))
            .unwrap();
        let expected_work = if calibrated_worker == 0 {
            6400.0
        } else {
            6400.0 + (381.15862558129953 + 0.004546336639186106 * e as f64) / 0.05896678305905126
        };
        assert_eq!(
            selected.prefill_load_tokens,
            Some(expected_work.ceil() as usize)
        );
        // Shared KV is not made to look locally cached to the worker.
        assert_eq!(
            selected.cached_tokens,
            if calibrated_worker == 0 { e } else { 0 }
        );
        let old_selected = old_policy
            .select_worker(selection_input(&workers, &request, 3200))
            .unwrap();
        assert_eq!(old_selected.prefill_load_tokens, None);
        if e == 60800 {
            let mut smaller_alpha = profile();
            smaller_alpha["ms_per_q_token"] = json!(0.05896678305905126 / 2.0);
            policy
                .update_runtime_config(RuntimePolicyUpdate::patch(
                    0,
                    json!({"l3_restore_cost": smaller_alpha})
                        .as_object()
                        .unwrap()
                        .clone(),
                ))
                .unwrap();
            assert_eq!(select(&policy), old_worker);
            policy
                .update_runtime_config(RuntimePolicyUpdate::reset(1))
                .unwrap();
            assert_eq!(select(&policy), calibrated_worker);
        }
        assert_eq!(select(&old_policy), old_worker);
    }
}

#[test]
fn booking_work_matches_score_without_including_existing_load_or_decode_cost() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        file.path(),
        json!({"worker_selection": {"prefill": {
            "type": "dynamo-default-cost-fn", "parameters": {
                "shared_cache_multiplier": 0.25, "l3_restore_cost": profile()
            }
        }}})
        .to_string(),
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(file.path().display().to_string()),
        ..Default::default()
    };
    let factory = registry.resolve(&config).unwrap().unwrap();
    let policy = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        WorkerType::Prefill,
        RoutingPartitionRef::new("model", "default"),
    ));
    // E=0, below support, negative credit, in support, upper boundary, and tail.
    for (e, q) in [
        (0, 0),
        (0, 6400),
        (1600, 0),
        (3200, 0),
        (60800, 6400),
        (684800, 6400),
        (688000, 6400),
    ] {
        let (workers, mut request) = fixture(1, e + q);
        request.overlap = Default::default();
        request.shared_cache_hits = Some(SharedCacheHits::from_ranges(
            std::iter::once(0..(e / 1600) as u32).collect(),
        ));
        request.pinned_worker = Some(WorkerWithDpRank::new(0, 0));
        for load in request.worker_loads.values_mut() {
            *load = Default::default();
            load.active_prefill_tokens = 12345;
            load.active_decode_blocks = 7;
        }
        let selected = policy
            .select_worker(selection_input(&workers, &request, 1600))
            .unwrap();
        let score = selected.log_fields.unwrap().logit;
        let work = score * 1600.0 - 12345.0 - 7.0 * 1600.0;
        assert_eq!(
            selected.prefill_load_tokens,
            Some(work.ceil() as usize),
            "E={e}"
        );
        assert_eq!(selected.cached_tokens, 0);
        if e > 0 && e <= 3200 {
            assert!(selected.prefill_load_tokens.unwrap() > request.isl_tokens);
        }
        request.track_prefill_tokens = false;
        let selected = policy
            .select_worker(selection_input(&workers, &request, 1600))
            .unwrap();
        assert_eq!(selected.prefill_load_tokens, None);
    }
}

#[test]
fn named_startup_profile_is_validated_and_plain_decode_keeps_no_cache_inputs() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let mut zero_alpha = profile();
    zero_alpha["ms_per_q_token"] = json!(0.0);
    let mut unknown_key = profile();
    unknown_key["ms_per_token"] = json!(1.0);
    for (model, succeeds) in [(profile(), true), (zero_alpha, false), (unknown_key, false)] {
        let file = tempfile::NamedTempFile::new().unwrap();
        let policy = json!({"type": "dynamo-default-cost-fn", "parameters": {
            "shared_cache_multiplier": 0.25, "l3_restore_cost": model
        }});
        std::fs::write(
            file.path(),
            json!({"worker_selection": {
                "prefill": policy, "decode": policy
            }})
            .to_string(),
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            ..Default::default()
        };
        let result = registry.resolve(&config);
        assert_eq!(result.is_ok(), succeeds);
        if let Ok(Some(factory)) = result {
            for role in [WorkerType::Prefill, WorkerType::Decode] {
                let policy = factory(WorkerSelectionPolicyContext::new(
                    &SelectionConfig::from(&config),
                    role,
                    RoutingPartitionRef::new("model", "default"),
                ));
                let state = policy.runtime_config().unwrap();
                assert_eq!(
                    state.parameters().contains_key("l3_restore_cost"),
                    role == WorkerType::Prefill
                );
                if role == WorkerType::Decode {
                    assert!(!<WorkerSelectionPolicy as WorkerSelector<TestWorker>>::required_worker_inputs(&policy)
                        .contains(WorkerInputs::CACHE));
                }
            }
        }
    }
}
