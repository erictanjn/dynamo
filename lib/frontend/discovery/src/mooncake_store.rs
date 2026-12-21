// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Query shared Store residency directly. Scoring stays native.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use dynamo_kv_indexer::host::KvRouterError;
use dynamo_scheduler::host::SharedKvCache;
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;
use dynamo_worker_selection::host::SharedCacheHits;

#[derive(Deserialize, PartialEq)]
struct StoreIdentity {
    cache_prefix: String,
    master_server_address: String,
    hash_algorithm: String,
}

#[derive(Serialize)]
struct Query<'a> {
    model: &'a str,
    tenant_id: &'a str,
    instance_id: &'a str,
    block_size: u32,
    token_ids: &'a [u32],
}

#[derive(Debug, Deserialize)]
struct TierHits {
    device: u32,
    cpu_local: u32,
    cpu_share: u32,
    disk: u32,
}

#[derive(Deserialize)]
struct QueryResponse {
    instances: HashMap<String, TierHits>,
}

pub(crate) struct MooncakeStoreSharedKvCache {
    client: reqwest::Client,
    url: String,
    instance: String,
    tenant: String,
    hash_block_size: u32,
    runtime_configs: RuntimeConfigWatch,
    prefill: bool,
    permits: Arc<Semaphore>,
}

impl MooncakeStoreSharedKvCache {
    pub(crate) fn new(runtime_configs: RuntimeConfigWatch, prefill: bool) -> anyhow::Result<Self> {
        let base = std::env::var("DYN_MOONCAKE_STORE_QUERY_URL")?;
        let url = reqwest::Url::parse(&format!("{}/query", base.trim_end_matches('/')))?;
        anyhow::ensure!(
            matches!(url.scheme(), "http" | "https"),
            "expected an HTTP URL"
        );
        let hash_block_size = std::env::var("DYN_MOONCAKE_STORE_HASH_BLOCK_SIZE")?.parse()?;
        anyhow::ensure!(
            hash_block_size > 0,
            "Store hash block size must be positive"
        );
        Ok(Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_millis(250))
                .build()?,
            url: url.to_string(),
            instance: std::env::var("DYN_MOONCAKE_STORE_SHARED_INSTANCE")
                .unwrap_or_else(|_| "shared-store".into()),
            tenant: std::env::var("DYN_MOONCAKE_STORE_TENANT").unwrap_or_else(|_| "default".into()),
            hash_block_size,
            runtime_configs,
            prefill,
            permits: Arc::new(Semaphore::new(32)),
        })
    }

    fn identity(&self) -> Option<StoreIdentity> {
        let configs = self.runtime_configs.borrow();
        let mut identity = None;
        for runtime in configs.values() {
            let current: StoreIdentity =
                runtime.get_engine_specific("vllm_mooncake_store").ok()??;
            if current.cache_prefix.is_empty()
                || identity.as_ref().is_some_and(|first| first != &current)
            {
                return None;
            }
            identity = Some(current);
        }
        identity
    }
}

fn validated_hits(hits: &TierHits, query_tokens: usize, hash_block_size: u32) -> Option<u32> {
    // The dedicated Store reader reports cumulative lengths. Local GPU/CPU
    // events must not earn global credit, and partial hash blocks are invalid.
    if hits.device != 0
        || hits.cpu_local != 0
        || hits.cpu_share > hits.disk
        || hits.disk as usize > query_tokens
        || !hits.cpu_share.is_multiple_of(hash_block_size)
        || !hits.disk.is_multiple_of(hash_block_size)
    {
        return None;
    }
    Some(hits.disk)
}

#[async_trait]
impl SharedKvCache for MooncakeStoreSharedKvCache {
    async fn check_blocks(
        &self,
        tokens: &[u32],
        block_size: u32,
        cache_namespace: Option<&str>,
    ) -> Result<SharedCacheHits, KvRouterError> {
        if block_size == 0
            || tokens.len() < block_size as usize
            || cache_namespace.is_some_and(|namespace| !namespace.is_empty())
        {
            return Ok(SharedCacheHits::default());
        }
        let Some(identity) = self.identity() else {
            tracing::trace!(target: "dynamo_l3_query", reason = "identity_unavailable", "L3 query skipped");
            return Ok(SharedCacheHits::default());
        };
        let Ok(_permit) = self.permits.try_acquire() else {
            tracing::trace!(target: "dynamo_l3_query", reason = "query_capacity", "L3 query skipped");
            return Ok(SharedCacheHits::default());
        };
        let dispatched = if self.prefill {
            tokens.len() / block_size as usize * block_size as usize
        } else {
            tokens.len()
        };
        let query_tokens = &tokens[..dispatched.saturating_sub(1)];
        let request = Query {
            model: &identity.cache_prefix,
            tenant_id: &self.tenant,
            instance_id: &self.instance,
            block_size: self.hash_block_size,
            token_ids: query_tokens,
        };
        let begin = Instant::now();
        let result = async {
            let body = rmp_serde::to_vec_named(&request)?;
            let response = self
                .client
                .post(&self.url)
                .header(reqwest::header::CONTENT_TYPE, "application/msgpack")
                .body(body)
                .send()
                .await?
                .error_for_status()?;
            let bytes = response.bytes().await?;
            anyhow::ensure!(bytes.len() <= 1_048_576, "oversized Store response");
            Ok::<_, anyhow::Error>(rmp_serde::from_slice::<QueryResponse>(&bytes)?)
        }
        .await;
        let response = match result {
            Ok(response) => response,
            Err(error) => {
                tracing::trace!(target: "dynamo_l3_query", elapsed_us = begin.elapsed().as_micros() as u64,
                    query_tokens = query_tokens.len(), %error, "L3 query failed");
                return Ok(SharedCacheHits::default());
            }
        };
        let hits = response.instances.get(&self.instance);
        let accepted =
            hits.and_then(|h| validated_hits(h, query_tokens.len(), self.hash_block_size));
        tracing::trace!(target: "dynamo_l3_query", elapsed_us = begin.elapsed().as_micros() as u64,
            query_tokens = query_tokens.len(), scheduler_block_size = block_size,
            hash_block_size = self.hash_block_size, ?hits, ?accepted, "L3 query completed");
        let blocks = accepted.unwrap_or(0) / block_size;
        Ok(if blocks == 0 {
            SharedCacheHits::default()
        } else {
            SharedCacheHits::from_ranges(std::iter::once(0..blocks).collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_credit_requires_aligned_store_residency() {
        let mut hits = TierHits {
            device: 0,
            cpu_local: 0,
            cpu_share: 3200,
            disk: 6400,
        };
        assert_eq!(validated_hits(&hits, 9599, 3200), Some(6400));
        hits.device = 3200;
        assert_eq!(validated_hits(&hits, 9599, 3200), None);
        hits.device = 0;
        hits.disk = 9600;
        assert_eq!(validated_hits(&hits, 9599, 3200), None);
        hits.disk = 3199;
        assert_eq!(validated_hits(&hits, 9599, 3200), None);
    }
}
