# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish Store identity without changing prefill scheduling or its score."""

import json


def publish_mooncake_store(runtime_config, vllm_config) -> None:
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return
    connectors = (
        transfer.kv_connector_extra_config.get("connectors", [])
        if transfer.kv_connector == "MultiConnector"
        else [
            {
                "kv_connector": transfer.kv_connector,
                "kv_connector_extra_config": transfer.kv_connector_extra_config,
            }
        ]
    )
    for connector in connectors:
        if connector["kv_connector"] != "MooncakeStoreConnector":
            continue
        extra = connector.get("kv_connector_extra_config", {})
        if not extra.get("enable_lookup", True):
            continue
        from vllm.distributed.mooncake_store import MooncakeStoreConfig

        store = MooncakeStoreConfig.load_from_config()
        runtime_config.set_engine_specific(
            "vllm_mooncake_store",
            json.dumps(
                {
                    "cache_prefix": extra["cache_prefix"],
                    "master_server_address": store.master_server_address,
                    "hash_algorithm": vllm_config.cache_config.prefix_caching_hash_algo,
                }
            ),
        )
