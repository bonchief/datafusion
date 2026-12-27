// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Hashes shared by a local hash exchange and its aggregate consumers.
use arrow::array::ArrayRef;
use datafusion_common::hash_utils::{RandomState, create_hashes};

/// The ordinary routing hash. Partitioning consumes low bits for power-of-two
/// fanout. Rotate the halves for hash table probes so the home slot and the
/// seven-bit tag both vary within one partition. Full keys still decide equality.
#[derive(Clone, Copy, Debug)]
pub struct GroupHash(u64);

impl GroupHash {
    /// Wrap a routing hash computed with the exchange's seed.
    pub const fn new(hash: u64) -> Self {
        Self(hash)
    }

    /// The hash used by the local group table.
    pub const fn table(self) -> u64 {
        self.0.rotate_left(32)
    }
}

pub(crate) fn table_hashes(
    values: &ArrayRef,
    carried: Option<&[u64]>,
    random_state: &RandomState,
    out: &mut Vec<u64>,
) {
    out.clear();
    match carried {
        Some(carried) => {
            assert_eq!(values.len(), carried.len());
            out.extend(carried.iter().map(|&hash| GroupHash::new(hash).table()));
        }
        None => {
            out.resize(values.len(), 0);
            create_hashes([values], random_state, out)
                // hash is supported for all types and create_hashes only
                // returns errors for unsupported types
                .unwrap();
        }
    }
}
