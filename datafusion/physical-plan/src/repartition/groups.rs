// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Private hash columns shared by cooperating grouped aggregations and shuffles.

use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt64Type};
use datafusion_common::hash_utils::{create_hashes, hash_column};
use datafusion_common::{Result, ScalarValue, internal_datafusion_err, internal_err};
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::{Column, Literal};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;
use futures::TryStreamExt;

use super::{REPARTITION_RANDOM_STATE, RepartitionExec, StrengthReducedU64};
use crate::aggregates::{AggregateExec, AggregateMode};
use crate::stream::RecordBatchStreamAdapter;
use crate::{ExecutionPlan, Partitioning, PhysicalExpr, SendableRecordBatchStream};

/// Implemented only by exchanges that can deliver the ordinary key hash
/// alongside the full row. The partitioning excludes any worker-selection salt.
#[doc(hidden)]
pub trait GroupExchange: Send + Sync {
    fn group_partitioning(&self) -> &Partitioning;
    fn execute_grouped(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream>;
}

/// The input schema never includes the hash. Wire fields bind the hash
/// algorithm and ordered column positions to a negotiated stream. Ordinary
/// input always has one fewer field, even when a user chose the same name.
#[doc(hidden)]
pub struct GroupHashLayout {
    keys: Vec<usize>,
    wire: SchemaRef,
    internal: SchemaRef,
}

impl GroupHashLayout {
    /// Build a contract for unsalted hash keys only.
    pub fn try_new(schema: SchemaRef, partitioning: &Partitioning) -> Option<Self> {
        let Partitioning::Hash(exprs, _) = partitioning else {
            return None;
        };
        Self::for_keys(schema, exprs)
    }

    fn for_keys(schema: SchemaRef, exprs: &[Arc<dyn PhysicalExpr>]) -> Option<Self> {
        let mut keys = Vec::with_capacity(exprs.len());
        let mut bytes = false;
        for expr in exprs {
            let index = expr.downcast_ref::<Column>()?.index();
            match schema.fields().get(index)?.data_type() {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                | DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
                    bytes = true;
                }
                ty if ty.is_integer() => {}
                _ => return None,
            }
            keys.push(index);
        }
        if !bytes {
            return None;
        }
        // Increment the wire version if the seed or hash algorithm changes.
        let name = format!("__df_group_hash_v1_{keys:?}");
        Some(Self {
            keys,
            wire: with_hash(&schema, &name),
            internal: GroupRoute::Raw.schema(schema),
        })
    }

    /// The private schema for coalescing and aggregate consumption.
    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.internal)
    }

    /// Normalize one negotiated response. An older worker can return the
    /// original schema. In that case compute the same hash here, never read
    /// a user column as a hash or mix different table seeds in one stream.
    pub fn receive(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let width = self.wire.fields().len();
        let fields = batch.schema();
        if fields.fields() == self.wire.fields() {
            routing_hashes(&batch)?;
            return Ok(RecordBatch::try_new(self.schema(), batch.into_parts().1)?);
        }
        if fields.fields()[..] != self.wire.fields()[..width - 1] {
            return internal_err!("Unexpected schema for grouped exchange");
        }
        let mut hashes = vec![0; batch.num_rows()];
        create_hashes(
            self.keys.iter().map(|&i| batch.column(i)),
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hashes,
        )?;
        let mut columns = batch.into_parts().1;
        columns.push(Arc::new(UInt64Array::from(hashes)));
        Ok(RecordBatch::try_new(self.schema(), columns)?)
    }
}

fn with_hash(schema: &Schema, name: &str) -> SchemaRef {
    let mut fields = schema.fields().to_vec();
    fields.push(Arc::new(Field::new(name, DataType::UInt64, false)));
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

pub(crate) fn routing_hashes(batch: &RecordBatch) -> Result<&[u64]> {
    let hashes = batch
        .columns()
        .last()
        .and_then(|array| array.as_primitive_opt::<UInt64Type>())
        .filter(|array| array.null_count() == 0)
        .ok_or_else(|| internal_datafusion_err!("Missing group routing hashes"))?;
    Ok(hashes.values())
}

/// All partitions of one exchange share this selection for its lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GroupRoute {
    Ordinary,
    Partial,
    Raw,
    SaltedPartial,
    SaltedRaw,
    Forward,
}

impl GroupRoute {
    pub(super) fn schema(self, schema: SchemaRef) -> SchemaRef {
        if self == Self::Ordinary {
            return schema;
        }
        with_hash(&schema, "__routing_hash")
    }

    pub(super) fn input(
        self,
        input: &Arc<dyn ExecutionPlan>,
        partition: usize,
        ctx: &Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        match self {
            Self::Partial | Self::SaltedPartial => input
                .downcast_ref::<AggregateExec>()
                .ok_or_else(|| internal_datafusion_err!("Missing partial aggregate"))?
                .partial_with_hash(partition, ctx, self.schema(input.schema())),
            Self::Forward => input
                .group_exchange()
                .ok_or_else(|| internal_datafusion_err!("Missing grouped exchange"))?
                .execute_grouped(partition, Arc::clone(ctx)),
            _ => input.execute(partition, Arc::clone(ctx)),
        }
    }

    pub(super) fn partition(
        self,
        batch: RecordBatch,
        exprs: &[Arc<dyn PhysicalExpr>],
        buffer: &mut Vec<u64>,
        reducer: StrengthReducedU64,
        indices: &mut [Vec<u32>],
    ) -> Result<RecordBatch> {
        if matches!(self, Self::Forward | Self::Partial) {
            reducer.partition_indices(routing_hashes(&batch)?, indices);
            return Ok(batch);
        }
        let salted = matches!(self, Self::SaltedRaw | Self::SaltedPartial);
        let keys = exprs.len() - usize::from(salted);
        let routing = REPARTITION_RANDOM_STATE;
        let state = routing.random_state();
        let mut carried = None;
        buffer.clear();
        if self == Self::SaltedPartial {
            buffer.extend_from_slice(routing_hashes(&batch)?);
        } else {
            let arrays = evaluate_expressions_to_arrays(&exprs[..keys], &batch)?;
            buffer.resize(batch.num_rows(), 0);
            create_hashes(&arrays, state, buffer)?;
        }
        if salted {
            // Exactly the last step of create_hashes(key..., salt). The
            // pre-salt vector continues to the consumer's local exchange.
            if self == Self::SaltedRaw {
                carried = Some(buffer.clone());
            }
            let salt = exprs[keys].evaluate(&batch)?.into_array(batch.num_rows())?;
            hash_column(salt.as_ref(), state, buffer, true)?;
        }
        reducer.partition_indices(buffer, indices);
        if self == Self::Raw {
            carried = Some(std::mem::take(buffer));
        }
        let Some(hashes) = carried else {
            return Ok(batch);
        };
        let (schema, mut columns, _) = batch.into_parts();
        columns.push(Arc::new(UInt64Array::from(hashes)));
        Ok(RecordBatch::try_new(self.schema(schema), columns)?)
    }
}

impl RepartitionExec {
    /// Produce a versioned private stream for a cooperating worker. Only
    /// the task's actual repartition expressions can supply the hashes.
    #[doc(hidden)]
    pub fn execute_group_output(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let Partitioning::Hash(exprs, _) = self.partitioning() else {
            return internal_err!("Expected a hash exchange for grouped output");
        };
        if self.preserve_order() || self.fetch().is_some() {
            return internal_err!("Cannot carry hashes through an ordered or limited exchange");
        }
        let salted = exprs
            .last()
            .and_then(|expr| expr.downcast_ref::<Literal>())
            .is_some_and(|lit| matches!(lit.value(), ScalarValue::UInt64(Some(_))));
        let keys = &exprs[..exprs.len() - usize::from(salted)];
        let layout = GroupHashLayout::for_keys(self.schema(), keys)
            .ok_or_else(|| internal_datafusion_err!("Invalid group exchange keys"))?;
        let input = self.input();
        let partial = input.downcast_delegate().is_none()
            && context.session_config().options().execution.enable_migration_aggregate
            && input.downcast_ref::<AggregateExec>().is_some_and(|agg| {
                *agg.mode() == AggregateMode::Partial
                    && agg.plain_groups()
                    && agg.group_expr().expr().len() == layout.keys.len()
                    && layout.keys.iter().copied().eq(0..layout.keys.len())
            });
        let route = match (partial, salted) {
            (false, false) => GroupRoute::Raw,
            (true, false) => GroupRoute::Partial,
            (false, true) => GroupRoute::SaltedRaw,
            (true, true) => GroupRoute::SaltedPartial,
        };
        let stream = self.execute_for_groups(partition, context, route)?;
        let schema = layout.wire;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream.and_then(move |batch| {
                let wire = RecordBatch::try_new(Arc::clone(&schema), batch.into_parts().1);
                std::future::ready(wire.map_err(datafusion_common::DataFusionError::from))
            }),
        )))
    }
}
