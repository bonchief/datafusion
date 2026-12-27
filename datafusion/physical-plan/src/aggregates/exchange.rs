// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Reuse local exchange hashes only when all key expressions agree by position.

use std::sync::Arc;

use arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion_common::Result;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::{CastExpr, Column};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;

use super::hash_stream::PartialHashAggregateStream;
use super::{AggregateExec, AggregateKind, AggregateMode, GroupClusteringMode};
use crate::metrics::{Count, MetricBuilder};
use crate::repartition::{GroupRoute, RepartitionExec};
use crate::{ExecutionPlan, ExecutionPlanProperties, Partitioning, SendableRecordBatchStream};

/// A column whose values are unchanged by this grouping expression. Only a
/// dictionary unpack into the same byte domain can move past grouping.
pub fn group_key_column<'a>(
    expr: &'a dyn PhysicalExpr,
    schema: &Schema,
) -> Option<&'a Column> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return Some(column);
    }
    let cast = expr.downcast_ref::<CastExpr>()?;
    let column = cast.expr().downcast_ref::<Column>()?;
    let DataType::Dictionary(_, value) = schema.fields().get(column.index())?.data_type()
    else {
        return None;
    };
    matches!(
        (value.as_ref(), cast.cast_type()),
        (DataType::Utf8 | DataType::Utf8View, DataType::Utf8View)
            | (DataType::Binary | DataType::BinaryView, DataType::BinaryView)
    )
    .then_some(column)
}

impl AggregateExec {
    /// Request reuse of routing hashes from an adjacent local hash exchange.
    /// Returns None for unsupported shapes. Call after planning, when avoiding
    /// repeated hashing is worth carrying eight more bytes per exchanged row.
    /// This hint is not serialized and is revalidated at execution.
    pub fn with_group_hash_reuse(&self) -> Option<Self> {
        self.group_route()?;
        let mut plan = self.clone();
        plan.reuse_group_hash = true;
        Some(plan)
    }

    fn plain_groups(&self) -> bool {
        matches!(self.kind, AggregateKind::General { .. })
            && self.group_clustering_mode == GroupClusteringMode::None
            && self.dynamic_filter.is_none()
            && self.group_by().is_single()
            && matches!(self.group_by().groups(), [mask] if !mask.contains(&true))
            && self.aggr_expr().iter().all(|a| a.order_bys().is_empty())
    }

    fn group_route(&self) -> Option<(&RepartitionExec, GroupRoute)> {
        // Calling a private stream constructor must never bypass a wrapper
        // that delegates type inspection but still owns its own execution.
        if self.input.downcast_delegate().is_some() {
            return None;
        }
        let exchange = self.input.downcast_ref::<RepartitionExec>()?;
        let Partitioning::Hash(exprs, partitions) = exchange.partitioning() else {
            return None;
        };
        let groups = self.group_by().expr();
        if *partitions < 2
            || exchange.preserve_order()
            || exchange.fetch().is_some()
            || self.input.boundedness().is_unbounded()
            || !self.plain_groups()
            || groups.len() != exprs.len()
        {
            return None;
        }
        let route = match self.mode {
            AggregateMode::SinglePartitioned => GroupRoute::Raw,
            AggregateMode::FinalPartitioned => {
                if exchange.input().downcast_delegate().is_some() {
                    return None;
                }
                let partial = exchange.input().downcast_ref::<Self>()?;
                if !partial.plain_groups() || !self.matches_partial(partial) {
                    return None;
                }
                GroupRoute::Partial
            }
            _ => return None,
        };
        let schema = exchange.schema();
        let mut bytes = false;
        for (position, ((key, _), partition)) in groups.iter().zip(exprs).enumerate() {
            let index = key.downcast_ref::<Column>()?.index();
            if index != partition.downcast_ref::<Column>()?.index()
                || (route == GroupRoute::Partial && index != position)
            {
                return None;
            }
            // Never use dictionary slots for equality or assume that a cast,
            // collation or another expression preserves a partition hash.
            match schema.fields().get(index)?.data_type() {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                | DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
                    bytes = true;
                }
                data if data.is_integer() => {}
                _ => return None,
            }
        }
        bytes.then_some((exchange, route))
    }

    pub(super) fn group_input(
        &self,
        partition: usize,
        context: &Arc<TaskContext>,
    ) -> Result<(SendableRecordBatchStream, Option<Count>)> {
        if self.reuse_group_hash
            && context.session_config().options().execution.enable_migration_aggregate
            && let Some((exchange, route)) = self.group_route()
        {
            let input =
                exchange.execute_for_groups(partition, Arc::clone(context), route)?;
            let counter = MetricBuilder::new(&self.metrics)
                .counter("reused_group_hash_rows", partition);
            return Ok((input, Some(counter)));
        }
        Ok((self.input.execute(partition, Arc::clone(context))?, None))
    }

    pub(crate) fn partial_with_hash(
        &self,
        partition: usize,
        context: &Arc<TaskContext>,
        schema: SchemaRef,
    ) -> Result<SendableRecordBatchStream> {
        Ok(PartialHashAggregateStream::new_with_schema(
            self, context, partition, Some(schema),
        )?
        .into_stream())
    }
}
