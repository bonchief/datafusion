// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Reuse exchange hashes only when all key expressions agree by position.

use std::sync::Arc;

use arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion_common::Result;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::{CastExpr, Column};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;

use super::hash_stream::PartialHashAggregateStream;
use super::{AggregateExec, AggregateKind, AggregateMode, GroupClusteringMode};
use crate::metrics::{Count, MetricBuilder};
use crate::repartition::{GroupHashLayout, GroupRoute, RepartitionExec};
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

    pub(crate) fn plain_groups(&self) -> bool {
        matches!(self.kind, AggregateKind::General { .. })
            && self.group_clustering_mode == GroupClusteringMode::None
            && self.dynamic_filter.is_none()
            && self.group_by().is_single()
            && matches!(self.group_by().groups(), [mask] if !mask.contains(&true))
            && self.aggr_expr().iter().all(|a| a.order_bys().is_empty())
    }

    /// Return the matching partial and fanout when a planner may reconsider
    /// a bounded, ordinary two-stage exchange. Never bypass execution wrappers.
    pub fn partial_exchange(&self) -> Option<(&Self, usize)> {
        let exchange = self.unordered_exchange()?;
        let Partitioning::Hash(_, partitions) = exchange.partitioning() else {
            return None;
        };
        let partial = exchange.input().downcast_ref::<Self>()?;
        if *partitions < 2
            || self.mode != AggregateMode::FinalPartitioned
            || !self.matches_partial(partial)
            || self.aggr_expr() != partial.aggr_expr()
            || !partial.plain_groups()
            || partial.input.boundedness().is_unbounded()
            || [self, partial].iter().any(|agg| {
                agg.filter_expr().iter().any(Option::is_some)
                    || !agg.dynamic_expressions_produced().is_empty()
            })
        {
            return None;
        }
        Some((partial, *partitions))
    }

    fn unordered_exchange(&self) -> Option<&RepartitionExec> {
        let exchange = self.input.downcast_ref::<RepartitionExec>()?;
        (self.input.downcast_delegate().is_none()
            && exchange.input().downcast_delegate().is_none()
            && !exchange.preserve_order()
            && exchange.fetch().is_none()
            && !self.input.boundedness().is_unbounded()
            && self.plain_groups())
        .then_some(exchange)
    }

    fn matches_keys(&self, partitioning: &Partitioning) -> bool {
        let Partitioning::Hash(exprs, _) = partitioning else {
            return false;
        };
        let groups = self.group_by().expr();
        groups.len() == exprs.len()
            && groups.iter().zip(exprs).enumerate().all(|(i, ((key, _), route))| {
                let Some(column) = key.downcast_ref::<Column>() else {
                    return false;
                };
                (self.mode == AggregateMode::SinglePartitioned || column.index() == i)
                    && route.downcast_ref::<Column>()
                        .is_some_and(|other| other.index() == column.index())
            })
            && GroupHashLayout::try_new(self.input.schema(), partitioning).is_some()
    }

    fn group_route(&self) -> Option<(&RepartitionExec, GroupRoute)> {
        let exchange = self.unordered_exchange()?;
        if !self.matches_keys(exchange.partitioning()) {
            return None;
        }
        let route = match self.mode {
            AggregateMode::SinglePartitioned => GroupRoute::Raw,
            AggregateMode::FinalPartitioned => {
                self.partial_exchange()?;
                GroupRoute::Partial
            }
            _ => return None,
        };
        Some((exchange, route))
    }

    fn grouped_stream(
        &self,
        partition: usize,
        ctx: &Arc<TaskContext>,
    ) -> Option<Result<SendableRecordBatchStream>> {
        if !matches!(
            self.mode,
            AggregateMode::FinalPartitioned | AggregateMode::SinglePartitioned
        ) || !ctx.session_config().options().execution.enable_migration_aggregate
        {
            return None;
        }
        // Direct shuffle. A two-phase shuffle advertises unknown distribution,
        // so it can only enter through the local exchange below.
        if let Some(remote) = self.input.group_exchange() {
            if self.plain_groups()
                && !self.input.boundedness().is_unbounded()
                && self.input.output_partitioning() == remote.group_partitioning()
                && self.matches_keys(remote.group_partitioning())
            {
                return Some(remote.execute_grouped(partition, Arc::clone(ctx)));
            }
            return None;
        }
        let exchange = self.unordered_exchange()?;
        let route = if let Some(remote) = exchange.input().group_exchange() {
            if exchange.partitioning() != remote.group_partitioning()
                || !self.matches_keys(exchange.partitioning())
            {
                return None;
            }
            GroupRoute::Forward
        } else if self.reuse_group_hash {
            self.group_route()?.1
        } else {
            return None;
        };
        Some(exchange.execute_for_groups(partition, Arc::clone(ctx), route))
    }

    pub(super) fn group_input(
        &self,
        partition: usize,
        context: &Arc<TaskContext>,
    ) -> Result<(SendableRecordBatchStream, Option<Count>)> {
        if let Some(stream) = self.grouped_stream(partition, context) {
            let counter = MetricBuilder::new(&self.metrics)
                .counter("reused_group_hash_rows", partition);
            return Ok((stream?, Some(counter)));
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
