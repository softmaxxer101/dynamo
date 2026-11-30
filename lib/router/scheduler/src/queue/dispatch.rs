// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dispatching queued requests: which lane heads may go now, and the drain that admits them.

use super::*;

/// Whether a head's eligible ranks are the class's: no pin, caller allow-list, LoRA, or
/// required taint. Such heads share one room answer per class unless an exclusive selector
/// narrows them to an affinity target.
fn unconstrained(request: &SchedulingRequest) -> bool {
    request.pinned_worker.is_none()
        && request.allowed_worker_ids.is_none()
        && request.lora_name.is_none()
        && !request.routing_constraints.has_hard_constraints()
}

/// Asks the dispatch gate about one head inside a dispatch predicate: `false` holds the head
/// and records the earliest requested recheck still in the future; `true` stores the gate's
/// target on the head.
fn gate_allows(
    gate: &dyn DispatchGate,
    policy_class: &str,
    queued: &QueuedRequest,
    recheck_at: &Cell<Option<Instant>>,
) -> bool {
    match gate.check(&queued.dispatch_head(policy_class)) {
        DispatchDecision::Go { target } => {
            queued.gate_target.set(target);
            true
        }
        DispatchDecision::Hold { until } => {
            // A deadline that already passed arms nothing: re-arming it would wake the actor
            // again at once while the gate still holds.
            if let Some(until) = until.filter(|until| *until > Instant::now()) {
                recheck_at.set(Some(recheck_at.get().map_or(until, |at| at.min(until))));
            }
            false
        }
    }
}

/// One pass over the ready lane heads, asking whether each may dispatch now: the gate
/// first, then capacity for a class that queues on it, judged on the target the gate named
/// when it named one. Load is read per head, so a head sees the bookings made earlier in
/// the drain. The ranks past the host's reject thresholds are recorded at most once per
/// pass, for the first head with an exclusive affinity target, whichever lane it waits in.
struct DispatchPass<'a, P: SequencePublisher, C> {
    slots: &'a ActorSlots<P>,
    eligibility: &'a QueueEligibility,
    workers: &'a watch::Receiver<HashMap<WorkerId, C>>,
    gate: Option<&'a dyn DispatchGate>,
    /// The earliest recheck a held head asked for.
    gate_recheck_at: &'a Cell<Option<Instant>>,
    reject: Option<&'a RejectThresholdsProvider>,
    full_ranks: &'a mut FullRankCounts,
    /// Whether this pass has recorded `full_ranks` yet.
    full_ranks_fresh: bool,
    /// Per class, the room answer its unconstrained heads share; all None as the pass starts.
    class_room: &'a mut [Option<bool>],
    /// Refreshes stale heads that would dispatch; `None` when the queue has no refresher.
    refresher: Option<&'a HeadRefresher>,
    /// Whether the pass only asks if a drain has work: a probe starts no refresh.
    probe: bool,
    decay_now: Instant,
}

impl<P: SequencePublisher + 'static, C: WorkerConfigLike> DispatchPass<'_, P, C> {
    /// Whether the head may dispatch now. A head that would dispatch on overlap scores older
    /// than the refresh threshold waits for a refresh instead, and is asked again when it ends.
    fn check(
        &mut self,
        class_index: usize,
        class: &PolicyClassConfig,
        queued: &QueuedRequest,
    ) -> LaneCheck {
        let Some(refresher) = self.refresher else {
            return self.judge(class_index, class, queued).0;
        };
        // A head held for a refresh reports a capacity block. The refresher names its lane
        // when the refresh ends, and the actor asks it again then.
        let held = LaneCheck::Blocked(BlockReason::Capacity);
        let scores = refresher.scores(queued, self.decay_now);
        if scores == Scores::Running {
            // Neither the gate nor the ranks are consulted while the refresh runs.
            return held;
        }
        let (verdict, shared_answer) = self.judge(class_index, class, queued);
        match (scores, verdict) {
            // For a probe, a refresh the drain would start is work for the drain.
            (Scores::Stale, LaneCheck::Dispatch) if !self.probe => {
                if refresher.start(queued) || !shared_answer {
                    held
                } else {
                    // Another head's refresh is running, and one runs at a time. Nothing has
                    // booked yet, so every stale head would find the same room. This one
                    // answers as its class's unconstrained heads do without room, which
                    // keeps a capacity change at one ask per class however many heads are
                    // stale. The cost is bounded: a fresher head behind it in the class waits
                    // until the running refresh ends, at most `OVERLAP_REFRESH_TIMEOUT`.
                    LaneCheck::Blocked(BlockReason::SharedCapacity)
                }
            }
            // The caller left during the refresh and capacity refuses the head: it leaves the
            // queue, where booking finds the closed response, rather than hold a place for
            // room it will not use. The answer is the same each time the queue asks, which
            // can be twice in one pass.
            (Scores::Refreshed, LaneCheck::Blocked(reason))
                if reason != BlockReason::Gate && queued.request.response_is_closed() =>
            {
                LaneCheck::Dispatch
            }
            _ => verdict,
        }
    }

    /// The gate's and capacity's answer for the head, and whether that answer is the one the
    /// class's unconstrained heads share.
    fn judge(
        &mut self,
        class_index: usize,
        class: &PolicyClassConfig,
        queued: &QueuedRequest,
    ) -> (LaneCheck, bool) {
        if let Some(gate) = self.gate
            && !gate_allows(gate, &class.name, queued, self.gate_recheck_at)
        {
            return (LaneCheck::Blocked(BlockReason::Gate), false);
        }
        if !class.queueing_enabled() {
            return (LaneCheck::Dispatch, false);
        }
        let request = &queued.request;
        let target = queued.affinity_target();
        let has_exclusive_target = self.eligibility.exclusive && target.is_some();
        let shared_answer = !has_exclusive_target && unconstrained(request);
        if shared_answer && let Some(room) = self.class_room[class_index] {
            let check = if room {
                LaneCheck::Dispatch
            } else {
                LaneCheck::Blocked(BlockReason::SharedCapacity)
            };
            return (check, true);
        }
        if has_exclusive_target && !self.full_ranks_fresh {
            let rejecting = reset_full_ranks(self.full_ranks, reject_limits(self.reject));
            if let Some(full_ranks) = rejecting {
                self.slots
                    .record_full_worker_ranks_at(self.decay_now, full_ranks);
            }
            self.full_ranks_fresh = true;
        }
        let check = self.eligibility.with(
            request,
            target,
            self.workers,
            self.full_ranks,
            false,
            |configs, routing, _, _, _| {
                if !all_eligible_workers_full(
                    &self.slots.worker_load_reader(self.decay_now),
                    configs,
                    class.busy_thresholds,
                    routing,
                ) {
                    LaneCheck::Dispatch
                } else if has_exclusive_target
                    && request.pinned_worker.is_none()
                    && !routing.has_affinity_target()
                {
                    // `QueueEligibility::with` keeps an exclusive target only while it is
                    // eligible. It is gone: the head may go anywhere with room, so it
                    // competes on every pass.
                    LaneCheck::Blocked(BlockReason::Fallback)
                } else {
                    LaneCheck::Blocked(BlockReason::Capacity)
                }
            },
        );
        if shared_answer {
            self.class_room[class_index] = Some(check == LaneCheck::Dispatch);
            if check == LaneCheck::Blocked(BlockReason::Capacity) {
                // Every unconstrained head of the class shares this refusal, so the queue
                // probes one of them on the next capacity change.
                return (LaneCheck::Blocked(BlockReason::SharedCapacity), true);
            }
        }
        (check, shared_answer)
    }
}

impl<
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
> SchedulerQueueActor<P, C, Sel>
{
    /// Whether a lane head can dispatch now. A hold this asks about still arms the gate's
    /// recheck, so a newly exposed root is woken at its own deadline.
    pub(super) fn has_dispatchable_ready_head(&mut self) -> bool {
        let gate = self.dispatch_gate.get().cloned();
        self.with_dispatch_pass(gate.as_deref(), Instant::now(), true, |pending, pass| {
            pending
                .any_ready_head(|class_index, class, queued| pass.check(class_index, class, queued))
        })
    }

    /// Runs `ask` over the pending queue with a pass that starts here: no class has a room
    /// answer and the full ranks are not recorded yet. The earliest recheck the gate asked
    /// for during the pass is kept. `probe` is true for a pass that dispatches nothing.
    fn with_dispatch_pass<R>(
        &mut self,
        gate: Option<&dyn DispatchGate>,
        decay_now: Instant,
        probe: bool,
        ask: impl FnOnce(&mut PolicyQueue<QueuedRequest>, &mut DispatchPass<'_, P, C>) -> R,
    ) -> R {
        let gate_recheck_at = Cell::new(self.gate_recheck_at);
        self.class_room.clear();
        self.class_room.resize(self.pending.class_count(), None);
        let mut pass = DispatchPass {
            slots: &self.slots,
            eligibility: &self.eligibility,
            workers: &self.workers_with_configs,
            gate,
            gate_recheck_at: &gate_recheck_at,
            reject: self.reject_thresholds.as_ref(),
            full_ranks: &mut self.gate_full_ranks,
            full_ranks_fresh: false,
            class_room: &mut self.class_room,
            refresher: self.head_refresher.as_ref(),
            probe,
            decay_now,
        };
        let result = ask(&mut self.pending, &mut pass);
        self.gate_recheck_at = gate_recheck_at.get();
        result
    }

    /// Consume recorded capacity changes before draining. A worker free re-asks the lanes
    /// waiting on that worker and every session lane blocked on capacity; a full recheck
    /// re-asks every capacity-blocked lane. Lanes the gate holds are re-asked only when the
    /// gate wakes the actor or its hold timer fires, since capacity alone cannot free them.
    /// `recheck` widens the scope for the caller's own reason.
    pub(super) fn recheck_capacity_updates(&mut self, recheck: Option<RecheckScope>) {
        let drained = self.capacity_updates.drain_into(&mut self.capacity_workers);
        // A refresh that ended asks again only the lanes that waited on it.
        if let Some(refresher) = &self.head_refresher {
            refresher.settle(|lane| self.pending.recheck_lane(lane));
        }
        let mut scope = recheck;
        if drained.gate_recheck {
            scope = Some(RecheckScope::All);
        }
        // Consume hints even when there is no pending work.
        if self.pending.pending_count() == 0 {
            return;
        }
        let mut capacity_all = drained.full_recheck;
        if !capacity_all && scope.is_none() {
            // A changed worker without a config is gone: its lanes must look elsewhere.
            let configs = self.workers_with_configs.borrow();
            capacity_all = self
                .capacity_workers
                .iter()
                .any(|&worker| worker_config_for_rank(&configs, worker).is_err());
        }
        if capacity_all {
            scope = Some(scope.map_or(RecheckScope::Capacity, |scope| {
                scope.max(RecheckScope::Capacity)
            }));
        }
        match scope {
            Some(scope) => self.pending.recheck_blocked_lanes(scope),
            // Named workers freed: re-ask the lanes pinned or bound to them, and the session
            // lanes, which may run on any of them.
            None => {
                for &worker in &self.capacity_workers {
                    self.pending.recheck_worker(worker);
                }
            }
        }
    }

    /// Drains after a change that may free blocked lanes: `recheck` names the lanes to ask
    /// again beyond what the recorded capacity changes call for.
    pub(super) fn handle_update(&mut self, recheck: Option<RecheckScope>) {
        self.expire_due_classes(Instant::now());
        self.recheck_capacity_updates(recheck);
        self.drain_ready();
    }

    /// Admits ready work until no lane head can dispatch. It never awaits: a head whose
    /// overlap scores need a refresh stays queued until the refresh ends.
    fn drain_ready(&mut self) {
        // The gate is installed once, before the actor starts.
        let gate = self.dispatch_gate.get().cloned();
        // Continuation draining stays actor-local; never self-send through the
        // bounded command channel while processing an update.
        loop {
            if self.pending.pending_count() == 0 {
                break;
            }
            let decay_now = Instant::now();
            // An expired head is rejected here rather than dispatched.
            self.expire_due_classes(decay_now);
            // Load is read after the previous admission booked, so this one sees that
            // reservation. Frees and peer bookings from other tasks can land between
            // two reads, as they can right after the gate.
            let extracted =
                self.with_dispatch_pass(gate.as_deref(), decay_now, false, |pending, pass| {
                    pending.extract_next(|class_index, class, queued| {
                        pass.check(class_index, class, queued)
                    })
                });
            let Some((candidate, charge)) = extracted else {
                break;
            };
            let class_index = candidate.class_index();
            let mut queued = candidate.into_payload();
            // A refresh that ended while the request waited replaces its queued scores.
            let refreshed = queued.refresh.get_mut().take_scores();
            let was_refreshed = refreshed.is_some();
            if let Some(refreshed) = refreshed {
                tracing::debug!(
                    request_id = queued.request.mode.request_id().unwrap_or("unknown"),
                    wait_ms = queued.enqueue_at.elapsed().as_millis() as u64,
                    "refreshed overlap scores after long queue wait"
                );
                queued.request.overlap = refreshed.overlap;
                queued.request.kv_transfer_candidates = if queued.request.retain_kv_transfer_chain {
                    refreshed.kv_transfer_candidates
                } else {
                    None
                };
            }
            // The request selects under the target its dispatch check judged; the gate learns
            // the head left the queue once, here.
            if let Some(gate) = &gate {
                queued.request.affinity_target = queued.affinity_target();
                let target = queued.gate_target.take();
                let policy_class = &self.profile.class(class_index).name;
                gate.dispatched(
                    &queued.dispatch_head(policy_class),
                    queued.request.pinned_worker.or(target),
                );
            }
            let prepared = self
                .turn_prepared
                .take_for(queued.enqueue_turn, was_refreshed);
            tracing::trace!(
                policy_class = self.profile.class(class_index).name,
                "scheduling request from pending queue"
            );
            let context = AdmissionContext {
                class_index,
                due_at: queued.due_at,
                attempt_tx: queued.attempt_tx,
                lifecycle_transfer: queued.lifecycle_transfer,
            };
            // Admission checks the due time again before selection and before booking or
            // delivery.
            let admission = self.admit_one(context, queued.request, Instant::now(), prepared);
            self.pending.settle(charge, admission != Admission::Refused);
        }
    }
}
