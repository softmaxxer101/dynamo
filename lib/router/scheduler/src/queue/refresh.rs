// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The optional overlap refresh of a request that waited in the queue. The request stays
//! queued while another task reads its scores again, and its lane is held until that ends.

use super::*;

/// Where a queued request's overlap scores stand. Only the actor touches it.
pub(super) enum HeadRefresh {
    /// The queue does not refresh this request: it has no refresher or no block hashes.
    Never,
    /// Scored when the request was enqueued, from these block hashes.
    Queued(Vec<LocalBlockHash>),
    /// A refresh is running. Its task sends the outcome here.
    Running(oneshot::Receiver<Box<RefreshOutcome>>),
    /// A refresh ended.
    Scored(Box<RefreshOutcome>),
}

/// How a refresh ended.
pub(super) struct RefreshOutcome {
    block_hashes: Vec<LocalBlockHash>,
    /// Refreshed scores the request has not taken yet. `None` when the refresh failed or timed
    /// out with no earlier refresh to fall back on: the request keeps its queued scores.
    scores: Option<RefreshedOverlap>,
    /// When the actor received the outcome. The result ages from that check, not from the
    /// task's end, so every refresh gets one chance to dispatch, whatever the threshold.
    scored_at: Instant,
}

/// What the dispatch check has to do about a head's overlap scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Scores {
    /// Scored at enqueue and younger than the threshold, or never refreshed.
    Current,
    /// Read again by a refresh, and that result still stands.
    Refreshed,
    /// At least the threshold old: the head refreshes before it dispatches.
    Stale,
    /// A refresh is running.
    Running,
}

impl HeadRefresh {
    pub(super) fn new(block_hashes: Option<Vec<LocalBlockHash>>) -> Self {
        block_hashes.map_or(Self::Never, Self::Queued)
    }

    /// The refreshed scores for a request that leaves the queue, if a refresh left any.
    pub(super) fn take_scores(&mut self) -> Option<RefreshedOverlap> {
        match self {
            Self::Scored(outcome) => outcome.scores.take(),
            _ => None,
        }
    }
}

/// Refreshes the overlap scores of lane heads that waited past the threshold.
pub(super) struct HeadRefresher {
    refresher: Arc<dyn OverlapScoresRefresh>,
    /// Scores this old are read again before the request dispatches.
    after: Duration,
    /// The actor's wake channel, which a refresh that ends notifies.
    wake: Arc<CapacityUpdates>,
    /// Set by a refresh task as it ends, and taken by [`Self::settle`].
    ended: Arc<AtomicBool>,
    /// Whether a refresh was started and `settle` has not yet acted on its end. One runs at
    /// a time, as when the actor awaited it, so refreshes follow dispatches rather than the
    /// number of stale heads. Only the actor touches it: a refresh that ends in the middle
    /// of a drain is not replaced before the head it ran for is asked again.
    busy: Cell<bool>,
    /// The lanes to ask again when the refresh ends: its own head's, and those of the heads
    /// that could not start one meanwhile.
    waiting: RefCell<FxHashSet<QueueLane>>,
}

/// Marks a refresh task's end, however it ends, and wakes the actor. A refresher that
/// panics must not strand the head it holds.
struct RefreshEnded {
    ended: Arc<AtomicBool>,
    wake: Arc<CapacityUpdates>,
}

impl Drop for RefreshEnded {
    fn drop(&mut self) {
        self.ended.store(true, AtomicOrdering::Release);
        self.wake.wake();
    }
}

impl HeadRefresher {
    pub(super) fn new(
        refresher: Arc<dyn OverlapScoresRefresh>,
        after: Duration,
        wake: Arc<CapacityUpdates>,
    ) -> Self {
        Self {
            refresher,
            after,
            wake,
            ended: Arc::default(),
            busy: Cell::new(false),
            waiting: RefCell::default(),
        }
    }

    /// Where the head's scores stand at `now`. A refresh that ended is recorded as scored
    /// at `now`.
    pub(super) fn scores(&self, queued: &QueuedRequest, now: Instant) -> Scores {
        let mut refresh = queued.refresh.borrow_mut();
        if let HeadRefresh::Running(outcome) = &mut *refresh {
            match outcome.try_recv() {
                Ok(mut outcome) => {
                    outcome.scored_at = now;
                    *refresh = HeadRefresh::Scored(outcome);
                }
                Err(oneshot::error::TryRecvError::Empty) => return Scores::Running,
                // The task ended without an outcome, so the request keeps the scores it has.
                Err(oneshot::error::TryRecvError::Closed) => *refresh = HeadRefresh::Never,
            }
        }
        let (scored_at, fresh) = match &*refresh {
            HeadRefresh::Queued(_) => (queued.enqueue_at, Scores::Current),
            HeadRefresh::Scored(outcome) => (outcome.scored_at, Scores::Refreshed),
            HeadRefresh::Never | HeadRefresh::Running(_) => return Scores::Current,
        };
        if now.saturating_duration_since(scored_at) >= self.after {
            Scores::Stale
        } else {
            fresh
        }
    }

    /// Starts a stale head's refresh on its own task and returns whether it did: it does not
    /// while another head's refresh is running. Either way the head's lane is asked again
    /// when the running refresh ends. The refresh is bounded by [`OVERLAP_REFRESH_TIMEOUT`],
    /// counted from here, and the task drops it if the request leaves the queue first.
    pub(super) fn start(&self, queued: &QueuedRequest) -> bool {
        self.waiting.borrow_mut().insert(queued.lane);
        if self.busy.get() {
            return false;
        }
        let mut refresh = queued.refresh.borrow_mut();
        let (block_hashes, earlier) = match std::mem::replace(&mut *refresh, HeadRefresh::Never) {
            HeadRefresh::Queued(block_hashes) => (block_hashes, None),
            HeadRefresh::Scored(outcome) => (outcome.block_hashes, outcome.scores),
            other => {
                *refresh = other;
                return false;
            }
        };
        let (outcome_tx, outcome_rx) = oneshot::channel();
        *refresh = HeadRefresh::Running(outcome_rx);
        let refresher = Arc::clone(&self.refresher);
        let retain_kv_transfer_chain = queued.request.retain_kv_transfer_chain;
        self.busy.set(true);
        let ended = RefreshEnded {
            ended: Arc::clone(&self.ended),
            wake: Arc::clone(&self.wake),
        };
        // The lane is held from now, so the bound counts from now, not from the task's
        // first poll.
        let deadline = Instant::now() + OVERLAP_REFRESH_TIMEOUT;
        tokio::spawn(async move {
            // Declared before the sender, so it drops after it even when the refresh panics:
            // the actor it wakes finds the outcome, or the channel closed.
            let _ended = ended;
            let mut outcome_tx = outcome_tx;
            let scores = tokio::select! {
                scores = tokio::time::timeout_at(
                    deadline,
                    refresher.refresh(&block_hashes, retain_kv_transfer_chain),
                ) => scores.ok().flatten(),
                _ = outcome_tx.closed() => return,
            };
            if scores.is_none() {
                tracing::debug!("overlap refresh ended without scores");
            }
            let _ = outcome_tx.send(Box::new(RefreshOutcome {
                block_hashes,
                scores: scores.or(earlier),
                scored_at: Instant::now(),
            }));
        });
        true
    }

    /// Once the running refresh has ended, passes each lane that waited on it to `ask` and
    /// lets the next refresh start. Called before every drain.
    pub(super) fn settle(&self, ask: impl FnMut(QueueLane)) {
        if self.ended.swap(false, AtomicOrdering::AcqRel) {
            self.busy.set(false);
            self.waiting.borrow_mut().drain().for_each(ask);
        }
    }
}
