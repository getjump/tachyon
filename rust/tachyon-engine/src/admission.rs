//! Batch admission: shape buckets, KV/prefix budget, FIFO queue.
//!
//! Model-free bookkeeping, tested on its own (`tachyon-testkit`); the live
//! decode path keeps its MLX caches in `tachyon-model` and does not use it yet.
//!
//! MLX `qmm` dispatch is shape dependent, and the measured small-batch curve
//! has a cliff at M=9..13 (M=13 is 22% slower than M=12 on the 4096² 4-bit
//! probe). Batches are therefore admitted only into compile buckets:
//!
//! | bucket | real batch | padded M |
//! |--------|-----------|----------|
//! | 1–8    | 1..=8     | 8        |
//! | 14–16  | 14..=16   | 16       |
//! | 32     | 32        | 32       |
//! | 64     | 64        | 64       |
//!
//! Batch sizes 9..=12 (and 0, 13, 17..=31, 33..=63, >64) are rejected with
//! [`RejectReason::UnsupportedBatch`]: the caller must split or merge them.
//! Keeping the mapping a pure integer function makes the decision deterministic
//! and cheap to check in tests.
//!
//! Admission has three independent limits:
//!
//! - **KV budget** — bytes for the tokens this request will actually write
//!   (prompt tokens not covered by a prefix hit, plus the decode window).
//! - **Prefix budget** — bytes for the shared prefix-cache extent. Prefix
//!   blocks are shared with copy-on-write, so they are accounted in their own
//!   pool instead of the per-request KV pool.
//! - **Concurrency** — `max_active` running requests and a bounded FIFO
//!   `queue_capacity` behind them. Admission reserves memory at enqueue time,
//!   so the queue cannot overcommit the budget; releasing a ticket (cancel or
//!   completion) frees its bytes and promotes the next queued ticket in FIFO
//!   order.
//!
//! All arithmetic is checked; decisions depend only on the config, the
//! controller state and the request, never on wall-clock time or hash order.

use std::collections::VecDeque;

/// Token ranges admitted by the scheduler, in ascending order.
pub const BUCKET_RANGES: [(usize, usize); 4] = [(1, 8), (14, 16), (32, 32), (64, 64)];

/// A compile bucket for a batch size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchBucket {
    /// Real batch 1..=8, padded to 8 rows.
    B1To8,
    /// Real batch 14..=16, padded to 16 rows.
    B14To16,
    /// Real batch 32.
    B32,
    /// Real batch 64.
    B64,
}

impl BatchBucket {
    /// Every bucket in ascending order.
    pub const ALL: [Self; 4] = [Self::B1To8, Self::B14To16, Self::B32, Self::B64];

    /// Smallest real batch accepted by the bucket.
    pub const fn min_batch(self) -> usize {
        match self {
            Self::B1To8 => 1,
            Self::B14To16 => 14,
            Self::B32 => 32,
            Self::B64 => 64,
        }
    }

    /// Largest real batch accepted by the bucket.
    pub const fn max_batch(self) -> usize {
        match self {
            Self::B1To8 => 8,
            Self::B14To16 => 16,
            Self::B32 => 32,
            Self::B64 => 64,
        }
    }

    /// Kernel row count: the real batch is padded to this M.
    pub const fn padded_batch(self) -> usize {
        self.max_batch()
    }

    /// Whether `batch` is accepted by this bucket.
    pub const fn accepts(self, batch: usize) -> bool {
        batch >= self.min_batch() && batch <= self.max_batch()
    }
}

/// Map a real batch size to its compile bucket, or `None` when it must be
/// split/merged. This is the single source of truth for the bucket table.
pub const fn bucket_for(batch: usize) -> Option<BatchBucket> {
    match batch {
        1..=8 => Some(BatchBucket::B1To8),
        14..=16 => Some(BatchBucket::B14To16),
        32 => Some(BatchBucket::B32),
        64 => Some(BatchBucket::B64),
        _ => None,
    }
}

/// Whether [`bucket_for`] accepts `batch` (1..=8, 14..=16, 32, 64).
pub const fn is_admissible_batch(batch: usize) -> bool {
    bucket_for(batch).is_some()
}

/// KV bytes per token, used to convert token counts into budget bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayout {
    /// Bytes of KV cache consumed by one token.
    pub bytes_per_token: u64,
}

/// Bytes available for each pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    /// Per-request KV bytes.
    pub kv_bytes: u64,
    /// Shared prefix-cache bytes.
    pub prefix_bytes: u64,
}

/// Cost model used to estimate queue delay. Integer nanoseconds only, so the
/// estimate is deterministic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceModel {
    /// Nanoseconds to prefill one fresh prompt token.
    pub prefill_nanos_per_token: u64,
    /// Nanoseconds to decode one token for the request.
    pub decode_nanos_per_token: u64,
}

impl ServiceModel {
    /// Estimated service time for one request, in nanoseconds.
    ///
    /// Only the tokens this request itself writes are charged: the fresh prompt
    /// (prompt minus prefix hit) plus the decode window.
    pub fn estimate_nanos(&self, request: &AdmissionRequest) -> u64 {
        let fresh_prompt = request.prompt_tokens.saturating_sub(request.prefix_tokens) as u64;
        let prefill = fresh_prompt.saturating_mul(self.prefill_nanos_per_token);
        let decode = (request.max_new_tokens as u64).saturating_mul(self.decode_nanos_per_token);
        prefill.saturating_add(decode)
    }
}

/// Admission limits and cost model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionConfig {
    /// KV and prefix budget.
    pub budget: Budget,
    /// Bytes per token for this model/KV representation.
    pub layout: KvLayout,
    /// Queue-delay cost model.
    pub service: ServiceModel,
    /// Number of requests that can run at once. Zero means everything queues.
    pub max_active: usize,
    /// Maximum queued requests behind the active set.
    pub queue_capacity: usize,
}

/// One request asking for admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionRequest {
    /// Real batch size (must map to a bucket).
    pub batch: usize,
    /// Prompt tokens, including any prefix-cache hit.
    pub prompt_tokens: usize,
    /// Leading prompt tokens served from the prefix cache (COW shared).
    pub prefix_tokens: usize,
    /// Decode window the request wants to reserve.
    pub max_new_tokens: usize,
}

/// A reservation. Holding the ticket holds the budget; dropping/releasing it
/// frees both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionTicket {
    /// Stable, monotonically increasing ticket id.
    pub id: u64,
    /// FIFO sequence number (identical to `id`).
    pub seq: u64,
    /// Real batch size.
    pub batch: usize,
    /// Compile bucket for `batch`.
    pub bucket: BatchBucket,
    /// Reserved per-request KV bytes.
    pub kv_bytes: u64,
    /// Reserved shared-prefix bytes.
    pub prefix_bytes: u64,
    /// Estimated service time, nanoseconds.
    pub service_nanos: u64,
}

/// Why a request was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectReason {
    /// Batch size has no compile bucket (9..=12, 0, 13, 17..=31, 33..=63, >64).
    UnsupportedBatch { batch: usize },
    /// `prefix_tokens > prompt_tokens`.
    InvalidRequest {
        prompt_tokens: usize,
        prefix_tokens: usize,
    },
    /// Not enough per-request KV budget.
    KvBudget { need_bytes: u64, free_bytes: u64 },
    /// Not enough prefix-cache budget.
    PrefixBudget { need_bytes: u64, free_bytes: u64 },
    /// Queue is full and no active slot is free.
    QueueFull { capacity: usize },
    /// Checked arithmetic overflowed.
    Overflow,
}

/// Deterministic admission result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionDecision {
    /// Admitted and running now.
    Admitted {
        ticket: AdmissionTicket,
        delay_nanos: u64,
    },
    /// Admitted into the FIFO queue; memory is reserved while waiting.
    Queued {
        ticket: AdmissionTicket,
        position: usize,
        delay_nanos: u64,
    },
    /// Rejected; nothing was reserved.
    Rejected { reason: RejectReason },
}

impl AdmissionDecision {
    /// The ticket for both admitted and queued outcomes.
    pub fn ticket(&self) -> Option<&AdmissionTicket> {
        match self {
            Self::Admitted { ticket, .. } | Self::Queued { ticket, .. } => Some(ticket),
            Self::Rejected { .. } => None,
        }
    }

    /// The rejection reason, if rejected.
    pub fn reason(&self) -> Option<&RejectReason> {
        match self {
            Self::Rejected { reason } => Some(reason),
            _ => None,
        }
    }
}

/// Whether a ticket is currently running or waiting in the FIFO queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TicketState {
    /// Running (owns an active slot).
    Active,
    /// Waiting for an active slot.
    Queued,
}

/// Current controller accounting. `kv_bytes`/`prefix_bytes` cover active and
/// queued reservations alike, so they can never exceed the configured budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Active (running) requests.
    pub active: usize,
    /// Queued requests.
    pub queued: usize,
    /// Reserved per-request KV bytes.
    pub kv_bytes: u64,
    /// Reserved shared-prefix bytes.
    pub prefix_bytes: u64,
}

struct Reservation {
    ticket: AdmissionTicket,
    active: bool,
}

/// Deterministic admission controller.
///
/// State transitions are: `admit` reserves budget and either runs the request
/// or appends it to the FIFO queue; `release` frees the reservation and
/// promotes queued tickets in FIFO order while active slots remain.
pub struct AdmissionController {
    config: AdmissionConfig,
    next_id: u64,
    reservations: Vec<Reservation>,
    waiting: VecDeque<u64>,
    usage: Usage,
}

impl AdmissionController {
    /// Create an empty controller.
    pub fn new(config: AdmissionConfig) -> Self {
        Self {
            config,
            next_id: 0,
            reservations: Vec::new(),
            waiting: VecDeque::new(),
            usage: Usage::default(),
        }
    }

    /// The configured limits.
    pub fn config(&self) -> &AdmissionConfig {
        &self.config
    }

    /// Current accounting.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// State of a reservation, if it still exists.
    pub fn ticket_state(&self, ticket_id: u64) -> Option<TicketState> {
        self.reservations
            .iter()
            .find(|r| r.ticket.id == ticket_id)
            .map(|r| {
                if r.active {
                    TicketState::Active
                } else {
                    TicketState::Queued
                }
            })
    }

    /// Estimate the wait before a request at the tail of the queue starts.
    /// Uses the whole reserved set ahead of it, divided by the active width.
    pub fn queue_delay_estimate_nanos(&self) -> u64 {
        ceil_div(
            self.pending_work_nanos(),
            self.config.max_active.max(1) as u64,
        )
    }

    /// Admit, queue, or reject `request`.
    ///
    /// Budget is checked before any state changes; a rejection leaves the
    /// controller untouched.
    pub fn admit(&mut self, request: AdmissionRequest) -> AdmissionDecision {
        let Some(bucket) = bucket_for(request.batch) else {
            return AdmissionDecision::Rejected {
                reason: RejectReason::UnsupportedBatch {
                    batch: request.batch,
                },
            };
        };
        let Some(fresh_prompt) = request.prompt_tokens.checked_sub(request.prefix_tokens) else {
            return AdmissionDecision::Rejected {
                reason: RejectReason::InvalidRequest {
                    prompt_tokens: request.prompt_tokens,
                    prefix_tokens: request.prefix_tokens,
                },
            };
        };
        let Some(kv_tokens) = fresh_prompt.checked_add(request.max_new_tokens) else {
            return AdmissionDecision::Rejected {
                reason: RejectReason::Overflow,
            };
        };
        let bytes_per_token = self.config.layout.bytes_per_token;
        let Some(kv_bytes) = (kv_tokens as u64).checked_mul(bytes_per_token) else {
            return AdmissionDecision::Rejected {
                reason: RejectReason::Overflow,
            };
        };
        let Some(prefix_bytes) = (request.prefix_tokens as u64).checked_mul(bytes_per_token) else {
            return AdmissionDecision::Rejected {
                reason: RejectReason::Overflow,
            };
        };

        let kv_free = self
            .config
            .budget
            .kv_bytes
            .saturating_sub(self.usage.kv_bytes);
        if kv_bytes > kv_free {
            return AdmissionDecision::Rejected {
                reason: RejectReason::KvBudget {
                    need_bytes: kv_bytes,
                    free_bytes: kv_free,
                },
            };
        }
        let prefix_free = self
            .config
            .budget
            .prefix_bytes
            .saturating_sub(self.usage.prefix_bytes);
        if prefix_bytes > prefix_free {
            return AdmissionDecision::Rejected {
                reason: RejectReason::PrefixBudget {
                    need_bytes: prefix_bytes,
                    free_bytes: prefix_free,
                },
            };
        }

        let has_slot = self.usage.active < self.config.max_active;
        if !has_slot && self.waiting.len() >= self.config.queue_capacity {
            return AdmissionDecision::Rejected {
                reason: RejectReason::QueueFull {
                    capacity: self.config.queue_capacity,
                },
            };
        }

        let Some(id) = self.next_id.checked_add(1) else {
            return AdmissionDecision::Rejected {
                reason: RejectReason::Overflow,
            };
        };
        self.next_id = id;

        let ticket = AdmissionTicket {
            id,
            seq: id,
            batch: request.batch,
            bucket,
            kv_bytes,
            prefix_bytes,
            service_nanos: self.config.service.estimate_nanos(&request),
        };

        // Wait estimate covers everything already admitted, not this request.
        let delay_nanos = if has_slot {
            0
        } else {
            self.queue_delay_estimate_nanos()
        };

        // Reserve first: queue memory is held, so the budget stays bounded.
        self.usage.kv_bytes += kv_bytes;
        self.usage.prefix_bytes += prefix_bytes;
        self.reservations.push(Reservation {
            ticket,
            active: has_slot,
        });

        if has_slot {
            self.usage.active += 1;
            AdmissionDecision::Admitted {
                ticket,
                delay_nanos,
            }
        } else {
            let position = self.waiting.len();
            self.waiting.push_back(id);
            self.usage.queued += 1;
            AdmissionDecision::Queued {
                ticket,
                position,
                delay_nanos,
            }
        }
    }

    /// Release a reservation (cancellation or completion).
    ///
    /// Frees its bytes, removes it from the active set or the FIFO queue, and
    /// promotes queued tickets in order while active slots remain. Returns
    /// `false` for an unknown ticket id, leaving state unchanged.
    pub fn release(&mut self, ticket_id: u64) -> bool {
        let Some(index) = self
            .reservations
            .iter()
            .position(|r| r.ticket.id == ticket_id)
        else {
            return false;
        };
        let reservation = self.reservations.remove(index);
        self.usage.kv_bytes -= reservation.ticket.kv_bytes;
        self.usage.prefix_bytes -= reservation.ticket.prefix_bytes;
        if reservation.active {
            self.usage.active -= 1;
        } else {
            self.waiting.retain(|id| *id != ticket_id);
            self.usage.queued -= 1;
        }
        self.promote();
        true
    }

    /// Total estimated service time of every reservation (active + queued).
    fn pending_work_nanos(&self) -> u64 {
        self.reservations.iter().fold(0u64, |total, r| {
            total.saturating_add(r.ticket.service_nanos)
        })
    }

    /// Fill free active slots from the head of the FIFO queue.
    fn promote(&mut self) {
        while self.usage.active < self.config.max_active {
            let Some(id) = self.waiting.pop_front() else {
                break;
            };
            let Some(reservation) = self.reservations.iter_mut().find(|r| r.ticket.id == id) else {
                continue;
            };
            reservation.active = true;
            self.usage.active += 1;
            self.usage.queued -= 1;
        }
    }
}

fn ceil_div(value: u64, divisor: u64) -> u64 {
    debug_assert!(divisor > 0);
    let quotient = value / divisor;
    if value % divisor == 0 {
        quotient
    } else {
        quotient + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN_BYTES: u64 = 100;

    fn config() -> AdmissionConfig {
        AdmissionConfig {
            budget: Budget {
                kv_bytes: 1_000_000,
                prefix_bytes: 1_000_000,
            },
            layout: KvLayout {
                bytes_per_token: TOKEN_BYTES,
            },
            service: ServiceModel {
                prefill_nanos_per_token: 1_000,
                decode_nanos_per_token: 10_000,
            },
            max_active: 2,
            queue_capacity: 8,
        }
    }

    fn request(batch: usize, prompt: usize, prefix: usize, max_new: usize) -> AdmissionRequest {
        AdmissionRequest {
            batch,
            prompt_tokens: prompt,
            prefix_tokens: prefix,
            max_new_tokens: max_new,
        }
    }

    /// Small deterministic PRNG so the property tests need no dependency.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    #[test]
    fn bucket_table_covers_every_batch_size() {
        let expected = [
            (1, 8, BatchBucket::B1To8, 8),
            (14, 16, BatchBucket::B14To16, 16),
            (32, 32, BatchBucket::B32, 32),
            (64, 64, BatchBucket::B64, 64),
        ];
        for (index, (min, max, bucket, padded)) in expected.into_iter().enumerate() {
            assert_eq!(BUCKET_RANGES[index], (min, max));
            assert_eq!(bucket.min_batch(), min);
            assert_eq!(bucket.max_batch(), max);
            assert_eq!(bucket.padded_batch(), padded);
            for batch in min..=max {
                assert_eq!(bucket_for(batch), Some(bucket), "batch {batch}");
                assert!(bucket.accepts(batch));
                assert!(is_admissible_batch(batch));
            }
        }
    }

    #[test]
    fn every_batch_size_maps_to_a_bucket_or_is_rejected() {
        for batch in 0..=512 {
            match bucket_for(batch) {
                Some(bucket) => {
                    assert!(bucket.accepts(batch), "batch {batch} in {bucket:?}");
                    assert!(is_admissible_batch(batch));
                }
                None => assert!(!is_admissible_batch(batch)),
            }
        }
        // The exact holes, spelled out.
        for batch in 0..=64 {
            let allowed = (1..=8).contains(&batch)
                || (14..=16).contains(&batch)
                || batch == 32
                || batch == 64;
            assert_eq!(is_admissible_batch(batch), allowed, "batch {batch}");
        }
        for batch in [65, 100, 127, 128, 512, usize::MAX] {
            assert_eq!(bucket_for(batch), None);
        }
    }

    #[test]
    fn batches_9_to_12_are_rejected_with_reason() {
        let mut controller = AdmissionController::new(config());
        for batch in 9..=12 {
            let decision = controller.admit(request(batch, 100, 0, 100));
            assert_eq!(
                decision,
                AdmissionDecision::Rejected {
                    reason: RejectReason::UnsupportedBatch { batch }
                },
                "batch {batch}"
            );
        }
        assert_eq!(controller.usage(), Usage::default());
    }

    #[test]
    fn other_unsupported_batches_are_rejected() {
        let mut controller = AdmissionController::new(config());
        for batch in [0usize, 13, 17, 31, 33, 63, 65, usize::MAX] {
            let decision = controller.admit(request(batch, 10, 0, 10));
            assert_eq!(
                decision,
                AdmissionDecision::Rejected {
                    reason: RejectReason::UnsupportedBatch { batch }
                }
            );
        }
    }

    #[test]
    fn kv_and_prefix_bytes_are_computed_from_uncached_tokens() {
        let mut controller = AdmissionController::new(config());
        let decision = controller.admit(request(4, 1_000, 400, 100));
        let ticket = decision.ticket().copied().expect("admitted");
        assert_eq!(ticket.bucket, BatchBucket::B1To8);
        // 1000 - 400 prompt + 100 decode = 700 tokens in the KV pool.
        assert_eq!(ticket.kv_bytes, 700 * TOKEN_BYTES);
        // The 400 cached tokens occupy the shared prefix pool.
        assert_eq!(ticket.prefix_bytes, 400 * TOKEN_BYTES);
        assert_eq!(controller.usage().kv_bytes, 700 * TOKEN_BYTES);
        assert_eq!(controller.usage().prefix_bytes, 400 * TOKEN_BYTES);
    }

    #[test]
    fn invalid_prefix_request_is_rejected() {
        let mut controller = AdmissionController::new(config());
        let decision = controller.admit(request(8, 10, 11, 10));
        assert_eq!(
            decision,
            AdmissionDecision::Rejected {
                reason: RejectReason::InvalidRequest {
                    prompt_tokens: 10,
                    prefix_tokens: 11
                }
            }
        );
        assert_eq!(controller.usage(), Usage::default());
    }

    #[test]
    fn kv_budget_is_enforced() {
        let mut controller = AdmissionController::new(AdmissionConfig {
            budget: Budget {
                kv_bytes: 1_000,
                prefix_bytes: 1_000,
            },
            layout: KvLayout { bytes_per_token: 1 },
            ..config()
        });
        let first = controller.admit(request(1, 600, 0, 0));
        assert!(matches!(first, AdmissionDecision::Admitted { .. }));

        let second = controller.admit(request(1, 500, 0, 0));
        assert_eq!(
            second,
            AdmissionDecision::Rejected {
                reason: RejectReason::KvBudget {
                    need_bytes: 500,
                    free_bytes: 400
                }
            }
        );
        assert_eq!(controller.usage().kv_bytes, 600);
    }

    #[test]
    fn prefix_budget_is_enforced() {
        let mut controller = AdmissionController::new(AdmissionConfig {
            budget: Budget {
                kv_bytes: 10_000,
                prefix_bytes: 1_000,
            },
            layout: KvLayout { bytes_per_token: 1 },
            ..config()
        });
        let first = controller.admit(request(1, 600, 600, 0));
        assert!(matches!(first, AdmissionDecision::Admitted { .. }));
        assert_eq!(controller.usage().prefix_bytes, 600);

        let second = controller.admit(request(1, 500, 500, 0));
        assert_eq!(
            second,
            AdmissionDecision::Rejected {
                reason: RejectReason::PrefixBudget {
                    need_bytes: 500,
                    free_bytes: 400
                }
            }
        );
        assert_eq!(controller.usage().prefix_bytes, 600);
    }

    #[test]
    fn cancellation_frees_budget() {
        let config = AdmissionConfig {
            budget: Budget {
                kv_bytes: 1_000,
                prefix_bytes: 1_000,
            },
            layout: KvLayout { bytes_per_token: 1 },
            ..config()
        };
        let mut controller = AdmissionController::new(config);
        let first = controller.admit(request(1, 700, 100, 0));
        let ticket = first.ticket().copied().expect("admitted");
        assert_eq!(controller.usage().kv_bytes, 600);
        assert_eq!(controller.usage().prefix_bytes, 100);

        assert_eq!(
            controller.admit(request(1, 500, 0, 0)).reason(),
            Some(&RejectReason::KvBudget {
                need_bytes: 500,
                free_bytes: 400
            })
        );

        assert!(controller.release(ticket.id));
        assert_eq!(controller.usage(), Usage::default());
        assert_eq!(controller.ticket_state(ticket.id), None);

        let retried = controller.admit(request(1, 500, 0, 0));
        assert!(matches!(retried, AdmissionDecision::Admitted { .. }));
        assert_eq!(controller.usage().kv_bytes, 500);
    }

    #[test]
    fn releasing_unknown_ticket_does_nothing() {
        let mut controller = AdmissionController::new(config());
        assert!(!controller.release(42));
        assert_eq!(controller.usage(), Usage::default());
    }

    #[test]
    fn queue_delay_is_fifo_monotone_and_promotes_in_order() {
        let config = AdmissionConfig {
            budget: Budget {
                kv_bytes: 1_000_000,
                prefix_bytes: 1_000_000,
            },
            layout: KvLayout { bytes_per_token: 1 },
            service: ServiceModel {
                prefill_nanos_per_token: 1,
                decode_nanos_per_token: 0,
            },
            max_active: 1,
            queue_capacity: 3,
        };
        let mut controller = AdmissionController::new(config);

        let first = controller.admit(request(1, 1_000, 0, 0));
        let first_ticket = first.ticket().copied().expect("admitted");
        assert_eq!(
            first,
            AdmissionDecision::Admitted {
                ticket: first_ticket,
                delay_nanos: 0
            }
        );

        // Each queued request has a distinct service time (1000, 2000, 3000).
        let mut queued = Vec::new();
        let mut ahead_nanos = 1_000u64; // service of the active request
        for (position, tokens) in [1_000usize, 2_000, 3_000].into_iter().enumerate() {
            let decision = controller.admit(request(1, tokens, 0, 0));
            match decision {
                AdmissionDecision::Queued {
                    ticket,
                    position: reported,
                    delay_nanos,
                } => {
                    assert_eq!(reported, position);
                    assert_eq!(ticket.bucket, BatchBucket::B1To8);
                    // max_active == 1: the wait is exactly the work ahead.
                    assert_eq!(delay_nanos, ahead_nanos);
                    ahead_nanos += tokens as u64;
                    queued.push(ticket);
                }
                other => panic!("expected queue, got {other:?}"),
            }
        }

        // The queue is now full (capacity 3, all waiting).
        assert_eq!(
            controller.admit(request(1, 1_000, 0, 0)),
            AdmissionDecision::Rejected {
                reason: RejectReason::QueueFull { capacity: 3 }
            }
        );

        // Releasing the active ticket promotes the head, once, in FIFO order.
        assert!(controller.release(first_ticket.id));
        assert_eq!(
            controller.ticket_state(queued[0].id),
            Some(TicketState::Active)
        );
        assert_eq!(
            controller.ticket_state(queued[1].id),
            Some(TicketState::Queued)
        );
        assert_eq!(controller.usage().active, 1);
        assert_eq!(controller.usage().queued, 2);

        // Cancelling a queued ticket removes it from the FIFO queue; the next
        // release promotes the remaining head, not the cancelled ticket.
        assert!(controller.release(queued[1].id));
        assert_eq!(controller.ticket_state(queued[1].id), None);
        assert_eq!(controller.usage().queued, 1);
        assert!(controller.release(queued[0].id));
        assert_eq!(
            controller.ticket_state(queued[2].id),
            Some(TicketState::Active)
        );
        assert_eq!(controller.usage().active, 1);
        assert_eq!(controller.usage().queued, 0);
    }

    #[test]
    fn fifo_fairness_is_bounded_by_reserved_work() {
        const QUEUE_CAPACITY: usize = 8;
        const MAX_SERVICE: u64 = 5_000 * 1_000;
        let config = AdmissionConfig {
            budget: Budget {
                kv_bytes: u64::MAX,
                prefix_bytes: u64::MAX,
            },
            layout: KvLayout { bytes_per_token: 1 },
            service: ServiceModel {
                prefill_nanos_per_token: 1_000,
                decode_nanos_per_token: 0,
            },
            max_active: 1,
            queue_capacity: QUEUE_CAPACITY,
        };
        let mut controller = AdmissionController::new(config);

        // One active request; every queued request's wait is bounded by the
        // work already reserved ahead of it, which FIFO only ever appends to.
        let active = controller.admit(request(1, 5_000, 0, 0));
        assert!(matches!(active, AdmissionDecision::Admitted { .. }));
        let mut ahead_service = 5_000 * MAX_SERVICE;

        for index in 0..QUEUE_CAPACITY {
            let decision = controller.admit(request(1, 1_000, 0, 0));
            match decision {
                AdmissionDecision::Queued { delay_nanos, .. } => {
                    assert!(
                        delay_nanos <= ahead_service,
                        "delay {delay_nanos} exceeds reserved work {ahead_service} at {index}"
                    );
                    // Hard bound: active set plus queue, all at max service.
                    assert!(delay_nanos <= (1 + QUEUE_CAPACITY as u64) * MAX_SERVICE);
                    ahead_service = ahead_service.saturating_add(1_000 * 1_000);
                }
                other => panic!("expected queue, got {other:?}"),
            }
        }
        assert_eq!(
            controller.admit(request(1, 1_000, 0, 0)),
            AdmissionDecision::Rejected {
                reason: RejectReason::QueueFull {
                    capacity: QUEUE_CAPACITY
                }
            }
        );
    }

    #[test]
    fn budget_is_never_exceeded_under_random_churn() {
        let config = AdmissionConfig {
            budget: Budget {
                kv_bytes: 64_000,
                prefix_bytes: 16_000,
            },
            layout: KvLayout {
                bytes_per_token: TOKEN_BYTES,
            },
            service: ServiceModel {
                prefill_nanos_per_token: 1_000,
                decode_nanos_per_token: 10_000,
            },
            max_active: 3,
            queue_capacity: 5,
        };
        let mut controller = AdmissionController::new(config);
        let mut rng = Lcg(0x5eed);
        let buckets = [1usize, 4, 8, 14, 16, 32, 64, 9, 12, 20];
        let mut held: Vec<u64> = Vec::new();
        let mut admitted = 0usize;

        for _ in 0..10_000 {
            let batch = buckets[rng.below(buckets.len() as u64) as usize];
            let prompt = rng.below(1_200) as usize;
            let prefix = rng.below((prompt + 1) as u64) as usize;
            let max_new = rng.below(600) as usize;
            let decision = controller.admit(request(batch, prompt, prefix, max_new));

            if let Some(ticket) = decision.ticket() {
                admitted += 1;
                // Every ticket fits the pools it reserved from.
                assert!(ticket.kv_bytes <= config.budget.kv_bytes);
                assert!(ticket.prefix_bytes <= config.budget.prefix_bytes);
                held.push(ticket.id);
            }

            let usage = controller.usage();
            assert!(
                usage.kv_bytes <= config.budget.kv_bytes,
                "kv {} > {}",
                usage.kv_bytes,
                config.budget.kv_bytes
            );
            assert!(
                usage.prefix_bytes <= config.budget.prefix_bytes,
                "prefix {} > {}",
                usage.prefix_bytes,
                config.budget.prefix_bytes
            );
            assert!(usage.active <= config.max_active);
            assert!(usage.queued <= config.queue_capacity);

            if !held.is_empty() && rng.below(3) == 0 {
                let index = rng.below(held.len() as u64) as usize;
                let id = held.swap_remove(index);
                assert!(controller.release(id));
            }
        }

        assert!(admitted > 0, "the property test never admitted anything");
        assert!(controller.usage().active <= config.max_active);
        while let Some(id) = held.pop() {
            assert!(controller.release(id));
            assert!(controller.usage().kv_bytes <= config.budget.kv_bytes);
        }
        assert_eq!(controller.usage(), Usage::default());
    }

    #[test]
    fn decisions_are_deterministic() {
        let run = || {
            let mut controller = AdmissionController::new(AdmissionConfig {
                budget: Budget {
                    kv_bytes: 300_000,
                    prefix_bytes: 50_000,
                },
                max_active: 1,
                queue_capacity: 2,
                ..config()
            });
            let mut decisions = Vec::new();
            let requests = [
                request(8, 1_000, 200, 128),
                request(9, 1_000, 200, 128),
                request(14, 2_000, 0, 256),
                request(32, 300, 0, 64),
                request(64, 100, 0, 16),
                request(8, 900, 100, 100),
                request(4, 10_000, 0, 0),
            ];
            for request in requests {
                decisions.push(controller.admit(request));
            }
            if let Some(ticket) = decisions[0].ticket() {
                assert!(controller.release(ticket.id));
            }
            decisions.push(controller.admit(request(2, 100, 0, 10)));
            (decisions, controller.usage())
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn queue_delay_accounts_for_active_and_queued_work() {
        let config = AdmissionConfig {
            budget: Budget {
                kv_bytes: u64::MAX,
                prefix_bytes: u64::MAX,
            },
            layout: KvLayout { bytes_per_token: 1 },
            service: ServiceModel {
                prefill_nanos_per_token: 100,
                decode_nanos_per_token: 0,
            },
            max_active: 2,
            queue_capacity: 2,
        };
        let mut controller = AdmissionController::new(config);
        // Two active requests: 1000 and 2000 tokens.
        assert!(matches!(
            controller.admit(request(1, 1_000, 0, 0)),
            AdmissionDecision::Admitted { .. }
        ));
        assert!(matches!(
            controller.admit(request(1, 2_000, 0, 0)),
            AdmissionDecision::Admitted { .. }
        ));
        // Pending work 3000 / max_active 2 = 1500.
        assert_eq!(controller.queue_delay_estimate_nanos(), 150_000);

        // A queued 1000-token request leaves 4000 / 2 = 2000 for the next.
        match controller.admit(request(1, 1_000, 0, 0)) {
            AdmissionDecision::Queued { delay_nanos, .. } => assert_eq!(delay_nanos, 150_000),
            other => panic!("expected queue, got {other:?}"),
        }
        assert_eq!(controller.queue_delay_estimate_nanos(), 200_000);
    }

    #[test]
    fn overflow_is_rejected() {
        let mut controller = AdmissionController::new(AdmissionConfig {
            layout: KvLayout {
                bytes_per_token: u64::MAX,
            },
            ..config()
        });
        assert_eq!(
            controller.admit(request(8, usize::MAX, 0, 0)),
            AdmissionDecision::Rejected {
                reason: RejectReason::Overflow
            }
        );

        let mut controller = AdmissionController::new(config());
        assert_eq!(
            controller.admit(request(8, usize::MAX, 0, 1)),
            AdmissionDecision::Rejected {
                reason: RejectReason::Overflow
            }
        );
        assert_eq!(controller.usage(), Usage::default());
    }

    #[test]
    fn service_estimate_charges_only_fresh_tokens() {
        let service = ServiceModel {
            prefill_nanos_per_token: 7,
            decode_nanos_per_token: 11,
        };
        let with_prefix = request(1, 1_000, 400, 100);
        // 600 fresh prompt * 7 + 100 decode * 11 = 5_300 ns.
        assert_eq!(service.estimate_nanos(&with_prefix), 5_300);

        let no_prefix = request(1, 1_000, 0, 100);
        assert_eq!(service.estimate_nanos(&no_prefix), 8_100);
        assert!(service.estimate_nanos(&with_prefix) < service.estimate_nanos(&no_prefix));
    }
}
