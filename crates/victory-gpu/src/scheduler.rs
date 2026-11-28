//! Conservative, memory-aware submission scheduling for constrained PCs.
//!
//! The first iteration only bounds the existing stage-1 flight queue. It
//! deliberately does not change write ordering, copy-back, residency, or
//! present semantics. The feature remains opt-in until real-game validation.

const GIB: u64 = 1 << 30;

/// Bound queued GPU work without allowing speculative flights to consume an
/// unbounded amount of host-side staging and descriptor memory.
pub(crate) fn in_flight_limit(
    requested: usize,
    available_physical: u64,
    pressured: bool,
    critical: bool,
) -> usize {
    let memory_limit = if critical || pressured || available_physical < 2 * GIB {
        2
    } else if available_physical < 4 * GIB {
        4
    } else if available_physical < 8 * GIB {
        8
    } else {
        32
    };
    requested.max(1).min(memory_limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_gib_machine_with_low_headroom_gets_a_tiny_flight_queue() {
        assert_eq!(in_flight_limit(256, 1536 * (1 << 20), false, false), 2);
        assert_eq!(in_flight_limit(256, 3 * GIB, false, false), 4);
        assert_eq!(in_flight_limit(256, 6 * GIB, false, false), 8);
    }

    #[test]
    fn pressure_and_critical_memory_override_available_ram() {
        assert_eq!(in_flight_limit(256, 12 * GIB, true, false), 2);
        assert_eq!(in_flight_limit(256, 12 * GIB, false, true), 2);
    }

    #[test]
    fn user_limit_is_respected_and_never_zero() {
        assert_eq!(in_flight_limit(1, 12 * GIB, false, false), 1);
        assert_eq!(in_flight_limit(4, 12 * GIB, false, false), 4);
        assert_eq!(in_flight_limit(64, 12 * GIB, false, false), 32);
        assert_eq!(in_flight_limit(0, 12 * GIB, false, false), 1);
    }
}
