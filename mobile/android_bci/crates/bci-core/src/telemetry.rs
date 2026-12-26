//! Monotonic arrival scheduling and device measurements for validation replay.
#![forbid(unsafe_code)]
use crate::{invalid, BciError, Result};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};
use std::time::{Duration, Instant};

fn origin() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}
pub fn monotonic_ms() -> f64 {
    origin().elapsed().as_secs_f64() * 1000.
}

pub const QUANTUM: Duration = Duration::from_millis(320);
pub struct Pacer {
    enabled: bool,
    next: Option<Instant>,
}
impl Pacer {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            next: None,
        }
    }

    /// Return the original scheduled time even if the previous quantum ran
    /// over its deadline. Scheduling from completion would hide backlog.
    pub fn wait_for_arrival(&mut self, cancel: Option<&AtomicBool>) -> Result<Option<f64>> {
        if !self.enabled {
            return Ok(None);
        }
        let origin = origin();
        let target = self.next.unwrap_or_else(Instant::now);
        self.next = Some(target + QUANTUM);
        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(BciError::Cancelled);
            }
            let now = Instant::now();
            if now >= target {
                break;
            }
            let remaining = target - now;
            std::thread::sleep(if cancel.is_some() {
                remaining.min(Duration::from_millis(10))
            } else {
                remaining
            });
        }
        Ok(Some((target - origin).as_secs_f64() * 1000.))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryUsage {
    pub vm_rss_bytes: u64,
    pub vm_hwm_bytes: u64,
}

#[cfg(any(target_os = "linux", target_os = "android", test))]
fn proc_memory(status: &str) -> MemoryUsage {
    let mut result = MemoryUsage::default();
    for line in status.lines() {
        let mut fields = line.split_ascii_whitespace();
        let key = fields.next();
        let Some(bytes) = fields
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .and_then(|n| n.checked_mul(1024))
        else {
            continue;
        };
        match key {
            Some("VmRSS:") => result.vm_rss_bytes = bytes,
            Some("VmHWM:") => result.vm_hwm_bytes = bytes,
            _ => {}
        }
    }
    result
}

pub fn memory_usage() -> MemoryUsage {
    #[cfg(target_os = "macos")]
    {
        let (vm_rss_bytes, vm_hwm_bytes) = crate::mmap::resident_memory();
        MemoryUsage {
            vm_rss_bytes,
            vm_hwm_bytes,
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        proc_memory(&std::fs::read_to_string("/proc/self/status").unwrap_or_default())
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    {
        MemoryUsage::default()
    }
}

#[cfg(any(target_os = "android", test))]
#[derive(Default)]
struct ThermalCache {
    sample: Option<f32>,
    last: Option<Instant>,
}
#[cfg(any(target_os = "android", test))]
impl ThermalCache {
    fn query(&mut self, now: Instant, read: impl FnOnce() -> Option<f32>) -> Option<f32> {
        let period = Duration::from_secs(if self.sample.is_some() { 10 } else { 1 });
        if !self
            .last
            .is_some_and(|last| now.saturating_duration_since(last) < period)
        {
            self.last = Some(now);
            self.sample = read().filter(|x| x.is_finite());
        }
        self.sample
    }
}
pub fn thermal_headroom() -> Option<f32> {
    #[cfg(target_os = "android")]
    {
        use std::sync::Mutex;
        static CACHE: OnceLock<Mutex<ThermalCache>> = OnceLock::new();
        let mut cache = CACHE.get_or_init(Mutex::default).lock().ok()?;
        cache.query(Instant::now(), crate::mmap::thermal_sample)
    }
    #[cfg(not(target_os = "android"))]
    {
        None
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LatencySummary {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub chunks_over_320ms: usize,
}
pub fn summarize_latency(ms: &[f64]) -> Result<LatencySummary> {
    if ms.is_empty() {
        return Ok(LatencySummary::default());
    }
    if ms.iter().any(|&v| !v.is_finite() || v < 0.) {
        return Err(invalid("invalid latency"));
    }
    let mut values = ms.to_vec();
    values.sort_unstable_by(f64::total_cmp);
    let last = values.len() - 1;
    let percentile = |q: f64| {
        let pos = q * last as f64;
        let i = pos as usize;
        values[i] + (pos - i as f64) * (values[(i + 1).min(last)] - values[i])
    };
    Ok(LatencySummary {
        p50: percentile(0.5),
        p95: percentile(0.95),
        p99: percentile(0.99),
        max: values[last],
        chunks_over_320ms: values.len() - values.partition_point(|&v| v <= 320.),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retries_nan_in_one_second_then_caches_for_ten() {
        let mut cache = ThermalCache::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(cache.query(at(0), || Some(f32::NAN)), None);
        assert_eq!(cache.query(at(999), || unreachable!()), None);
        assert_eq!(cache.query(at(1000), || Some(0.4)), Some(0.4));
        assert_eq!(cache.query(at(10999), || unreachable!()), Some(0.4));
        assert_eq!(cache.query(at(11000), || None), None);
        assert_eq!(cache.query(at(12000), || Some(0.1)), Some(0.1));
    }
    #[test]
    fn proc_memory_uses_kib_and_peak_and_ignores_invalid_rows() {
        let status =
            "Name: bci\nVmHWM:\t1048576 kB\nVmRSS:\t32768 kB\nVmRSS: 18446744073709551615 kB\n";
        assert_eq!(
            proc_memory(status),
            MemoryUsage {
                vm_rss_bytes: 32 * 1024 * 1024,
                vm_hwm_bytes: 1024 * 1024 * 1024
            }
        );
        let m = memory_usage();
        #[cfg(any(target_os = "linux", target_os = "macos", target_os = "android"))]
        assert!(m.vm_hwm_bytes >= m.vm_rss_bytes && m.vm_rss_bytes > 0);
    }
    #[test]
    fn interpolation_and_strict_misses() {
        let r = summarize_latency(&[400., 320., 10., 20., 0.]).unwrap();
        assert_eq!((r.p50, r.max, r.chunks_over_320ms), (20., 400., 1));
        assert!((r.p95 - 384.).abs() < 1e-8 && (r.p99 - 396.8).abs() < 1e-8);
        for bad in [f64::NAN, f64::INFINITY, -1.] {
            assert!(summarize_latency(&[bad]).is_err());
        }
        assert_eq!(summarize_latency(&[]).unwrap().max, 0.);
    }
}
