// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Array-level micro-benchmark for vortex-data/vortex#12827.
//!
//! The PR evaluates filters on a non-UTC zoned timestamp column as
//! `compare(convert_time_zone(col, "UTC"), lit_utc)`. A UTC column gets `compare(col, lit_utc)`.
//! This program builds physically identical arrays that differ only in the time zone of their
//! dtype and times three plans over each encoding:
//!
//! - `utc`      : `compare(root, lit_utc)` over the UTC array (what any UTC column gets).
//! - `wrapped`  : `compare(convert_time_zone(root, "UTC"), lit_utc)` over the NY array (the PR).
//! - `retagged` : `compare(root, lit_ny)` over the NY array (literal adopts the column's zone).
//!
//! It reports the minimum time, the bytes allocated by one evaluation, and, with `--trace`, the
//! executor trace of a small input, which names the kernels and rules that fired.
//!
//! Usage: `tz_micro [rows] [reps] [--trace]`

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::builtins::ArrayBuiltins;
use vortex::compressor::BtrBlocksCompressor;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::encodings::datetime_parts::DateTimeParts;
use vortex::encodings::datetime_parts::TemporalParts;
use vortex::encodings::datetime_parts::split_temporal;
use vortex::error::VortexResult;
use vortex::expr::ArrayExprExt;
use vortex::expr::Expression;
use vortex::expr::and;
use vortex::expr::convert_time_zone;
use vortex::expr::eq;
use vortex::expr::gt_eq;
use vortex::expr::lit;
use vortex::expr::lt_eq;
use vortex::expr::root;
use vortex::extension::datetime::TimeUnit;
use vortex::extension::datetime::Timestamp;
use vortex::mask::Mask;
use vortex::scalar::Scalar;
use vortex::session::VortexSession;
use vortex::temporal::arrays::TemporalArray;
use vortex_array::test_harness::trace::TraceOptions;
use vortex_array::test_harness::trace::TraceResolution;
use vortex_array::test_harness::trace::trace_op_with;

// ---------------------------------------------------------------------------------------------
// Allocation counting
// ---------------------------------------------------------------------------------------------

struct CountingAlloc;

static ALLOCATED: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

fn note_alloc(size: usize) {
    ALLOCATED.fetch_add(size as u64, Ordering::Relaxed);
    let live = LIVE.fetch_add(size as u64, Ordering::Relaxed) + size as u64;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        note_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// ---------------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------------

/// 2024-03-10 00:00:00 UTC (a US DST transition day), in microseconds.
const BASE_US: i64 = 1_710_028_800_000_000;
const DAY_US: i64 = 86_400_000_000;
const NY: &str = "America/New_York";

/// A deterministic xorshift generator, so runs and builds see the same data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The datasets: name and generated microsecond counts.
fn datasets(rows: usize) -> Vec<(&'static str, Vec<i64>)> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let random_us = (0..rows)
        .map(|_| BASE_US + rng.below((30 * DAY_US) as u64) as i64)
        .collect();
    let mut acc = BASE_US;
    let sorted_us = (0..rows)
        .map(|_| {
            acc += 1 + rng.below(2_000_000) as i64;
            acc
        })
        .collect();
    let seconds = (0..rows)
        .map(|_| BASE_US + rng.below(30 * 86_400) as i64 * 1_000_000)
        .collect();
    let midnight = (0..rows)
        .map(|_| BASE_US + rng.below(3650) as i64 * DAY_US)
        .collect();
    let lowcard_values: Vec<i64> = (0..64)
        .map(|_| BASE_US + rng.below((30 * DAY_US) as u64) as i64)
        .collect();
    let lowcard = (0..rows)
        .map(|_| lowcard_values[rng.below(64) as usize])
        .collect();
    let runs = (0..rows)
        .map(|i| BASE_US + (i as i64 / 4096) * 3_600_000_000 + 123)
        .collect();
    let sequence = (0..rows).map(|i| BASE_US + i as i64 * 1_000_000).collect();
    vec![
        ("random_us", random_us),
        ("sorted_us", sorted_us),
        ("seconds", seconds),
        ("midnight", midnight),
        ("lowcard", lowcard),
        ("runs", runs),
        ("sequence", sequence),
    ]
}

fn tz_dtype(tz: &str) -> DType {
    DType::Extension(
        Timestamp::new_with_tz(TimeUnit::Microseconds, Some(tz.into()), Nullability::NonNullable)
            .erased(),
    )
}

fn ts_lit(value: i64, tz: &str) -> Expression {
    let DType::Extension(ext) = tz_dtype(tz) else {
        unreachable!()
    };
    lit(Scalar::try_extension_ref(ext, Scalar::from(value)).expect("timestamp literal"))
}

/// Re-tags an array of a timestamp dtype with another zone, keeping every child as it is.
fn retag(array: &ArrayRef, tz: &str) -> VortexResult<ArrayRef> {
    let dtype = tz_dtype(tz);
    if let Some(ext) = array.as_opt::<vortex::array::arrays::Extension>() {
        let DType::Extension(target) = dtype else {
            unreachable!()
        };
        return Ok(ExtensionArray::try_new(target, ext.storage_array().clone())?.into_array());
    }
    if let Some(dtp) = array.as_opt::<DateTimeParts>() {
        use vortex::encodings::datetime_parts::DateTimePartsArraySlotsExt;
        return Ok(DateTimeParts::try_new(
            dtype,
            dtp.days().clone(),
            dtp.seconds().clone(),
            dtp.subseconds().clone(),
        )?
        .into_array());
    }
    if let Some(chunked) = array.as_opt::<vortex::array::arrays::Chunked>() {
        use vortex::array::arrays::chunked::ChunkedArrayExt;
        let chunks = chunked
            .iter_chunks()
            .map(|chunk| retag(chunk, tz))
            .collect::<VortexResult<Vec<_>>>()?;
        return Ok(vortex::array::arrays::ChunkedArray::try_new(chunks, dtype)?.into_array());
    }
    panic!("cannot retag {}", array.encoding_id())
}

/// The encoded variants of one dataset, all in UTC.
fn variants(
    values: &[i64],
    session: &VortexSession,
) -> VortexResult<Vec<(&'static str, ArrayRef)>> {
    let mut ctx = session.create_execution_ctx();
    let compressor = BtrBlocksCompressor::from_session(session);
    let storage = PrimitiveArray::from_iter(values.iter().copied()).into_array();
    let canonical = TemporalArray::new_timestamp(
        storage.clone(),
        TimeUnit::Microseconds,
        Some("UTC".into()),
    )
    .into_array();

    let default = compressor.compress(&canonical, &mut ctx)?;
    let storage_only = {
        let compressed_storage = compressor.compress(&storage, &mut ctx)?;
        let DType::Extension(ext) = tz_dtype("UTC") else {
            unreachable!()
        };
        ExtensionArray::try_new(ext, compressed_storage)?.into_array()
    };
    let dtp = {
        let TemporalParts {
            days,
            seconds,
            subseconds,
        } = split_temporal(TemporalArray::try_from(canonical.clone())?, &mut ctx)?;
        DateTimeParts::try_new(
            tz_dtype("UTC"),
            compressor.compress(&days, &mut ctx)?,
            compressor.compress(&seconds, &mut ctx)?,
            compressor.compress(&subseconds, &mut ctx)?,
        )?
        .into_array()
    };
    // Eight chunks, each compressed on its own as the file writer compresses blocks.
    let chunked = {
        let n = values.len();
        let step = n.div_ceil(8);
        let chunks = (0..n)
            .step_by(step)
            .map(|start| compressor.compress(&canonical.slice(start..(start + step).min(n))?, &mut ctx))
            .collect::<VortexResult<Vec<_>>>()?;
        vortex::array::arrays::ChunkedArray::try_new(chunks, tz_dtype("UTC"))?.into_array()
    };
    Ok(vec![
        ("canonical", canonical),
        ("default", default),
        ("storage", storage_only),
        ("dtp", dtp),
        ("chunked", chunked),
    ])
}

fn evaluate(array: &ArrayRef, expr: &Expression, session: &VortexSession) -> VortexResult<Mask> {
    let mut ctx = session.create_execution_ctx();
    array
        .clone()
        .apply(expr)?
        .fill_null(false)?
        .execute::<Mask>(&mut ctx)
}

struct Measured {
    best: Duration,
    allocated: u64,
    peak: u64,
    true_count: usize,
}

fn measure(
    array: &ArrayRef,
    expr: &Expression,
    session: &VortexSession,
    reps: usize,
) -> VortexResult<Measured> {
    // Warm up, and measure the memory of one evaluation.
    let before = ALLOCATED.load(Ordering::Relaxed);
    let live = LIVE.load(Ordering::Relaxed);
    PEAK.store(live, Ordering::Relaxed);
    let mask = evaluate(array, expr, session)?;
    let allocated = ALLOCATED.load(Ordering::Relaxed) - before;
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(live);
    let true_count = mask.true_count();
    drop(mask);

    let mut best = Duration::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        let mask = evaluate(array, expr, session)?;
        best = best.min(start.elapsed());
        drop(mask);
    }
    Ok(Measured {
        best,
        allocated,
        peak,
        true_count,
    })
}

fn trace(array: &ArrayRef, expr: &Expression, session: &VortexSession) -> VortexResult<String> {
    let traced = trace_op_with(
        TraceOptions {
            resolution: TraceResolution::ExecutedOnly,
        },
        || evaluate(array, expr, session),
    )?;
    Ok(traced.trace.to_string())
}

/// The predicates: name, and a builder from (input expression, literal maker).
fn predicates(sorted: &[i64]) -> Vec<(&'static str, Box<dyn Fn(Expression, &str) -> Expression>)> {
    let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f) as usize];
    let (p90, p40, p45, hit) = (q(0.9), q(0.4), q(0.45), q(0.5));
    vec![
        (
            "gte_p90",
            Box::new(move |input, tz| gt_eq(input, ts_lit(p90, tz))),
        ),
        ("eq_hit", Box::new(move |input, tz| eq(input, ts_lit(hit, tz)))),
        (
            "between_p40_p45",
            Box::new(move |input, tz| {
                and(
                    gt_eq(input.clone(), ts_lit(p40, tz)),
                    lt_eq(input, ts_lit(p45, tz)),
                )
            }),
        ),
    ]
}

fn main() -> VortexResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let rows: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(4_000_000);
    let reps: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(7);
    let want_trace = args.iter().any(|a| a == "--trace");
    let only: Option<&str> = args
        .iter()
        .find_map(|a| a.strip_prefix("--only="));

    let session = VortexSession::default();

    println!(
        "dataset\tvariant\tencoding\tpredicate\tplan\tbest_ms\talloc_bytes\tpeak_bytes\ttrue_count"
    );
    for (name, values) in datasets(rows) {
        if only.is_some_and(|o| o != name) {
            continue;
        }
        let mut sorted = values.clone();
        sorted.sort_unstable();
        for (variant, utc_array) in variants(&values, &session)? {
            let ny_array = retag(&utc_array, NY)?;
            let encoding = utc_array.display_tree_encodings_only().to_string();
            let encoding = encoding
                .lines()
                .map(str::trim)
                .collect::<Vec<_>>()
                .join(" / ");
            for (pred_name, pred) in predicates(&sorted) {
                let plans: [(&str, &ArrayRef, Expression); 3] = [
                    ("utc", &utc_array, pred(root(), "UTC")),
                    (
                        "wrapped",
                        &ny_array,
                        pred(convert_time_zone(root(), "UTC"), "UTC"),
                    ),
                    ("retagged", &ny_array, pred(root(), NY)),
                ];
                let mut counts = Vec::new();
                for (plan, array, expr) in &plans {
                    let m = measure(array, expr, &session, reps)?;
                    counts.push(m.true_count);
                    println!(
                        "{name}\t{variant}\t{encoding}\t{pred_name}\t{plan}\t{:.3}\t{}\t{}\t{}",
                        m.best.as_secs_f64() * 1e3,
                        m.allocated,
                        m.peak,
                        m.true_count
                    );
                }
                assert!(
                    counts.windows(2).all(|w| w[0] == w[1]),
                    "plans disagree on {name}/{variant}/{pred_name}: {counts:?}"
                );
            }
        }
    }

    if want_trace {
        let values: Vec<i64> = datasets(4096)
            .into_iter()
            .find(|(n, _)| *n == only.unwrap_or("seconds"))
            .map(|(_, v)| v)
            .unwrap_or_default();
        let mut sorted = values.clone();
        sorted.sort_unstable();
        for (variant, utc_array) in variants(&values, &session)? {
            let ny_array = retag(&utc_array, NY)?;
            let (_, pred) = predicates(&sorted).into_iter().next().unwrap();
            println!("\n===== trace {variant} utc: compare(root, lit_utc) =====");
            println!("{}", trace(&utc_array, &pred(root(), "UTC"), &session)?);
            println!("===== trace {variant} wrapped: compare(convert_time_zone(root), lit_utc) =====");
            println!(
                "{}",
                trace(
                    &ny_array,
                    &pred(convert_time_zone(root(), "UTC"), "UTC"),
                    &session
                )?
            );
        }
    }
    Ok(())
}
