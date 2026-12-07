// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DuckDB end-to-end benchmark for vortex-data/vortex#12827.
//!
//! For each dataset it writes two Vortex files with the default writer that differ only in the
//! time zone of the timestamp column `t` (`UTC` and `America/New_York`), then runs the same
//! queries over both and reports wall time, CPU time, Rust allocations, scan splits pruned, and
//! segment bytes read. Results of the two files must match.
//!
//! Usage: `tz_e2e <data-dir> [rows] [reps] [threads] [--v2] [--only=<dataset>] [--write]`

#[path = "tz_common/mod.rs"]
mod tz_common;

use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use tz_common::*;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::error::VortexResult;
use vortex::extension::datetime::TimeUnit;
use vortex::temporal::arrays::TemporalArray;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// 2024-03-10 00:00:00 UTC (a US DST transition day), in microseconds.
const BASE_US: i64 = 1_710_028_800_000_000;
const ZONES: [&str; 2] = ["UTC", "America/New_York"];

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

fn file_path(dir: &Path, dataset: &str, tz: &str) -> PathBuf {
    let tz = if tz == "UTC" { "utc" } else { "ny" };
    dir.join(format!("{dataset}_{tz}.vortex"))
}

fn write_dataset(dir: &Path, name: &str, values: &[i64]) -> VortexResult<()> {
    let rows = values.len();
    let mut rng = Rng(42);
    let v: Vec<i64> = (0..rows).map(|_| rng.below(1000) as i64).collect();
    for tz in ZONES {
        let path = file_path(dir, name, tz);
        let t = TemporalArray::new_timestamp(
            PrimitiveArray::from_iter(values.iter().copied()).into_array(),
            TimeUnit::Microseconds,
            Some(tz.into()),
        )
        .into_array();
        write_file(
            &path,
            vec![
                (
                    "id",
                    PrimitiveArray::from_iter(0..rows as i64).into_array(),
                ),
                ("t", t),
                ("v", PrimitiveArray::from_iter(v.iter().copied()).into_array()),
            ],
        )?;
    }
    Ok(())
}

/// The queries over file `{f}`: name and SQL. Every query returns one BIGINT.
fn queries(sorted: &[i64]) -> Vec<(&'static str, String)> {
    let q = |f: f64| tstz_us(sorted[((sorted.len() - 1) as f64 * f) as usize]);
    let (p10, p40, p45, p50, p90, p999) = (q(0.1), q(0.4), q(0.45), q(0.5), q(0.9), q(0.999));
    vec![
        ("gte_p90", format!("SELECT count(*) FROM {{f}} WHERE t >= {p90}")),
        ("eq_p50", format!("SELECT count(*) FROM {{f}} WHERE t = {p50}")),
        (
            "between",
            format!("SELECT count(*) FROM {{f}} WHERE t BETWEEN {p40} AND {p45}"),
        ),
        (
            "in3",
            format!("SELECT count(*) FROM {{f}} WHERE t IN ({p10}, {p50}, {p90})"),
        ),
        (
            "or_other_col",
            format!("SELECT count(*) FROM {{f}} WHERE t >= {p90} OR v = 7"),
        ),
        (
            "sum_other_col",
            format!("SELECT sum(v) FROM {{f}} WHERE t >= {p90}"),
        ),
        (
            "sum_epoch_t",
            format!("SELECT sum(epoch_us(t) % 1000003) FROM {{f}} WHERE t >= {p90}"),
        ),
        (
            "max_t_agg",
            format!("SELECT epoch_us(max(t)) FROM {{f}} WHERE t < {p10}"),
        ),
        (
            "topn",
            "SELECT sum(id) FROM (SELECT id FROM {f} ORDER BY t DESC, id LIMIT 10)".to_string(),
        ),
        (
            "join3",
            format!(
                "SELECT count(*) FROM {{f}} AS f JOIN (SELECT unnest([{p10}, {p50}, {p90}]) AS x) s ON f.t = s.x"
            ),
        ),
        (
            "gte_p999",
            format!("SELECT count(*) FROM {{f}} WHERE t >= {p999}"),
        ),
    ]
}

fn main() -> VortexResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).expect("data dir"));
    let rows: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(8_000_000);
    let reps: usize = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(5);
    let threads: usize = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(0);
    let v2 = args.iter().any(|a| a == "--v2");
    let write = args.iter().any(|a| a == "--write");
    let only: Option<&str> = args.iter().find_map(|a| a.strip_prefix("--only="));
    vortex_duckdb::set_scan_v2(v2);
    std::fs::create_dir_all(&dir)?;

    let (_db, conn) = connect(threads)?;
    println!(
        "dataset\tquery\ttz\tstatus\tbest_ms\tmedian_ms\tcpu_ms\trust_alloc_mb\tsplits\tsplits_pruned\tsplits_empty\tsegments\tread_mb\tresult\tfilter"
    );
    for (name, values) in datasets(rows) {
        if only.is_some_and(|o| o != name) {
            continue;
        }
        if write || !file_path(&dir, name, "UTC").exists() {
            write_dataset(&dir, name, &values)?;
        }
        for tz in ZONES {
            let (tree, _) = describe_column(&file_path(&dir, name, tz), "t")?;
            let tree = tree.lines().map(str::trim).collect::<Vec<_>>().join(" / ");
            eprintln!("# {name} {tz}: first chunk of t: {tree}");
        }
        let mut sorted = values.clone();
        sorted.sort_unstable();
        for (qname, sql) in queries(&sorted) {
            let mut results = Vec::new();
            for tz in ZONES {
                let path = file_path(&dir, name, tz);
                let sql = sql.replace("{f}", &format!("'{}'", path.display()));
                // Warm up and capture the pushed filter.
                vortex_duckdb::_investigation::take_filters();
                let first = query_i64(&conn, &sql);
                let filters = vortex_duckdb::_investigation::take_filters().join(" | ");
                let result = match first {
                    Ok(v) => format!("{v:?}"),
                    Err(e) => {
                        let msg = e.to_string().replace(['\n', '\t'], " ");
                        println!(
                            "{name}\t{qname}\t{tz}\terror\t\t\t\t\t\t\t\t\t\t{}\t{filters}",
                            &msg[..msg.len().min(300)]
                        );
                        results.push(None);
                        continue;
                    }
                };
                let mut times = Vec::new();
                let cpu0 = cpu_seconds();
                let alloc0 = ALLOCATED.load(std::sync::atomic::Ordering::Relaxed);
                let usage0 = vortex_duckdb::_investigation::snapshot();
                for _ in 0..reps {
                    let start = Instant::now();
                    query_i64(&conn, &sql)?;
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                }
                let usage = vortex_duckdb::_investigation::snapshot().since(&usage0);
                let cpu = (cpu_seconds() - cpu0) * 1e3 / reps as f64;
                let alloc = (ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) - alloc0)
                    as f64
                    / 1e6
                    / reps as f64;
                times.sort_by(f64::total_cmp);
                let per = |x: u64| x as f64 / reps as f64;
                println!(
                    "{name}\t{qname}\t{tz}\tok\t{:.2}\t{:.2}\t{cpu:.1}\t{alloc:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.2}\t{result}\t{filters}",
                    times[0],
                    times[times.len() / 2],
                    per(usage.splits_attempted),
                    per(usage.splits_pruned),
                    per(usage.splits_empty_after_predicate),
                    per(usage.segments_requested),
                    per(usage.bytes_requested) / 1e6,
                );
                results.push(Some(result));
            }
            if let [Some(a), Some(b)] = results.as_slice()
                && a != b
            {
                println!("MISMATCH\t{name}\t{qname}\tutc={a}\tny={b}");
            }
        }
    }
    Ok(())
}
