// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zone-pruning correctness and effectiveness for vortex-data/vortex#12827.
//!
//! Writes a file of 64 zones of 4096 rows, one zone per chunk, so the scan's split counters count
//! zones. Zones hold disjoint, increasing time ranges with gaps between them and cross the epoch;
//! some are all null, half null, or constant. Every timestamp column stores the same instants:
//! `t_utc`, `t_ny`, `t_kol` (microseconds in UTC, New York and Kolkata), `tn_ny` and `tn_utc`
//! (nanoseconds), `t_flat_utc` and `t_flat_ny` (written without zone statistics), and `s.tu` and
//! `s.t` (struct fields in UTC and New York).
//!
//! For each predicate it checks the count against a count computed here from the data, the number
//! of pruned zones against the zones whose min/max statistics rule the predicate out, and the scan
//! usage of each column against its UTC twin. A scan with no splits counts as every zone pruned:
//! file statistics skipped the file.
//!
//! Usage: `tz_prune <data-dir>`

#[path = "tz_common/mod.rs"]
mod tz_common;

use std::path::Path;
use std::sync::Arc;

use tz_common::*;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::dtype::Field;
use vortex::dtype::FieldPath;
use vortex::error::VortexResult;
use vortex::extension::datetime::TimeUnit;
use vortex::file::WriteOptionsSessionExt;
use vortex::file::WriteStrategyBuilder;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::temporal::arrays::TemporalArray;
use vortex_duckdb::duckdb::Connection;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const ZONE: usize = 4096;
const ZONES: usize = 64;
const HOUR_US: i64 = 3_600_000_000;
/// The first zone starts 32 days before the epoch, so zones cross it.
const BASE_US: i64 = -32 * DAY_US;
const GAP_US: i64 = DAY_US;
const SPAN_US: i64 = 20 * HOUR_US;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Sorted,
    SortedSomeNull,
    AllNull,
    HalfNull,
    Constant,
}

fn kind(z: usize) -> Kind {
    match z % 8 {
        0..=3 => Kind::Sorted,
        4 => Kind::SortedSomeNull,
        5 => Kind::AllNull,
        6 => Kind::HalfNull,
        _ => Kind::Constant,
    }
}

fn zone_lo(z: usize) -> i64 {
    BASE_US + z as i64 * GAP_US
}

fn zone_hi(z: usize) -> i64 {
    zone_lo(z) + SPAN_US
}

fn generate() -> Vec<Option<i64>> {
    let mut rng = Rng(7);
    let mut out = Vec::with_capacity(ZONE * ZONES);
    for z in 0..ZONES {
        let (lo, hi) = (zone_lo(z), zone_hi(z));
        let mut values: Vec<i64> = (0..ZONE)
            .map(|_| lo + rng.below((hi - lo + 1) as u64) as i64)
            .collect();
        values.sort_unstable();
        values[0] = lo;
        values[ZONE - 1] = hi;
        for (i, v) in values.into_iter().enumerate() {
            let edge = i == 0 || i == ZONE - 1;
            out.push(match kind(z) {
                Kind::Sorted => Some(v),
                Kind::SortedSomeNull => (edge || !rng.chance(0.1)).then_some(v),
                Kind::AllNull => None,
                Kind::HalfNull => (edge || !rng.chance(0.5)).then_some(v),
                Kind::Constant => Some(lo),
            });
        }
    }
    out
}

fn timestamps(values: &[Option<i64>], unit: TimeUnit, tz: &str, scale: i64) -> ArrayRef {
    TemporalArray::new_timestamp(
        PrimitiveArray::from_option_iter(values.iter().map(|v| v.map(|v| v * scale))).into_array(),
        unit,
        Some(tz.into()),
    )
    .into_array()
}

fn columns(values: &[Option<i64>]) -> VortexResult<Vec<(&'static str, ArrayRef)>> {
    let n = values.len();
    let us = |tz| timestamps(values, TimeUnit::Microseconds, tz, 1);
    let ns = |tz| timestamps(values, TimeUnit::Nanoseconds, tz, 1000);
    let s = StructArray::try_from_iter([
        ("t", us("America/New_York")),
        ("tu", us("UTC")),
        ("k", PrimitiveArray::from_iter(0..n as i64).into_array()),
    ])?
    .into_array();
    Ok(vec![
        ("id", PrimitiveArray::from_iter(0..n as i64).into_array()),
        ("t_utc", us("UTC")),
        ("t_ny", us("America/New_York")),
        ("t_kol", us("Asia/Kolkata")),
        ("tn_ny", ns("America/New_York")),
        ("tn_utc", ns("UTC")),
        ("t_flat_utc", us("UTC")),
        ("t_flat_ny", us("America/New_York")),
        ("s", s),
    ])
}

fn write_zoned(path: &Path, columns: Vec<(&str, ArrayRef)>) -> VortexResult<()> {
    let strategy = WriteStrategyBuilder::from_session(&SESSION)
        .with_row_block_size(ZONE)
        .with_data_block_target_bytes(None)
        .with_field_writer(
            FieldPath::from(Field::from("t_flat_utc")),
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
        )
        .with_field_writer(
            FieldPath::from(Field::from("t_flat_ny")),
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
        )
        .build();
    let array = StructArray::try_from_iter(columns)?.into_array();
    RUNTIME.block_on(async {
        let mut file = async_fs::File::create(path).await?;
        SESSION
            .write_options()
            .with_strategy(strategy)
            .write(&mut file, array.to_array_stream())
            .await?;
        Ok(())
    })
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Gte,
    Gt,
    Lte,
    Lt,
    Eq,
    Ne,
}

impl Op {
    fn sql(self) -> &'static str {
        match self {
            Op::Gte => ">=",
            Op::Gt => ">",
            Op::Lte => "<=",
            Op::Lt => "<",
            Op::Eq => "=",
            Op::Ne => "<>",
        }
    }

    fn eval(self, v: i64, x: i64) -> bool {
        match self {
            Op::Gte => v >= x,
            Op::Gt => v > x,
            Op::Lte => v <= x,
            Op::Lt => v < x,
            Op::Eq => v == x,
            Op::Ne => v != x,
        }
    }
}

/// A predicate over instants: a comparison, a between, or an in-list.
#[derive(Clone, Debug)]
enum Pred {
    Cmp(Op, i64),
    Between(i64, i64),
    In(Vec<i64>),
}

/// A literal of the column's precision: DuckDB refuses to compare `TIMESTAMPTZ_NS` with
/// `TIMESTAMPTZ` without a cast. The cast of a constant folds before pushdown.
fn literal(col: &str, us: i64) -> String {
    if col.starts_with("tn_") {
        format!("CAST({} AS TIMESTAMPTZ_NS)", tstz_us(us))
    } else {
        tstz_us(us)
    }
}

impl Pred {
    fn sql(&self, col: &str) -> String {
        let lit = |x: i64| literal(col, x);
        match self {
            Pred::Cmp(op, x) => format!("{col} {} {}", op.sql(), lit(*x)),
            Pred::Between(a, b) => format!("{col} BETWEEN {} AND {}", lit(*a), lit(*b)),
            Pred::In(xs) => format!(
                "{col} IN ({})",
                xs.iter().map(|x| lit(*x)).collect::<Vec<_>>().join(", ")
            ),
        }
    }

    fn eval(&self, v: i64) -> bool {
        match self {
            Pred::Cmp(op, x) => op.eval(v, *x),
            Pred::Between(a, b) => *a <= v && v <= *b,
            Pred::In(xs) => xs.contains(&v),
        }
    }

    /// Whether min/max statistics of a zone prove that no row satisfies the predicate. An
    /// all-null zone has no min/max; it is counted apart.
    fn stats_rule_out(&self, min: Option<i64>, max: Option<i64>) -> bool {
        let (Some(min), Some(max)) = (min, max) else {
            return false;
        };
        match self {
            Pred::Cmp(Op::Gte, x) => max < *x,
            Pred::Cmp(Op::Gt, x) => max <= *x,
            Pred::Cmp(Op::Lte, x) => min > *x,
            Pred::Cmp(Op::Lt, x) => min >= *x,
            Pred::Cmp(Op::Eq, x) => *x < min || *x > max,
            Pred::Cmp(Op::Ne, x) => min == *x && max == *x,
            Pred::Between(a, b) => max < *a || min > *b || a > b,
            Pred::In(xs) => xs.iter().all(|x| *x < min || *x > max),
        }
    }
}

fn predicates() -> Vec<Pred> {
    let mut points = vec![zone_lo(0) - 1, zone_hi(ZONES - 1) + 1, 0, -1, 1];
    for z in [0usize, 3, 4, 5, 6, 7, 13, 31, 32, 63] {
        let (lo, hi) = (zone_lo(z), zone_hi(z));
        points.extend([lo, hi, lo - 1, hi + 1, (hi + zone_lo(z + 1)) / 2]);
    }
    let mut preds = Vec::new();
    for &x in &points {
        for op in [Op::Gte, Op::Gt, Op::Lte, Op::Lt, Op::Eq, Op::Ne] {
            preds.push(Pred::Cmp(op, x));
        }
    }
    for z in [0usize, 4, 6, 30, 62] {
        preds.push(Pred::Between(zone_lo(z), zone_hi(z)));
        preds.push(Pred::Between(zone_hi(z) + 1, zone_lo(z + 1) - 1));
        preds.push(Pred::Between(zone_lo(z) + HOUR_US, zone_lo(z + 2) + HOUR_US));
        preds.push(Pred::In(vec![zone_lo(z), zone_hi(z + 1), zone_hi(z) + 7]));
    }
    preds
}

/// The UTC column whose stored values equal those of `col`.
fn utc_twin(col: &str) -> Option<&'static str> {
    match col {
        "t_ny" | "t_kol" => Some("t_utc"),
        "tn_ny" => Some("tn_utc"),
        "t_flat_ny" => Some("t_flat_utc"),
        "s.t" => Some("s.tu"),
        _ => None,
    }
}

struct Outcome {
    count: Option<i64>,
    pruned: u64,
    splits: u64,
    bytes: u64,
    error: Option<String>,
}

fn run(conn: &Connection, sql: &str) -> Outcome {
    let before = vortex_duckdb::_investigation::snapshot();
    let result = query_i64(conn, sql);
    let usage = vortex_duckdb::_investigation::snapshot().since(&before);
    match result {
        Ok(v) => Outcome {
            count: v.first().copied().flatten(),
            pruned: usage.splits_pruned,
            splits: usage.splits_attempted,
            bytes: usage.bytes_requested,
            error: None,
        },
        Err(e) => Outcome {
            count: None,
            pruned: 0,
            splits: 0,
            bytes: 0,
            error: Some(e.to_string().lines().next().unwrap_or_default().to_string()),
        },
    }
}

fn main() -> VortexResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("data dir"));
    if args.iter().any(|a| a == "--v2") {
        vortex_duckdb::set_scan_v2(true);
    }
    std::fs::create_dir_all(&dir)?;
    let values = generate();
    let path = dir.join("zones.vortex");
    write_zoned(&path, columns(&values)?)?;
    // The same rows split over four files, for file-level pruning.
    let quarter = values.len() / 4;
    for i in 0..4 {
        let part = &values[i * quarter..(i + 1) * quarter];
        write_zoned(&dir.join(format!("part{i}.vortex")), columns(part)?)?;
    }

    let zone_stats: Vec<(Option<i64>, Option<i64>)> = values
        .chunks(ZONE)
        .map(|zone| {
            let present = zone.iter().flatten();
            (present.clone().min().copied(), present.max().copied())
        })
        .collect();

    let (_db, conn) = connect(1)?;
    let file = format!("'{}'", path.display());
    let glob = format!("'{}/part*.vortex'", dir.display());
    let cols = [
        "t_utc", "t_ny", "t_kol", "tn_utc", "tn_ny", "t_flat_utc", "t_flat_ny", "s.tu", "s.t",
    ];

    println!(
        "source\tpredicate\tcolumn\texpected_count\tcount\texpected_pruned\tall_null_zones\tpruned\tsplits\tread_bytes\tverdict"
    );
    let all_null_zones = zone_stats.iter().filter(|(min, _)| min.is_none()).count();
    let mut problems = 0usize;
    for pred in predicates() {
        let expected = values.iter().flatten().filter(|v| pred.eval(**v)).count() as i64;
        let expected_pruned = zone_stats
            .iter()
            .filter(|(min, max)| pred.stats_rule_out(*min, *max))
            .count() as u64;
        for (source, from) in [("file", &file), ("glob", &glob)] {
            let mut usage_of = std::collections::HashMap::new();
            for col in cols {
                let sql = format!("SELECT count(*) FROM {from} WHERE {}", pred.sql(col));
                let o = run(&conn, &sql);
                // A scan with no splits was skipped by file statistics.
                let pruned = if o.splits == 0 { ZONES as u64 } else { o.pruned };
                let mut verdict = Vec::new();
                if let Some(e) = &o.error {
                    verdict.push(format!("ERROR {e}"));
                } else {
                    if o.count != Some(expected) {
                        verdict.push("WRONG_COUNT".to_string());
                    }
                    // Only zoned columns of the single file have one zone per split.
                    if source == "file" && !col.starts_with("t_flat") && pruned < expected_pruned {
                        verdict.push("UNDER_PRUNED".to_string());
                    }
                    usage_of.insert(col, (pruned, o.bytes));
                    if let Some(twin) = utc_twin(col)
                        && let Some(utc) = usage_of.get(twin)
                        && *utc != (pruned, o.bytes)
                    {
                        verdict.push(format!("USAGE_DIFFERS_FROM_{twin}{utc:?}"));
                    }
                }
                let verdict = if verdict.is_empty() {
                    "ok".to_string()
                } else {
                    problems += 1;
                    verdict.join(",")
                };
                println!(
                    "{source}\t{}\t{col}\t{expected}\t{}\t{expected_pruned}\t{all_null_zones}\t{pruned}\t{}\t{}\t{verdict}",
                    pred.sql("t"),
                    o.count.map_or("-".to_string(), |c| c.to_string()),
                    o.splits,
                    o.bytes
                );
            }
        }
    }

    // Top-N: a dynamic filter that tightens while the scan runs, single threaded.
    for (order, nulls) in [("ASC", "NULLS LAST"), ("DESC", "NULLS LAST")] {
        let mut present: Vec<(i64, i64)> = values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.map(|v| (v, i as i64)))
            .collect();
        present.sort_unstable();
        if order == "DESC" {
            present.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        }
        let expected: i64 = present.iter().take(5).map(|(_, id)| id).sum();
        for col in cols {
            let sql = format!(
                "SELECT sum(id) FROM (SELECT id FROM {file} ORDER BY {col} {order} {nulls}, id LIMIT 5)"
            );
            let o = run(&conn, &sql);
            let ok = o.error.is_none() && o.count == Some(expected);
            if !ok {
                problems += 1;
            }
            println!(
                "topn\t{order} {nulls}\t{col}\t{expected}\t{}\t-\t-\t{}\t{}\t{}\t{}",
                o.count.map_or("-".to_string(), |c| c.to_string()),
                o.pruned,
                o.splits,
                o.bytes,
                o.error.unwrap_or_else(|| if ok { "ok".into() } else { "WRONG".into() })
            );
        }
    }
    eprintln!("problems: {problems}");
    Ok(())
}
