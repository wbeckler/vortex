// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Randomized differential test of zoned timestamp filters for vortex-data/vortex#12827.
//!
//! Writes one Vortex file of zoned timestamp columns, copies it into a native DuckDB table, and
//! runs random queries over both: the Vortex scan receives pushed filters, the native table is the
//! oracle. Values cluster around DST transitions, cross the epoch, reach far years, and include
//! nulls and DuckDB's infinity sentinels. Predicates cover comparisons, BETWEEN, IN, NOT IN,
//! IS [NOT] DISTINCT FROM, null tests, comparisons between columns, struct fields, casts that
//! depend on the session time zone, and AND/OR/NOT of these; queries add aggregates, top-N, and
//! joins. Every query runs under several session time zones.
//!
//! Usage: `tz_diff <data-dir> [queries-per-zone] [seed] [threads] [--v2]`

#[path = "tz_common/mod.rs"]
mod tz_common;

use std::fmt::Write as _;

use tz_common::*;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::error::VortexResult;
use vortex::extension::datetime::TimeUnit;
use vortex::temporal::arrays::TemporalArray;
use vortex_duckdb::duckdb::Connection;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const ROWS: usize = 120_000;
const HOUR_US: i64 = 3_600_000_000;
/// DuckDB's infinity sentinels.
const INF: i64 = i64::MAX;
const NINF: i64 = -i64::MAX;

/// DST transitions in UTC microseconds: New York and London, spring and fall 2024, and Lord Howe
/// (a 30 minute shift).
const TRANSITIONS_US: [i64; 6] = [
    1_710_054_000_000_000, // 2024-03-10 07:00 UTC, New York spring forward
    1_730_613_600_000_000, // 2024-11-03 06:00 UTC, New York fall back
    1_711_846_800_000_000, // 2024-03-31 01:00 UTC, London spring forward
    1_729_990_800_000_000, // 2024-10-27 01:00 UTC, London fall back
    1_712_415_600_000_000, // 2024-04-06 15:00 UTC, Lord Howe fall back
    1_727_877_600_000_000, // 2024-10-02 14:00 UTC, near Lord Howe spring forward
];

/// A random instant in microseconds, from a mixture that stresses time zone handling.
fn instant_us(rng: &mut Rng) -> i64 {
    let pick = rng.below(100);
    let around = |rng: &mut Rng, center: i64, span: i64| {
        center - span + rng.below((2 * span + 1) as u64) as i64
    };
    match pick {
        0..=29 => {
            let t = TRANSITIONS_US[rng.below(TRANSITIONS_US.len() as u64) as usize];
            let v = around(rng, t, 3 * HOUR_US);
            if rng.chance(0.5) { v - v.rem_euclid(1_000_000) } else { v }
        }
        30..=49 => around(rng, -1_000_000 * 86_400 * 365 * 35, 1_000_000 * 86_400 * 365 * 35),
        50..=59 => around(rng, 0, DAY_US),
        60..=79 => around(rng, 1_640_995_200_000_000, 1_000_000 * 86_400 * 365 * 20),
        80..=86 => around(rng, 0, 1_000_000 * 86_400 * 365 * 4_000),
        87..=88 => {
            if rng.chance(0.5) {
                INF
            } else {
                NINF
            }
        }
        _ => {
            let days = around(rng, 19_000, 20_000);
            days * DAY_US
        }
    }
}

/// A random instant in nanoseconds, within the range of an i64 count of nanoseconds.
fn instant_ns(rng: &mut Rng) -> i64 {
    let us = loop {
        let v = instant_us(rng);
        if v.abs() < 9_000_000_000_000_000 / 1000 || v == INF || v == NINF {
            break v;
        }
    };
    match us {
        INF => INF,
        NINF => NINF,
        us => us * 1000 + rng.below(1000) as i64,
    }
}

fn with_nulls(rng: &mut Rng, values: Vec<i64>, p: f64) -> Vec<Option<i64>> {
    values
        .into_iter()
        .map(|v| (!rng.chance(p)).then_some(v))
        .collect()
}

fn timestamps(values: &[Option<i64>], unit: TimeUnit, tz: &str) -> ArrayRef {
    TemporalArray::new_timestamp(
        PrimitiveArray::from_option_iter(values.iter().copied()).into_array(),
        unit,
        Some(tz.into()),
    )
    .into_array()
}

/// The table's columns: name, unit, and values.
struct Data {
    columns: Vec<(&'static str, bool, Vec<Option<i64>>)>,
}

fn generate(seed: u64) -> Data {
    let mut rng = Rng(seed | 1);
    let a: Vec<i64> = (0..ROWS).map(|_| instant_us(&mut rng)).collect();
    let b: Vec<i64> = (0..ROWS).map(|_| instant_us(&mut rng)).collect();
    let c: Vec<i64> = (0..ROWS).map(|_| instant_us(&mut rng)).collect();
    // `t_ny` equals `t_utc` on half the rows, so comparisons between columns hit equality.
    let ny: Vec<i64> = (0..ROWS)
        .map(|i| if rng.chance(0.5) { a[i] } else { b[i] })
        .collect();
    let kol: Vec<i64> = (0..ROWS)
        .map(|i| if rng.chance(0.3) { a[i] } else { c[i] })
        .collect();
    let midnight: Vec<i64> = (0..ROWS)
        .map(|_| (19_700 + rng.below(1_000) as i64) * DAY_US)
        .collect();
    let ns: Vec<i64> = (0..ROWS).map(|_| instant_ns(&mut rng)).collect();
    let mut cols = vec![
        ("t_utc", false, with_nulls(&mut rng, a.clone(), 0.1)),
        ("t_ny", false, with_nulls(&mut rng, ny, 0.1)),
        ("t_lon", false, with_nulls(&mut rng, a, 0.1)),
        ("t_kol", false, with_nulls(&mut rng, kol, 0.1)),
        ("d_ny", false, with_nulls(&mut rng, midnight.clone(), 0.05)),
        ("d_utc", false, with_nulls(&mut rng, midnight, 0.05)),
        ("tn_ny", true, with_nulls(&mut rng, ns.clone(), 0.1)),
        ("tn_utc", true, with_nulls(&mut rng, ns, 0.1)),
    ];
    // Sort the first rows of d_ny so some zones have narrow ranges.
    let d = &mut cols[4].2;
    d[..ROWS / 2].sort();
    Data { columns: cols }
}

fn zone_of(col: &str) -> &'static str {
    if col.ends_with("_utc") || col == "s.u" {
        "UTC"
    } else if col.ends_with("_lon") {
        "Europe/London"
    } else if col.ends_with("_kol") {
        "Asia/Kolkata"
    } else {
        "America/New_York"
    }
}

fn write(data: &Data, path: &std::path::Path) -> VortexResult<()> {
    let mut columns: Vec<(&str, ArrayRef)> = vec![(
        "id",
        PrimitiveArray::from_iter(0..ROWS as i64).into_array(),
    )];
    for (name, ns, values) in &data.columns {
        let unit = if *ns {
            TimeUnit::Nanoseconds
        } else {
            TimeUnit::Microseconds
        };
        columns.push((name, timestamps(values, unit, zone_of(name))));
    }
    let t_ny = &data.columns[1].2;
    let t_utc = &data.columns[0].2;
    let s = StructArray::try_from_iter([
        ("t", timestamps(t_ny, TimeUnit::Microseconds, "America/New_York")),
        ("u", timestamps(t_utc, TimeUnit::Microseconds, "UTC")),
    ])?
    .into_array();
    columns.push(("s", s));
    let mut rng = Rng(99);
    columns.push((
        "v",
        PrimitiveArray::from_iter((0..ROWS).map(|_| rng.below(100) as i64)).into_array(),
    ));
    write_file(path, columns)
}

// ---------------------------------------------------------------------------------------------
// Literals
// ---------------------------------------------------------------------------------------------

fn tstz_ns(ns: i64) -> String {
    let us = ns.div_euclid(1000);
    let sub = ns.rem_euclid(1000);
    // `tstz_us` prints `TIMESTAMPTZ '<date> <time>.<6 digits>+00'`; append three digits.
    let lit = tstz_us(us);
    let inner = lit
        .trim_start_matches("TIMESTAMPTZ '")
        .trim_end_matches('\'')
        .replace("+00", &format!("{sub:03}+00"));
    format!("CAST('{inner}' AS TIMESTAMPTZ_NS)")
}

fn literal(ns: bool, v: i64) -> String {
    match (v, ns) {
        (INF, false) => "'infinity'::TIMESTAMPTZ".to_string(),
        (NINF, false) => "'-infinity'::TIMESTAMPTZ".to_string(),
        (INF, true) => "'infinity'::TIMESTAMPTZ_NS".to_string(),
        (NINF, true) => "'-infinity'::TIMESTAMPTZ_NS".to_string(),
        // DuckDB rejects BC dates in a literal with an offset; this form folds to a constant.
        (v, false) if v < -62_135_596_800_000_000 => {
            format!("timezone('UTC', make_timestamp({v}::BIGINT))")
        }
        (v, false) => tstz_us(v),
        (v, true) => tstz_ns(v),
    }
}

// ---------------------------------------------------------------------------------------------
// Random predicates
// ---------------------------------------------------------------------------------------------

struct Gen<'a> {
    rng: Rng,
    data: &'a Data,
}

const US_COLS: [&str; 8] = ["t_utc", "t_ny", "t_lon", "t_kol", "d_ny", "d_utc", "s.t", "s.u"];
const NS_COLS: [&str; 2] = ["tn_ny", "tn_utc"];

fn column_values<'a>(data: &'a Data, col: &str) -> &'a [Option<i64>] {
    let name = match col {
        "s.t" => "t_ny",
        "s.u" => "t_utc",
        c => c,
    };
    &data
        .columns
        .iter()
        .find(|(n, ..)| *n == name)
        .expect("column")
        .2
}

impl Gen<'_> {
    fn column(&mut self) -> (&'static str, bool) {
        if self.rng.chance(0.2) {
            (NS_COLS[self.rng.below(2) as usize], true)
        } else {
            (US_COLS[self.rng.below(US_COLS.len() as u64) as usize], false)
        }
    }

    fn value(&mut self, col: &str, ns: bool) -> i64 {
        let scale = if ns { 1000 } else { 1 };
        match self.rng.below(100) {
            0..=49 => {
                let values = column_values(self.data, col);
                loop {
                    if let Some(v) = values[self.rng.below(values.len() as u64) as usize] {
                        break v;
                    }
                }
            }
            50..=69 => {
                let t = TRANSITIONS_US[self.rng.below(TRANSITIONS_US.len() as u64) as usize];
                let offset = [-HOUR_US, -1, 0, 1, HOUR_US, 30 * 60_000_000][self.rng.below(6) as usize];
                (t + offset) * scale
            }
            70..=74 => [INF, NINF][self.rng.below(2) as usize],
            75..=79 => [0, -1, 1][self.rng.below(3) as usize],
            _ => {
                if ns {
                    instant_ns(&mut self.rng)
                } else {
                    instant_us(&mut self.rng)
                }
            }
        }
    }

    fn lit(&mut self, col: &str, ns: bool) -> String {
        let v = self.value(col, ns);
        literal(ns, v)
    }

    fn leaf(&mut self) -> String {
        let (col, ns) = self.column();
        let ops = ["=", "<>", "<", "<=", ">", ">="];
        match self.rng.below(100) {
            0..=39 => {
                let op = ops[self.rng.below(6) as usize];
                let lit = self.lit(col, ns);
                if self.rng.chance(0.2) {
                    format!("{lit} {op} {col}")
                } else {
                    format!("{col} {op} {lit}")
                }
            }
            40..=49 => {
                let (a, b) = (self.lit(col, ns), self.lit(col, ns));
                let not = if self.rng.chance(0.2) { "NOT " } else { "" };
                format!("{col} {not}BETWEEN {a} AND {b}")
            }
            50..=59 => {
                let n = 1 + self.rng.below(12);
                let lits: Vec<String> = (0..n).map(|_| self.lit(col, ns)).collect();
                let not = if self.rng.chance(0.25) { "NOT " } else { "" };
                format!("{col} {not}IN ({})", lits.join(", "))
            }
            60..=64 => {
                let lit = if self.rng.chance(0.2) {
                    "NULL".to_string()
                } else {
                    self.lit(col, ns)
                };
                let not = if self.rng.chance(0.5) { "NOT " } else { "" };
                format!("{col} IS {not}DISTINCT FROM {lit}")
            }
            65..=69 => {
                let not = if self.rng.chance(0.5) { "NOT " } else { "" };
                format!("{col} IS {not}NULL")
            }
            70..=84 => {
                // A comparison between two columns of the same precision.
                let other = if ns {
                    NS_COLS[self.rng.below(2) as usize]
                } else {
                    US_COLS[self.rng.below(US_COLS.len() as u64) as usize]
                };
                let op = ops[self.rng.below(6) as usize];
                format!("{col} {op} {other}")
            }
            85..=89 => {
                // Mixed precision needs an explicit cast, which DuckDB keeps above the scan.
                let op = ops[self.rng.below(6) as usize];
                // Only the midnight columns stay within the range of nanosecond counts.
                let us_col = ["d_ny", "d_utc"][self.rng.below(2) as usize];
                let ns_col = NS_COLS[self.rng.below(2) as usize];
                format!("CAST({us_col} AS TIMESTAMPTZ_NS) {op} {ns_col}")
            }
            90..=94 => {
                // Casts that depend on the session time zone.
                let v = self.value(col, ns);
                let lit = literal(ns, v);
                match self.rng.below(3) {
                    0 => format!("CAST({col} AS DATE) = CAST({lit} AS DATE)"),
                    1 => format!("CAST({col} AS TIMESTAMP) < CAST({lit} AS TIMESTAMP)"),
                    _ => format!("date_part('hour', {col}) = {}", self.rng.below(24)),
                }
            }
            _ => {
                // A naive timestamp literal, which DuckDB reads in the session time zone.
                let t = TRANSITIONS_US[self.rng.below(TRANSITIONS_US.len() as u64) as usize];
                let v = t - 3 * HOUR_US + self.rng.below(6 * HOUR_US as u64) as i64;
                let lit = tstz_us(v).replace("TIMESTAMPTZ", "TIMESTAMP").replace("+00", "");
                let op = ops[self.rng.below(6) as usize];
                format!("{col} {op} {lit}")
            }
        }
    }

    fn predicate(&mut self, depth: u32) -> String {
        if depth >= 2 || self.rng.chance(0.55) {
            return self.leaf();
        }
        match self.rng.below(10) {
            0..=4 => format!("({} AND {})", self.predicate(depth + 1), self.predicate(depth + 1)),
            5..=8 => format!("({} OR {})", self.predicate(depth + 1), self.predicate(depth + 1)),
            _ => format!("NOT ({})", self.predicate(depth + 1)),
        }
    }

    /// A query over `{src}` that returns one BIGINT.
    fn query(&mut self) -> String {
        let pred = self.predicate(0);
        match self.rng.below(100) {
            0..=59 => format!(
                "SELECT count(*)::BIGINT * 100000000000 + coalesce(sum(id), 0)::BIGINT FROM {{src}} WHERE {pred}"
            ),
            60..=69 => {
                let (col, ns) = self.column();
                let (f, ty) = if ns {
                    ("epoch_ns", "TIMESTAMPTZ_NS")
                } else {
                    ("epoch_us", "TIMESTAMPTZ")
                };
                let agg = if self.rng.chance(0.5) { "max" } else { "min" };
                format!(
                    "SELECT coalesce({f}({agg}({col})), -42) FROM {{src}} WHERE {pred} AND {col} > '-infinity'::{ty} AND {col} < 'infinity'::{ty}"
                )
            }
            70..=79 => format!("SELECT count(*)::BIGINT FROM {{src}} WHERE {pred}"),
            80..=89 => {
                let (col, _) = self.column();
                let dir = if self.rng.chance(0.5) { "ASC" } else { "DESC" };
                let n = 1 + self.rng.below(20);
                format!(
                    "SELECT coalesce(sum(id), 0)::BIGINT FROM (SELECT id FROM {{src}} WHERE {pred} ORDER BY {col} {dir} NULLS LAST, id LIMIT {n})"
                )
            }
            _ => {
                let col = US_COLS[self.rng.below(6) as usize];
                format!(
                    "SELECT count(*)::BIGINT * 100000000000 + coalesce(sum(f.id), 0)::BIGINT FROM {{src}} AS f JOIN keys AS k ON f.{col} = k.x WHERE {pred}"
                )
            }
        }
    }
}

fn run(conn: &Connection, sql: &str) -> Result<Vec<Option<i64>>, String> {
    query_i64(conn, sql).map_err(|e| e.to_string().lines().next().unwrap_or_default().to_string())
}

fn main() -> VortexResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("data dir"));
    let per_zone: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(500);
    let seed: u64 = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(1);
    let threads: usize = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(4);
    if args.iter().any(|a| a == "--v2") {
        vortex_duckdb::set_scan_v2(true);
    }
    std::fs::create_dir_all(&dir)?;
    let data = generate(seed);
    let path = dir.join(format!("diff_{seed}.vortex"));
    write(&data, &path)?;
    for col in ["t_ny", "d_ny", "tn_ny"] {
        let (tree, _) = describe_column(&path, col)?;
        eprintln!("# {col}: {}", tree.lines().map(str::trim).collect::<Vec<_>>().join(" / "));
    }

    let (_db, conn) = connect(threads)?;
    let file = format!("'{}'", path.display());
    conn.query(&format!("CREATE TABLE native AS SELECT * FROM {file}"))?;
    conn.query(&format!(
        "CREATE TABLE keys AS SELECT DISTINCT t_utc AS x FROM native USING SAMPLE 300 ROWS"
    ))?;

    let mut generator = Gen {
        rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
        data: &data,
    };
    let zones = ["UTC", "America/New_York", "Asia/Kolkata", "Australia/Lord_Howe"];
    let (mut total, mut both_err, mut mismatches, mut vortex_only_err) = (0, 0, 0, 0);
    let mut pushed = 0usize;
    let mut wrapped = 0usize;
    let mut errors = std::collections::BTreeMap::<String, usize>::new();
    let mut report = String::new();
    for zone in zones {
        if let Err(e) = conn.query(&format!("SET TimeZone = '{zone}'")) {
            eprintln!("cannot set TimeZone {zone}: {e}");
            continue;
        }
        for _ in 0..per_zone {
            let q = generator.query();
            let vortex_sql = q.replace("{src}", &file);
            let native_sql = q.replace("{src}", "native");
            vortex_duckdb::_investigation::take_filters();
            let got = run(&conn, &vortex_sql);
            let filters = vortex_duckdb::_investigation::take_filters().join(" | ");
            let want = run(&conn, &native_sql);
            total += 1;
            if !filters.is_empty() && filters != "true" {
                pushed += 1;
            }
            if filters.contains("convert_time_zone") {
                wrapped += 1;
            }
            match (&got, &want) {
                (Ok(g), Ok(w)) if g == w => {}
                (Err(_), Err(e)) => {
                    both_err += 1;
                    let key: String = e.chars().take(90).collect();
                    *errors.entry(key).or_default() += 1;
                }
                _ => {
                    if got.is_err() {
                        vortex_only_err += 1;
                    } else {
                        mismatches += 1;
                    }
                    writeln!(
                        report,
                        "zone={zone}\n  sql: {native_sql}\n  vortex: {got:?}\n  native: {want:?}\n  pushed: {filters}"
                    )
                    .ok();
                }
            }
        }
    }
    print!("{report}");
    for (e, n) in &errors {
        println!("  both failed {n}x: {e}");
    }
    println!(
        "seed={seed} queries={total} pushed={pushed} wrapped={wrapped} mismatches={mismatches} vortex_only_errors={vortex_only_err} both_errors={both_err}"
    );
    Ok(())
}
