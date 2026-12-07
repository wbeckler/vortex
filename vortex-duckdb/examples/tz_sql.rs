// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A probe for the vortex-data/vortex#12827 investigation: runs SQL statements from stdin, one
//! per line, and prints the first column of each result as BIGINT values, or the error.
//! Lines starting with `--` are echoed. The pushed filters of each statement are printed too.

#[path = "tz_common/mod.rs"]
mod tz_common;

use std::io::BufRead;

use tz_common::*;
use vortex::error::VortexResult;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() -> VortexResult<()> {
    if std::env::args().any(|a| a == "--v2") {
        vortex_duckdb::set_scan_v2(true);
    }
    let (_db, conn) = connect(0)?;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("--") {
            println!("{line}");
            continue;
        }
        vortex_duckdb::_investigation::take_filters();
        let before = vortex_duckdb::_investigation::snapshot();
        match conn.query(line) {
            Ok(result) => {
                let mut values = Vec::new();
                let is_bigint = result.column_count() > 0
                    && format!("{:?}", result.column_type(0).as_type_id()).ends_with("_BIGINT");
                if is_bigint {
                    for chunk in result {
                        let len = usize::try_from(chunk.len()).expect("len");
                        let vector = chunk.get_vector(0);
                        let slice = vector.as_slice_with_len::<i64>(len);
                        for (i, v) in slice.iter().enumerate() {
                            values.push((!vector.row_is_null(i as u64)).then_some(*v));
                        }
                    }
                    println!("{line}\n  => {values:?}");
                } else {
                    println!("{line}\n  => ok ({} rows, non-BIGINT)", result.row_count());
                }
            }
            Err(e) => println!("{line}\n  => ERROR: {e}"),
        }
        let usage = vortex_duckdb::_investigation::snapshot().since(&before);
        for filter in vortex_duckdb::_investigation::take_filters() {
            println!("  filter: {filter}");
        }
        if usage.splits_attempted > 0 || usage.segments_requested > 0 {
            println!(
                "  usage: splits={} pruned={} empty={} segments={} bytes={}",
                usage.splits_attempted,
                usage.splits_pruned,
                usage.splits_empty_after_predicate,
                usage.segments_requested,
                usage.bytes_requested
            );
        }
    }
    Ok(())
}
