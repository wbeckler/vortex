// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared helpers of the vortex-data/vortex#12827 investigation examples.

#![allow(dead_code)]

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::path::Path;
use std::sync::LazyLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use futures::StreamExt;
use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::StructArray;
use vortex::dtype::DType;
use vortex::editions::CORE_2026_08_3;
use vortex::editions::EditionSessionExt;
use vortex::error::VortexResult;
use vortex::expr::get_item;
use vortex::expr::root;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::current::CurrentThreadRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;
use vortex_duckdb::duckdb::Connection;
use vortex_duckdb::duckdb::Database;

// ---------------------------------------------------------------------------------------------
// Allocation counting
// ---------------------------------------------------------------------------------------------

pub struct CountingAlloc;

pub static ALLOCATED: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATED.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATED.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATED.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

// ---------------------------------------------------------------------------------------------
// CPU time
// ---------------------------------------------------------------------------------------------

#[repr(C)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i32,
}

#[repr(C)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    rest: [i64; 14],
}

unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

/// User plus system CPU seconds of this process.
pub fn cpu_seconds() -> f64 {
    let mut usage = std::mem::MaybeUninit::<Rusage>::zeroed();
    // SAFETY: RUSAGE_SELF = 0, and `usage` is a valid out pointer of the platform layout.
    unsafe {
        getrusage(0, usage.as_mut_ptr());
        let usage = usage.assume_init();
        let t = |tv: &Timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
        t(&usage.ru_utime) + t(&usage.ru_stime)
    }
}

// ---------------------------------------------------------------------------------------------
// Sessions, files and DuckDB
// ---------------------------------------------------------------------------------------------

pub static RUNTIME: LazyLock<CurrentThreadRuntime> = LazyLock::new(CurrentThreadRuntime::new);

/// A session configured as the DuckDB extension configures its own.
pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    session
        .enable_edition(CORE_2026_08_3)
        .expect("edition is registered");
    vortex_spatial::initialize(&session);
    session
});

pub fn write_file(path: &Path, columns: Vec<(&str, ArrayRef)>) -> VortexResult<()> {
    let array = StructArray::try_from_iter(columns)?.into_array();
    RUNTIME.block_on(async {
        let mut file = async_fs::File::create(path).await?;
        SESSION
            .write_options()
            .write(&mut file, array.to_array_stream())
            .await?;
        Ok(())
    })
}

/// The encoding tree of the first chunk of `column`, and the file's layout tree.
pub fn describe_column(path: &Path, column: &str) -> VortexResult<(String, String)> {
    let bytes = std::fs::read(path)?;
    let file = SESSION.open_options().open_buffer(bytes)?;
    let layout = file.footer().layout().display_tree().to_string();
    let dtype = file.dtype().clone();
    let projection = get_item(column, root()).bind(&dtype)?;
    let first = RUNTIME.block_on(async {
        let mut stream = file.scan()?.with_projection(projection).into_array_stream()?;
        stream.next().await.transpose()
    })?;
    let tree = first
        .map(|a| a.display_tree_encodings_only().to_string())
        .unwrap_or_default();
    Ok((tree, layout))
}

pub fn connect(threads: usize) -> VortexResult<(Database, Connection)> {
    let db = Database::open_in_memory()?;
    db.register_vortex_scan_replacement()?;
    vortex_duckdb::initialize(&db)?;
    let conn = db.connect()?;
    if threads > 0 {
        conn.query(&format!("SET threads = {threads}"))?;
    }
    Ok((db, conn))
}

/// Runs a query that returns one BIGINT column, returning its values (`None` for null).
pub fn query_i64(conn: &Connection, sql: &str) -> VortexResult<Vec<Option<i64>>> {
    let result = conn.query(sql)?;
    let mut values = Vec::new();
    for chunk in result {
        let len = usize::try_from(chunk.len()).expect("len");
        let vector = chunk.get_vector(0);
        let slice = vector.as_slice_with_len::<i64>(len);
        for (i, v) in slice.iter().enumerate() {
            values.push((!vector.row_is_null(i as u64)).then_some(*v));
        }
    }
    Ok(values)
}

// ---------------------------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------------------------

pub const DAY_US: i64 = 86_400_000_000;

/// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// A `TIMESTAMPTZ` literal of an instant in microseconds since the epoch.
pub fn tstz_us(us: i64) -> String {
    let days = us.div_euclid(DAY_US);
    let rem = us.rem_euclid(DAY_US);
    let (y, m, d) = civil_from_days(days);
    let (h, rem) = (rem / 3_600_000_000, rem % 3_600_000_000);
    let (mi, rem) = (rem / 60_000_000, rem % 60_000_000);
    let (s, frac) = (rem / 1_000_000, rem % 1_000_000);
    let year = if y <= 0 {
        format!("{:04}", 1 - y)
    } else {
        format!("{y:04}")
    };
    let era = if y <= 0 { " BC" } else { "" };
    format!("TIMESTAMPTZ '{year}-{m:02}-{d:02} {h:02}:{mi:02}:{s:02}.{frac:06}+00{era}'")
}

/// A deterministic xorshift generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn chance(&mut self, p: f64) -> bool {
        (self.next() as f64 / u64::MAX as f64) < p
    }
}

pub fn dtype_is_extension(dtype: &DType) -> bool {
    dtype.is_extension()
}
