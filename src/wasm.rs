//! WebAssembly entry points (wasm32-unknown-unknown, no JS toolchain). The JS wrapper in `wasm/`
//! instantiates the module once per check, hands over the module sources and the config, and reads
//! back one JSON result. Imports: `env.es_print(ptr, len)`, `env.es_now() -> f64` and, for a check with
//! a state store, `env.es_sql(query, query_len, args, args_len)`.
use crate::checker::{CheckOptions, NoEvents};
use crate::cli::{result_json, setup_error_json};
use crate::host::Host;
use crate::intern::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

#[link(wasm_import_module = "env")]
extern "C" {
    fn es_print(ptr: *const u8, len: usize);
    fn es_now() -> f64;
    /// Runs one statement on the storage object the caller of `check` handed in (`JsSql`).
    fn es_sql(query: *const u8, query_len: usize, args: *const u8, args_len: usize);
}

/// The state store's SQL run by JavaScript: `store.exec(query, ...bindings)` of the object given to
/// `check`, which is the interface of a Durable Object's `ctx.storage.sql`. An argument crosses as 9
/// bytes: a tag, then a number (tag 0: f64) or the address and length of a blob (tag 1) in
/// this module's memory. JavaScript hands every row of a result back with `es_sql_row` before `es_sql`
/// returns. An exception thrown by `exec` ends the check: it passes through to the caller of `check`.
struct JsSql;
thread_local! {
    static ROWS: RefCell<Vec<(i64, Vec<u8>)>> = const { RefCell::new(Vec::new()) };
}
impl crate::store::sql::Sql for JsSql {
    fn exec(&mut self, query: &'static str, args: &[crate::store::sql::Arg], row: &mut dyn FnMut(i64, &[u8])) -> Result<(), String> {
        use crate::store::sql::Arg;
        let mut a: Vec<u8> = Vec::with_capacity(9 * args.len());
        for x in args {
            match x {
                Arg::Int(i) => {
                    a.push(0);
                    a.extend_from_slice(&(*i as f64).to_le_bytes());
                }
                Arg::Blob(b) => {
                    a.push(1);
                    a.extend_from_slice(&(b.as_ptr() as u32).to_le_bytes());
                    a.extend_from_slice(&(b.len() as u32).to_le_bytes());
                }
            }
        }
        unsafe { es_sql(query.as_ptr(), query.len(), a.as_ptr(), a.len()) };
        for (first, data) in ROWS.with(|r| std::mem::take(&mut *r.borrow_mut())) {
            row(first, &data);
        }
        Ok(())
    }
}
/// One row of the result of the statement `es_sql` is running: an integer and a blob. The buffer must
/// come from `es_alloc` and is consumed.
#[no_mangle]
pub unsafe extern "C" fn es_sql_row(first: f64, ptr: *mut u8, len: usize) {
    let data = Vec::from_raw_parts(ptr, len, len.max(1));
    ROWS.with(|r| r.borrow_mut().push((first as i64, data)));
}

struct WasmHost;
impl Host for WasmHost {
    fn read_file(&self, path: &str) -> Result<Vec<u8>, String> {
        Err(format!("{} (file access is not available in WebAssembly)", path))
    }
    fn write_file(&self, path: &str, _: &[u8]) -> Result<(), String> {
        Err(format!("{} (file access is not available in WebAssembly)", path))
    }
    fn append_file(&self, path: &str, _: &[u8]) -> Result<(), String> {
        Err(format!("{} (file access is not available in WebAssembly)", path))
    }
    fn exists(&self, _: &str) -> bool {
        false
    }
    fn env(&self) -> Vec<(String, String)> {
        vec![]
    }
    fn exec(&self, _: &[String], _: Option<&[(String, String)]>) -> Result<(i32, String, String), String> {
        Err("process execution is not available in WebAssembly".into())
    }
    fn print(&self, s: &str) {
        // Print/PrintT lines arrive with a trailing newline; the callback receives the bare line
        let line = s.strip_suffix('\n').unwrap_or(s);
        unsafe { es_print(line.as_ptr(), line.len()) }
    }
    fn now_ms(&self) -> f64 {
        unsafe { es_now() }
    }
}

thread_local! {
    static MODULES: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn es_alloc(len: usize) -> *mut u8 {
    let mut v: Vec<u8> = Vec::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

unsafe fn take_str(ptr: *mut u8, len: usize) -> String {
    let v = Vec::from_raw_parts(ptr, len, len.max(1));
    String::from_utf8_lossy(&v).into_owned()
}

/// Registers the source of a module. Both buffers must come from `es_alloc` and are consumed.
#[no_mangle]
pub unsafe extern "C" fn es_add_module(name: *mut u8, name_len: usize, src: *mut u8, src_len: usize) {
    let (n, s) = (take_str(name, name_len), take_str(src, src_len));
    MODULES.with(|m| m.borrow_mut().insert(n, s));
}

/// Model-checks `root` with the given config text. `deadlock`: 1 = check (unless the config disables it),
/// 0 = do not check. `depth_limit`: bytes of the linear-memory stack evaluation may use (0 = default).
/// Returns a pointer to the JSON result; its length is `es_result_len()`.
#[no_mangle]
pub unsafe extern "C" fn es_check(root: *mut u8, root_len: usize, cfg: *mut u8, cfg_len: usize, deadlock: i32) -> *const u8 {
    let (root, cfg_text) = (take_str(root, root_len), take_str(cfg, cfg_len));
    // The shadow stack is 64 MiB (see .cargo/config.toml); stop cleanly before it is exhausted.
    crate::eval::set_stack_limit(56 << 20);
    let json = run(&root, &cfg_text, deadlock != 0, None, false);
    RESULT.with(|r| {
        *r.borrow_mut() = json.into_bytes();
        r.borrow().as_ptr()
    })
}

/// `es_check` with the states kept in the SQLite storage behind `env.es_sql` instead of memory.
#[no_mangle]
pub unsafe extern "C" fn es_check_stored(root: *mut u8, root_len: usize, cfg: *mut u8, cfg_len: usize, deadlock: i32) -> *const u8 {
    let (root, cfg_text) = (take_str(root, root_len), take_str(cfg, cfg_len));
    crate::eval::set_stack_limit(56 << 20);
    let json = run(&root, &cfg_text, deadlock != 0, None, true);
    RESULT.with(|r| {
        *r.borrow_mut() = json.into_bytes();
        r.borrow().as_ptr()
    })
}

/// Random simulation of `root` (TLC's `-simulate`) instead of exhaustive checking. `traces`: number of
/// behaviours to generate (0 or NaN: the default of 1000; a run in WebAssembly cannot be interrupted, so
/// it is always bounded). `depth`: maximal number of steps of a behaviour (negative: the default of
/// 100). `seed`, `aril`: integers selecting the random choices (NaN seed: taken from the clock; the
/// result reports it). Returns the JSON result like `es_check`.
#[no_mangle]
pub unsafe extern "C" fn es_simulate(root: *mut u8, root_len: usize, cfg: *mut u8, cfg_len: usize, deadlock: i32, traces: f64, depth: i32, seed: f64, aril: f64) -> *const u8 {
    use crate::simulate::{clock_seed, SimOptions, DEFAULT_DEPTH, DEFAULT_TRACES};
    let (root, cfg_text) = (take_str(root, root_len), take_str(cfg, cfg_len));
    crate::eval::set_stack_limit(56 << 20);
    let opts = SimOptions {
        num: Some(if traces >= 1.0 { traces as u64 } else { DEFAULT_TRACES }),
        depth: Some(if depth >= 0 { depth as u32 } else { DEFAULT_DEPTH }),
        seed: if seed.is_nan() { clock_seed(es_now()) } else { seed as i64 },
        aril: if aril.is_nan() { 0 } else { aril as i64 },
        check_deadlock: deadlock != 0,
        trace_file: None,
        trace_json: false,
    };
    let json = run(&root, &cfg_text, deadlock != 0, Some(opts), false);
    RESULT.with(|r| {
        *r.borrow_mut() = json.into_bytes();
        r.borrow().as_ptr()
    })
}

/// Translates the PlusCal algorithm in the text of a module (no file access). `opts`: the
/// translator's command-line options, one per line. Returns a pointer to a JSON object
/// `{"output": text or null, "messages": [...]}`; its length is `es_result_len()`.
#[no_mangle]
pub unsafe extern "C" fn es_pcal(src: *mut u8, src_len: usize, opts: *mut u8, opts_len: usize) -> *const u8 {
    let (source, opts) = (take_str(src, src_len), take_str(opts, opts_len));
    let options: Vec<String> = opts.split('\n').filter(|o| !o.is_empty()).map(|o| o.to_string()).collect();
    let (output, messages) = crate::pcal::trans::translate_text(&source, &options);
    let mut json = String::from("{\"output\":");
    match &output {
        Some(t) => json_string(t, &mut json),
        None => json.push_str("null"),
    }
    json.push_str(",\"messages\":[");
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json_string(m, &mut json);
    }
    json.push_str("]}");
    RESULT.with(|r| {
        *r.borrow_mut() = json.into_bytes();
        r.borrow().as_ptr()
    })
}

fn json_string(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}

#[no_mangle]
pub extern "C" fn es_result_len() -> usize {
    RESULT.with(|r| r.borrow().len())
}

fn setup(root: &str, cfg_text: &str) -> R<crate::model::Model> {
    let cfg = crate::cfg::parse_config(cfg_text)?;
    let resolve: crate::modules::SourceResolver = Box::new(|name: &str| {
        MODULES.with(|m| m.borrow().get(name).cloned()).or_else(|| crate::bundled::BUNDLED.iter().find(|(n, _)| *n == name).map(|(_, s)| s.to_string()))
    });
    crate::model::build_model(root, resolve, &cfg, Rc::new(WasmHost))
}

fn run(root: &str, cfg_text: &str, deadlock: bool, sim: Option<crate::simulate::SimOptions>, stored: bool) -> String {
    let model = match setup(root, cfg_text) {
        Ok(m) => m,
        Err(e) => return setup_error_json(&e).0,
    };
    if let Some(mut opts) = sim {
        opts.check_deadlock = deadlock && model.check_deadlock;
        let out = crate::simulate::simulate(&model, &opts, &mut crate::simulate::NoSimEvents);
        return crate::simulate::sim_json(&model, &out, &opts, true);
    }
    let store: Option<Box<dyn crate::store::StateStore>> = if stored { crate::store::sql::SqlStore::new(JsSql).ok().map(|s| Box::new(s) as _) } else { None };
    let (res, _checker) = crate::liveness::model_check(&model, CheckOptions { check_deadlock: deadlock && model.check_deadlock, record_graph: false, lncheck: Default::default(), par: None, store }, &mut NoEvents);
    result_json(&model, &res, true)
}

/// Trace conformance: is `trace` (JSON Lines or a JSON array of observations) a behaviour of `root`
/// with the given config text? `hidden`: unlogged steps allowed before each observation. `limit`:
/// maximum number of candidate states (0 = default). `flags`: 1 = stutter, 2 = report a matching
/// behaviour, 4 = ignore CONSTRAINTs. Returns a pointer to the JSON result; its length is `es_result_len()`.
#[no_mangle]
pub unsafe extern "C" fn es_conform(root: *mut u8, root_len: usize, cfg: *mut u8, cfg_len: usize, trace: *mut u8, trace_len: usize, hidden: u32, limit: u32, flags: u32) -> *const u8 {
    let (root, cfg_text, trace) = (take_str(root, root_len), take_str(cfg, cfg_len), take_str(trace, trace_len));
    crate::eval::set_stack_limit(56 << 20);
    let mut opts = crate::conform::ConformOptions { hidden, stutter: flags & 1 != 0, behavior: flags & 2 != 0, constraints: flags & 4 == 0, ..Default::default() };
    if limit > 0 {
        opts.limit = limit as usize;
    }
    let json = match setup(&root, &cfg_text) {
        Ok(model) => crate::conform::report_json(&model, &crate::conform::check_trace(&model, &trace, &opts)),
        Err(e) => setup_error_json(&e).0,
    };
    RESULT.with(|r| {
        *r.borrow_mut() = json.into_bytes();
        r.borrow().as_ptr()
    })
}
