//! Random simulation: TLC's `-simulate` mode. Instead of enumerating every reachable state it generates
//! random behaviours of bounded length and checks each of them, which is how models too large to
//! enumerate are explored.
//!
//! One behaviour is generated the way TLC's `SimulationWorker` does it: pick an initial state at random;
//! then repeatedly pick an action at random, compute all its successors, check every one of them
//! (invariants, action properties), drop those outside the state and action constraints, and move to one
//! of the remaining ones at random. An action without admissible successors is replaced by the next one
//! (in a random stride) until every action has been tried; if none has one the behaviour ends there. A
//! behaviour that ends without an error is checked against the temporal properties.
//!
//! One deliberate difference: TLC's simulator reports "Deadlock reached" whenever no action has an
//! admissible successor, also when successors exist and the CONSTRAINTs merely exclude them, which
//! makes it report deadlocks on models that exhaustive checking passes. Here a deadlock is a state
//! without any successor, as in exhaustive checking; a behaviour that runs into the constraints just ends.
//!
//! The random choices come from a small seeded generator (no operating-system randomness, so the
//! WebAssembly build behaves the same): a run is reproduced by passing the seed it printed. The numbers
//! differ from Java TLC's, whose generator is not reproduced.
use crate::ast::{Res, E};
use crate::checker::*;
use crate::cli::{report, result_json_with, state_text, Reporter};
use crate::conform::{to_json, Json};
use crate::eval::*;
use crate::intern::*;
use crate::liveness::{check_postconditions, PreparedLiveness};
use crate::model::*;
use crate::modules::{def_level, Sym};
use crate::value::*;
use std::cell::RefCell;
use std::collections::HashMap;

/// The number of behaviours generated when no bound is given and the caller cannot be interrupted
/// (`-json`, the WebAssembly API). The plain command line runs until an error is found, as TLC does.
pub const DEFAULT_TRACES: u64 = 1000;
/// TLC's default for `-depth`.
pub const DEFAULT_DEPTH: u32 = 100;

#[derive(Clone)]
pub struct SimOptions {
    /// Number of behaviours to generate; `None`: until an error is found.
    pub num: Option<u64>,
    /// Maximal number of steps of a behaviour; `None`: unbounded (`-depth -1`).
    pub depth: Option<u32>,
    pub seed: i64,
    pub aril: i64,
    pub check_deadlock: bool,
    /// `file=PREFIX`: every behaviour is written to `PREFIX_0_<n>` as a TLA+ module.
    pub trace_file: Option<String>,
    /// `format=json`: write traces as JSON (`PREFIX_0_<n>.json`) with action parameters.
    pub trace_json: bool,
}

/// splitmix64: small, seedable and identical on every target.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: i64, aril: i64) -> Rng {
        let mut r = Rng((seed as u64) ^ (aril as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(29));
        r.next();
        r
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A number in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
}

/// A seed for a run that was not given one: derived from the clock, and small enough to survive a
/// round trip through a JSON number.
pub fn clock_seed(now_ms: f64) -> i64 {
    let mut r = Rng::new(now_ms.to_bits() as i64, 0);
    (r.next() >> 11) as i64
}

#[derive(Clone, Default)]
pub struct SimStats {
    /// States generated: the initial states plus every successor computed.
    pub generated: u64,
    /// Behaviours started.
    pub traces: u64,
    /// Running mean of the behaviour lengths and sum of squared differences (Welford's algorithm in
    /// integer arithmetic, as in TLC).
    pub mean: i64,
    pub m2: i64,
    /// Number of states of the longest behaviour.
    pub longest: u32,
}
impl SimStats {
    fn record(&mut self, len: i64) {
        let delta = len - self.mean;
        self.mean += delta / (self.traces.max(1) as i64);
        self.m2 += delta * (len - self.mean);
    }
    pub fn variance(&self) -> i64 {
        (self.m2 as f64 / (self.traces as f64 + 1.0) + 0.5).floor() as i64
    }
    pub fn sd(&self) -> i64 {
        ((self.m2 as f64 / (self.traces as f64 + 1.0)).sqrt() + 0.5).floor() as i64
    }
}

pub trait SimEvents {
    fn branches(&mut self, _n: usize) {}
    fn init_computed(&mut self, _generated: u64) {}
    fn init_done(&mut self, _usable: u64) {}
    fn progress(&mut self, _stats: &SimStats) {}
}
pub struct NoSimEvents;
impl SimEvents for NoSimEvents {}

pub struct SimOutcome {
    pub result: CheckResult,
    pub stats: SimStats,
    /// Whether TLC prints the simulation statistics after this result, ...
    pub summary: bool,
    /// ... and the closing progress line.
    pub final_progress: bool,
}

/// The label TLC's simulator prints for the first state of a trace: the initial predicate by name
/// with the location of its definition body.
pub fn init_label(model: &Model) -> String {
    let p = match model.inits.last() {
        Some(p) => p,
        None => return "<Initial predicate>".to_string(),
    };
    let root = &model.root_name;
    let mut at = (p.e.loc, p.e.module_str().unwrap_or_else(|| root.clone()));
    if let E::App { name: n, args, r, .. } = &p.e.e {
        if let (true, Res::Def(d)) = (args.is_empty() && n.to_string() == p.name, r.get()) {
            at = body_loc(Sym::Def(d));
        }
    }
    // an initial predicate written inside the specification formula has no name of its own
    let named = matches!(model.root.syms.get(name(&p.name)), Some(Sym::Def(d)) if def_level(d) <= 1);
    format!("<{} {}>", if named { p.name.as_str() } else { "Initial predicate" }, loc_str(&at.0, &at.1))
}

struct Sim<'a, 'o> {
    model: &'a Model,
    ck: Checker<'a>,
    ev: &'static Evaluator,
    opts: &'o SimOptions,
    rng: Rng,
    stats: SimStats,
    nvars: usize,
    /// the successor an action left incompletely specified (shown as the last state of the trace)
    partial: RefCell<Option<StateRef>>,
    live: Option<PreparedLiveness>,
}

/// Strides for trying the other actions when the chosen one has no successor.
const PRIMES: [usize; 24] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89];

fn same_state(a: &StateRef, b: &StateRef, n: usize) -> bool {
    (0..n).all(|i| !a.is_undef(i) && !b.is_undef(i) && matches!(val_eq(&a.get(i), &b.get(i)), Ok(true)))
}

impl<'a, 'o> Sim<'a, 'o> {
    fn result(&self, status: &'static str) -> CheckResult {
        self.fix(self.ck.result(status))
    }
    /// A result of the checker with the counters of this run.
    fn fix(&self, mut r: CheckResult) -> CheckResult {
        r.generated = self.stats.generated;
        r.distinct = 0;
        r.queue = 0;
        r.depth = self.stats.longest;
        r.init_generated = 0;
        r.init_distinct = 0;
        r.print_summary = false;
        r.outdegree = None;
        r
    }
    fn error(&self, message: String, trace: Option<Vec<TraceStep>>) -> CheckResult {
        self.fix(self.ck.error(message, trace))
    }
    fn outcome(&self, mut result: CheckResult, summary: bool, final_progress: bool) -> SimOutcome {
        let mut stats = self.stats.clone();
        // the behaviour that ends in the error counts towards the longest one
        stats.longest = stats.longest.max(result.trace.as_ref().map_or(0, |t| t.len().min(u32::MAX as usize) as u32));
        result.depth = stats.longest;
        SimOutcome { result, stats, summary, final_progress }
    }

    /// The behaviour as TLC reports it: finite stuttering (a step that changes nothing) is left out.
    fn compress(&self, trace: &[TraceStep], last: Option<(&StateRef, usize)>) -> Vec<TraceStep> {
        let mut out: Vec<TraceStep> = Vec::with_capacity(trace.len() + 1);
        let extra = last.map(|(s, a)| TraceStep { state: s.clone(), action: Some(a), id: 0 });
        for t in trace.iter().chain(extra.iter()) {
            if let Some(prev) = out.last() {
                if same_state(&prev.state, &t.state, self.nvars) {
                    continue;
                }
            }
            out.push(TraceStep { state: t.state.clone(), action: t.action, id: out.len() as i64 });
        }
        out
    }

    /// The successors of `s` by one action, in enumeration order.
    /// `defers`: for a successor that `TLCDefer` was evaluated for, its index in `out` and the expression.
    fn action_successors(&self, s: &StateRef, ai: usize, out: &mut Vec<StateRef>, defers: &mut Vec<(usize, Value)>, out_params: &mut Vec<Vec<(String, Value)>>) -> R<()> {
        let ev = self.ev;
        let n = self.nvars;
        let actions = &self.model.actions;
        let a = &actions[ai];
        let nxt = StateData::blank(n);
        let nxt = &nxt;
        ev.set_state(s, Some(nxt));
        ev.init_mode.set(false);
        ev.prime_depth.set(0);
        ev.call_depth.set(0);
        ev.n_assigned.set(0);
        ev.deferred.take();
        let record = self.opts.trace_json;
        let static_binds = if record { ev.collect_ctx_bindings(&a.ctx, &None) } else { vec![] };
        ev.quant_bindings.borrow_mut().clear();
        ev.record_bindings.set(record);
        let r = ev.enumerate(a.e, &a.ctx, &mut || {
            for k in 0..n {
                if nxt.is_undef(k) {
                    let missing = self.ck.missing(nxt);
                    *self.partial.borrow_mut() = Some(StateData::new(nxt.snapshot(n)));
                    let which = if actions.len() == 1 { "the next-state action".to_string() } else { format!("action {} of the next-state relation", a.name) };
                    return Err(Box::new(Fail::Check {
                        status: "incomplete",
                        message: format!(
                            "Successor state is not completely specified by {}. The following variable{} not defined: {}.",
                            which,
                            if missing.len() > 1 { "s are" } else { " is" },
                            missing.join(", ")
                        ),
                    }));
                }
            }
            out.push(StateData::new(nxt.snapshot(n)));
            if record {
                let mut params: Vec<(String, Value)> = Vec::with_capacity(static_binds.len() + ev.quant_bindings.borrow().len());
                let mut push_param = |key: String, val: Value| {
                    if let Some(slot) = params.iter_mut().find(|(k, _)| k == &key) {
                        slot.1 = val;
                    } else {
                        params.push((key, val));
                    }
                };
                for (nm, val) in &static_binds {
                    push_param(name_str(*nm).to_string(), val.clone());
                }
                for (nm, val) in ev.quant_bindings.borrow().iter() {
                    push_param(name_str(*nm).to_string(), val.clone());
                }
                out_params.push(params);
            }
            // (the next successor of the same enumeration has none unless TLCDefer is evaluated again)
            if let Some(d) = ev.deferred.take() {
                defers.push((out.len() - 1, d));
            }
            Ok(())
        });
        ev.record_bindings.set(false);
        ev.quant_bindings.borrow_mut().clear();
        r
    }

    /// One step from the last state of `trace`: the chosen successor and its action, `None` when no
    /// action has an admissible successor and deadlock is not an error, or the error to report.
    fn step(&mut self, trace: &[TraceStep], succs: &mut Vec<StateRef>, keep: &mut Vec<StateRef>) -> Result<Option<(StateRef, usize, Vec<(String, Value)>)>, SimOutcome> {
        let m = self.model;
        let ev = self.ev;
        let s = trace[trace.len() - 1].state.clone();
        let lvl = trace.len() as i64;
        let n = m.actions.len();
        let mut index = self.rng.below(n);
        // a prime that does not divide the number of actions visits every action
        let mut pi = self.rng.below(PRIMES.len());
        let mut stride = 1;
        for _ in 0..PRIMES.len() {
            if n % PRIMES[pi] != 0 {
                stride = PRIMES[pi];
                break;
            }
            pi = (pi + 1) % PRIMES.len();
        }
        let mut has_successor = false;
        for _ in 0..n {
            succs.clear();
            keep.clear();
            let mut succ_params: Vec<Vec<(String, Value)>> = vec![];
            let mut keep_params: Vec<Vec<(String, Value)>> = vec![];
            // The expression deferred (`TLCDefer`) for each kept successor, and whether it was deferred by
            // a predicate on the successor alone: TLC runs the last one, for the successor it chooses.
            let mut defers: Vec<(usize, Value)> = vec![];
            let mut kept_defer: Vec<Option<(Value, bool)>> = vec![];
            ev.stats.level.set(lvl);
            self.partial.borrow_mut().take();
            if let Err(e) = self.action_successors(&s, index, succs, &mut defers, &mut succ_params) {
                self.stats.generated += ev.extra_generated.replace(0);
                return Err(match *e {
                    Fail::Check { status, message } => {
                        let mut r = self.result(status);
                        r.message = Some(message);
                        let partial = self.partial.borrow_mut().take();
                        r.trace = Some(self.compress(trace, partial.as_ref().map(|p| (p, index))));
                        self.outcome(r, true, true)
                    }
                    // TLC reports an exception thrown by the next-state relation without the statistics
                    ref other => self.outcome(self.error(self.ck.describe_err(other, true), Some(self.compress(trace, None))), false, true),
                });
            }
            self.stats.generated += ev.extra_generated.replace(0);
            has_successor |= !succs.is_empty();
            ev.deferred.take();
            for (ti, t) in succs.iter().enumerate() {
                let mut defer: Option<(Value, bool)> = defers.iter().find(|d| d.0 == ti).map(|d| (d.1.clone(), false));
                let deferred_by = |on_state: bool, defer: &mut Option<(Value, bool)>| {
                    if let Some(d) = ev.deferred.take() {
                        *defer = Some((d, on_state));
                    }
                };
                self.stats.generated += 1;
                ev.stats.generated.set(self.stats.generated as i64);
                let with = |sim: &Sim| Some(sim.compress(trace, Some((t, index))));
                ev.stats.level.set(lvl + 1);
                for inv in &m.invariants {
                    match self.ck.eval_pred(inv, t, None) {
                        Err(e) => {
                            let mut r = self.error(format!("Evaluating invariant {} failed.\n{}", inv.name, self.ck.describe_err(&e, false)), with(self));
                            r.code = Some(2111);
                            return Err(self.outcome(r, true, true));
                        }
                        Ok(false) => {
                            let mut r = self.result("invariant");
                            r.name = Some(inv.name.clone());
                            r.trace = with(self);
                            return Err(self.outcome(r, true, true));
                        }
                        Ok(true) => {}
                    }
                }
                deferred_by(true, &mut defer);
                ev.stats.level.set(lvl);
                for p in &m.implied_actions {
                    match self.ck.eval_pred(p, &s, Some(t)) {
                        Err(e) => {
                            let mut r = self.error(format!("Evaluating action property {} failed.\n{}", p.name, self.ck.describe_err(&e, false)), with(self));
                            r.code = Some(2113);
                            return Err(self.outcome(r, true, true));
                        }
                        Ok(false) => {
                            let mut r = self.result("action-property");
                            r.name = Some(p.name.clone());
                            r.trace = with(self);
                            return Err(self.outcome(r, true, true));
                        }
                        Ok(true) => {}
                    }
                }
                deferred_by(false, &mut defer);
                let admissible: R<bool> = (|| {
                    ev.stats.level.set(lvl + 1);
                    for c in &m.constraints {
                        if !self.ck.eval_pred(c, t, None)? {
                            return Ok(false);
                        }
                    }
                    deferred_by(true, &mut defer);
                    ev.stats.level.set(lvl);
                    for c in &m.action_constraints {
                        if !self.ck.eval_pred(c, &s, Some(t))? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                })();
                deferred_by(false, &mut defer);
                match admissible {
                    Err(e) => return Err(self.outcome(self.error(self.ck.describe_err(&e, true), with(self)), false, true)),
                    Ok(true) => {
                        keep.push(t.clone());
                        kept_defer.push(defer);
                        if self.opts.trace_json {
                            keep_params.push(succ_params[ti].clone());
                        }
                    }
                    Ok(false) => {}
                }
            }
            if !keep.is_empty() {
                let k = self.rng.below(keep.len());
                let t = keep[k].clone();
                let params = if self.opts.trace_json { std::mem::take(&mut keep_params[k]) } else { vec![] };
                if let Some((d, on_state)) = kept_defer[k].take() {
                    if on_state {
                        ev.set_state(&t, None);
                    } else {
                        ev.set_state(&s, Some(&t));
                    }
                    ev.stats.level.set(if on_state { lvl + 1 } else { lvl });
                    ev.init_mode.set(false);
                    ev.prime_depth.set(0);
                    ev.call_depth.set(0);
                    ev.n_assigned.set(0);
                    if let Err(e) = ev.unthunk(&d) {
                        return Err(self.outcome(self.error(self.ck.describe_err(&e, true), Some(self.compress(trace, Some((&t, index))))), false, true));
                    }
                }
                return Ok(Some((t, index, params)));
            }
            index = (index + stride) % n;
        }
        if self.opts.check_deadlock && !has_successor {
            let mut r = self.result("deadlock");
            r.trace = Some(self.compress(trace, None));
            return Err(self.outcome(r, true, true));
        }
        Ok(None)
    }

    /// Checks the temporal properties on one behaviour: on the graph of its states, with the steps it
    /// took and stuttering at every state, exactly as TLC does for a simulated behaviour.
    fn check_liveness(&mut self, trace: &[TraceStep]) -> Option<CheckResult> {
        self.live.as_ref()?;
        let tr = self.compress(trace, None);
        let n = self.nvars;
        self.ck.states.clear();
        self.ck.succ.clear();
        self.ck.succ_act.clear();
        self.ck.inits.clear();
        let mut index: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut ids: Vec<u32> = Vec::with_capacity(tr.len());
        for t in &tr {
            let mut h = Hasher::new();
            let hashed: R<()> = t.state.with(|vals| {
                for v in &vals[..n] {
                    h.value(v)?;
                }
                Ok(())
            });
            if let Err(e) = hashed {
                let msg = self.ck.describe_err(&e, true);
                return Some(self.error(msg, None));
            }
            let bucket = index.entry(h.finish()).or_default();
            let id = match bucket.iter().find(|&&i| same_state(&self.ck.states[i as usize], &t.state, n)) {
                Some(&i) => i,
                None => {
                    let i = self.ck.states.len() as u32;
                    self.ck.states.push(t.state.clone());
                    self.ck.succ.push(vec![]);
                    self.ck.succ_act.push(vec![]);
                    bucket.push(i);
                    i
                }
            };
            ids.push(id);
        }
        self.ck.inits.push(ids[0]);
        for i in 1..tr.len() {
            let (a, b) = (ids[i - 1] as usize, ids[i]);
            if !self.ck.succ[a].contains(&b) {
                self.ck.succ[a].push(b);
                self.ck.succ_act[a].push(tr[i].action.unwrap_or(0) as u32);
            }
        }
        let live = self.live.as_mut().unwrap();
        match live.check(self.model, &self.ck) {
            Ok(None) => None,
            Ok(Some(r)) => Some(self.fix(r)),
            Err(e) => Some(self.error(self.ck.describe_err(&e, true), None)),
        }
    }

    /// Replays the trace of a result with the exhaustive checker's functions: the first state must be
    /// one of its initial states and every step (the step back to the start of a liveness loop
    /// included) one of the successors it computes, by the action the trace names.
    fn replay(&self, r: &CheckResult) -> Result<(), String> {
        let tr = match &r.trace {
            Some(t) if !t.is_empty() => t,
            _ => return Ok(()),
        };
        let n = self.nvars;
        let describe = |e: Box<Fail>| self.ck.describe_err(&e, true);
        let inits = self.ck.init_states().map_err(|r| r.message.unwrap_or_default())?;
        if !inits.iter().any(|s| same_state(s, &tr[0].state, n)) {
            return Err("state 1 is not an initial state".into());
        }
        let (mut succs, mut acts) = (vec![], vec![]);
        let mut steps: Vec<(usize, usize, Option<usize>)> = (1..tr.len()).map(|i| (i - 1, i, tr[i].action)).collect();
        if let Some(l) = r.loop_to {
            if l >= 0 {
                steps.push((tr.len() - 1, l as usize, r.loop_action));
            }
        }
        for (i, j, action) in steps {
            let (s, t) = (&tr[i].state, &tr[j].state);
            if (0..n).any(|k| t.is_undef(k)) {
                continue; // the incompletely specified successor that the error is about
            }
            succs.clear();
            acts.clear();
            self.ck.successors(s, &mut succs, &mut acts).map_err(describe)?;
            if !succs.iter().zip(acts.iter()).any(|(u, a)| same_state(u, t, n) && Some(*a as usize) == action) {
                return Err(format!("state {} is not a successor of state {} by the action named", j + 1, i + 1));
            }
        }
        Ok(())
    }

    /// `file=PREFIX`: the behaviour as a TLA+ module, in TLC's layout.
    fn write_trace(&self, prefix: &str, number: u64, trace: &[TraceStep], first: &str) -> Result<(), String> {
        let file = format!("{}_0_{}", prefix, number);
        let mut out = format!("---------------- MODULE {} -----------------\n", file);
        for (i, t) in self.compress(trace, None).iter().enumerate() {
            let label = match t.action {
                Some(a) if i > 0 => crate::cli::action_label(Some(&self.model.actions[a])),
                _ => first.to_string(),
            };
            out += &format!("\\* {}\nSTATE_{} == \n{}\n\n", label, i + 1, state_text(self.model, &t.state));
        }
        out += "=================================================\n";
        let host = self.ev.host.borrow().clone();
        host.write_file(&file, out.as_bytes())
    }

    fn state_json(&self, state: &StateRef) -> Json {
        Json::Obj((0..self.nvars).map(|k| (self.model.vars[k].name.to_string(), to_json(&state.get(k)))).collect())
    }

    /// `file=PREFIX,format=json`: the behaviour as a JSON file with action parameters and before/after states.
    fn write_trace_json(&self, prefix: &str, number: u64, trace: &[TraceStep], step_params: &[Vec<(String, Value)>]) -> Result<(), String> {
        let file = format!("{}_0_{}.json", prefix, number);
        let initial = self.state_json(&trace[0].state);
        let mut steps = vec![];
        let mut prev = &trace[0].state;
        for (i, t) in trace.iter().enumerate().skip(1) {
            if same_state(prev, &t.state, self.nvars) {
                continue;
            }
            let action = t.action.map(|a| self.model.actions[a].name.clone()).unwrap_or_default();
            let params = Json::Obj(step_params[i].iter().map(|(k, v)| (k.clone(), to_json(v))).collect());
            steps.push(Json::Obj(vec![
                ("action".to_string(), Json::Str(action)),
                ("params".to_string(), params),
                ("before".to_string(), self.state_json(prev)),
                ("after".to_string(), self.state_json(&t.state)),
            ]));
            prev = &t.state;
        }
        let doc = Json::Obj(vec![
            ("seed".to_string(), Json::Int(self.opts.seed)),
            ("trace".to_string(), Json::Int(number as i64)),
            ("initial".to_string(), initial),
            ("steps".to_string(), Json::Arr(steps)),
        ]);
        let host = self.ev.host.borrow().clone();
        host.write_file(&file, format!("{}\n", doc.text()).as_bytes())
    }
}

/// Generates random behaviours of `model` and checks them.
pub fn simulate(model: &Model, opts: &SimOptions, events: &mut dyn SimEvents) -> SimOutcome {
    let ev = model.ev;
    let ck = Checker::new(model, CheckOptions { check_deadlock: opts.check_deadlock, record_graph: true, lncheck: crate::checker::LnCheck::Final, par: None, store: None });
    let mut rng = Rng::new(opts.seed, opts.aril);
    // RandomElement and the Randomization module follow the seed too
    ev.rng.set(rng.next() | 1);
    ev.stats.sim.set(Some((opts.depth.map_or(-1, |d| d as i64), opts.num.map_or(-1, |n| n.min(i64::MAX as u64) as i64), opts.seed, opts.aril)));
    ev.stats.traces.set(0);
    let mut sim = Sim { model, ck, ev, opts, rng, stats: SimStats::default(), nvars: model.vars.len(), partial: RefCell::new(None), live: None };
    let mut out = run(&mut sim, events);
    // Self-check for the test suite (EVERYSTATE_SIM_REPLAY=1): a reported trace must be a behaviour
    // according to the functions the exhaustive checker explores the state space with.
    let host = ev.host.borrow().clone();
    if host.env().iter().any(|(k, v)| k == "EVERYSTATE_SIM_REPLAY" && v == "1") {
        if let Err(why) = sim.replay(&out.result) {
            out.result = sim.error(format!("Internal error: the trace reported by the simulation is not a behavior of the specification ({}).", why), out.result.trace.take());
            out.result.status = "replay-failed";
        }
    }
    out
}

fn run(sim: &mut Sim, events: &mut dyn SimEvents) -> SimOutcome {
    let (model, opts, ev) = (sim.model, sim.opts, sim.ev);
    match PreparedLiveness::new(model, &sim.ck) {
        Err(r) => return sim.outcome(sim.fix(r), false, false),
        Ok(l) => sim.live = l,
    }
    if let Some(l) = &sim.live {
        events.branches(l.branches);
    }
    if let Some(r) = sim.ck.check_assumptions() {
        return sim.outcome(sim.fix(r), false, false);
    }
    if model.inits.is_empty() {
        // a specification without behaviours: only the assumptions are checked
        return sim.outcome(sim.result("ok"), true, false);
    }

    // ---- initial states ----
    let inits = match sim.ck.init_states() {
        Ok(v) => v,
        Err(r) => return sim.outcome(sim.fix(r), true, false),
    };
    sim.stats.generated = inits.len() as u64;
    sim.stats.longest = inits.len().min(1) as u32;
    ev.stats.generated.set(inits.len() as i64);
    ev.stats.level.set(1);
    events.init_computed(sim.stats.generated);
    let mut start: Vec<StateRef> = vec![];
    for s in inits {
        let one = |id: i64| Some(vec![TraceStep { state: s.clone(), action: None, id }]);
        for inv in &model.invariants {
            match sim.ck.eval_pred(inv, &s, None) {
                Err(e) => {
                    let mut r = sim.error(format!("Evaluating invariant {} failed.\n{}", inv.name, sim.ck.describe_err(&e, true)), one(0));
                    r.code = Some(2111);
                    return sim.outcome(r, true, false);
                }
                Ok(false) => {
                    let mut r = sim.result("invariant-init");
                    r.name = Some(inv.name.clone());
                    r.trace = one(0);
                    return sim.outcome(r, false, false);
                }
                Ok(true) => {}
            }
        }
        // TLC's simulator does not check state predicates given as PROPERTY; they are checked here so
        // that no property of the configuration is silently skipped
        for p in &model.implied_inits {
            match sim.ck.eval_pred(p, &s, None) {
                Err(e) => return sim.outcome(sim.error(format!("Evaluating property {} failed.\n{}", p.name, sim.ck.describe_err(&e, true)), one(-1)), true, false),
                Ok(false) => {
                    let mut r = sim.result("implied-init");
                    r.name = Some(p.name.clone());
                    r.trace = one(0);
                    return sim.outcome(r, false, false);
                }
                Ok(true) => {}
            }
        }
        let in_model: R<bool> = (|| {
            for c in &model.constraints {
                if !sim.ck.eval_pred(c, &s, None)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        match in_model {
            Err(e) => return sim.outcome(sim.error(sim.ck.describe_err(&e, true), one(-1)), true, false),
            Ok(true) => start.push(s),
            Ok(false) => {}
        }
    }
    if sim.stats.generated == 0 || start.is_empty() {
        let mut r = if sim.stats.generated == 0 {
            sim.error("There is no state satisfying the initial state predicate.".into(), None)
        } else {
            sim.error("There is no state satisfying the initial state predicate and the state-constraint(s).".into(), None)
        };
        r.code = Some(if sim.stats.generated == 0 { 2118 } else { 2256 });
        return sim.outcome(r, false, false);
    }
    events.init_done(start.len() as u64);
    if model.actions.is_empty() {
        let mut r = sim.error("No next state actions defined to generate successor states from.".into(), None);
        r.code = Some(2115);
        return sim.outcome(r, false, false);
    }

    // ---- behaviours ----
    let first = init_label(model);
    let mut last_progress = ev.host.borrow().now_ms();
    let mut trace: Vec<TraceStep> = vec![];
    let mut step_params: Vec<Vec<(String, Value)>> = vec![];
    let (mut succs, mut keep): (Vec<StateRef>, Vec<StateRef>) = (vec![], vec![]);
    let limit = opts.num.map(|n| n.max(1));
    while limit.map_or(true, |n| sim.stats.traces < n) && !ev.stats.stop_requested.get() {
        sim.stats.traces += 1;
        ev.stats.traces.set(sim.stats.traces as i64);
        trace.clear();
        step_params.clear();
        trace.push(TraceStep { state: start[sim.rng.below(start.len())].clone(), action: None, id: 0 });
        step_params.push(vec![]);
        let mut steps: u32 = 0;
        while opts.depth.map_or(true, |d| steps < d) && !ev.stats.stop_requested.get() {
            steps = steps.saturating_add(1);
            match sim.step(&trace, &mut succs, &mut keep) {
                Err(out) => return out,
                Ok(None) => break,
                Ok(Some((t, a, params))) => {
                    trace.push(TraceStep { state: t, action: Some(a), id: trace.len() as i64 });
                    step_params.push(params);
                }
            }
            sim.stats.longest = sim.stats.longest.max(trace.len().min(u32::MAX as usize) as u32);
            if steps & 255 == 0 {
                let now = ev.host.borrow().now_ms();
                if now - last_progress > 60000.0 {
                    last_progress = now;
                    events.progress(&sim.stats);
                }
            }
        }
        ev.stats.level.set(trace.len() as i64);
        if let Some(r) = sim.check_liveness(&trace) {
            let summary = r.status == "liveness";
            return sim.outcome(r, summary, true);
        }
        if let Some(prefix) = &opts.trace_file {
            let res = if opts.trace_json {
                sim.write_trace_json(prefix, sim.stats.traces - 1, &trace, &step_params)
            } else {
                sim.write_trace(prefix, sim.stats.traces - 1, &trace, &first)
            };
            if let Err(e) = res {
                return sim.outcome(sim.error(format!("Failed to write the trace file: {}", e), None), true, true);
            }
        }
        let len = trace.len() as i64;
        sim.stats.record(opts.depth.map_or(len, |d| len.min(d as i64)));
        let now = ev.host.borrow().now_ms();
        if now - last_progress > 60000.0 {
            last_progress = now;
            events.progress(&sim.stats);
        }
    }
    if let Some(r) = check_postconditions(model, &sim.ck) {
        return sim.outcome(sim.fix(r), false, true);
    }
    sim.outcome(sim.result("ok"), true, true)
}

// ---------------------------------------------------------------------------------------------
// command line

/// The simulation options of TLC's command line, collected while the arguments are read.
#[derive(Default)]
pub struct SimArgs {
    on: bool,
    num: Option<u64>,
    file: Option<String>,
    json: bool,
    depth: Option<i64>,
    seed: Option<i64>,
    aril: Option<i64>,
}
impl SimArgs {
    /// Handles `argv[*i]`, one of `-simulate`, `-generate`, `-depth`, `-seed` and `-aril`, and leaves
    /// `*i` on the last argument it consumed. Errors are worded as TLC words them.
    pub fn parse(&mut self, argv: &[String], i: &mut usize) -> Result<(), String> {
        let flag = argv[*i].as_str();
        if flag == "-generate" {
            return Err("Error: -generate (TLC's probabilistic generation mode) is not supported by everystate; use -simulate.".into());
        }
        if flag == "-simulate" {
            self.on = true;
            if let Some(a) = argv.get(*i + 1) {
                if a.contains("stats=") || a.contains("file=") || a.contains("num=") || a.contains("sched") || a.contains("format=") {
                    *i += 1;
                    for part in a.split(',') {
                        if let Some(n) = part.strip_prefix("num=") {
                            self.num = Some(n.parse::<i64>().map_err(|_| format!("Error: An integer for the number of traces required. But encountered {}", n))?.max(0) as u64);
                        } else if let Some(f) = part.strip_prefix("file=") {
                            self.file = Some(f.to_string());
                        } else if let Some(fmt) = part.strip_prefix("format=") {
                            match fmt {
                                "json" => self.json = true,
                                "tla" => self.json = false,
                                other => return Err(format!("Error: Unknown simulation trace format '{}'; expected 'tla' or 'json'.", other)),
                            }
                        }
                        // stats=... and sched=... select reports and schedulers everystate does not have
                    }
                    if self.num.is_none() && self.file.is_some() {
                        return Err("Error: You need to specify a 'num' argument when using the 'file' argument, for example: '\"num=5,file=test.txt\"'.".into());
                    }
                }
            }
            return Ok(());
        }
        let (what, slot) = match flag {
            "-depth" => ("trace length", &mut self.depth),
            "-seed" => ("seed", &mut self.seed),
            _ => ("aril", &mut self.aril),
        };
        *i += 1;
        match argv.get(*i) {
            None => Err(format!("Error: {} required.", what)),
            Some(a) => {
                let ok = if flag == "-depth" { a.parse::<i32>().map(|v| v as i64).ok() } else { a.parse::<i64>().ok() };
                *slot = Some(ok.ok_or_else(|| format!("Error: An integer for {} required. But encountered {}", what, a))?);
                Ok(())
            }
        }
    }

    /// The options of the run, or `None` without `-simulate`. A run without `num=` goes on until it
    /// finds an error, as in TLC, except with `-json`, whose single result needs the run to end.
    pub fn options(&self, json: bool, now_ms: f64) -> Option<SimOptions> {
        if !self.on {
            return None;
        }
        Some(SimOptions {
            num: self.num.or(if json { Some(DEFAULT_TRACES) } else { None }),
            depth: match self.depth {
                None => Some(DEFAULT_DEPTH),
                Some(-1) => None,
                Some(d) => Some(d.max(0) as u32),
            },
            seed: self.seed.unwrap_or_else(|| clock_seed(now_ms)),
            aril: self.aril.unwrap_or(0),
            check_deadlock: true,
            trace_file: self.file.clone(),
            trace_json: self.json,
        })
    }
}

struct CliSim<'r> {
    rep: &'r Reporter,
    json: bool,
}
fn progress_line(rep: &Reporter, st: &SimStats) {
    if rep.tool {
        // the layout of model checking, which is what tools parse
        rep.msg(2209, 0, &format!("Progress({}) at {}: {} states generated, -1 distinct states found, -1 states left on queue.", st.traces, rep.now(), st.generated));
    } else {
        rep.msg(
            2209,
            0,
            &format!("Progress: {} states checked, {} traces generated (trace length: mean={}, var(x)={}, sd={})", st.generated, st.traces, st.mean, st.variance(), st.sd()),
        );
    }
}
impl SimEvents for CliSim<'_> {
    fn branches(&mut self, n: usize) {
        if !self.json {
            self.rep.msg(2212, 0, &format!("Implied-temporal checking--satisfiability problem has {} branches.", n));
        }
    }
    fn init_computed(&mut self, generated: u64) {
        if !self.json {
            self.rep.msg(2269, 0, &format!("Computed {} initial states...", generated));
        }
    }
    fn init_done(&mut self, usable: u64) {
        if !self.json {
            self.rep.msg(2190, 0, &format!("Finished computing initial states: {} distinct state generated at {}.", usable, self.rep.now()));
        }
    }
    fn progress(&mut self, stats: &SimStats) {
        if !self.json {
            progress_line(self.rep, stats);
        }
    }
}

/// The `-json` result of a simulation: the fields of a model-checking result, with `mode`, the number
/// of behaviours and the seed added. `distinct` and `queue` do not apply and are -1 (as in TLC's
/// `-tool` progress lines); `depth` is the number of states of the longest behaviour.
pub fn sim_json(model: &Model, out: &SimOutcome, opts: &SimOptions, extended: bool) -> String {
    let st = &out.stats;
    let counts = format!(
        ",\"mode\":\"simulate\",\"generated\":{},\"distinct\":-1,\"queue\":-1,\"depth\":{},\"traces\":{},\"seed\":{},\"aril\":{}",
        st.generated, st.longest, st.traces, opts.seed, opts.aril
    );
    result_json_with(model, &out.result, extended, &counts)
}

/// Runs a simulation for the command line and prints TLC's output; returns the exit status.
pub(crate) fn run_cli(rep: &Reporter, model: &Model, opts: &SimOptions, deadlock: bool, json: bool, t0: f64) -> i32 {
    let mut opts = opts.clone();
    opts.check_deadlock = deadlock && model.check_deadlock;
    *rep.init_label.borrow_mut() = Some(init_label(model));
    let out = simulate(model, &opts, &mut CliSim { rep, json });
    let res = &out.result;
    let code = crate::cli::exit_of(res);
    if json {
        rep.host.print(&format!("{}\n", sim_json(model, &out, &opts, false)));
        return code;
    }
    let summary = || {
        if rep.tool {
            progress_line(rep, &out.stats);
        }
        rep.msg(2210, 0, &format!("The number of states generated: {}\nSimulation using seed {} and aril {}", out.stats.generated, opts.seed, opts.aril));
    };
    if res.status == "ok" {
        if out.final_progress {
            progress_line(rep, &out.stats);
        }
        summary();
        return code;
    }
    report(rep, model, res, t0);
    if out.summary {
        summary();
    }
    if out.final_progress {
        progress_line(rep, &out.stats);
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conform::{check_trace, parse_json, ConformOptions, Json};
    use crate::host::Host;
    use std::collections::BTreeSet;
    use std::rc::Rc;

    struct MemHost(RefCell<HashMap<String, String>>);
    impl Host for MemHost {
        fn read_file(&self, p: &str) -> Result<Vec<u8>, String> { Err(p.into()) }
        fn write_file(&self, p: &str, d: &[u8]) -> Result<(), String> {
            self.0.borrow_mut().insert(p.to_string(), String::from_utf8(d.to_vec()).map_err(|e| e.to_string())?);
            Ok(())
        }
        fn append_file(&self, p: &str, _: &[u8]) -> Result<(), String> { Err(p.into()) }
        fn exists(&self, _: &str) -> bool { false }
        fn env(&self) -> Vec<(String, String)> { vec![] }
        fn exec(&self, _: &[String], _: Option<&[(String, String)]>) -> Result<(i32, String, String), String> { Err("no exec".into()) }
        fn print(&self, _: &str) {}
        fn now_ms(&self) -> f64 { 0.0 }
    }

    fn build_and_sim(name: &str, tla: &str, num: u64, depth: u32, seed: i64, json: bool) -> (Model, HashMap<String, String>) {
        let cfg = crate::cfg::parse_config("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n").unwrap();
        let host = Rc::new(MemHost(RefCell::new(HashMap::new())));
        let src = tla.to_string();
        let mod_name = name.to_string();
        let model = crate::model::build_model(
            name,
            Box::new(move |n| if n == mod_name { Some(src.clone()) } else { crate::bundled::BUNDLED.iter().find(|(k, _)| *k == n).map(|(_, s)| s.to_string()) }),
            &cfg,
            host.clone(),
        ).unwrap();
        let mut args = SimArgs::default();
        let fmt = if json { "json" } else { "tla" };
        let argv = vec!["-simulate".into(), format!("num={},file=trace,format={}", num, fmt)];
        let mut i = 0;
        args.parse(&argv, &mut i).unwrap();
        let mut opts = args.options(false, 0.0).unwrap();
        opts.seed = seed;
        opts.depth = Some(depth);
        opts.check_deadlock = false;
        let out = simulate(&model, &opts, &mut NoSimEvents);
        assert_eq!(out.result.status, "ok", "sim status {:?} msg {:?}", out.result.status, out.result.message);
        let files = host.0.borrow().clone();
        (model, files)
    }

    fn field<'a>(obj: &'a [(String, Json)], key: &str) -> &'a Json {
        &obj.iter().find(|(k, _)| k == key).expect(key).1
    }

    type JsonStep = (String, Vec<(String, Json)>, Vec<(String, Json)>, Vec<(String, Json)>);

    fn assert_json_trace_conforms(model: &Model, raw_json: &str) -> (Vec<(String, Json)>, Vec<JsonStep>) {
        let Json::Obj(top) = parse_json(raw_json).unwrap() else { panic!("expected object") };
        let Json::Obj(initial) = field(&top, "initial").clone() else { panic!("expected initial obj") };
        let Json::Arr(steps_raw) = field(&top, "steps") else { panic!("expected steps arr") };
        let mut lines = vec![Json::Obj(vec![("state".into(), Json::Obj(initial.clone()))]).text()];
        let mut steps = vec![];
        let mut expected_prev = initial.clone();
        for s in steps_raw {
            let Json::Obj(so) = s else { panic!("expected step obj") };
            let Json::Str(act) = field(so, "action").clone() else { panic!("action") };
            let Json::Obj(params) = field(so, "params").clone() else { panic!("params") };
            let Json::Obj(before) = field(so, "before").clone() else { panic!("before") };
            let Json::Obj(after) = field(so, "after").clone() else { panic!("after") };
            assert_eq!(before, expected_prev, "step before mismatches previous state");
            expected_prev = after.clone();
            lines.push(Json::Obj(vec![("action".into(), Json::Str(act.clone())), ("state".into(), Json::Obj(after.clone()))]).text());
            steps.push((act, params, before, after));
        }
        let rep = check_trace(model, &lines.join("\n"), &ConformOptions::default());
        assert_eq!(rep.status, "conforms", "conform failed: {} (line {:?})", rep.message, rep.line);
        (initial, steps)
    }

    #[test]
    fn simulate_format_json_records_static_and_dynamic_quantifier_params() {
        let tla = r#"---- MODULE QuantParams ----
EXTENDS Integers
VARIABLES bal, orders
Init == bal = 2 /\ orders = [o \in 1..2 |-> 0]
Spend ==
    \E o \in 1..2:
        /\ orders[o] = 0
        /\ bal > 0
        /\ \E amt \in 1..bal:
            /\ bal' = bal - amt
            /\ orders' = [orders EXCEPT ![o] = amt]
Next == Spend
===="#;
        let (model, files) = build_and_sim("QuantParams", tla, 2, 3, 1, true);
        assert_eq!(files.len(), 2);
        let (_, steps) = assert_json_trace_conforms(&model, &files["trace_0_0.json"]);
        assert!(!steps.is_empty());
        let (act, params, _, _) = &steps[0];
        assert_eq!(act, "Spend");
        assert!(params.iter().any(|(k, v)| k == "o" && matches!(v, Json::Int(1 | 2))));
        assert!(params.iter().any(|(k, v)| k == "amt" && matches!(v, Json::Int(1 | 2))));
    }

    #[test]
    fn simulate_format_json_nested_quantifiers_backtracking_and_branches() {
        let tla = r#"---- MODULE NestedBranchBacktrack ----
EXTENDS Integers
VARIABLES x, y, branch
Init == x = 0 /\ y = 0 /\ branch = "none"
ActA ==
    \E a \in 1..3:
        /\ a = 2
        /\ \E b \in a..(a + 1):
            /\ b = a + 1
            /\ x' = a
            /\ y' = b
            /\ branch' = "A"
ActB ==
    \/ (x = 0 /\ \E pick \in {7, 8}: x' = pick /\ y' = 0 /\ branch' = "B1")
    \/ (x > 0 /\ \E alt \in {9}: x' = x /\ y' = alt /\ branch' = "B2")
Next == ActA \/ ActB
===="#;
        let (model, files) = build_and_sim("NestedBranchBacktrack", tla, 12, 4, 7, true);
        let mut saw_a = false;
        let mut saw_b1 = false;
        for f in files.values() {
            let (_, steps) = assert_json_trace_conforms(&model, f);
            for (act, p, before, after) in steps {
                let p_map: HashMap<_, _> = p.into_iter().collect();
                match act.as_str() {
                    "ActA" => {
                        saw_a = true;
                        assert_eq!(p_map.get("a"), Some(&Json::Int(2)));
                        assert_eq!(p_map.get("b"), Some(&Json::Int(3)));
                        assert!(!p_map.contains_key("pick") && !p_map.contains_key("alt"));
                        assert_eq!(after.iter().find(|(k, _)| k == "x").unwrap().1, Json::Int(2));
                        assert_eq!(after.iter().find(|(k, _)| k == "y").unwrap().1, Json::Int(3));
                    }
                    "ActB" => {
                        let b = after.iter().find(|(k, _)| k == "branch").unwrap().1.clone();
                        if b == Json::Str("B1".into()) {
                            saw_b1 = true;
                            assert_eq!(before.iter().find(|(k, _)| k == "x").unwrap().1, Json::Int(0));
                            assert!(matches!(p_map.get("pick"), Some(Json::Int(7 | 8))));
                            assert_eq!(after.iter().find(|(k, _)| k == "x").unwrap().1, p_map["pick"]);
                            assert!(!p_map.contains_key("alt") && !p_map.contains_key("a"));
                        } else {
                            assert_eq!(b, Json::Str("B2".into()));
                            assert_eq!(p_map.get("alt"), Some(&Json::Int(9)));
                            assert!(!p_map.contains_key("pick"));
                        }
                    }
                    other => panic!("unexpected action {}", other),
                }
            }
        }
        assert!(saw_a && saw_b1, "expected both ActA and ActB branch B1 across traces");
    }

    #[test]
    fn simulate_format_json_shadowed_and_reused_param_names_have_unique_keys() {
        let tla = r#"---- MODULE ShadowedParams ----
EXTENDS Integers
VARIABLES v, w
Init == v = 0 /\ w = 0
Shadow ==
    \E x \in 1..2:
        /\ \E x \in 10..11:
            /\ v' = x
            /\ w' = x + 1
Sibling ==
    /\ (\E k \in {1}: k = 1)
    /\ \E k \in {5}: v' = v /\ w' = k
Next == Shadow \/ Sibling
===="#;
        let (model, files) = build_and_sim("ShadowedParams", tla, 10, 3, 11, true);
        let mut saw_shadow = false;
        let mut saw_sibling = false;
        for f in files.values() {
            let (_, steps) = assert_json_trace_conforms(&model, f);
            for (act, p, _, after) in steps {
                let keys: BTreeSet<_> = p.iter().map(|(k, _)| k.clone()).collect();
                assert_eq!(keys.len(), p.len(), "duplicate param keys in {:?}", p);
                if act == "Shadow" {
                    saw_shadow = true;
                    assert_eq!(p.len(), 1);
                    let xv = &p.iter().find(|(k, _)| k == "x").unwrap().1;
                    assert!(matches!(xv, Json::Int(10 | 11)), "expected inner x, got {:?}", xv);
                    assert_eq!(&after.iter().find(|(k, _)| k == "v").unwrap().1, xv);
                } else if act == "Sibling" {
                    saw_sibling = true;
                    assert_eq!(p, vec![("k".to_string(), Json::Int(5))]);
                }
            }
        }
        assert!(saw_shadow && saw_sibling);
    }

    #[test]
    fn simulate_format_json_records_sequences_equiv_succs_and_multi_init() {
        let tla = r#"---- MODULE ComplexValues ----
EXTENDS Integers, Sequences
VARIABLES initVal, rec, log, equiv
Init == initVal \in {1, 2, 3} /\ rec = [tag |-> "init", seq |-> <<>>] /\ log = <<>> /\ equiv = 0
PushRec ==
    /\ log = <<>>
    /\ \E item \in {[tag |-> "a", nums |-> <<1, 2>>], [tag |-> "b", nums |-> <<3>>]}:
        /\ rec' = item
        /\ log' = Append(log, item.tag)
        /\ UNCHANGED <<initVal, equiv>>
EquivStep ==
    /\ equiv = 0
    /\ \E w \in {10, 20}:
        /\ equiv' = 1
        /\ UNCHANGED <<initVal, rec, log>>
Next == PushRec \/ EquivStep
===="#;
        let (model, files) = build_and_sim("ComplexValues", tla, 20, 4, 3, true);
        let mut inits = BTreeSet::new();
        let mut saw_rec = false;
        let mut equiv_witnesses = BTreeSet::new();
        for f in files.values() {
            let (initial, steps) = assert_json_trace_conforms(&model, f);
            let Json::Int(iv) = initial.iter().find(|(k, _)| k == "initVal").unwrap().1 else { panic!("initVal") };
            assert!(matches!(iv, 1 | 2 | 3));
            inits.insert(iv);
            for (act, p, _, after) in steps {
                if act == "PushRec" {
                    saw_rec = true;
                    let item = &p.iter().find(|(k, _)| k == "item").unwrap().1;
                    let Json::Obj(rec_fields) = item else { panic!("expected record obj in params") };
                    assert!(rec_fields.iter().any(|(k, v)| k == "nums" && matches!(v, Json::Arr(_))));
                    assert_eq!(&after.iter().find(|(k, _)| k == "rec").unwrap().1, item);
                } else if act == "EquivStep" {
                    let Json::Int(w) = p.iter().find(|(k, _)| k == "w").unwrap().1 else { panic!("w") };
                    assert!(matches!(w, 10 | 20));
                    equiv_witnesses.insert(w);
                    assert_eq!(after.iter().find(|(k, _)| k == "equiv").unwrap().1, Json::Int(1));
                }
            }
        }
        assert!(inits.len() >= 2, "expected multiple initial states across traces, saw {:?}", inits);
        assert!(saw_rec && equiv_witnesses.len() == 2, "equiv witnesses: {:?}", equiv_witnesses);
    }

    #[test]
    fn simulate_format_json_is_seed_deterministic_and_matches_tla_mode() {
        let tla = r#"---- MODULE SeedParity ----
EXTENDS Integers
VARIABLES n, tag
Init == n \in 0..1 /\ tag = "s"
Step == \E d \in 1..3: n' = (n + d) % 5 /\ tag' = IF d = 2 THEN "two" ELSE "other"
Next == Step
===="#;
        let (_, json_a) = build_and_sim("SeedParity", tla, 5, 5, 42, true);
        let (_, json_b) = build_and_sim("SeedParity", tla, 5, 5, 42, true);
        assert_eq!(json_a, json_b, "repeated simulation with same seed must be identical");
        let (_, tla_out) = build_and_sim("SeedParity", tla, 5, 5, 42, false);
        assert_eq!(json_a.len(), tla_out.len());
        for i in 0..5 {
            let jtxt = &json_a[&format!("trace_0_{}.json", i)];
            let ttxt = &tla_out[&format!("trace_0_{}", i)];
            let Json::Obj(top) = parse_json(jtxt).unwrap() else { panic!("obj") };
            let Json::Arr(steps) = field(&top, "steps") else { panic!("steps") };
            let state_headers = ttxt.lines().filter(|l| l.starts_with("STATE_")).count();
            assert_eq!(state_headers, steps.len() + 1, "tla and json traces should have same non-stuttering length");
        }
    }
}
