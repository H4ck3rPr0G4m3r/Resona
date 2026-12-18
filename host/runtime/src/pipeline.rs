//! Real-time audio pipeline.
//!
//! ```text
//! capture cb ──► CaptureSide: file player, self-test, VAD, recorder (dry), input chain,
//!                              meter, 48k→16k, block ──► SHM in-ring ──► engine
//!            └─► dry FIFO (48k) ─────────────┐
//! engine ──► SHM out-ring ──► DSP thread: SOLA, output chain, gate, limiter, recorder (wet), gain ──► out FIFO ──► RenderSide ──► VAC
//!                                         └─ passthrough/mute when engine is down    └► mon FIFO ──► RenderSide ──► headphones
//! ```
//!
//! `CaptureSide` and `RenderSide` run on device threads and never allocate or lock. The DSP
//! thread is woken by the engine's output event.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};
use resona_dsp::fx::denoise::VadTracker;
use resona_dsp::fx::{live_chain, Effect, Limiter, LiveChain};
use resona_dsp::{AtomicF32, Meter, MeterState, Resampler, Sola};

use crate::fx::FxHub;
use crate::player::{PlayerHub, PlayerSide};
use crate::recorder::{DrySide, RecorderHub, WetSide};
use crate::selftest::{Injector, SelfTestHub};
use resona_shm_ipc::{NamedEvent, ShmRing};
use serde::{Deserialize, Serialize};

pub const RATE: usize = 48_000;
const FADE: usize = 240; // 5 ms at 48 kHz
const CAPTURE_MAX_CHUNK: usize = 4096;
/// Frame the capture side works in (10 ms).
const FRAME: usize = resona_dsp::fx::MAX_CHUNK;
const CAPTURE_TAPS: usize = 64;

/// Engine stream layout (mirrors the Python `StreamLayout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub model_sr: usize,
    pub block_in: usize,
    pub block_out: usize,
    pub out_len: usize,
    pub crossfade: usize,
    pub search: usize,
    pub nominal_offset: usize,
}

impl Layout {
    pub fn block_ms(&self) -> f32 {
        self.block_in as f32 / 16.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DownMode {
    /// Silence while the engine is not producing audio.
    #[default]
    Mute,
    /// Pass the dry microphone through while the engine is not producing audio.
    Passthrough,
}

/// State shared between the device threads, the DSP thread and the runtime.
pub struct Shared {
    pub in_meter: Meter,
    pub out_meter: Meter,
    pub underruns: AtomicU64,
    pub blocks_sent: AtomicU64,
    pub blocks_received: AtomicU64,
    pub ring_full: AtomicU64,
    pub captured: AtomicU64,
    pub rendered: AtomicU64,
    pub fifo_samples: AtomicUsize,
    /// What a new block finds in the output FIFO in front of it (48 kHz samples, smoothed): the
    /// time it waits there. 0 = not measured yet.
    pub fifo_wait: AtomicUsize,
    /// Current (adaptive) render jitter target in 48 kHz samples.
    pub jitter_samples: AtomicUsize,
    pub engine_live: AtomicBool,
    pub down_mode: AtomicU8,
    pub muted: AtomicBool,
    pub output_gain: AtomicF32,
    pub monitor_gain: AtomicF32,
    pub monitor_tap: AtomicU8, // 0 = processed, 1 = dry
    pub sola_ncc: AtomicF32,
    pub stop: AtomicBool,
    /// The monitor stream failed (e.g. headphones unplugged); the DSP thread drops its FIFO.
    pub monitor_lost: AtomicBool,
    /// Set when the DSP thread panicked.
    pub dsp_panicked: AtomicBool,
    /// Called (once) with the panic message when the DSP thread dies; set by `Pipeline::start`.
    pub dsp_panic_hook: std::sync::Mutex<Option<PanicHook>>,
    pub fx: FxHub,
    pub player: PlayerHub,
    pub recorder: Arc<RecorderHub>,
    pub selftest: SelfTestHub,
}

type PanicHook = Arc<dyn Fn(String) + Send + Sync>;

impl Default for Shared {
    fn default() -> Self {
        Self {
            in_meter: Meter::default(),
            out_meter: Meter::default(),
            underruns: AtomicU64::new(0),
            blocks_sent: AtomicU64::new(0),
            blocks_received: AtomicU64::new(0),
            ring_full: AtomicU64::new(0),
            captured: AtomicU64::new(0),
            rendered: AtomicU64::new(0),
            fifo_samples: AtomicUsize::new(0),
            fifo_wait: AtomicUsize::new(0),
            jitter_samples: AtomicUsize::new(0),
            engine_live: AtomicBool::new(false),
            down_mode: AtomicU8::new(0),
            muted: AtomicBool::new(false),
            output_gain: AtomicF32::new(1.0),
            monitor_gain: AtomicF32::new(1.0),
            monitor_tap: AtomicU8::new(0),
            sola_ncc: AtomicF32::new(1.0),
            stop: AtomicBool::new(false),
            monitor_lost: AtomicBool::new(false),
            dsp_panicked: AtomicBool::new(false),
            dsp_panic_hook: std::sync::Mutex::new(None),
            fx: FxHub::default(),
            player: PlayerHub::default(),
            recorder: Arc::default(),
            selftest: SelfTestHub::default(),
        }
    }
}

impl Shared {
    pub fn down_mode(&self) -> DownMode {
        if self.down_mode.load(Ordering::Relaxed) == 1 {
            DownMode::Passthrough
        } else {
            DownMode::Mute
        }
    }
    pub fn set_down_mode(&self, m: DownMode) {
        self.down_mode.store(matches!(m, DownMode::Passthrough) as u8, Ordering::Relaxed);
    }
}

/// Engine-side transport handles (rings + wake events).
pub struct Transport {
    pub ring_in: ShmRing,
    pub ring_out: ShmRing,
    pub ev_in: NamedEvent,
    pub ev_out: NamedEvent,
}

impl Transport {
    pub const IN_SLOT: usize = 1600; // 100 ms at 16 kHz
    pub const OUT_SLOT: usize = 6144; // (100 + 10 + 10) ms at 48 kHz, rounded up
    pub const SLOTS: usize = 16;

    pub fn create(prefix: &str) -> resona_shm_ipc::Result<Self> {
        Ok(Self {
            ring_in: ShmRing::create(&format!("{prefix}-in"), Self::SLOTS, Self::IN_SLOT)?,
            ring_out: ShmRing::create(&format!("{prefix}-out"), Self::SLOTS, Self::OUT_SLOT)?,
            ev_in: NamedEvent::create(&format!("{prefix}-in-ev"))?,
            ev_out: NamedEvent::create(&format!("{prefix}-out-ev"))?,
        })
    }
}

fn push_slice(p: &mut rtrb::Producer<f32>, x: &[f32]) -> usize {
    let n = x.len().min(p.slots());
    if n == 0 {
        return 0;
    }
    let mut chunk = p.write_chunk(n).expect("slots checked");
    let (a, b) = chunk.as_mut_slices();
    a.copy_from_slice(&x[..a.len()]);
    b.copy_from_slice(&x[a.len()..n]);
    chunk.commit_all();
    n
}

fn pop_into(c: &mut rtrb::Consumer<f32>, out: &mut [f32]) -> usize {
    let n = out.len().min(c.slots());
    if n == 0 {
        return 0;
    }
    let chunk = c.read_chunk(n).expect("slots checked");
    let (a, b) = chunk.as_slices();
    out[..a.len()].copy_from_slice(a);
    out[a.len()..n].copy_from_slice(b);
    chunk.commit_all();
    n
}

fn discard(c: &mut rtrb::Consumer<f32>, n: usize) {
    let n = n.min(c.slots());
    if n > 0 {
        c.read_chunk(n).expect("slots checked").commit_all();
    }
}

// ------------------------------------------------------------------------------------------------

/// Device-thread side of capture.
pub struct CaptureSide {
    rs: Resampler,
    tmp: Vec<f32>,
    block: Vec<f32>,
    fill: usize,
    seq: u64,
    transport: Arc<Transport>,
    dry: rtrb::Producer<f32>,
    meter: MeterState,
    shared: Arc<Shared>,
    fx: LiveChain,
    vad: VadTracker,
    /// The 10 ms frame being collected. Everything from here on runs on whole frames, whatever
    /// packet size the device delivers: effect chains need that (see `resona_dsp::fx`), and an
    /// engine block is a whole number of frames, so no sample waits longer for it.
    work: Vec<f32>,
    work_fill: usize,
    /// Capture time of `work[0]` (100 ns QPC units, 0 = unknown).
    work_qpc: u64,
    player: PlayerSide,
    rec: DrySide,
    injector: Injector,
    /// Raw-capture samples so far (the timeline the gate and recorder use).
    raw_t: u64,
}

impl CaptureSide {
    pub fn process(&mut self, x: &[f32]) {
        self.process_timed(x, 0);
    }

    /// `qpc`: capture time of `x[0]` in 100 ns QPC units (0 = unknown).
    pub fn process_timed(&mut self, x: &[f32], qpc: u64) {
        const HNS: f64 = 1e7 / RATE as f64;
        let mut i = 0;
        while i < x.len() {
            if self.work_fill == 0 {
                self.work_qpc = if qpc == 0 { 0 } else { qpc + (i as f64 * HNS) as u64 };
            }
            let take = (FRAME - self.work_fill).min(x.len() - i);
            self.work[self.work_fill..self.work_fill + take].copy_from_slice(&x[i..i + take]);
            self.work_fill += take;
            i += take;
            if self.work_fill == FRAME {
                self.work_fill = 0;
                self.process_frame();
            }
        }
    }

    fn process_frame(&mut self) {
        let sh = &*self.shared;
        let w = &mut self.work[..];
        self.player.process(&sh.player, w);
        self.injector.process(&sh.selftest, w, self.work_qpc);
        self.vad.feed(w, |p| sh.fx.push_vad(p));
        self.rec.push(&sh.recorder, self.raw_t, w);
        self.raw_t += FRAME as u64;
        self.fx.process(w);
        sh.fx.input_latency.store(self.fx.latency(), Ordering::Relaxed);
        let mut buf = std::mem::take(&mut self.work);
        self.process_chunk(&buf);
        std::mem::swap(&mut self.work, &mut buf);
    }

    fn process_chunk(&mut self, x: &[f32]) {
        self.meter.process(x, &self.shared.in_meter);
        self.shared.captured.fetch_add(x.len() as u64, Ordering::Relaxed);
        push_slice(&mut self.dry, x);
        for chunk in x.chunks(CAPTURE_MAX_CHUNK) {
            let n = self.rs.process(chunk, &mut self.tmp);
            let mut i = 0;
            while i < n {
                let take = (self.block.len() - self.fill).min(n - i);
                self.block[self.fill..self.fill + take].copy_from_slice(&self.tmp[i..i + take]);
                self.fill += take;
                i += take;
                if self.fill == self.block.len() {
                    self.fill = 0;
                    if self.transport.ring_in.push(self.seq, 0, &self.block).is_ok() {
                        self.shared.blocks_sent.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.shared.ring_full.fetch_add(1, Ordering::Relaxed);
                    }
                    self.seq += 1;
                    self.transport.ev_in.set();
                }
            }
        }
    }
}

/// Device-thread side of rendering: underrun concealment plus a latency controller.
///
/// Blocks arrive in bursts of one engine block, so the FIFO level saw-tooths between a floor
/// and floor + block. The floor is what the latest block left; the controller keeps it at the
/// jitter target:
///
/// * It remembers the floor of each of the last `FLOOR_MEMORY` seconds and skips (with a short
///   crossfade) only what stayed above the target in all of them. So the latency follows the
///   latest block of the last ten seconds, not of the last one: a GPU that a game stalls every
///   few seconds costs its headroom once instead of a dropout at every stall, and the headroom
///   is given back ten seconds after the stalls end.
/// * After an underrun it waits for the target on top of the block that came too late, so an
///   equally late block finds the target still buffered.
/// * The target itself adapts as a backstop: an underrun within `RELAX_AFTER` of the previous
///   one (that headroom was not enough) raises it by `ADAPT_UP`, up to `adapt_max` above the
///   configured minimum; after `RELAX_AFTER` without one it eases back.
/// * The first `GRACE` of a stream teaches it nothing: the engine's first blocks are slow in a
///   way later ones are not, so an underrun there is only refilled.
pub struct RenderSide {
    fifo: rtrb::Consumer<f32>,
    starved: bool,
    fade_in: usize,
    last: f32,
    prefill: usize,
    base_prefill: usize,
    adapt_max: usize,
    clean: usize,
    window_min: usize,
    window_pos: usize,
    /// Floors of the last seconds, oldest first, as they would be at the current skip position.
    floors: [usize; FLOOR_MEMORY],
    floors_len: usize,
    /// Samples of silence still to play before resuming after an underrun.
    hold: usize,
    /// Samples played so far, and since the latest underrun that counted.
    played: usize,
    since_underrun: usize,
    scratch: Vec<f32>,
    pending: [f32; FADE],
    pending_len: usize,
    pending_pos: usize,
    gain: Option<Arc<Shared>>, // monitor sides read monitor_gain
    shared: Arc<Shared>,
    count_underruns: bool,
}

const CONTROL_WINDOW: usize = RATE; // 1 s
const FLOOR_MEMORY: usize = 10; // control windows
const CONTROL_SLACK: usize = 3 * RATE / 1000; // tolerate 3 ms above target
const ADAPT_UP: usize = 5 * RATE / 1000;
/// Least headroom the target may grow by. With larger blocks it may grow by one block: a GPU
/// shared with a game delays blocks by tens of ms, and a 40 ms cap then left a 100 ms block
/// dropping out over and over instead of settling.
const ADAPT_MAX: usize = 40 * RATE / 1000;
const ADAPT_DOWN: usize = RATE / 1000;
const RELAX_AFTER: usize = 10 * RATE; // underrun-free time before easing the target down
const RELAX_EVERY: usize = RATE;
const GRACE: usize = 3 * RATE;

impl RenderSide {
    fn new(fifo: rtrb::Consumer<f32>, prefill: usize, adapt_max: usize, gain: Option<Arc<Shared>>, shared: Arc<Shared>, count_underruns: bool) -> Self {
        Self {
            fifo,
            starved: true,
            fade_in: 0,
            last: 0.0,
            prefill: prefill.max(1),
            base_prefill: prefill.max(1),
            adapt_max,
            clean: 0,
            window_min: usize::MAX,
            window_pos: 0,
            floors: [0; FLOOR_MEMORY],
            floors_len: 0,
            hold: 0,
            played: 0,
            since_underrun: RELAX_AFTER,
            scratch: vec![0.0; RATE + FADE],
            pending: [0.0; FADE],
            pending_len: 0,
            pending_pos: 0,
            gain,
            shared,
            count_underruns,
        }
    }

    pub fn process(&mut self, out: &mut [f32]) {
        let avail = self.fifo.slots();
        if self.count_underruns {
            self.shared.fifo_samples.store(avail, Ordering::Relaxed);
            self.shared.jitter_samples.store(self.prefill, Ordering::Relaxed);
            self.shared.rendered.fetch_add(out.len() as u64, Ordering::Relaxed);
        }
        if self.starved {
            if avail < self.prefill {
                self.decay_last(out);
                return;
            }
            if self.hold > 0 {
                self.hold = self.hold.saturating_sub(out.len());
                self.decay_last(out);
                return;
            }
            self.starved = false;
            self.fade_in = 0;
            self.window_min = usize::MAX;
            self.window_pos = 0;
        }
        self.played += out.len();
        self.since_underrun = self.since_underrun.saturating_add(out.len());
        self.control(avail, out.len());

        // Crossfade remainder from a latency correction goes first.
        let mut w = 0;
        while self.pending_pos < self.pending_len && w < out.len() {
            out[w] = self.pending[self.pending_pos];
            self.pending_pos += 1;
            w += 1;
        }
        let n = w + pop_into(&mut self.fifo, &mut out[w..]);
        if n < out.len() {
            // Underrun: conceal with a short decay from the last good sample, then re-prefill.
            if self.count_underruns {
                self.shared.underruns.fetch_add(1, Ordering::Relaxed);
            }
            if self.played >= GRACE {
                if self.since_underrun < RELAX_AFTER {
                    self.prefill = (self.prefill + ADAPT_UP).min(self.base_prefill + self.adapt_max);
                }
                self.since_underrun = 0;
                self.clean = 0;
                // The block that ran us dry gets `prefill` on top when playback resumes, and
                // counts as a floor at the target, so that position is kept while such blocks
                // may recur.
                self.hold = self.prefill;
                self.floors[0] = self.prefill;
                self.floors_len = 1;
            }
            if n > 0 {
                self.last = out[n - 1];
            }
            self.decay_last(&mut out[n..]);
            self.starved = true;
        }
        for v in out[w..n].iter_mut() {
            if self.fade_in < FADE {
                *v *= self.fade_in as f32 / FADE as f32;
                self.fade_in += 1;
            }
        }
        if let Some(s) = &self.gain {
            let g = s.monitor_gain.load();
            out.iter_mut().for_each(|v| *v *= g);
        }
        if n > 0 && !self.starved {
            self.last = out[n - 1];
        }
    }

    /// Track the FIFO floor; once per window, skip what stayed above the target for as long as
    /// the controller remembers.
    fn control(&mut self, avail: usize, period: usize) {
        self.clean += period;
        if self.clean >= RELAX_AFTER {
            self.prefill = self.prefill.saturating_sub(ADAPT_DOWN).max(self.base_prefill);
            self.clean = RELAX_AFTER - RELAX_EVERY;
        }
        self.window_min = self.window_min.min(avail);
        self.window_pos += period;
        if self.window_pos < CONTROL_WINDOW {
            return;
        }
        if self.floors_len == FLOOR_MEMORY {
            self.floors.copy_within(1.., 0);
            self.floors_len -= 1;
        }
        self.floors[self.floors_len] = self.window_min;
        self.floors_len += 1;
        self.window_min = usize::MAX;
        self.window_pos = 0;
        let floor = self.floors[..self.floors_len].iter().copied().min().unwrap_or(0);
        if floor <= self.prefill + CONTROL_SLACK || self.pending_pos < self.pending_len {
            return;
        }
        let excess = (floor - self.prefill).min(self.scratch.len() - FADE);
        let need = excess + FADE;
        if self.fifo.slots() < need {
            return;
        }
        let got = pop_into(&mut self.fifo, &mut self.scratch[..need]);
        debug_assert_eq!(got, need);
        // Equal-gain crossfade from "where we were" to "where we skip to".
        for i in 0..FADE {
            let t = (i as f32 + 0.5) / FADE as f32;
            let fi = (t * std::f32::consts::FRAC_PI_2).sin().powi(2);
            self.pending[i] = self.scratch[i] * (1.0 - fi) + self.scratch[excess + i] * fi;
        }
        self.pending_len = FADE;
        self.pending_pos = 0;
        // Everything remembered sits `excess` lower from here on.
        self.floors[..self.floors_len].iter_mut().for_each(|f| *f -= excess);
    }

    fn decay_last(&mut self, out: &mut [f32]) {
        for v in out.iter_mut() {
            self.last *= 0.98; // ~-40 dB in 5 ms
            *v = self.last;
        }
    }
}

// ------------------------------------------------------------------------------------------------

pub enum DspCmd {
    Layout(Layout),
    Prime,
}

struct DspThread {
    transport: Arc<Transport>,
    shared: Arc<Shared>,
    layout: Layout,
    sola: Sola,
    rs: Resampler,
    y: Vec<f32>,
    block: Vec<f32>,
    up: Vec<f32>,
    dry_buf: Vec<f32>,
    out: rtrb::Producer<f32>,
    mon: Option<rtrb::Producer<f32>>,
    dry: rtrb::Consumer<f32>,
    cmds: Receiver<DspCmd>,
    jitter: usize,
    primed: bool,
    mute_gain: f32,
    fx: LiveChain,
    limiter: Limiter,
    gate_g: f32,
    gate_held: usize,
    rec: WetSide,
}

impl DspThread {
    fn new_resampler(layout: &Layout) -> Resampler {
        Resampler::new(layout.model_sr as u32, RATE as u32, layout.block_out.max(1), 48)
    }

    fn set_layout(&mut self, layout: Layout) {
        self.layout = layout;
        self.sola = Sola::new(layout.crossfade, layout.search);
        self.rs = Self::new_resampler(&layout);
        self.block = vec![0.0; layout.block_out];
        self.up = vec![0.0; self.rs.max_out(layout.block_out).max(layout.block_out)];
        self.primed = false;
    }

    fn push_out(&mut self, n: usize, dry: bool) {
        let g = self.shared.output_gain.load();
        let target_mute = if self.shared.muted.load(Ordering::Relaxed) { 0.0 } else { 1.0 };
        let step = 1.0 / FADE as f32;
        let buf = if dry { &mut self.dry_buf[..n] } else { &mut self.up[..n] };
        for v in buf.iter_mut() {
            self.mute_gain += (target_mute - self.mute_gain).clamp(-step, step);
            *v *= g * self.mute_gain;
        }
        if !dry {
            let level = self.out.buffer().capacity() - self.out.slots();
            let wait = &self.shared.fifo_wait;
            let ema = match wait.load(Ordering::Relaxed) {
                0 => level,
                prev => (prev * 15 + level) / 16,
            };
            wait.store(ema, Ordering::Relaxed);
        }
        push_slice(&mut self.out, buf);
        if let Some(m) = &mut self.mon {
            let tap_dry = self.shared.monitor_tap.load(Ordering::Relaxed) == 1;
            if !tap_dry || dry {
                push_slice(m, buf);
            }
        }
    }

    /// Fixed delay (48 kHz samples) between capture and the DSP thread's output, beyond the
    /// block/lookahead framing: the 48→16 kHz filter, SOLA's nominal offset and the upsampler.
    fn path_delay(&self) -> i64 {
        let model = self.layout.model_sr as f32;
        let capture = (CAPTURE_TAPS - 1) as f32 / 2.0;
        let sola = self.layout.nominal_offset as f32 * RATE as f32 / model;
        let up = if self.layout.model_sr == RATE { 0.0 } else { self.rs.delay_in() * RATE as f32 / model };
        (capture + sola + up).round() as i64
    }

    /// Output chain, voice gate and limiter on the freshly rendered block `seq` (`up[..n]`).
    fn post(&mut self, seq: u64, n: usize) {
        let path_delay = self.path_delay();
        let buf = &mut self.up[..n];
        self.fx.process(buf);
        let fx = &self.shared.fx;
        // Raw-capture time of this block's first output sample: block k covers input
        // [k*B - L, (k+1)*B - L); the input chain, both resamplers and SOLA's nominal offset
        // delay it further.
        let t0 = (seq as i64) * (self.layout.block_in * (RATE / 16_000)) as i64
            - fx.lookahead.load(Ordering::Relaxed) as i64
            - fx.input_latency.load(Ordering::Relaxed) as i64
            - path_delay;
        // The self-test's buzz is not speech to the VAD; it measures the path, not the gate.
        if fx.gate_on.load(Ordering::Relaxed) && !self.shared.selftest.active.load(Ordering::Relaxed) {
            let thr = fx.gate_threshold.load();
            let hold = fx.gate_hold.load(Ordering::Relaxed);
            let rel = fx.gate_release.load();
            let range = fx.gate_range.load();
            let att = 1.0 - (-1.0f32 / (0.002 * RATE as f32)).exp();
            let mut open = false;
            for (j, v) in buf.iter_mut().enumerate() {
                if j % 48 == 0 {
                    // ~1 ms resolution; look 20 ms ahead so the gate is open before a word starts.
                    open = fx.vad_at(t0 + j as i64, 2) >= thr;
                }
                if open {
                    self.gate_held = hold;
                } else {
                    self.gate_held = self.gate_held.saturating_sub(1);
                }
                let target = if open || self.gate_held > 0 { 1.0 } else { range };
                self.gate_g += (target - self.gate_g) * if target > self.gate_g { att } else { rel };
                *v *= self.gate_g;
            }
            fx.gate_open.store(self.gate_g > 0.5, Ordering::Relaxed);
        } else {
            self.gate_g = 1.0;
            fx.gate_open.store(true, Ordering::Relaxed);
        }
        self.limiter.enabled = fx.limiter_on.load(Ordering::Relaxed);
        self.limiter.set(0, fx.limiter_ceiling_db.load());
        self.limiter.process(buf);
        let out_lat = self.fx.latency() + Limiter::LATENCY;
        fx.output_latency.store(out_lat, Ordering::Relaxed);
        // Output-chain and limiter delay: what leaves now entered the chain `out_lat` ago.
        self.rec.push(&self.shared.recorder, t0 - out_lat as i64, buf);
    }

    fn run(mut self) {
        let mut out_meter = MeterState::new(RATE as f32);
        let mut quiet_ms = 0u32;
        while !self.shared.stop.load(Ordering::Acquire) {
            if self.mon.is_some() && self.shared.monitor_lost.load(Ordering::Acquire) {
                self.mon = None;
            }
            while let Ok(cmd) = self.cmds.try_recv() {
                match cmd {
                    DspCmd::Layout(l) => self.set_layout(l),
                    DspCmd::Prime => {
                        self.primed = false;
                        self.sola.reset();
                    }
                }
            }
            let woke = self.transport.ev_out.wait(10);
            let mut got = false;
            while let Some(h) = self.transport.ring_out.pop(&mut self.y) {
                got = true;
                self.shared.blocks_received.fetch_add(1, Ordering::Relaxed);
                if h.n < self.layout.out_len {
                    continue; // stale block from a previous layout
                }
                if !self.primed {
                    self.shared.fifo_wait.store(0, Ordering::Relaxed);
                    // Lead with a jitter cushion of silence so the next block arrives in time.
                    let zeros = vec![0.0; self.jitter];
                    push_slice(&mut self.out, &zeros);
                    if let Some(m) = &mut self.mon {
                        push_slice(m, &zeros);
                    }
                    self.primed = true;
                }
                if !self.sola.process(&self.y[..h.n], self.layout.block_out, &mut self.block) {
                    log::debug!("sola: block of {} samples too short for layout, emitting silence", h.n);
                }
                self.shared.sola_ncc.store(self.sola.last_ncc);
                let n = if self.layout.model_sr as usize == RATE {
                    // The engine already delivers 48 kHz (all voices do since M4).
                    self.up[..self.block.len()].copy_from_slice(&self.block);
                    self.block.len()
                } else {
                    self.rs.process(&self.block, &mut self.up)
                };
                self.post(h.seq, n);
                self.push_out(n, false);
                out_meter.process(&self.up[..n], &self.shared.out_meter);
            }
            let live = self.shared.engine_live.load(Ordering::Relaxed);
            if got || woke {
                quiet_ms = 0;
            } else {
                quiet_ms = quiet_ms.saturating_add(10);
            }
            // Dry FIFO: pass through when the engine is down (and configured), else keep it drained.
            let avail = self.dry.slots();
            if !live && self.shared.down_mode() == DownMode::Passthrough && quiet_ms >= 100 {
                let n = pop_into(&mut self.dry, &mut self.dry_buf[..avail.min(4096)]);
                if n > 0 {
                    self.push_out(n, true);
                    out_meter.process(&self.dry_buf[..n], &self.shared.out_meter);
                    self.primed = false;
                }
            } else if self.shared.monitor_tap.load(Ordering::Relaxed) == 1 && self.mon.is_some() {
                let n = pop_into(&mut self.dry, &mut self.dry_buf[..avail.min(4096)]);
                if let Some(m) = &mut self.mon {
                    push_slice(m, &self.dry_buf[..n]);
                }
            } else {
                discard(&mut self.dry, avail);
            }
            if !live && quiet_ms >= 100 && !got {
                out_meter.process(&[0.0; 16], &self.shared.out_meter);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------

pub struct PipelineParts {
    pub capture: CaptureSide,
    pub render: RenderSide,
    pub monitor: Option<RenderSide>,
    pub dsp: JoinHandle<()>,
    pub cmds: Sender<DspCmd>,
}

/// Build the pipeline pieces (device-independent, so tests can drive them directly).
pub fn build(transport: Arc<Transport>, shared: Arc<Shared>, layout: Layout, jitter_ms: f32, with_monitor: bool) -> PipelineParts {
    let fifo_cap = RATE; // 1 s
    let (out_p, out_c) = rtrb::RingBuffer::new(fifo_cap);
    let (mon_p, mon_c) = if with_monitor {
        let (p, c) = rtrb::RingBuffer::new(fifo_cap);
        (Some(p), Some(c))
    } else {
        (None, None)
    };
    let (dry_p, dry_c) = rtrb::RingBuffer::new(fifo_cap / 2);
    let (tx, rx) = crossbeam_channel::unbounded();
    let jitter = (jitter_ms * RATE as f32 / 1000.0) as usize;
    let adapt_max = ADAPT_MAX.max(layout.block_out * RATE / layout.model_sr.max(1));
    let render_side = |fifo, is_monitor: bool| {
        RenderSide::new(fifo, jitter, adapt_max, is_monitor.then(|| shared.clone()), shared.clone(), !is_monitor)
    };
    let render = render_side(out_c, false);
    let monitor = mon_c.map(|c| render_side(c, true));
    let (in_live, in_ctl) = live_chain();
    let (out_live, out_ctl) = live_chain();
    shared.fx.attach(in_ctl, out_ctl);
    let player = shared.player.attach();
    let (dry_rec, wet_rec) = shared.recorder.attach();
    let mut limiter = Limiter::new();
    limiter.reset();
    let capture = CaptureSide {
        rs: Resampler::new(RATE as u32, 16_000, CAPTURE_MAX_CHUNK, CAPTURE_TAPS),
        tmp: vec![0.0; CAPTURE_MAX_CHUNK / 3 + 8],
        block: vec![0.0; layout.block_in],
        fill: 0,
        seq: 0,
        transport: transport.clone(),
        dry: dry_p,
        meter: MeterState::new(RATE as f32),
        shared: shared.clone(),
        fx: in_live,
        vad: VadTracker::new(),
        work: vec![0.0; FRAME],
        work_fill: 0,
        work_qpc: 0,
        player,
        rec: dry_rec,
        injector: Injector::default(),
        raw_t: 0,
    };
    let rs = DspThread::new_resampler(&layout);
    let up = vec![0.0; rs.max_out(layout.block_out).max(layout.block_out)];
    let dsp = DspThread {
        transport,
        shared,
        layout,
        sola: Sola::new(layout.crossfade, layout.search),
        rs,
        y: vec![0.0; Transport::OUT_SLOT],
        block: vec![0.0; layout.block_out],
        up,
        dry_buf: vec![0.0; 4096],
        out: out_p,
        mon: mon_p,
        dry: dry_c,
        cmds: rx,
        jitter,
        primed: false,
        mute_gain: 1.0,
        fx: out_live,
        limiter,
        gate_g: 1.0,
        gate_held: 0,
        rec: wet_rec,
    };
    let panic_shared = dsp.shared.clone();
    let handle = std::thread::Builder::new()
        .name("resona-dsp".into())
        .spawn(move || {
            boost_thread_priority();
            if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dsp.run())) {
                let msg = p
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".into());
                log::error!("dsp thread panicked: {msg}");
                panic_shared.dsp_panicked.store(true, Ordering::Release);
                if !panic_shared.stop.load(Ordering::Acquire) {
                    let hook = panic_shared.dsp_panic_hook.lock().ok().and_then(|h| h.clone());
                    if let Some(h) = hook {
                        h(msg);
                    }
                }
            }
        })
        .expect("spawn dsp thread");
    PipelineParts { capture, render, monitor, dsp: handle, cmds: tx }
}

fn boost_thread_priority() {
    use windows::core::w;
    use windows::Win32::System::Threading::AvSetMmThreadCharacteristicsW;
    let mut idx = 0u32;
    // SAFETY: valid task name/out-pointer; the registration lives until the thread exits.
    let _ = unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut idx) };
}

/// Running pipeline bound to real devices.
pub struct Pipeline {
    capture: Option<resona_audio_io::CaptureStream>,
    render: Option<resona_audio_io::RenderStream>,
    monitor: Option<resona_audio_io::RenderStream>,
    dsp: Option<JoinHandle<()>>,
    pub cmds: Sender<DspCmd>,
    pub shared: Arc<Shared>,
    pub info: PipelineInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct PipelineInfo {
    pub input: resona_audio_io::StreamInfo,
    pub output: resona_audio_io::StreamInfo,
    pub monitor: Option<resona_audio_io::StreamInfo>,
    pub jitter_ms: f32,
}

pub struct DeviceConfig {
    pub input: resona_audio_io::StreamConfig,
    pub output: resona_audio_io::StreamConfig,
    pub monitor: Option<resona_audio_io::StreamConfig>,
    pub jitter_ms: f32,
}

impl Pipeline {
    pub fn start<E, M>(transport: Arc<Transport>, shared: Arc<Shared>, layout: Layout, dev: DeviceConfig, on_device_error: E, on_monitor_lost: M) -> Result<Self, resona_audio_io::AudioError>
    where
        E: Fn(String) + Send + Sync + Clone + 'static,
        M: Fn(String) + Send + Sync + 'static,
    {
        shared.stop.store(false, Ordering::Release);
        shared.monitor_lost.store(false, Ordering::Release);
        shared.dsp_panicked.store(false, Ordering::Release);
        let parts = build(transport, shared.clone(), layout, dev.jitter_ms, dev.monitor.is_some());
        let PipelineParts { mut capture, mut render, monitor, dsp, cmds } = parts;
        {
            let hook: Arc<dyn Fn(String) + Send + Sync> = {
                let e = on_device_error.clone();
                Arc::new(move |m| e(format!("dsp: {m}")))
            };
            if let Ok(mut h) = shared.dsp_panic_hook.lock() {
                *h = Some(hook.clone());
            }
            // The thread may have died before the hook was in place.
            if shared.dsp_panicked.load(Ordering::Acquire) {
                hook("dsp thread panicked during startup".into());
            }
        }
        let stop_all = |shared: &Arc<Shared>, dsp: JoinHandle<()>| {
            shared.stop.store(true, Ordering::Release);
            let _ = dsp.join();
        };
        let e1 = on_device_error.clone();
        let render_stream = match resona_audio_io::RenderStream::start(dev.output, move |out| render.process(out), move |e| e1(format!("output: {e}"))) {
            Ok(s) => s,
            Err(e) => {
                stop_all(&shared, dsp);
                return Err(e);
            }
        };
        let monitor_stream = match (dev.monitor, monitor) {
            (Some(cfg), Some(mut side)) => {
                // A failing monitor only silences itself; the main voice keeps running.
                let lost_shared = shared.clone();
                match resona_audio_io::RenderStream::start(cfg, move |out| side.process(out), move |e| {
                    lost_shared.monitor_lost.store(true, Ordering::Release);
                    on_monitor_lost(format!("monitor output lost: {e}"));
                }) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        log::warn!("monitor output unavailable: {e}");
                        None
                    }
                }
            }
            _ => None,
        };
        let e3 = on_device_error.clone();
        let capture_stream = match resona_audio_io::CaptureStream::start_timed(dev.input, move |x, qpc| capture.process_timed(x, qpc), move |e| e3(format!("input: {e}"))) {
            Ok(s) => s,
            Err(e) => {
                drop(render_stream);
                drop(monitor_stream);
                stop_all(&shared, dsp);
                return Err(e);
            }
        };
        let info = PipelineInfo {
            input: capture_stream.info().clone(),
            output: render_stream.info().clone(),
            monitor: monitor_stream.as_ref().map(|m| m.info().clone()),
            jitter_ms: dev.jitter_ms,
        };
        Ok(Self { capture: Some(capture_stream), render: Some(render_stream), monitor: monitor_stream, dsp: Some(dsp), cmds, shared, info })
    }

    /// What waits in the output device's buffer in front of a sample handed over now, in ms
    /// (`None` until the device has run). Measured, because it depends on the driver: one period
    /// where the device wakes us after taking its audio, two where it wakes us before.
    pub fn output_queue_ms(&self) -> Option<f32> {
        let frames = self.render.as_ref()?.queued_frames();
        (frames > 0).then(|| frames as f32 * 1000.0 / RATE as f32)
    }

    pub fn stop(&mut self) {
        if let Some(c) = self.capture.take() {
            c.stop();
        }
        if let Some(r) = self.render.take() {
            r.stop();
        }
        if let Some(m) = self.monitor.take() {
            m.stop();
        }
        self.shared.stop.store(true, Ordering::Release);
        if let Some(d) = self.dsp.take() {
            if d.join().is_err() {
                log::error!("dsp thread join failed");
            }
        }
        if let Ok(mut h) = self.shared.dsp_panic_hook.lock() {
            *h = None;
        }
        self.shared.fx.detach();
        self.shared.player.detach();
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Small helper for waiting in tests and supervisors.
pub fn sleep_ms(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(p: &mut rtrb::Producer<f32>, n: usize) {
        for _ in 0..n {
            p.push(0.1).unwrap();
        }
    }

    /// Everything the capture side sent to the engine so far, as one stream.
    fn drain(t: &Transport) -> Vec<f32> {
        let mut all = Vec::new();
        let mut buf = vec![0.0; Transport::IN_SLOT];
        while let Some(h) = t.ring_in.pop(&mut buf) {
            all.extend_from_slice(&buf[..h.n]);
        }
        all
    }

    #[test]
    fn capture_runs_in_whole_frames_whatever_the_packet_size() {
        // Noise suppression in a chain costs one frame only when the chain gets whole frames.
        // Devices do not all deliver 480-sample packets (low-latency mode: 128), so the capture
        // side re-frames. The engine must receive the same audio either way.
        let layout = Layout { model_sr: 48_000, block_in: 960, block_out: 2880, out_len: 3840, crossfade: 480, search: 480, nominal_offset: 240 };
        let x: Vec<f32> = (0..48_000).map(|i| 0.3 * (i as f32 * 0.02).sin() + 0.1 * (i as f32 * 0.31).sin()).collect();
        let mut sent = Vec::new();
        for (k, sizes) in [vec![480usize], vec![128], vec![441, 7, 1000, 333]].into_iter().enumerate() {
            let shared = Arc::new(Shared::default());
            let fx = serde_json::from_value(serde_json::json!({
                "input": {"slots": [{"id": 1, "kind": "denoise", "params": {"amount": 0.0}}]}
            }))
            .unwrap();
            shared.fx.update(fx).unwrap();
            let transport = Arc::new(Transport::create(&format!("Local\\resona-frames-{}-{k}", std::process::id())).unwrap());
            let parts = build(transport.clone(), shared.clone(), layout, 10.0, false);
            let mut cap = parts.capture;
            let mut i = 0;
            for n in sizes.iter().cycle() {
                if i + n > x.len() {
                    break;
                }
                cap.process(&x[i..i + n]);
                i += n;
            }
            assert_eq!(shared.fx.input_latency.load(Ordering::Relaxed), 480, "one frame, with {sizes:?} packets");
            sent.push(drain(&transport));
            shared.stop.store(true, Ordering::Release);
            parts.dsp.join().unwrap();
        }
        assert!(sent[0].len() >= 15 * 960, "blocks reached the engine");
        for other in &sent[1..] {
            let n = other.len().min(sent[0].len());
            assert!(n >= 14 * 960);
            assert_eq!(&other[..n], &sent[0][..n], "same audio for every packet size");
        }
    }

    /// Play `secs` of 60 ms blocks through a render side in 10 ms device periods. Block k is
    /// due at k * 60 ms and arrives `late(k)` ms after that. Returns the underruns counted in
    /// each second and the lowest FIFO level seen in each second (samples).
    fn play(r: &mut RenderSide, tx: &mut rtrb::Producer<f32>, shared: &Shared, secs: usize, late: impl Fn(usize) -> usize) -> (Vec<u64>, Vec<usize>) {
        let mut out = [0.0f32; 480];
        let (mut per_sec, mut floors) = (Vec::new(), Vec::new());
        let mut next = 0usize;
        for sec in 0..secs {
            let before = shared.underruns.load(Ordering::Relaxed);
            let mut floor = usize::MAX;
            for tick in sec * 100..(sec + 1) * 100 {
                while next * 60 + late(next) <= tick * 10 {
                    feed(tx, 2880);
                    next += 1;
                }
                floor = floor.min(tx.buffer().capacity() - tx.slots());
                r.process(&mut out);
            }
            per_sec.push(shared.underruns.load(Ordering::Relaxed) - before);
            floors.push(floor);
        }
        (per_sec, floors)
    }

    #[test]
    fn a_gpu_spike_every_few_seconds_drops_out_once_not_every_time() {
        // A game sharing the GPU: most blocks take 10 ms, one in fifty (every 3 s) takes 50.
        let shared = Arc::new(Shared::default());
        let (mut tx, rx) = rtrb::RingBuffer::new(RATE);
        let base = 10 * RATE / 1000;
        let mut r = RenderSide::new(rx, base, ADAPT_MAX.max(2880), None, shared.clone(), true);
        feed(&mut tx, base); // the DSP thread's start-up cushion
        let spiky = |k: usize| if k % 50 == 49 { 50 } else { 10 };
        let (drops, _) = play(&mut r, &mut tx, &shared, 60, spiky);
        // The first spike is a surprise. After it the buffer must remember how late a block can
        // be for longer than the spikes are apart, instead of trimming back within a second
        // and running dry at each of the 19 that follow.
        assert!(drops.iter().sum::<u64>() <= 2, "dropouts per second: {drops:?}");
        assert_eq!(drops[10..].iter().sum::<u64>(), 0, "still dropping out after settling: {drops:?}");
    }

    #[test]
    fn latency_comes_back_soon_after_the_spikes_stop() {
        let shared = Arc::new(Shared::default());
        let (mut tx, rx) = rtrb::RingBuffer::new(RATE);
        let base = 10 * RATE / 1000;
        let mut r = RenderSide::new(rx, base, ADAPT_MAX.max(2880), None, shared.clone(), true);
        feed(&mut tx, base);
        // 20 s of spikes (blocks 0..333), then calm.
        let late = |k: usize| if k < 333 && k % 50 == 49 { 50 } else { 10 };
        let (_, floors) = play(&mut r, &mut tx, &shared, 50, late);
        let during = floors[15];
        let after = *floors[40..].iter().max().unwrap();
        assert!(during >= base + 30 * RATE / 1000, "holds headroom for the next spike while they come: {during}");
        // Calm again: within 20 s the buffer is back at its configured minimum (it used to take
        // 20 s to start and then 3 s per ms).
        assert!(after <= base + CONTROL_SLACK + 480, "floor {after} samples 20 s after the last spike");
        assert_eq!(r.prefill, base);
    }

    #[test]
    fn jitter_target_adapts_to_repeated_underruns_and_relaxes() {
        let shared = Arc::new(Shared::default());
        let (mut tx, rx) = rtrb::RingBuffer::new(RATE);
        let base = 10 * RATE / 1000;
        let mut r = RenderSide::new(rx, base, ADAPT_MAX, None, shared.clone(), true);
        let mut out = [0.0f32; 480];
        let underruns = || shared.underruns.load(Ordering::Relaxed);
        let run_dry = |r: &mut RenderSide, tx: &mut rtrb::Producer<f32>| {
            let mut out = [0.0f32; 480];
            let before = underruns();
            feed(tx, r.prefill + 240);
            while underruns() == before {
                r.process(&mut out);
            }
        };
        // Start-up: an underrun in the first seconds is refilled and otherwise ignored.
        run_dry(&mut r, &mut tx);
        assert_eq!((underruns(), r.prefill, r.hold), (1, base, 0));
        // Steady supply past the grace period.
        feed(&mut tx, base);
        for _ in 0..(5 * RATE / 480) {
            feed(&mut tx, 480);
            r.process(&mut out);
        }
        // A first underrun buys headroom at the current target; it does not raise the target.
        run_dry(&mut r, &mut tx);
        assert_eq!((underruns(), r.prefill, r.hold), (2, base, base));
        // Another one soon after means that was not enough: now the target grows.
        run_dry(&mut r, &mut tx);
        assert_eq!((underruns(), r.prefill), (3, base + ADAPT_UP));
        // Steady supply for 40 s: the target eases back to the configured minimum.
        feed(&mut tx, r.prefill);
        for _ in 0..(40 * RATE / 480) {
            feed(&mut tx, 480);
            r.process(&mut out);
        }
        assert_eq!((underruns(), r.prefill), (3, base));
        // Underruns in quick succession never push it past the cap.
        for _ in 0..20 {
            run_dry(&mut r, &mut tx);
        }
        assert_eq!(r.prefill, base + ADAPT_MAX);
    }

}
