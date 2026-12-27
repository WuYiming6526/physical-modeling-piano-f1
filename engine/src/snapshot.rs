//! Deterministic, zero-allocation-restore dynamic state snapshots for `Engine` and `BassBoost`.
//!
//! Excludes read-only physical tables (`pow_tab`, `Soundboard::rads/modes`, `Leveling`,
//! static string designs) and captures every dynamic delay line, resonator, hammer,
//! damper, coupling matrix, room buffer, and ordering state needed for bit-exact
//! Warm-start synthesis.

use crate::bank::{Bank, Lines, CHUNK, KPB, L};
use crate::design::{MAX_AP, MAX_BQ, MAX_STRINGS, NKEYS, NZONES};
use crate::engine::Engine;
use crate::post::BassBoost;
use crate::room::{Room, NF};
use crate::simd::F4;
use crate::soundboard::{Soundboard, NOUT};
use crate::voice::Voice;

const NL_ROOM: usize = 8;
const ZSPAN: usize = 4;

#[derive(Clone)]
pub struct HammerSnapshot {
    pub active: bool,
    pub y: f64,
    pub v: f64,
    pub t: u32,
    pub contact_samples: u32,
    pub peak_force: f64,
}

#[derive(Clone)]
pub struct LongitudinalSnapshot {
    pub on: bool,
    pub sr: f64,
    pub si: f64,
    pub hp_s: f64,
    pub peak: f64,
    pub count: u32,
    pub phase: u32,
    pub held: f64,
}

#[derive(Clone)]
pub struct VoiceSnapshot {
    pub is_light: bool,
    pub sc: [f64; 2],
    pub lever: f64,
    pub struck: bool,
    pub e_last: f64,
    pub e_peak: f64,
    pub hammer: HammerSnapshot,
    pub ys: [f64; MAX_STRINGS],
    pub xi_prev: [f64; MAX_STRINGS],
    pub f_prev: [f64; MAX_STRINGS],
    pub long: LongitudinalSnapshot,
    pub damp_target: f64,
    pub held: bool,
    pub active: bool,
    pub keep_alive: bool,
    pub e_sum: f64,
    pub e_cnt: usize,
    pub quiet: usize,
    pub bridge: f64,
    pub morph_sr: Vec<F4>,
    pub morph_si: Vec<F4>,
    pub morph_fade: f64,
}

#[derive(Clone)]
pub struct BankSnapshot {
    pub nap: usize,
    pub nbq: usize,
    pub ap_a: [[F4; MAX_STRINGS]; MAX_AP],
    pub ap_s: [[F4; MAX_STRINGS]; MAX_AP],
    pub bq0: [[F4; MAX_STRINGS]; MAX_BQ],
    pub bq1: [[F4; MAX_STRINGS]; MAX_BQ],
    pub bs1: [[F4; MAX_STRINGS]; MAX_BQ],
    pub bs2: [[F4; MAX_STRINGS]; MAX_BQ],
    pub loss_g: [F4; MAX_STRINGS],
    pub loss_p: [F4; MAX_STRINGS],
    pub loss_s: [F4; MAX_STRINGS],
    pub eta: [F4; MAX_STRINGS],
    pub frac_s: [F4; MAX_STRINGS],
    pub w: [F4; MAX_STRINGS],
    pub wn: [f32; L],
    pub dg: F4,
    pub dg_tgt: F4,
    pub hp_s: F4,
    pub lp_s: F4,
    pub gl: F4,
    pub gr: F4,
    pub e_acc: F4,
    pub wz: [F4; ZSPAN],
    pub sc: [[f64; 2]; KPB],
    pub long_sc: [[f64; 2]; KPB],
    pub(crate) lines: [Lines; 2 * MAX_STRINGS],
    pub pos: u32,
    pub room: u32,
    pub buf: Vec<f32>,
    pub kap: [usize; KPB],
    pub kbq: [usize; KPB],
    pub kblk: [usize; KPB],
    pub blk: usize,
    pub active: [bool; KPB],
    pub n_active: usize,
    pub long_on: [bool; KPB],
    pub xk: [[f32; KPB]; CHUNK],
    pub a_done: usize,
    pub b_done: usize,
    pub vb: [[f32; CHUNK]; KPB],
}

#[derive(Clone)]
pub struct SoundboardSnapshot {
    pub qr: Vec<F4>,
    pub qi: Vec<F4>,
    pub h: [f64; NZONES],
    pub peak: f32,
    pub count: u32,
    pub quiet: bool,
}

#[derive(Clone)]
pub struct RoomSnapshot {
    pub bufs: [Vec<f32>; NF],
    pub wpos: usize,
    pub er_s: [f32; 2],
    pub lines: [Vec<f32>; NL_ROOM],
    pub pos: [usize; NL_ROOM],
    pub lp: [f32; NL_ROOM],
    pub peak: f32,
    pub count: u32,
    pub quiet: bool,
}

#[derive(Clone, Copy, Default)]
pub struct BassBoostSnapshot {
    pub shelf_s: [[f64; 2]; 2],
    pub hp_s: [[f64; 2]; 2],
    pub gain: f64,
    pub min_gain: f64,
}

#[derive(Clone)]
pub struct EngineSnapshot {
    pub fs: f64,
    pub reference_pitch_hz: f64,
    pub voices: Vec<VoiceSnapshot>,
    pub banks: Vec<BankSnapshot>,
    pub active: Vec<usize>,
    pub pending: Vec<usize>,
    pub board: SoundboardSnapshot,
    pub room: RoomSnapshot,
    pub pedal: bool,
    pub idle: bool,
    pub dirty: bool,
    pub k_mat: [[f64; NZONES]; NZONES],
    pub p_mat: [[f64; NZONES]; NZONES],
    pub q_mat: [[f64; NZONES]; NZONES],
    pub knock_buf: Vec<f32>,
    pub knock_pos: usize,
    pub knock_left: usize,
    pub stale: Vec<bool>,
    pub stale_left: usize,
    pub retune_clock: usize,
    pub last_hammer_velocity: f64,
    pub dip_s: [f32; NOUT],
    pub vz: [[f32; CHUNK]; NZONES],
    pub rad: [[f32; CHUNK]; NOUT],
}

impl VoiceSnapshot {
    fn from_voice(v: &Voice) -> Self {
        VoiceSnapshot {
            is_light: v.is_light,
            sc: v.sc,
            lever: v.lever,
            struck: v.struck,
            e_last: v.e_last,
            e_peak: v.e_peak,
            hammer: HammerSnapshot {
                active: v.hammer.active,
                y: v.hammer.y,
                v: v.hammer.v,
                t: v.hammer.t,
                contact_samples: v.hammer.contact_samples,
                peak_force: v.hammer.peak_force,
            },
            ys: v.ys,
            xi_prev: v.xi_prev,
            f_prev: v.f_prev,
            long: LongitudinalSnapshot {
                on: v.long.on,
                sr: v.long.sr,
                si: v.long.si,
                hp_s: v.long.hp_s,
                peak: v.long.peak,
                count: v.long.count,
                phase: v.long.phase,
                held: v.long.held,
            },
            damp_target: v.damp_target,
            held: v.held,
            active: v.active,
            keep_alive: v.keep_alive,
            e_sum: v.e_sum,
            e_cnt: v.e_cnt,
            quiet: v.quiet,
            bridge: v.bridge,
            morph_sr: v.morph.blocks.iter().map(|b| b.sr).collect(),
            morph_si: v.morph.blocks.iter().map(|b| b.si).collect(),
            morph_fade: v.morph_fade,
        }
    }

    fn restore_to(&self, v: &mut Voice) {
        v.is_light = self.is_light;
        v.sc = self.sc;
        v.lever = self.lever;
        v.struck = self.struck;
        v.e_last = self.e_last;
        v.e_peak = self.e_peak;
        v.hammer.active = self.hammer.active;
        v.hammer.y = self.hammer.y;
        v.hammer.v = self.hammer.v;
        v.hammer.t = self.hammer.t;
        v.hammer.contact_samples = self.hammer.contact_samples;
        v.hammer.peak_force = self.hammer.peak_force;
        v.ys = self.ys;
        v.xi_prev = self.xi_prev;
        v.f_prev = self.f_prev;
        v.long.on = self.long.on;
        v.long.sr = self.long.sr;
        v.long.si = self.long.si;
        v.long.hp_s = self.long.hp_s;
        v.long.peak = self.long.peak;
        v.long.count = self.long.count;
        v.long.phase = self.long.phase;
        v.long.held = self.long.held;
        v.damp_target = self.damp_target;
        v.held = self.held;
        v.active = self.active;
        v.keep_alive = self.keep_alive;
        v.e_sum = self.e_sum;
        v.e_cnt = self.e_cnt;
        v.quiet = self.quiet;
        v.bridge = self.bridge;
        assert_eq!(v.morph.blocks.len(), self.morph_sr.len());
        for ((b, &sr), &si) in v.morph.blocks.iter_mut().zip(&self.morph_sr).zip(&self.morph_si) {
            b.sr = sr;
            b.si = si;
        }
        v.morph_fade = self.morph_fade;
    }
}

impl BankSnapshot {
    fn from_bank(b: &Bank) -> Self {
        BankSnapshot {
            nap: b.nap,
            nbq: b.nbq,
            ap_a: b.ap_a,
            ap_s: b.ap_s,
            bq0: b.bq0,
            bq1: b.bq1,
            bs1: b.bs1,
            bs2: b.bs2,
            loss_g: b.loss_g,
            loss_p: b.loss_p,
            loss_s: b.loss_s,
            eta: b.eta,
            frac_s: b.frac_s,
            w: b.w,
            wn: b.wn,
            dg: b.dg,
            dg_tgt: b.dg_tgt,
            hp_s: b.hp_s,
            lp_s: b.lp_s,
            gl: b.gl,
            gr: b.gr,
            e_acc: b.e_acc,
            wz: b.wz,
            sc: b.sc,
            long_sc: b.long_sc,
            lines: b.lines,
            pos: b.pos,
            room: b.room,
            buf: b.buf.clone(),
            kap: b.kap,
            kbq: b.kbq,
            kblk: b.kblk,
            blk: b.blk,
            active: b.active,
            n_active: b.n_active,
            long_on: b.long_on,
            xk: b.xk,
            a_done: b.a_done,
            b_done: b.b_done,
            vb: b.vb,
        }
    }

    fn restore_to(&self, b: &mut Bank) {
        b.nap = self.nap;
        b.nbq = self.nbq;
        b.ap_a = self.ap_a;
        b.ap_s = self.ap_s;
        b.bq0 = self.bq0;
        b.bq1 = self.bq1;
        b.bs1 = self.bs1;
        b.bs2 = self.bs2;
        b.loss_g = self.loss_g;
        b.loss_p = self.loss_p;
        b.loss_s = self.loss_s;
        b.eta = self.eta;
        b.frac_s = self.frac_s;
        b.w = self.w;
        b.wn = self.wn;
        b.dg = self.dg;
        b.dg_tgt = self.dg_tgt;
        b.hp_s = self.hp_s;
        b.lp_s = self.lp_s;
        b.gl = self.gl;
        b.gr = self.gr;
        b.e_acc = self.e_acc;
        b.wz = self.wz;
        b.sc = self.sc;
        b.long_sc = self.long_sc;
        b.lines = self.lines;
        b.pos = self.pos;
        b.room = self.room;
        assert_eq!(b.buf.len(), self.buf.len());
        b.buf.copy_from_slice(&self.buf);
        b.kap = self.kap;
        b.kbq = self.kbq;
        b.kblk = self.kblk;
        b.blk = self.blk;
        b.active = self.active;
        b.n_active = self.n_active;
        b.long_on = self.long_on;
        b.xk = self.xk;
        b.a_done = self.a_done;
        b.b_done = self.b_done;
        b.vb = self.vb;
    }
}

impl SoundboardSnapshot {
    fn from_board(sb: &Soundboard) -> Self {
        SoundboardSnapshot {
            qr: sb.blocks.iter().map(|b| b.qr).collect(),
            qi: sb.blocks.iter().map(|b| b.qi).collect(),
            h: sb.h,
            peak: sb.peak,
            count: sb.count,
            quiet: sb.quiet,
        }
    }

    fn restore_to(&self, sb: &mut Soundboard) {
        assert_eq!(sb.blocks.len(), self.qr.len());
        for ((b, &qr), &qi) in sb.blocks.iter_mut().zip(&self.qr).zip(&self.qi) {
            b.qr = qr;
            b.qi = qi;
        }
        sb.h = self.h;
        sb.peak = self.peak;
        sb.count = self.count;
        sb.quiet = self.quiet;
    }
}

impl RoomSnapshot {
    fn from_room(r: &Room) -> Self {
        RoomSnapshot {
            bufs: r.bufs.clone(),
            wpos: r.wpos,
            er_s: r.er_s,
            lines: r.lines.clone(),
            pos: r.pos,
            lp: r.lp,
            peak: r.peak,
            count: r.count,
            quiet: r.quiet,
        }
    }

    fn restore_to(&self, r: &mut Room) {
        for (dst, src) in r.bufs.iter_mut().zip(&self.bufs) {
            assert_eq!(dst.len(), src.len());
            dst.copy_from_slice(src);
        }
        r.wpos = self.wpos;
        r.er_s = self.er_s;
        for (dst, src) in r.lines.iter_mut().zip(&self.lines) {
            assert_eq!(dst.len(), src.len());
            dst.copy_from_slice(src);
        }
        r.pos = self.pos;
        r.lp = self.lp;
        r.peak = self.peak;
        r.count = self.count;
        r.quiet = self.quiet;
    }
}

impl EngineSnapshot {
    /// Approximate heap + inline dynamic byte footprint of the snapshot.
    pub fn byte_size_approx(&self) -> usize {
        let mut total = core::mem::size_of::<Self>()
            + self.voices.capacity() * core::mem::size_of::<VoiceSnapshot>()
            + self.banks.capacity() * core::mem::size_of::<BankSnapshot>()
            + (self.active.capacity() + self.pending.capacity()) * core::mem::size_of::<usize>()
            + self.knock_buf.capacity() * 4
            + self.stale.capacity()
            + (self.board.qr.capacity() + self.board.qi.capacity()) * core::mem::size_of::<F4>();
        for v in &self.voices {
            total += (v.morph_sr.capacity() + v.morph_si.capacity()) * core::mem::size_of::<F4>();
        }
        for b in &self.banks {
            total += b.buf.capacity() * 4;
        }
        for b in &self.room.bufs {
            total += b.capacity() * 4;
        }
        for l in &self.room.lines {
            total += l.capacity() * 4;
        }
        total
    }
}

impl Engine {
    pub fn save_snapshot(&self) -> EngineSnapshot {
        EngineSnapshot {
            fs: self.fs,
            reference_pitch_hz: self.reference_pitch_hz,
            voices: self.voices.iter().map(VoiceSnapshot::from_voice).collect(),
            banks: self.banks.iter().map(BankSnapshot::from_bank).collect(),
            active: self.active.clone(),
            pending: self.pending.clone(),
            board: SoundboardSnapshot::from_board(&self.board),
            room: RoomSnapshot::from_room(&self.room),
            pedal: self.pedal,
            idle: self.idle,
            dirty: self.dirty,
            k_mat: self.k_mat,
            p_mat: self.p_mat,
            q_mat: self.q_mat,
            knock_buf: self.knock_buf.clone(),
            knock_pos: self.knock_pos,
            knock_left: self.knock_left,
            stale: self.stale.clone(),
            stale_left: self.stale_left,
            retune_clock: self.retune_clock,
            last_hammer_velocity: self.last_hammer_velocity,
            dip_s: self.dip_s,
            vz: self.vz,
            rad: self.rad,
        }
    }

    pub fn load_snapshot(&mut self, snap: &EngineSnapshot) {
        assert_eq!(self.fs.to_bits(), snap.fs.to_bits(), "sample_rate mismatch");
        assert_eq!(
            self.reference_pitch_hz.to_bits(),
            snap.reference_pitch_hz.to_bits(),
            "reference_pitch mismatch"
        );
        assert_eq!(self.voices.len(), NKEYS);
        assert_eq!(snap.voices.len(), NKEYS);
        for (v, sv) in self.voices.iter_mut().zip(&snap.voices) {
            sv.restore_to(v);
        }
        assert_eq!(self.banks.len(), snap.banks.len());
        for (b, sb) in self.banks.iter_mut().zip(&snap.banks) {
            sb.restore_to(b);
        }
        self.active.clear();
        self.active.extend_from_slice(&snap.active);
        self.pending.clear();
        self.pending.extend_from_slice(&snap.pending);
        snap.board.restore_to(&mut self.board);
        snap.room.restore_to(&mut self.room);
        self.pedal = snap.pedal;
        self.idle = snap.idle;
        self.dirty = snap.dirty;
        self.k_mat = snap.k_mat;
        self.p_mat = snap.p_mat;
        self.q_mat = snap.q_mat;
        assert_eq!(self.knock_buf.len(), snap.knock_buf.len());
        self.knock_buf.copy_from_slice(&snap.knock_buf);
        self.knock_pos = snap.knock_pos;
        self.knock_left = snap.knock_left;
        assert_eq!(self.stale.len(), snap.stale.len());
        self.stale.copy_from_slice(&snap.stale);
        self.stale_left = snap.stale_left;
        self.retune_clock = snap.retune_clock;
        self.last_hammer_velocity = snap.last_hammer_velocity;
        self.dip_s = snap.dip_s;
        self.vz = snap.vz;
        self.rad = snap.rad;
    }
}

impl BassBoost {
    pub fn save_snapshot(&self) -> BassBoostSnapshot {
        BassBoostSnapshot {
            shelf_s: self.shelf.s,
            hp_s: self.hp.s,
            gain: self.gain,
            min_gain: self.min_gain,
        }
    }

    pub fn load_snapshot(&mut self, snap: &BassBoostSnapshot) {
        self.shelf.s = snap.shelf_s;
        self.hp.s = snap.hp_s;
        self.gain = snap.gain;
        self.min_gain = snap.min_gain;
    }
}
