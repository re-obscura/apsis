use super::*;

pub(super) fn expert_slot_bytes(exp_sizes: &[[usize; 3]], layer: usize) -> u64 {
    exp_sizes
        .get(layer)
        .map(|s| (s.iter().sum::<usize>() as u64 + 255) & !255)
        .unwrap_or(1)
        .max(1)
}

pub(super) static GLOBAL_SLOTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_GLOBAL_SLOTS: default off (0/false/off/unset = equal-VRAM-per-class partitioning).
pub(super) fn global_slots_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub(super) fn global_slots_on() -> bool {
    *GLOBAL_SLOTS.get_or_init(|| global_slots_parse(std::env::var("LMX_GLOBAL_SLOTS").ok().as_deref()))
}

/// Global density-optimal per-class expert slot counts from saved usage counts.
/// Ranks every non-dense `(layer, expert)` by `usage / class_size` (hits/MiB) and
/// greedily packs classes within `free` bytes, skipping classes that no longer fit.
/// Returns `None` when `usage` is missing, malformed, non-finite, negative, all zero,
/// or when no slot fits inside `free` (caller reverts to equal-VRAM-per-class layout).
pub(super) fn global_slot_counts(
    usage: &[f32],
    dense: &[bool],
    layer_class: &[usize],
    class_size: &[u64],
    ne: usize,
    free: u64,
) -> Option<Vec<usize>> {
    let nl = dense.len();
    if nl == 0
        || ne == 0
        || class_size.is_empty()
        || free == 0
        || layer_class.len() != nl
        || usage.len() != nl * ne
    {
        return None;
    }
    if !usage.iter().all(|x| x.is_finite() && *x >= 0.0) {
        return None;
    }
    let mib_denom = (1u64 << 20) as f32;
    let mut ranked: Vec<(f32, usize, usize)> = Vec::with_capacity(nl * ne);
    let mut has_pos = false;
    for l in 0..nl {
        if dense[l] {
            continue;
        }
        let ci = layer_class[l];
        let cs = class_size.get(ci).copied()?;
        if cs == 0 {
            continue;
        }
        let mib = cs as f32 / mib_denom;
        let base = l * ne;
        for e in 0..ne {
            let k = base + e;
            let u = usage[k];
            if u > 0.0 {
                has_pos = true;
            }
            ranked.push((u / mib, k, ci));
        }
    }
    if !has_pos || ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut counts = vec![0usize; class_size.len()];
    let mut spent = 0u64;
    let min_cs = class_size.iter().copied().filter(|&s| s > 0).min()?;
    for (_, _, ci) in ranked {
        let cs = class_size[ci];
        if spent.saturating_add(cs) <= free {
            spent += cs;
            counts[ci] += 1;
            if free - spent < min_cs {
                break;
            }
        }
    }
    counts.iter().any(|&n| n > 0).then_some(counts)
}

/// LCNU probability estimate for one (layer, expert): EMA of "routed on this
/// layer visit" blended with smoothed visit frequency and prior nu/ne
/// (α=0.3, β=0.5, prior weight 4).
pub(super) fn lcnu_prob(ema: f32, freq: f32, visits: f32, prior: f32) -> f32 {
    0.5 * ema + 0.5 * (freq + 4.0 * prior) / (visits + 4.0)
}

/// One layer visit observation from the distinct routed experts (once per
/// expert per visit, not per token). Updates every expert's EMA and frequency.
pub(super) fn lcnu_observe<I: IntoIterator<Item = usize>>(
    ema: &mut [f32],
    freq: &mut [f32],
    visits: &mut [f32],
    once: &mut [bool],
    l: usize,
    ne: usize,
    routed: I,
) {
    if ema.is_empty() || l >= visits.len() || once.len() < ne {
        return;
    }
    visits[l] += 1.0;
    for b in once.iter_mut() {
        *b = false;
    }
    for e in routed {
        if e < ne {
            once[e] = true;
        }
    }
    let base = l * ne;
    for e in 0..ne {
        let k = base + e;
        let hit = once[e];
        ema[k] = 0.7 * ema[k] + if hit { 0.3 } else { 0.0 };
        if hit {
            freq[k] += 1.0;
        }
    }
}

/// Seed LCNU state from saved usage counts so warm-start ranks match prior heat.
pub(super) fn lcnu_seed(v: &[f32], ema: &mut [f32], freq: &mut [f32], visits: &mut [f32], nl: usize, ne: usize) {
    if v.len() < nl * ne || ema.len() < nl * ne || freq.len() < nl * ne || visits.len() < nl {
        return;
    }
    for l in 0..nl {
        let sum: f32 = v[l * ne..(l + 1) * ne].iter().sum();
        visits[l] = sum.max(1.0);
        for e in 0..ne {
            let k = l * ne + e;
            freq[k] = v[k];
            ema[k] = if sum > 0.0 { (v[k] / sum).clamp(0.0, 1.0) } else { 0.0 };
        }
    }
}

/// Expected hits per MiB of VRAM: a popular expert in a large slot must not
/// crowd out a cheaper expert with a higher hit density (GSQ-RCO mixed sizes).
pub(super) fn expert_density_w<W: Fn(usize) -> f32>(w: &W, exp_sizes: &[[usize; 3]], ne: usize, key: usize) -> f32 {
    let mib = expert_slot_bytes(exp_sizes, key / ne) as f32 / ((1u64 << 20) as f32);
    w(key) / mib
}

#[cfg(test)]
pub(super) fn expert_density(counts: &[f32], exp_sizes: &[[usize; 3]], ne: usize, key: usize) -> f32 {
    expert_density_w(&|k| counts[k], exp_sizes, ne, key)
}

/// Candidates for `warm_step` ordered by hits/MiB; picks respect slot class,
/// `ahead` keeps the prefetch order for the remaining dense candidates.
pub(super) fn warm_picks_w<W: Fn(usize) -> f32>(
    w: &W,
    exp_sizes: &[[usize; 3]],
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    mut free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut cand: Vec<usize> = (0..dense.len() * ne).filter(|k| !slot_of.contains_key(k) && !dense[k / ne]).collect();
    cand.sort_by(|a, b| {
        expert_density_w(w, exp_sizes, ne, *b)
            .total_cmp(&expert_density_w(w, exp_sizes, ne, *a))
            .then((a % ne).cmp(&(b % ne)))
            .then(a.cmp(b))
    });
    let mut picks = Vec::new();
    let mut ahead = Vec::new();
    for key in cand {
        let can_pick = picks.len() < max && !free.iter().all(|f| f.is_empty());
        if can_pick {
            if let Some(slot) = free[layer_class[key / ne]].pop() {
                picks.push((key, slot));
                continue;
            }
        }
        if ahead.len() < max {
            ahead.push(key);
        } else if !can_pick {
            break;
        }
    }
    (picks, ahead)
}

#[cfg(test)]
pub(super) fn warm_picks(
    counts: &[f32],
    exp_sizes: &[[usize; 3]],
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    warm_picks_w(&|k| counts[k], exp_sizes, ne, dense, layer_class, slot_of, max, free)
}

/// Resident expert slot with the lowest hits/MiB among slots accepted by `eligible`.
pub(super) fn density_victim_w<W: Fn(usize) -> f32, F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    w: &W,
    exp_sizes: &[[usize; 3]],
    ne: usize,
    eligible: F,
) -> Option<(usize, f32)> {
    owner
        .iter()
        .enumerate()
        .filter(|(s, o)| match o {
            Some(k) if *k != KV_OWN => eligible(*s, *k),
            _ => false,
        })
        .map(|(s, o)| (s, expert_density_w(w, exp_sizes, ne, o.unwrap())))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
}

pub(super) fn density_victim<F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    counts: &[f32],
    exp_sizes: &[[usize; 3]],
    ne: usize,
    eligible: F,
) -> Option<(usize, f32)> {
    density_victim_w(owner, &|k| counts[k], exp_sizes, ne, eligible)
}

/// Hits/MiB of `key` over the physical bytes of the slot it occupies.
pub(super) fn slot_density_w<W: Fn(usize) -> f32>(w: &W, key: usize, slot_bytes: u64) -> f32 {
    w(key) / (slot_bytes.max(1) as f32 / ((1u64 << 20) as f32))
}

/// Resident slot with the lowest hits/MiB counted against its physical slot bytes.
pub(super) fn density_victim_nested_w<W: Fn(usize) -> f32, F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    w: &W,
    slot_class: &[usize],
    class_size: &[u64],
    eligible: F,
) -> Option<(usize, f32)> {
    owner
        .iter()
        .enumerate()
        .filter(|(s, o)| match o {
            Some(k) if *k != KV_OWN => eligible(*s, *k),
            _ => false,
        })
        .map(|(s, o)| (s, slot_density_w(w, o.unwrap(), class_size[slot_class[s]])))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
}

/// Nested-class warm picks: a free slot of class `c` can host any candidate with
/// `layer_class <= c`. Slots are filled from smallest class upward with the
/// highest-weight fitting candidate (density over the occupied slot's bytes),
/// so small slots stay reserved for small experts.
pub(super) fn warm_picks_nested_w<W: Fn(usize) -> f32>(
    w: &W,
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut cand: Vec<usize> = (0..dense.len() * ne).filter(|k| !slot_of.contains_key(k) && !dense[k / ne]).collect();
    cand.sort_by(|a, b| w(*b).total_cmp(&w(*a)).then(a.cmp(b)));
    let mut used = vec![false; cand.len()];
    let mut picks = Vec::new();
    for (c, mut slots) in free.into_iter().enumerate() {
        if picks.len() >= max {
            break;
        }
        while let Some(s) = slots.pop() {
            if picks.len() >= max {
                break;
            }
            let Some(i) = cand.iter().enumerate().position(|(i, &k)| !used[i] && layer_class[k / ne] <= c) else { break };
            used[i] = true;
            picks.push((cand[i], s));
        }
    }
    let mut ahead = Vec::new();
    for (i, &k) in cand.iter().enumerate() {
        if !used[i] {
            if ahead.len() >= max {
                break;
            }
            ahead.push(k);
        }
    }
    (picks, ahead)
}


impl GpuModel {
    pub(super) fn set_slot(&mut self, key: usize, slot: Option<usize>) {
        match slot {
            Some(s) => {
                self.slot_of.insert(key, s);
            }
            None => {
                self.slot_of.remove(&key);
            }
        }
        if let Some(z) = self.zs.as_mut() {
            z.host_slot[key] = slot.map(|s| s as u32).unwrap_or(u32::MAX);
            z.dirty = true;
        }
    }

    pub fn cached_experts(&self) -> (usize, usize) {
        (self.slot_of.len(), self.slots.len())
    }

    pub fn usage(&self) -> (usize, usize, Vec<f32>) {
        let v = if self.life.iter().any(|x| *x > 0.0) { &self.life } else { &self.counts };
        (self.cpu.cfg.n_layer, self.dm.ne, v.clone())
    }

    pub fn settle_begin(&mut self) -> bool {
        let (a, b): (f32, f32) = (self.life.iter().sum(), self.counts.iter().sum());
        if a <= 0.0 || !self.exp_ok || self.slots.is_empty() {
            return false;
        }
        let mass = (200 * self.dm.nu * self.cpu.cfg.n_layer) as f32;
        let (wa, wb) = if b > 0.0 { (0.75 * mass / a, 0.25 * mass / b) } else { (mass / a, 0.0) };
        for (c, l) in self.counts.iter_mut().zip(&self.life) {
            *c = wa * l + wb * *c;
        }
        true
    }

    pub fn settle_step(&mut self, max: usize) -> Result<usize, String> {
        let n = self.trade(max, max, 1.1, 0.25, 0.25)?;
        self.g.flush_stage()?;
        Ok(n)
    }

    /// Residency priority key: raw counts when off, LCNU probability * scale when on.
    pub(super) fn weight(&self, key: usize) -> f32 {
        if self.lcnu {
            let ne = self.dm.ne;
            let prior = self.dm.nu as f32 / ne as f32;
            lcnu_prob(self.lcnu_ema[key], self.lcnu_freq[key], self.lcnu_visits[key / ne], prior) * self.lcnu_scale
        } else {
            self.counts[key]
        }
    }

    pub(super) fn weights(&self) -> Vec<f32> {
        if self.lcnu {
            let ne = self.dm.ne;
            let prior = self.dm.nu as f32 / ne as f32;
            (0..self.counts.len())
                .map(|k| lcnu_prob(self.lcnu_ema[k], self.lcnu_freq[k], self.lcnu_visits[k / ne], prior) * self.lcnu_scale)
                .collect()
        } else {
            self.counts.clone()
        }
    }

    pub(super) fn lcnu_visit<I: IntoIterator<Item = usize>>(&mut self, l: usize, routed: I) {
        if !self.lcnu {
            return;
        }
        let ne = self.dm.ne;
        let GpuModel { lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, .. } = self;
        lcnu_observe(lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, l, ne, routed);
    }

    pub fn set_usage(&mut self, v: &[f32]) {
        if v.len() == self.counts.len() {
            self.counts.copy_from_slice(v);
            self.life.copy_from_slice(v);
            if self.lcnu {
                let (nl, ne) = (self.lcnu_visits.len(), self.dm.ne);
                lcnu_seed(v, &mut self.lcnu_ema, &mut self.lcnu_freq, &mut self.lcnu_visits, nl, ne);
            }
        }
    }

    pub fn warm_step(&mut self, max: usize) -> Result<usize, String> {
        if !self.exp_ok || self.slot_of.len() >= self.exp_cap {
            return Ok(0);
        }
        let max = max.min(self.exp_cap - self.slot_of.len());
        let mut free: Vec<Vec<usize>> = vec![Vec::new(); self.slot_class.iter().max().map(|m| m + 1).unwrap_or(0)];
        for (s, o) in self.owner.iter().enumerate().rev() {
            if o.is_none() {
                free[self.slot_class[s]].push(s);
            }
        }
        if free.iter().all(|f| f.is_empty()) {
            return Ok(0);
        }
        let ne = self.dm.ne;
        let (picks, ahead) = if nested_on() {
            warm_picks_nested_w(&|k| self.weight(k), ne, &self.dense, &self.layer_class, &self.slot_of, max, free)
        } else {
            warm_picks_w(&|k| self.weight(k), &self.exp_sizes, ne, &self.dense, &self.layer_class, &self.slot_of, max, free)
        };
        let cpu = Arc::clone(&self.cpu);
        let bytes: Vec<&[u8]> = picks.iter().map(|p| p.0).chain(ahead.iter().copied()).flat_map(|k| cpu.expert_bytes(k / ne, k % ne)).collect();
        crate::os::prefetch(&bytes);
        if cfg!(target_os = "macos") {
            let moves: Vec<(vk::Buffer, u64, Vec<&[u8]>)> = picks.iter().map(|&(key, slot)| (self.slots[slot].1, self.slots[slot].2, cpu.expert_bytes(key / ne, key % ne).to_vec())).collect();
            self.g.stage_all(&moves)?;
        }
        for &(key, slot) in &picks {
            let parts = cpu.expert_bytes(key / ne, key % ne);
            let (_, buf, off) = self.slots[slot];
            if !cfg!(target_os = "macos") {
                self.g.stage(buf, off, &parts)?;
            }
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
        }
        self.g.flush_stage()?;
        for &(key, _) in &picks {
            crate::os::release(&cpu.expert_bytes(key / ne, key % ne));
        }
        Ok(picks.len())
    }

    /// Reset per-request timing counters (called between prefill and decode).
    pub fn reset_timers(&mut self) {
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
    }

    pub fn take_stats(&mut self, tokens: usize) -> String {
        let n = tokens.max(1) as f64;
        let s = format!(
            "forward {:.1} ms (submit {:.1} · fence {:.1} · GPU wait {:.1} · CPU experts {:.1} [{} slow calls, {:.0} ms] · host {:.1} · other {:.1}) · cache upkeep {:.1} ms per token · cache {}/{} · hit rate {:.0}% ({} hits, {} misses, {} streamed) · {} swaps · {} redone · {} answers late · {:.0}% of experts shared between words",
            self.t_fwd * 1000.0 / n,
            self.g.t_submit * 1000.0 / n,
            self.g.t_fence * 1000.0 / n,
            self.t_gpu * 1000.0 / n,
            self.t_experts * 1000.0 / n,
            self.slow_calls,
            self.t_slow * 1000.0,
            self.t_host * 1000.0 / n,
            (self.t_fwd - self.t_gpu - self.t_experts - self.t_host) * 1000.0 / n,
            self.t_maint * 1000.0 / n,
            self.slot_of.len(),
            self.slots.len(),
            100.0 * self.hits as f64 / (self.hits + self.misses).max(1) as f64,
            self.hits,
            self.misses,
            self.streamed,
            self.swaps,
            self.zs.as_ref().map(|z| z.redo).unwrap_or(0),
            self.n_late,
            100.0 - 100.0 * self.n_uniq as f64 / self.n_pick.max(1) as f64
        );
        let mut s = s;
        if self.moe_stats {
            use std::sync::atomic::Ordering::Relaxed;
            let c = DBG_CALLS.swap(0, Relaxed);
            let it = DBG_ITEMS.swap(0, Relaxed);
            let pr = DBG_PAIRS.swap(0, Relaxed);
            let on = DBG_ONE.swap(0, Relaxed);
            s.push_str(&format!(" · moe_batch {} calls, {} items ({:.1}/call), {} pairs ({:.1}/item), {} pc1", c, it, it as f64 / c.max(1) as f64, pr, pr as f64 / it.max(1) as f64, on));
            let mut h = String::new();
            for k in 0..8 {
                let a = DBG_B[k].swap(0, Relaxed);
                let b = DBG_BP[k].swap(0, Relaxed);
                if a > 0 { h.push_str(&format!(" [{}-{}]:{}i/{}p", k * 8 + 1, k * 8 + 8, a, b)); }
            }
            s.push_str(&format!(" · pc{}", h));
        }
        self.n_late = 0;
        self.n_pick = 0;
        self.n_uniq = 0;
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
        self.hits = 0;
        self.misses = 0;
        self.streamed = 0;
        self.swaps = 0;
        s
    }

    pub fn maintain_n(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let t0 = Instant::now();
        let r = self.maintain_inner(n_tok, max_swaps);
        self.t_maint += t0.elapsed().as_secs_f64();
        r
    }

    pub(super) fn maintain_inner(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let decay = decay_value().powi(n_tok as i32);
        for c in self.counts.iter_mut() {
            *c *= decay;
        }
        // LCNU (ema, freq, visits) is cumulative; recency comes from the EMA on each layer visit.
        if self.writing {
            let slow = 0.9995f32.powi(n_tok as i32);
            for c in self.life.iter_mut() {
                *c *= slow;
            }
        }
        if self.slots.is_empty() || max_swaps == 0 || !self.exp_ok {
            return Ok(());
        }
        let most = if self.writing { self.swap_most.max(max_swaps) } else { max_swaps };
        self.trade(max_swaps, most, 1.5, 0.5, 4.0)?;
        if self.writing {
            self.g.barrier();
            return Ok(());
        }
        self.g.flush_stage()
    }

    pub(super) fn trade(&mut self, sure: usize, most: usize, times: f32, plus: f32, extra: f32) -> Result<usize, String> {
        let ne = self.dm.ne;
        let weights = self.weights();
        let w = |k| weights[k];
        let nested = nested_on();
        let mut cand: Vec<(f32, usize)> = (0..self.counts.len())
            .filter(|k| w(*k) > 0.5 && !self.slot_of.contains_key(k))
            .map(|k| (if nested { w(k) } else { expert_density_w(&w, &self.exp_sizes, ne, k) }, k))
            .collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        cand.truncate(most);
        let mut free: Vec<Vec<usize>> = Vec::new();
        if nested {
            free = vec![Vec::new(); self.class_size.len()];
            for (s, o) in self.owner.iter().enumerate().rev() {
                if o.is_none() {
                    free[self.slot_class[s]].push(s);
                }
            }
        }
        let cpu = Arc::clone(&self.cpu);
        let mut moves: Vec<(vk::Buffer, u64, Vec<&[u8]>)> = Vec::new();
        for (i, (cnt, key)) in cand.into_iter().enumerate() {
            let kc = self.layer_class[key / ne];
            let mib = expert_slot_bytes(&self.exp_sizes, key / ne) as f32 / ((1u64 << 20) as f32);
            let room = self.slot_of.len() < self.exp_cap;
            let slot = if nested {
                match (kc..free.len()).find(|&c| room && !free[c].is_empty()) {
                    Some(c) => {
                        let s = free[c].pop().unwrap();
                        Some(s)
                    }
                    None => {
                        let Some((vs, vc)) = density_victim_nested_w(&self.owner, &w, &self.slot_class, &self.class_size, |s, _| self.slot_class[s] >= kc) else {
                            continue;
                        };
                        let bytes = self.class_size[self.slot_class[vs]];
                        let slot_mib = bytes as f32 / ((1u64 << 20) as f32);
                        // Both densities use the victim's occupied slot bytes, so the
                        // hysteresis margin stays in weight units (counts when off).
                        if vc * times + (if i < sure { plus } else { extra }) / slot_mib >= slot_density_w(&w, key, bytes) {
                            continue;
                        }
                        let old = self.owner[vs].take().unwrap();
                        self.set_slot(old, None);
                        Some(vs)
                    }
                }
            } else {
                match (0..self.owner.len()).find(|&s| room && self.owner[s].is_none() && self.slot_class[s] == kc) {
                    Some(s) => Some(s),
                    None => {
                        let Some((vs, vc)) = density_victim_w(&self.owner, &w, &self.exp_sizes, ne, |s, _| self.slot_class[s] == kc) else {
                            continue;
                        };
                        // Victim and candidate share class kc, so multiplying by mib
                        // keeps the hysteresis margin in weight units (counts when off).
                        if vc * times + (if i < sure { plus } else { extra }) / mib >= cnt {
                            continue;
                        }
                        let old = self.owner[vs].take().unwrap();
                        self.set_slot(old, None);
                        Some(vs)
                    }
                }
            };
            let Some(slot) = slot else { continue; };
            let (_, buf, off) = self.slots[slot];
            moves.push((buf, off, cpu.expert_bytes(key / ne, key % ne).to_vec()));
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
            self.swaps += 1;
        }
        self.g.stage_all(&moves)?;
        Ok(moves.len())
    }


    pub fn start_warm(&mut self, wait: bool) {
        self.start_warm_after(wait, 0, false);
    }

    pub fn start_warm_reported(&mut self) {
        self.start_warm_after(false, 0, true);
    }

    pub fn start_warm_after(&mut self, wait: bool, delay_secs: u64, report: bool) {
        if std::env::var("LMX_NOWARM").is_ok() {
            if report {
                warm_report_end();
            }
            return;
        }
        let cpu = Arc::clone(&self.cpu);
        let (nl, ne) = (cpu.cfg.n_layer, cpu.cfg.n_expert);
        let mut order: Vec<(f32, usize)> = (0..nl * ne).filter(|k| !self.slot_of.contains_key(k) && !self.dense[k / ne]).map(|k| (self.counts[k], k)).collect();
        if self.mtp && ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().all(|suf| cpu.weights().any(|(n, _)| *n == format!("blk.{nl}.{suf}"))) {
            for e in 0..ne {
                order.push((0.0, nl * ne + e));
            }
        }
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let order: Arc<Vec<usize>> = Arc::new(order.into_iter().map(|o| o.1).collect());
        if report {
            warm_report_begin(order.len());
        }
        self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        let total = crate::os::memory_status().map(|m| m.total).unwrap_or(0);
        let reserve = if cfg!(target_os = "linux") { (total / 6).max(3 << 30) } else { (total / 4).max(4 << 30) };
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers = std::env::var("LMX_WARMT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (cpu, order, next, stop) = (Arc::clone(&cpu), Arc::clone(&order), Arc::clone(&next), Arc::clone(&self.warm_stop));
                std::thread::spawn(move || {
                    crate::os::background_priority();
                    let t0 = Instant::now();
                    while t0.elapsed().as_secs() < delay_secs {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= order.len() || stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        if i % 16 == 0 && crate::os::memory_status().map(|m| m.avail < reserve).unwrap_or(true) {
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let k = order[i];
                        std::hint::black_box(crate::os::warm(&cpu.expert_bytes(k / ne, k % ne)));
                        if report {
                            WARM_DONE.fetch_max(i + 1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if w == 0 {
                        let got = next.load(std::sync::atomic::Ordering::Relaxed).min(order.len());
                        if report {
                            WARM_DONE.store(got, std::sync::atomic::Ordering::Relaxed);
                            warm_report_end();
                        }
                        crate::ipc::log("info", format!("ram warm-up stopped at {} of {} experts after {:.1}s", got, order.len(), t0.elapsed().as_secs_f64()));
                    }
                })
            })
            .collect();
        if wait {
            for h in handles {
                let _ = h.join();
            }
            if std::env::var("LMX_WARMLOG").is_ok() {
                eprintln!("warmed {} experts in {:.1}s", next.load(std::sync::atomic::Ordering::Relaxed).min(order.len()), t0.elapsed().as_secs_f64());
            }
            self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
pub(super) static WARM_DONE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static WARM_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static WARM_GEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static WARM_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn warm_msg(done: usize, total: usize, finished: bool) -> crate::json::Json {
    crate::json::Json::obj().set("type", "warm_progress").set("done", done).set("total", total).set("finished", finished)
}

pub fn warm_report_at(done: usize) {
    WARM_DONE.fetch_max(done, std::sync::atomic::Ordering::Relaxed);
}

pub fn warm_report_begin(total: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    WARM_DONE.store(0, Relaxed);
    WARM_TOTAL.store(total, Relaxed);
    WARM_ON.store(true, Relaxed);
    let gen = WARM_GEN.fetch_add(1, Relaxed) + 1;
    std::thread::spawn(move || loop {
        if WARM_GEN.load(Relaxed) != gen {
            return;
        }
        let on = WARM_ON.load(Relaxed);
        crate::ipc::send(&warm_msg(WARM_DONE.load(Relaxed), WARM_TOTAL.load(Relaxed), !on));
        if !on {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1000));
    });
}

pub fn warm_report_end() {
    WARM_ON.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
mod warm_bug_tests {
    use super::*;

    #[test]
    fn warm_picks_fills_larger_class_even_when_smaller_class_is_full() {
        // Class 0 layers (0..4): small experts (1 MiB), high density.
        // Class 1 layers (4..6): large experts (2 MiB), lower density.
        let ne = 8usize;
        let exp_sizes = vec![[512 << 10, 512 << 10, 0]; 4]
            .into_iter()
            .chain(vec![[1 << 20, 1 << 20, 0]; 2])
            .collect::<Vec<_>>();
        let dense = vec![false; 6];
        let layer_class = vec![0, 0, 0, 0, 1, 1];
        let mut counts = vec![0.0f32; 6 * ne];
        // Make all class 0 experts strictly denser than class 1 experts.
        for l in 0..4 {
            for e in 0..ne {
                counts[l * ne + e] = 100.0;
            }
        }
        for l in 4..6 {
            for e in 0..ne {
                counts[l * ne + e] = 1.0;
            }
        }
        let slot_of = HashMap::new();
        // Class 0 has ZERO free slots; class 1 has 3 free slots.
        let free = vec![vec![], vec![10, 11, 12]];
        let (picks, ahead) = warm_picks_w(&|k| counts[k], &exp_sizes, ne, &dense, &layer_class, &slot_of, 4, free);
        assert_eq!(picks.len(), 3, "must fill all 3 free slots in class 1 despite >max denser class 0 candidates");
        for &(key, _slot) in &picks {
            assert_eq!(layer_class[key / ne], 1);
        }
        assert_eq!(ahead.len(), 4);
    }
}

#[cfg(test)]
mod global_slot_tests {
    use super::*;

    fn equal_vram_counts(layer_class: &[usize], class_size: &[u64], ne: usize, free: u64) -> Vec<usize> {
        let nl = layer_class.len();
        class_size
            .iter()
            .enumerate()
            .map(|(ci, &cs)| {
                let lc = layer_class.iter().filter(|&&x| x == ci).count();
                let share = free * lc as u64 / nl as u64;
                ((share / cs.max(1)) as usize).min(lc * ne)
            })
            .collect()
    }

    fn captured_mass(usage: &[f32], dense: &[bool], layer_class: &[usize], ne: usize, counts: &[usize]) -> f64 {
        let mut total = 0.0f64;
        for (ci, &cap) in counts.iter().enumerate() {
            let mut vals: Vec<f32> = Vec::new();
            for l in 0..dense.len() {
                if !dense[l] && layer_class[l] == ci {
                    vals.extend_from_slice(&usage[l * ne..(l + 1) * ne]);
                }
            }
            vals.sort_by(|a, b| b.total_cmp(a));
            total += vals.into_iter().take(cap).map(|x| x as f64).sum::<f64>();
        }
        total
    }

    #[test]
    fn global_slots_env_parsing_defaults_off() {
        assert!(!global_slots_parse(None));
        for v in ["", "0", "false", "OFF", " no "] {
            assert!(!global_slots_parse(Some(v)), "expected off for {v:?}");
        }
        for v in ["1", "true", "on", " TRUE ", "On"] {
            assert!(global_slots_parse(Some(v)), "expected on for {v:?}");
        }
    }

    #[test]
    fn global_slot_counts_strictly_dominates_equal_vram_partition() {
        // 2 classes: 4 light layers (1 MiB) and 4 heavy layers (1.5 MiB), 16 experts each.
        let ne = 16usize;
        let dense = vec![false; 8];
        let class_size = vec![1u64 << 20, 3u64 << 19]; // 1 MiB, 1.5 MiB
        let layer_class = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let mut usage = vec![0.0f32; 8 * ne];
        // Light layers have skewed hot experts; heavy layers have flatter, colder tail.
        for l in 0..4 {
            for e in 0..ne {
                usage[l * ne + e] = if e < 12 { 10.0 + (12 - e) as f32 } else { 0.5 };
            }
        }
        for l in 4..8 {
            for e in 0..ne {
                usage[l * ne + e] = if e < 4 { 12.0 } else { 1.0 };
            }
        }
        let free = 48u64 << 20; // 48 MiB
        let eq = equal_vram_counts(&layer_class, &class_size, ne, free);
        let opt = global_slot_counts(&usage, &dense, &layer_class, &class_size, ne, free).unwrap();
        assert_eq!(eq, vec![24, 16]);
        // Budget & per-class capacity invariants.
        let spent: u64 = opt.iter().zip(&class_size).map(|(&n, &cs)| n as u64 * cs).sum();
        assert!(spent <= free);
        assert!(opt[0] <= 4 * ne && opt[1] <= 4 * ne);
        // Light class gets ALL 48 hot experts (12*4) because density >= 10/1.0 > 1/1.5;
        // heavy class gets only its 16 hot experts (4*4); wait budget=48 MiB => 48*1 > 24+24.
        // Actually light has 48 hot @ 10..21 hits/MiB, heavy has 16 hot @ 8 hits/MiB => opt == [48, 0].
        assert_eq!(opt, vec![48, 0]);
        let eq_mass = captured_mass(&usage, &dense, &layer_class, ne, &eq);
        let opt_mass = captured_mass(&usage, &dense, &layer_class, ne, &opt);
        assert!(opt_mass > eq_mass, "opt_mass={opt_mass} must exceed eq_mass={eq_mass}");

        // Deterministic repeat.
        assert_eq!(global_slot_counts(&usage, &dense, &layer_class, &class_size, ne, free), Some(opt));
    }

    #[test]
    fn global_slot_counts_skips_dense_and_fills_residual_bytes() {
        let ne = 4usize;
        let dense = vec![true, false, false];
        let class_size = vec![1u64 << 20, 2u64 << 20];
        let layer_class = vec![0, 0, 1];
        let mut usage = vec![0.0f32; 3 * ne];
        // Dense layer 0 has huge usage that MUST be ignored.
        for e in 0..ne {
            usage[e] = 1000.0;
        }
        // Layer 1 (class 0, 1 MiB): 2 hot (5/MiB), 2 cold (1/MiB).
        usage[ne] = 5.0;
        usage[ne + 1] = 5.0;
        usage[ne + 2] = 1.0;
        usage[ne + 3] = 1.0;
        // Layer 2 (class 1, 2 MiB): 1 hot (6/MiB), 3 cold (0.5/MiB).
        usage[2 * ne] = 12.0;
        usage[2 * ne + 1] = 1.0;
        usage[2 * ne + 2] = 1.0;
        usage[2 * ne + 3] = 1.0;

        // Free = 5 MiB: picks class 1 (2 MiB, d=6), then 2x class 0 (2 MiB, d=5),
        // leaving 1 MiB residual which packs 1x class 0 (d=1). Total = [3, 1].
        let got = global_slot_counts(&usage, &dense, &layer_class, &class_size, ne, 5u64 << 20).unwrap();
        assert_eq!(got, vec![3, 1]);
        assert!(got[0] <= ne); // Dense layer 0 excluded from class 0 cap.
    }

    #[test]
    fn global_slot_counts_returns_none_on_invalid_or_empty_usage() {
        let dense = vec![false; 2];
        let class_size = vec![1u64 << 20, 2u64 << 20];
        let layer_class = vec![0, 1];
        assert_eq!(global_slot_counts(&[], &dense, &layer_class, &class_size, 2, 4u64 << 20), None);
        assert_eq!(global_slot_counts(&[0.0; 4], &dense, &layer_class, &class_size, 2, 4u64 << 20), None);
        assert_eq!(global_slot_counts(&[1.0, f32::NAN, 1.0, 1.0], &dense, &layer_class, &class_size, 2, 4u64 << 20), None);
        assert_eq!(global_slot_counts(&[1.0, -0.5, 1.0, 1.0], &dense, &layer_class, &class_size, 2, 4u64 << 20), None);
        assert_eq!(global_slot_counts(&[1.0; 4], &dense, &layer_class, &class_size, 2, 512u64 << 10), None);
        assert_eq!(global_slot_counts(&[1.0; 4], &dense, &layer_class, &class_size, 2, 0), None);
    }
}

