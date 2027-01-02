// Centralized configuration, environment parsing, hot-loop flag caching,
// and named runtime profiles for Apsis Core.
//
// Resolution precedence: CLI flags > explicit LMX_* env var > --profile preset > default.

use std::sync::OnceLock;

/// Parse a boolean env var strictly (accepts 1/true/on/yes and 0/false/off/no).
/// Empty string returns `true` for legacy flag parity.
pub fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => default,
        },
        Err(_) => default,
    }
}

/// Read an env var with optional legacy alias.
#[allow(dead_code)]
pub fn env_bool_alias(primary: &str, legacy_inverted: &str, default: bool) -> bool {
    if std::env::var_os(primary).is_some() {
        return env_bool(primary, default);
    }
    if std::env::var_os(legacy_inverted).is_some() {
        return !env_bool(legacy_inverted, !default);
    }
    default
}

pub fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default)
}

#[allow(dead_code)]
pub fn env_f32(name: &str, default: f32, lo: f32, hi: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(default).clamp(lo, hi)
}

/// Set an env var only if it is not already explicitly provided by the user.
fn set_default(name: &str, value: &str) {
    if std::env::var_os(name).is_none() {
        unsafe { std::env::set_var(name, value) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Safe512k,
    Fast256k,
    Zs256k,
    Turbo256k,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "512k" | "safe" | "default" => Ok(Profile::Safe512k),
            "256k" | "fast" => Ok(Profile::Fast256k),
            "256k-zs" | "zs" | "zs256k" => Ok(Profile::Zs256k),
            "256k-turbo" | "turbo" | "turbo256k" => Ok(Profile::Turbo256k),
            other => Err(format!("unknown profile '{other}' (expected: 512k | 256k | 256k-zs | 256k-turbo)")),
        }
    }

    #[allow(dead_code)]
    pub fn default_context(self) -> usize {
        match self {
            Profile::Safe512k => 524_288,
            Profile::Fast256k | Profile::Zs256k | Profile::Turbo256k => 262_144,
        }
    }

    /// Apply preset defaults into the process environment for any variable that
    /// is not already explicitly set. Must be called single-threaded at startup
    /// before any worker threads or `OnceLock` accessors run.
    pub fn apply_env_defaults(self) {
        // Common production baseline (matches scripts/run-api.sh).
        set_default("LMX_KV_HOST", "1");
        set_default("LMX_STREAM", "0");
        set_default("LMX_DFCK", "4");
        set_default("LMX_ATTN_BATCH", "1");
        set_default("LMX_KBLK_Q8", "1");
        set_default("LMX_MOE_M4", "1");
        set_default("LMX_MOE_CB8", "1");
        set_default("LMX_MOE_CBK", "1");
        set_default("LMX_DNB", "auto");
        set_default("LMX_KQ_NATIVE", "1");
        set_default("LMX_KQ5_NATIVE", "1");

        match self {
            Profile::Safe512k => {
                set_default("LMX_IDX_CTX", "524288");
                set_default("LMX_MARGIN_MB", "200");
                set_default("LMX_KVC_BLOCKS", "32768");
                set_default("LMX_NOZS", "1");
            }
            Profile::Fast256k => {
                set_default("LMX_IDX_CTX", "262144");
                set_default("LMX_MARGIN_MB", "160");
                set_default("LMX_KVC_BLOCKS", "16384");
                set_default("LMX_PREFILL_SWAPS", "0.5");
                set_default("LMX_TOPK_COMPACT", "1");
                set_default("LMX_KBLK_SOA", "1");
                set_default("LMX_MTP_API", "1");
                set_default("LMX_MTP_N", "2");
                set_default("LMX_NOTURBO", "1");
                set_default("LMX_NOZS", "1");
            }
            Profile::Zs256k => {
                set_default("LMX_IDX_CTX", "262144");
                set_default("LMX_MARGIN_MB", "120");
                set_default("LMX_KVC_BLOCKS", "16384");
                set_default("LMX_PREFILL_SWAPS", "0.5");
                set_default("LMX_TOPK_COMPACT", "1");
                set_default("LMX_KBLK_SOA", "1");
                set_default("LMX_MTP_API", "1");
                set_default("LMX_MTP_N", "2");
                set_default("LMX_MTP_NGRAM", "1");
                set_default("LMX_NGRAM", "1");
                set_default("LMX_Q6K_NATIVE", "1");
                set_default("LMX_NOTURBO", "1");
                set_default("LMX_LCNU", "0");
                set_default("LMX_NOZS", "0");
                set_default("LMX_ZS_BAR", "1");
                set_default("LMX_ZS_NOGUARD", "1");
                set_default("LMX_IDX_DP4A", "1");
                set_default("LMX_MOE_DP4A", "1");
                set_default("LMX_FUSE_GLUE", "1");
                set_default("LMX_LATE_SHARE", "0.2");
                set_default("LMX_ZS_BATCH", "1");
                set_default("LMX_DECAY", "0.996");
                set_default("LMX_GDN_LAZY", "1");
                set_default("LMX_ATTN_DP4A", "1");
                set_default("LMX_ROUTE_SHARE", "1");
                set_default("LMX_KVC_FAST", "1");
            }
            Profile::Turbo256k => {
                set_default("LMX_IDX_CTX", "262144");
                set_default("LMX_MARGIN_MB", "120");
                set_default("LMX_KVC_BLOCKS", "16384");
                set_default("LMX_PREFILL_SWAPS", "0.5");
                set_default("LMX_TOPK_COMPACT", "1");
                set_default("LMX_KBLK_SOA", "1");
                set_default("LMX_MTP_API", "0");
                set_default("LMX_NOTURBO", "0");
                set_default("LMX_DRAFT_Q4", "0");
                set_default("LMX_DVOCAB", "65536");
                set_default("LMX_NGRAM", "1");
                set_default("LMX_Q6K_NATIVE", "1");
                set_default("LMX_LCNU", "0");
                set_default("LMX_NOZS", "0");
                set_default("LMX_ZS_BAR", "1");
                set_default("LMX_ZS_NOGUARD", "1");
                set_default("LMX_IDX_DP4A", "1");
                set_default("LMX_MOE_DP4A", "1");
                set_default("LMX_FUSE_GLUE", "1");
                set_default("LMX_LATE_SHARE", "0.2");
                set_default("LMX_ZS_BATCH", "1");
                set_default("LMX_DECAY", "0.996");
                set_default("LMX_GDN_LAZY", "1");
                set_default("LMX_ATTN_DP4A", "1");
                set_default("LMX_ROUTE_SHARE", "1");
                set_default("LMX_DTOPK16", "1");
                set_default("LMX_KVC_FAST", "1");
                set_default("LMX_RING_F16", "1");
            }
        }
    }
}

// ---------- Cached hot-loop flag accessors ----------

pub fn no_q8c() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NOQ8C", false))
}

#[allow(dead_code)]
pub fn zs_extra_barrier() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        if std::env::var_os("LMX_ZS_EXTRA_BARRIER").is_some() {
            env_bool("LMX_ZS_EXTRA_BARRIER", false)
        } else {
            env_bool("LMX_ZSBAR", false)
        }
    })
}

#[allow(dead_code)]
pub fn zs_zsm() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ZS_ZSM", true))
}

#[allow(dead_code)]
pub fn zs_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ZS_DEBUG", false))
}

#[allow(dead_code)]
pub fn attn_batch() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ATTN_BATCH", false))
}

#[allow(dead_code)]
pub fn attn_fast() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ATTN_FAST", false))
}

#[allow(dead_code)]
pub fn mtp_batch_eh() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MTP_BATCH_EH", true))
}

#[allow(dead_code)]
pub fn mtp_hfirst() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MTP_HFIRST", false))
}

#[allow(dead_code)]
pub fn old_attn() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_OLDATTN", false))
}

#[allow(dead_code)]
pub fn no_zsn() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NOZSN", false))
}

#[allow(dead_code)]
pub fn no_defer() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NODEFER", false))
}

#[allow(dead_code)]
pub fn no_pipe() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NOPIPE", false))
}

#[allow(dead_code)]
pub fn dot8() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_DOT8", false))
}

#[allow(dead_code)]
pub fn verify_argmax() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_VERIFY_ARGMAX", true))
}

#[allow(dead_code)]
pub fn mtp_n() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_usize("LMX_MTP_N", 2).clamp(1, 7))
}

#[allow(dead_code)]
pub fn moe_stats() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MOE_STATS", false))
}

#[allow(dead_code)]
pub fn zs_noguard() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ZS_NOGUARD", false))
}

#[allow(dead_code)]
pub fn mtp_slots() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_usize("LMX_MTP_SLOTS", 0))
}

#[allow(dead_code)]
pub fn moe_dp4a() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MOE_DP4A", false))
}

#[allow(dead_code)]
pub fn fuse_glue() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_FUSE_GLUE", false))
}

#[allow(dead_code)]
pub fn mtp_ngram() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MTP_NGRAM", false))
}

#[allow(dead_code)]
pub fn draft_argmax() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_DRAFT_ARGMAX", false))
}

#[allow(dead_code)]
pub fn gdn_lazy() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_GDN_LAZY", false))
}

#[allow(dead_code)]
pub fn attn_dp4a() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ATTN_DP4A", false))
}

#[allow(dead_code)]
pub fn route_share() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ROUTE_SHARE", false))
}

#[allow(dead_code)]
pub fn dtopk16() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_DTOPK16", false))
}

#[allow(dead_code)]
pub fn kvc_fast() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_KVC_FAST", false))
}

#[allow(dead_code)]
pub fn kvc_copy_fast() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_KVC_COPY_FAST", true))
}

#[allow(dead_code)]
pub fn ring_f16() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_RING_F16", false))
}

#[cfg(test)]
mod tests {
    use super::Profile;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    // Every env var read or defaulted by `Profile::apply_env_defaults` (plus M5).
    const PROFILE_KEYS: &[&str] = &[
        // Common baseline
        "LMX_KV_HOST",
        "LMX_STREAM",
        "LMX_DFCK",
        "LMX_ATTN_BATCH",
        "LMX_KBLK_Q8",
        "LMX_MOE_M4",
        "LMX_MOE_M5",
        "LMX_MOE_CB8",
        "LMX_MOE_CBK",
        "LMX_DNB",
        "LMX_KQ_NATIVE",
        "LMX_KQ5_NATIVE",
        // Profile-specific
        "LMX_IDX_CTX",
        "LMX_MARGIN_MB",
        "LMX_KVC_BLOCKS",
        "LMX_NOZS",
        "LMX_PREFILL_SWAPS",
        "LMX_TOPK_COMPACT",
        "LMX_KBLK_SOA",
        "LMX_MTP_API",
        "LMX_MTP_N",
        "LMX_MTP_NGRAM",
        "LMX_NOTURBO",
        "LMX_DRAFT_Q4",
        "LMX_DVOCAB",
        "LMX_NGRAM",
        "LMX_Q6K_NATIVE",
        "LMX_LCNU",
        "LMX_ZS_BAR",
        "LMX_ZS_NOGUARD",
        "LMX_IDX_DP4A",
        "LMX_MOE_DP4A",
        "LMX_FUSE_GLUE",
        "LMX_LATE_SHARE",
        "LMX_ZS_BATCH",
        "LMX_DECAY",
        "LMX_GDN_LAZY",
        "LMX_ATTN_DP4A",
        "LMX_ROUTE_SHARE",
        "LMX_DTOPK16",
        "LMX_KVC_FAST",
        "LMX_RING_F16",
    ];

    struct EnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl EnvGuard {
        fn clear(keys: &'static [&'static str]) -> Self {
            let saved = keys.iter().map(|&k| (k, std::env::var(k).ok())).collect();
            for &k in keys {
                unsafe { std::env::remove_var(k) };
            }
            Self { saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in self.saved.drain(..) {
                match v {
                    Some(val) => unsafe { std::env::set_var(k, val) },
                    None => unsafe { std::env::remove_var(k) },
                }
            }
        }
    }

    fn with_clean_w3_env(f: impl FnOnce()) {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = EnvGuard::clear(PROFILE_KEYS);
        f();
    }

    #[test]
    fn profile_parse_accepts_aliases() {
        assert_eq!(Profile::parse("512k").unwrap(), Profile::Safe512k);
        assert_eq!(Profile::parse("safe").unwrap(), Profile::Safe512k);
        assert_eq!(Profile::parse("256k").unwrap(), Profile::Fast256k);
        assert_eq!(Profile::parse("256k-zs").unwrap(), Profile::Zs256k);
        assert_eq!(Profile::parse("zs").unwrap(), Profile::Zs256k);
        assert_eq!(Profile::parse("256k-turbo").unwrap(), Profile::Turbo256k);
        assert_eq!(Profile::parse("turbo").unwrap(), Profile::Turbo256k);
        assert!(Profile::parse("nope").is_err());
    }

    #[test]
    fn turbo256k_sets_wave3_defaults_and_respects_overrides() {
        with_clean_w3_env(|| {
            Profile::Turbo256k.apply_env_defaults();
            assert_eq!(std::env::var("LMX_NGRAM").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_DECAY").as_deref(), Ok("0.996"));
            assert_eq!(std::env::var("LMX_DVOCAB").as_deref(), Ok("65536"));
            assert_eq!(std::env::var("LMX_DRAFT_Q4").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_DFCK").as_deref(), Ok("4"));
            assert_eq!(std::env::var("LMX_GDN_LAZY").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_ATTN_DP4A").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_ROUTE_SHARE").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_DTOPK16").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_KVC_FAST").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_RING_F16").as_deref(), Ok("1"));
        });

        with_clean_w3_env(|| {
            unsafe {
                std::env::set_var("LMX_NGRAM", "0");
                std::env::set_var("LMX_DECAY", "0.95");
                std::env::set_var("LMX_DVOCAB", "248320");
                std::env::set_var("LMX_DRAFT_Q4", "1");
                std::env::set_var("LMX_DFCK", "5");
                std::env::set_var("LMX_GDN_LAZY", "0");
                std::env::set_var("LMX_ATTN_DP4A", "0");
                std::env::set_var("LMX_ROUTE_SHARE", "0");
                std::env::set_var("LMX_DTOPK16", "0");
                std::env::set_var("LMX_KVC_FAST", "0");
                std::env::set_var("LMX_RING_F16", "0");
            }
            Profile::Turbo256k.apply_env_defaults();
            assert_eq!(std::env::var("LMX_NGRAM").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_DECAY").as_deref(), Ok("0.95"));
            assert_eq!(std::env::var("LMX_DVOCAB").as_deref(), Ok("248320"));
            assert_eq!(std::env::var("LMX_DRAFT_Q4").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_DFCK").as_deref(), Ok("5"));
            assert_eq!(std::env::var("LMX_GDN_LAZY").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_ATTN_DP4A").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_ROUTE_SHARE").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_DTOPK16").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_KVC_FAST").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_RING_F16").as_deref(), Ok("0"));
        });
    }

    #[test]
    fn zs256k_sets_wave3_defaults_and_respects_overrides() {
        with_clean_w3_env(|| {
            Profile::Zs256k.apply_env_defaults();
            assert_eq!(std::env::var("LMX_NGRAM").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_DECAY").as_deref(), Ok("0.996"));
            assert_eq!(std::env::var("LMX_GDN_LAZY").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_ATTN_DP4A").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_ROUTE_SHARE").as_deref(), Ok("1"));
            assert_eq!(std::env::var("LMX_KVC_FAST").as_deref(), Ok("1"));
            assert!(std::env::var_os("LMX_DVOCAB").is_none());
            assert!(std::env::var_os("LMX_DTOPK16").is_none());
            assert!(std::env::var_os("LMX_RING_F16").is_none());
        });

        with_clean_w3_env(|| {
            unsafe {
                std::env::set_var("LMX_DECAY", "0.97");
                std::env::set_var("LMX_GDN_LAZY", "0");
                std::env::set_var("LMX_ATTN_DP4A", "0");
                std::env::set_var("LMX_ROUTE_SHARE", "0");
                std::env::set_var("LMX_KVC_FAST", "0");
            }
            Profile::Zs256k.apply_env_defaults();
            assert_eq!(std::env::var("LMX_DECAY").as_deref(), Ok("0.97"));
            assert_eq!(std::env::var("LMX_GDN_LAZY").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_ATTN_DP4A").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_ROUTE_SHARE").as_deref(), Ok("0"));
            assert_eq!(std::env::var("LMX_KVC_FAST").as_deref(), Ok("0"));
        });
    }
}
