//! Human-readable, Cobaya-inspired YAML configuration interface for CosmoRattle.
//!
//! Zero external dependencies — parses a clean, well-defined YAML subset
//! (`run:`, `sampler:`, `params:`, `likelihood:`) directly into CosmoRattle
//! samplers, priors, and likelihoods so users can configure and run MCMC
//! analyses without writing any Rust or Rattle code.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::distributions::NormalSampler;
use crate::ffi::{CobayaWorkerLikelihood, SharedLibLikelihood};
use crate::likelihood::{
    FlatLcdmToy, FlatPrior, LogPosterior, MultivariateGaussian, flat_lcdm_distance_modulus,
    flat_lcdm_ez,
};
use crate::mcmc::{
    McmcConfig, SamplerResult, export_getdist_chains, run_multi_chain, run_multi_chain_parallel,
    run_multi_chain_with_factory,
};

/// Top-level parsed configuration for a CosmoRattle MCMC run.
#[derive(Clone)]
pub struct RunConfig {
    pub name: String,
    pub output_root: Option<String>,
    pub parallel: bool,
    pub n_chains: usize,
    pub mcmc: McmcConfig,
    pub params: Vec<ParamConfig>,
    pub initials: Option<Vec<Vec<f64>>>,
    pub likelihood: LikelihoodConfig,
}

/// Configuration for a single sampled parameter.
#[derive(Clone)]
pub struct ParamConfig {
    pub name: String,
    pub latex: String,
    pub prior_min: f64,
    pub prior_max: f64,
    pub ref_mean: f64,
    pub ref_std: f64,
    pub proposal: f64,
    pub gaussian_prior: Option<(f64, f64)>,
}

/// Supported built-in likelihood configurations.
#[derive(Clone)]
pub enum LikelihoodConfig {
    MultivariateGaussian {
        mean: Vec<f64>,
        cov: Vec<f64>,
    },
    FlatLcdm {
        z_mu: Vec<f64>,
        mu_obs: Vec<f64>,
        mu_err: Vec<f64>,
        z_hz: Vec<f64>,
        hz_obs: Vec<f64>,
        hz_err: Vec<f64>,
    },
    /// Compiled C / C++ / Fortran shared library loaded via POSIX `dlopen` (~3 ns call overhead).
    SharedLibrary {
        path: String,
        eval_symbol: String,
        init_symbol: Option<String>,
        free_symbol: Option<String>,
        config_str: String,
        thread_safe: bool,
    },
    /// Real Python Cobaya likelihood + CAMB (or CLASS) theory via persistent per-chain binary workers.
    CobayaBridge {
        python_bin: String,
        worker_script: String,
        cobaya_yaml: String,
        use_logpost: bool,
        omp_threads: usize,
    },
}

/// Wrapper that combines any `LogPosterior` with optional per-parameter Gaussian priors.
struct PosteriorWithGaussianPriors<P: LogPosterior> {
    inner: P,
    /// Indices and `(mean, inv_std)` for parameters that have a `gaussian_prior`.
    priors: Vec<(usize, f64, f64)>,
}

impl<P: LogPosterior> LogPosterior for PosteriorWithGaussianPriors<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn log_posterior(&self, theta: &[f64]) -> f64 {
        let lp = self.inner.log_posterior(theta);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut extra = 0.0;
        for &(idx, mu, inv_s) in &self.priors {
            let z = (theta[idx] - mu) * inv_s;
            extra -= 0.5 * z * z;
        }
        lp + extra
    }
}

/// Strips `# ...` comments outside single or double quotes.
fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && (in_single || in_double) {
            i += 2;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
        } else if b == b'#' && !in_single && !in_double {
            return &line[..i];
        }
        i += 1;
    }
    line
}

/// Unquotes a YAML string scalar and unescapes `\\` and `\"` inside double quotes.
fn unquote(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    match next {
                        '\\' => out.push('\\'),
                        '"' => out.push('"'),
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn parse_bool(val: &str, line_no: usize, key: &str) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" => Ok(true),
        "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "Line {}: expected boolean for '{}', got '{}'",
            line_no, key, other
        )),
    }
}

fn parse_usize(val: &str, line_no: usize, key: &str) -> Result<usize, String> {
    let cleaned = val.trim().replace('_', "");
    cleaned.parse::<usize>().map_err(|_| {
        format!(
            "Line {}: expected non-negative integer for '{}', got '{}'",
            line_no, key, val
        )
    })
}

fn parse_u64(val: &str, line_no: usize, key: &str) -> Result<u64, String> {
    let cleaned = val.trim().replace('_', "");
    cleaned.parse::<u64>().map_err(|_| {
        format!(
            "Line {}: expected unsigned 64-bit integer for '{}', got '{}'",
            line_no, key, val
        )
    })
}

fn parse_f64(val: &str, line_no: usize, key: &str) -> Result<f64, String> {
    let cleaned = val.trim().replace('_', "");
    cleaned
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| {
            format!(
                "Line {}: expected finite number for '{}', got '{}'",
                line_no, key, val
            )
        })
}

/// Splits a top-level comma-separated list inside `[ ... ]`, respecting nested brackets.
fn split_bracket_items(inner: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut depth = 0_i32;
    let mut start = 0;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                let piece = inner[start..idx].trim();
                if !piece.is_empty() {
                    items.push(piece);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        items.push(tail);
    }
    items
}

fn parse_f64_list(val: &str, line_no: usize, key: &str) -> Result<Vec<f64>, String> {
    let s = val.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(format!(
            "Line {}: expected list '[...]' for '{}', got '{}'",
            line_no, key, s
        ));
    }
    let inner = &s[1..s.len() - 1];
    let mut out = Vec::new();
    for item in split_bracket_items(inner) {
        out.push(parse_f64(item, line_no, key)?);
    }
    Ok(out)
}

fn parse_f64_matrix(val: &str, line_no: usize, key: &str) -> Result<Vec<Vec<f64>>, String> {
    let s = val.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(format!(
            "Line {}: expected 2D list '[[...], ...]' for '{}'",
            line_no, key
        ));
    }
    let inner = &s[1..s.len() - 1];
    let mut rows = Vec::new();
    for row_str in split_bracket_items(inner) {
        rows.push(parse_f64_list(row_str, line_no, key)?);
    }
    Ok(rows)
}

/// Joins logical lines when a `[` bracket list spans multiple lines.
fn collect_logical_lines(text: &str) -> Result<Vec<(usize, usize, String)>, String> {
    let mut out = Vec::new();
    let mut acc = String::new();
    let mut acc_line_no = 0;
    let mut acc_indent = 0;
    let mut bracket_depth: i32 = 0;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let clean = strip_comment(raw_line).trim_end();
        if clean.trim().is_empty() {
            continue;
        }
        let indent = clean.len() - clean.trim_start_matches(' ').len();
        if clean.contains('\t') && indent == 0 && clean.starts_with('\t') {
            return Err(format!(
                "Line {}: please use spaces rather than tabs for indentation",
                line_no
            ));
        }

        if bracket_depth > 0 {
            acc.push(' ');
            acc.push_str(clean.trim());
        } else {
            acc_line_no = line_no;
            acc_indent = indent;
            acc.clear();
            acc.push_str(clean.trim());
        }

        for ch in clean.chars() {
            if ch == '[' {
                bracket_depth += 1;
            } else if ch == ']' {
                bracket_depth -= 1;
            }
        }
        if bracket_depth < 0 {
            return Err(format!("Line {}: unmatched ']'", line_no));
        }
        if bracket_depth == 0 {
            out.push((acc_line_no, acc_indent, acc.clone()));
            acc.clear();
        }
    }

    if bracket_depth != 0 {
        return Err(format!(
            "Line {}: unclosed '[' in list or matrix",
            acc_line_no
        ));
    }
    Ok(out)
}

struct ParamBuilder {
    name: String,
    latex: Option<String>,
    prior: Option<(f64, f64)>,
    ref_dist: Option<(f64, f64)>,
    proposal: Option<f64>,
    gaussian_prior: Option<(f64, f64)>,
}

/// Parses a CosmoRattle YAML configuration string into a validated `RunConfig`.
pub fn parse_yaml_config(text: &str) -> Result<RunConfig, String> {
    let lines = collect_logical_lines(text)?;

    let mut run_name = String::from("cosmo_rattle_run");
    let mut output_root: Option<String> = None;
    let mut parallel = true;

    let mut n_chains: usize = 4;
    let mut mcmc = McmcConfig::default_with_steps(20_000, 4_000, 42);
    let mut initials: Option<Vec<Vec<f64>>> = None;

    let mut param_builders: Vec<ParamBuilder> = Vec::new();

    let mut like_type: Option<String> = None;
    let mut like_mean: Option<Vec<f64>> = None;
    let mut like_cov: Option<Vec<Vec<f64>>> = None;
    let mut like_std: Option<Vec<f64>> = None;
    let mut like_corr: Option<Vec<Vec<f64>>> = None;

    let mut z_mu: Vec<f64> = Vec::new();
    let mut mu_obs: Vec<f64> = Vec::new();
    let mut mu_err: Vec<f64> = Vec::new();
    let mut z_hz: Vec<f64> = Vec::new();
    let mut hz_obs: Vec<f64> = Vec::new();
    let mut hz_err: Vec<f64> = Vec::new();
    let mut synthetic_truth: Option<(f64, f64)> = None;

    let mut so_path: Option<String> = None;
    let mut eval_symbol = String::from("cosmorattle_logpost");
    let mut init_symbol: Option<String> = None;
    let mut free_symbol: Option<String> = None;
    let mut so_config_str = String::new();
    let mut thread_safe = true;

    let mut python_bin = String::from("python3");
    let mut worker_script = String::from("python_ref/cobaya_worker.py");
    let mut cobaya_yaml: Option<String> = None;
    let mut use_logpost = false;
    let mut omp_threads: usize = 1;

    let mut section = String::new();
    let mut current_param_idx: Option<usize> = None;
    let mut param_header_indent: Option<usize> = None;

    for (line_no, indent, content) in lines {
        let colon = content.find(':').ok_or_else(|| {
            format!(
                "Line {}: expected 'key: value' pair, got '{}'",
                line_no, content
            )
        })?;
        let key = content[..colon].trim();
        let val = content[colon + 1..].trim();

        if indent == 0 {
            if !val.is_empty() {
                return Err(format!(
                    "Line {}: top-level section '{}' should not have an inline value",
                    line_no, key
                ));
            }
            match key {
                "run" | "sampler" | "params" | "likelihood" => {
                    section = key.to_string();
                    current_param_idx = None;
                    param_header_indent = None;
                }
                other => {
                    return Err(format!(
                        "Line {}: unknown top-level section '{}' (expected run, sampler, params, or likelihood)",
                        line_no, other
                    ));
                }
            }
            continue;
        }

        match section.as_str() {
            "run" => match key {
                "name" => run_name = unquote(val),
                "output_root" => {
                    let s = unquote(val);
                    output_root = if s.is_empty() || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("null") {
                        None
                    } else {
                        Some(s)
                    };
                }
                "parallel" => parallel = parse_bool(val, line_no, key)?,
                other => {
                    return Err(format!(
                        "Line {}: unknown key '{}' in [run] (expected: name, output_root, parallel)",
                        line_no, other
                    ));
                }
            },
            "sampler" => match key {
                "n_chains" => n_chains = parse_usize(val, line_no, key)?,
                "n_steps" => mcmc.n_steps = parse_usize(val, line_no, key)?,
                "burn_in" => mcmc.burn_in = parse_usize(val, line_no, key)?,
                "thin" => mcmc.thin = parse_usize(val, line_no, key)?,
                "adapt_start" => mcmc.adapt_start = parse_usize(val, line_no, key)?,
                "adapt_interval" => mcmc.adapt_interval = parse_usize(val, line_no, key)?,
                "adapt_jitter" => mcmc.adapt_jitter = parse_f64(val, line_no, key)?,
                "tune_scale" => mcmc.tune_scale = parse_bool(val, line_no, key)?,
                "scale_sq_override" => {
                    if val.eq_ignore_ascii_case("none") || val.eq_ignore_ascii_case("null") {
                        mcmc.scale_sq_override = None;
                    } else {
                        mcmc.scale_sq_override = Some(parse_f64(val, line_no, key)?);
                    }
                }
                "seed" => mcmc.seed = parse_u64(val, line_no, key)?,
                "initials" => initials = Some(parse_f64_matrix(val, line_no, key)?),
                other => {
                    return Err(format!(
                        "Line {}: unknown key '{}' in [sampler] (expected: n_chains, n_steps, burn_in, thin, adapt_start, adapt_interval, adapt_jitter, tune_scale, scale_sq_override, seed, initials)",
                        line_no, other
                    ));
                }
            },
            "params" => {
                let is_header = match param_header_indent {
                    None => true,
                    Some(h) => indent <= h,
                };
                if is_header {
                    if !val.is_empty() {
                        return Err(format!(
                            "Line {}: parameter '{}' should introduce a block (no inline value)",
                            line_no, key
                        ));
                    }
                    param_header_indent = Some(indent);
                    param_builders.push(ParamBuilder {
                        name: key.to_string(),
                        latex: None,
                        prior: None,
                        ref_dist: None,
                        proposal: None,
                        gaussian_prior: None,
                    });
                    current_param_idx = Some(param_builders.len() - 1);
                } else {
                    let pidx = current_param_idx.ok_or_else(|| {
                        format!("Line {}: parameter property '{}' outside any parameter block", line_no, key)
                    })?;
                    let pb = &mut param_builders[pidx];
                    match key {
                        "latex" => pb.latex = Some(unquote(val)),
                        "prior" => {
                            let pair = parse_f64_list(val, line_no, key)?;
                            if pair.len() != 2 || pair[0] >= pair[1] {
                                return Err(format!(
                                    "Line {}: prior for '{}' must be [min, max] with min < max",
                                    line_no, pb.name
                                ));
                            }
                            pb.prior = Some((pair[0], pair[1]));
                        }
                        "ref" => {
                            let pair = parse_f64_list(val, line_no, key)?;
                            if pair.len() != 2 || pair[1] < 0.0 {
                                return Err(format!(
                                    "Line {}: ref for '{}' must be [center, spread] with spread >= 0",
                                    line_no, pb.name
                                ));
                            }
                            pb.ref_dist = Some((pair[0], pair[1]));
                        }
                        "proposal" => {
                            let p = parse_f64(val, line_no, key)?;
                            if p <= 0.0 {
                                return Err(format!(
                                    "Line {}: proposal std for '{}' must be > 0",
                                    line_no, pb.name
                                ));
                            }
                            pb.proposal = Some(p);
                        }
                        "gaussian_prior" => {
                            let pair = parse_f64_list(val, line_no, key)?;
                            if pair.len() != 2 || pair[1] <= 0.0 {
                                return Err(format!(
                                    "Line {}: gaussian_prior for '{}' must be [mean, std] with std > 0",
                                    line_no, pb.name
                                ));
                            }
                            pb.gaussian_prior = Some((pair[0], pair[1]));
                        }
                        other => {
                            return Err(format!(
                                "Line {}: unknown key '{}' in parameter '{}' (expected: latex, prior, ref, proposal, gaussian_prior)",
                                line_no, other, pb.name
                            ));
                        }
                    }
                }
            }
            "likelihood" => match key {
                "type" => like_type = Some(unquote(val)),
                "mean" => like_mean = Some(parse_f64_list(val, line_no, key)?),
                "cov" => like_cov = Some(parse_f64_matrix(val, line_no, key)?),
                "std" => like_std = Some(parse_f64_list(val, line_no, key)?),
                "corr" => like_corr = Some(parse_f64_matrix(val, line_no, key)?),
                "z_mu" => z_mu = parse_f64_list(val, line_no, key)?,
                "mu_obs" => mu_obs = parse_f64_list(val, line_no, key)?,
                "mu_err" => mu_err = parse_f64_list(val, line_no, key)?,
                "z_hz" => z_hz = parse_f64_list(val, line_no, key)?,
                "hz_obs" => hz_obs = parse_f64_list(val, line_no, key)?,
                "hz_err" => hz_err = parse_f64_list(val, line_no, key)?,
                "synthetic_truth" => {
                    let pair = parse_f64_list(val, line_no, key)?;
                    if pair.len() != 2 {
                        return Err(format!(
                            "Line {}: synthetic_truth must be [H0, Omega_m]",
                            line_no
                        ));
                    }
                    synthetic_truth = Some((pair[0], pair[1]));
                }
                "path" | "library" => so_path = Some(unquote(val)),
                "eval_symbol" => eval_symbol = unquote(val),
                "init_symbol" => init_symbol = Some(unquote(val)),
                "free_symbol" => free_symbol = Some(unquote(val)),
                "config_str" => so_config_str = unquote(val),
                "thread_safe" => thread_safe = parse_bool(val, line_no, key)?,
                "python_bin" => python_bin = unquote(val),
                "worker_script" => worker_script = unquote(val),
                "cobaya_yaml" => cobaya_yaml = Some(unquote(val)),
                "include_cobaya_prior" | "use_logpost" => {
                    use_logpost = parse_bool(val, line_no, key)?;
                }
                "omp_threads" => omp_threads = parse_usize(val, line_no, key)?,
                other => {
                    return Err(format!(
                        "Line {}: unknown key '{}' in [likelihood]",
                        line_no, other
                    ));
                }
            },
            _ => {
                return Err(format!(
                    "Line {}: key '{}' appears before any top-level section",
                    line_no, key
                ));
            }
        }
    }

    if param_builders.is_empty() {
        return Err("Config must define at least one parameter under 'params:'".to_string());
    }
    if n_chains == 0 {
        return Err("sampler.n_chains must be >= 1".to_string());
    }
    if mcmc.thin == 0 {
        return Err("sampler.thin must be >= 1".to_string());
    }
    if mcmc.burn_in >= mcmc.n_steps {
        return Err(format!(
            "sampler.burn_in ({}) must be strictly less than sampler.n_steps ({})",
            mcmc.burn_in, mcmc.n_steps
        ));
    }

    let mut params = Vec::with_capacity(param_builders.len());
    for pb in param_builders {
        let (pmin, pmax) = pb.prior.ok_or_else(|| {
            format!("Parameter '{}' is missing required 'prior: [min, max]'", pb.name)
        })?;
        let (rmean, rstd) = pb
            .ref_dist
            .unwrap_or_else(|| (0.5 * (pmin + pmax), 0.1 * (pmax - pmin)));
        let proposal = pb.proposal.unwrap_or_else(|| {
            if rstd > 0.0 {
                rstd * 0.5
            } else {
                0.05 * (pmax - pmin)
            }
        });
        params.push(ParamConfig {
            latex: pb.latex.unwrap_or_else(|| pb.name.clone()),
            name: pb.name,
            prior_min: pmin,
            prior_max: pmax,
            ref_mean: rmean,
            ref_std: rstd,
            proposal,
            gaussian_prior: pb.gaussian_prior,
        });
    }

    let d = params.len();
    if let Some(ref inits) = initials {
        if inits.len() != n_chains {
            return Err(format!(
                "sampler.initials has {} rows, expected n_chains = {}",
                inits.len(),
                n_chains
            ));
        }
        for (c, row) in inits.iter().enumerate() {
            if row.len() != d {
                return Err(format!(
                    "sampler.initials[{}] has {} values, expected {} parameters",
                    c,
                    row.len(),
                    d
                ));
            }
        }
    }

    let kind = like_type.ok_or_else(|| "Missing 'likelihood.type'".to_string())?;
    let likelihood = match kind.as_str() {
        "multivariate_gaussian" => {
            let mean = like_mean.ok_or_else(|| {
                "likelihood.mean is required for type: multivariate_gaussian".to_string()
            })?;
            if mean.len() != d {
                return Err(format!(
                    "likelihood.mean has {} entries, expected {} parameters",
                    mean.len(),
                    d
                ));
            }
            let cov = if let Some(cov_rows) = like_cov {
                if cov_rows.len() != d || cov_rows.iter().any(|r| r.len() != d) {
                    return Err(format!("likelihood.cov must be a {}x{} matrix", d, d));
                }
                let mut flat = Vec::with_capacity(d * d);
                for r in cov_rows {
                    flat.extend_from_slice(&r);
                }
                flat
            } else if let (Some(stds), Some(corr_rows)) = (like_std, like_corr) {
                if stds.len() != d {
                    return Err(format!("likelihood.std must have {} entries", d));
                }
                if corr_rows.len() != d || corr_rows.iter().any(|r| r.len() != d) {
                    return Err(format!("likelihood.corr must be a {}x{} matrix", d, d));
                }
                let mut flat = vec![0.0; d * d];
                for r in 0..d {
                    for c in 0..d {
                        flat[r * d + c] = corr_rows[r][c] * stds[r] * stds[c];
                    }
                }
                flat
            } else {
                return Err(
                    "multivariate_gaussian requires either 'cov' or both 'std' and 'corr'"
                        .to_string(),
                );
            };
            LikelihoodConfig::MultivariateGaussian { mean, cov }
        }
        "flat_lcdm" => {
            if d != 2 {
                return Err(format!(
                    "flat_lcdm expects exactly 2 parameters [H0, Omega_m], got {}",
                    d
                ));
            }
            if let Some((h0_t, om_t)) = synthetic_truth {
                if mu_obs.is_empty() && !z_mu.is_empty() {
                    mu_obs = z_mu
                        .iter()
                        .map(|&z| flat_lcdm_distance_modulus(z, h0_t, om_t))
                        .collect();
                }
                if hz_obs.is_empty() && !z_hz.is_empty() {
                    hz_obs = z_hz
                        .iter()
                        .map(|&z| h0_t * flat_lcdm_ez(z, om_t))
                        .collect();
                }
            }
            if z_mu.len() != mu_obs.len() || z_mu.len() != mu_err.len() {
                return Err("flat_lcdm: z_mu, mu_obs, and mu_err must have equal length".to_string());
            }
            if z_hz.len() != hz_obs.len() || z_hz.len() != hz_err.len() {
                return Err("flat_lcdm: z_hz, hz_obs, and hz_err must have equal length".to_string());
            }
            if z_mu.is_empty() && z_hz.is_empty() {
                return Err("flat_lcdm requires at least one mu(z) or H(z) data point".to_string());
            }
            LikelihoodConfig::FlatLcdm {
                z_mu,
                mu_obs,
                mu_err,
                z_hz,
                hz_obs,
                hz_err,
            }
        }
        "shared_library" => {
            let path = so_path.ok_or_else(|| {
                "likelihood.path is required for type: shared_library".to_string()
            })?;
            LikelihoodConfig::SharedLibrary {
                path,
                eval_symbol,
                init_symbol,
                free_symbol,
                config_str: so_config_str,
                thread_safe,
            }
        }
        "cobaya_bridge" => {
            let yaml = cobaya_yaml.ok_or_else(|| {
                "likelihood.cobaya_yaml is required for type: cobaya_bridge".to_string()
            })?;
            LikelihoodConfig::CobayaBridge {
                python_bin,
                worker_script,
                cobaya_yaml: yaml,
                use_logpost,
                omp_threads,
            }
        }
        other => {
            return Err(format!(
                "Unknown likelihood.type '{}' (supported: multivariate_gaussian, flat_lcdm, shared_library, cobaya_bridge)",
                other
            ));
        }
    };

    Ok(RunConfig {
        name: run_name,
        output_root,
        parallel,
        n_chains,
        mcmc,
        params,
        initials,
        likelihood,
    })
}

/// Reads and parses a CosmoRattle YAML file from disk.
pub fn load_yaml_config(path: &str) -> Result<RunConfig, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read config '{}': {}", path, e))?;
    parse_yaml_config(&text)
}

/// Generates dispersed initial points inside prior bounds from `ref: [center, spread]`.
pub fn resolve_initials(cfg: &RunConfig) -> Vec<Vec<f64>> {
    if let Some(ref explicit) = cfg.initials {
        return explicit.clone();
    }
    let d = cfg.params.len();
    let mut sampler = NormalSampler::for_chain(cfg.mcmc.seed ^ 0x517c_c1b7_2722_0a95, 0);
    let mut inits = Vec::with_capacity(cfg.n_chains);
    for _ in 0..cfg.n_chains {
        let mut pt = Vec::with_capacity(d);
        for p in &cfg.params {
            let draw = p.ref_mean + p.ref_std * sampler.next_standard_normal();
            let margin = 1e-6 * (p.prior_max - p.prior_min);
            let clamped = draw.clamp(p.prior_min + margin, p.prior_max - margin);
            pt.push(clamped);
        }
        inits.push(pt);
    }
    inits
}

/// Executes a parsed `RunConfig`, optionally exporting GetDist chains and a summary report.
pub fn execute_config(cfg: &RunConfig) -> Result<(SamplerResult, f64), String> {
    let lowers: Vec<f64> = cfg.params.iter().map(|p| p.prior_min).collect();
    let uppers: Vec<f64> = cfg.params.iter().map(|p| p.prior_max).collect();
    let proposals: Vec<f64> = cfg.params.iter().map(|p| p.proposal).collect();
    let box_prior = FlatPrior::new(lowers, uppers);
    let initials = resolve_initials(cfg);

    let g_priors: Vec<(usize, f64, f64)> = cfg
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.gaussian_prior.map(|(mu, s)| (i, mu, 1.0 / s)))
        .collect();

    let t0 = Instant::now();
    let res = match &cfg.likelihood {
        LikelihoodConfig::MultivariateGaussian { mean, cov } => {
            let target = PosteriorWithGaussianPriors {
                inner: MultivariateGaussian::new(mean.clone(), cov, Some(box_prior)),
                priors: g_priors,
            };
            if cfg.parallel && cfg.n_chains > 1 {
                run_multi_chain_parallel(Arc::new(target), &initials, &proposals, &cfg.mcmc)
            } else {
                run_multi_chain(&target, &initials, &proposals, &cfg.mcmc)
            }
        }
        LikelihoodConfig::FlatLcdm {
            z_mu,
            mu_obs,
            mu_err,
            z_hz,
            hz_obs,
            hz_err,
        } => {
            let target = PosteriorWithGaussianPriors {
                inner: FlatLcdmToy::new(
                    z_mu.clone(),
                    mu_obs.clone(),
                    mu_err.clone(),
                    z_hz.clone(),
                    hz_obs.clone(),
                    hz_err.clone(),
                    box_prior,
                ),
                priors: g_priors,
            };
            if cfg.parallel && cfg.n_chains > 1 {
                run_multi_chain_parallel(Arc::new(target), &initials, &proposals, &cfg.mcmc)
            } else {
                run_multi_chain(&target, &initials, &proposals, &cfg.mcmc)
            }
        }
        LikelihoodConfig::SharedLibrary {
            path,
            eval_symbol,
            init_symbol,
            free_symbol,
            config_str,
            thread_safe,
        } => {
            let inner = SharedLibLikelihood::open(
                path,
                init_symbol.as_deref(),
                eval_symbol,
                free_symbol.as_deref(),
                config_str,
                box_prior,
                *thread_safe,
            )?;
            let target = PosteriorWithGaussianPriors {
                inner,
                priors: g_priors,
            };
            if cfg.parallel && cfg.n_chains > 1 {
                run_multi_chain_parallel(Arc::new(target), &initials, &proposals, &cfg.mcmc)
            } else {
                run_multi_chain(&target, &initials, &proposals, &cfg.mcmc)
            }
        }
        LikelihoodConfig::CobayaBridge {
            python_bin,
            worker_script,
            cobaya_yaml,
            use_logpost,
            omp_threads,
        } => {
            let py = python_bin.clone();
            let script = worker_script.clone();
            let yaml = cobaya_yaml.clone();
            let pnames: Vec<String> = cfg.params.iter().map(|p| p.name.clone()).collect();
            let lp_mode = *use_logpost;
            let omp = *omp_threads;
            let d = cfg.params.len();
            run_multi_chain_with_factory(
                d,
                move |_chain_idx| {
                    let inner = CobayaWorkerLikelihood::spawn(
                        &py,
                        &script,
                        &yaml,
                        &pnames,
                        lp_mode,
                        omp,
                        box_prior.clone(),
                    )?;
                    Ok(PosteriorWithGaussianPriors {
                        inner,
                        priors: g_priors.clone(),
                    })
                },
                &initials,
                &proposals,
                &cfg.mcmc,
                cfg.parallel,
            )?
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    if let Some(ref root) = cfg.output_root {
        if let Some(parent) = Path::new(root).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("Failed to create output directory '{}': {}", parent.display(), e)
                })?;
            }
        }
        let names: Vec<&str> = cfg.params.iter().map(|p| p.name.as_str()).collect();
        let labels: Vec<&str> = cfg.params.iter().map(|p| p.latex.as_str()).collect();
        export_getdist_chains(root, &names, &labels, &res.chains)
            .map_err(|e| format!("Failed to export GetDist chains to '{}': {}", root, e))?;

        let summary_path = format!("{}.summary.txt", root);
        let mut f = File::create(&summary_path)
            .map_err(|e| format!("Failed to write summary '{}': {}", summary_path, e))?;
        let total_steps = cfg.mcmc.n_steps * cfg.n_chains;
        let rate = (total_steps as f64) / (elapsed_ms * 1e-3);
        writeln!(f, "# CosmoRattle run: {}", cfg.name).ok();
        writeln!(
            f,
            "# chains={} steps_per_chain={} burn_in={} thin={} elapsed_ms={:.2} steps_per_sec={:.0} mean_acc={:.4}",
            cfg.n_chains,
            cfg.mcmc.n_steps,
            cfg.mcmc.burn_in,
            cfg.mcmc.thin,
            elapsed_ms,
            rate,
            res.mean_acceptance_rate()
        )
        .ok();
        writeln!(f, "{:<14} {:>12} {:>12} {:>10} {:>10} {:>10}", "param", "mean", "std", "split_Rhat", "R_minus_1", "ESS").ok();
        for (p, s) in cfg.params.iter().zip(res.summaries.iter()) {
            writeln!(
                f,
                "{:<14} {:>12.6} {:>12.6} {:>10.5} {:>10.5} {:>10.1}",
                p.name, s.mean, s.std, s.rhat, s.r_minus_1, s.ess
            )
            .ok();
        }
    }

    Ok((res, elapsed_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_and_execute_yaml_gaussian() {
        let yaml = r#"
# Mini test config
run:
  name: unit_gauss
  parallel: true

sampler:
  n_chains: 4
  n_steps: 12000
  burn_in: 3000
  thin: 2
  adapt_start: 200
  adapt_interval: 100
  seed: 77

params:
  x:
    latex: "x"
    prior: [-10.0, 10.0]
    ref: [1.0, 1.0]
    proposal: 0.5
  y:
    latex: "y"
    prior: [-10.0, 10.0]
    ref: [-2.0, 1.0]
    proposal: 0.7

likelihood:
  type: multivariate_gaussian
  mean: [1.0, -2.0]
  std: [1.0, 1.5]
  corr: [[1.0, 0.6], [0.6, 1.0]]
"#;
        let cfg = parse_yaml_config(yaml).expect("YAML parse failed");
        let (res, _ms) = execute_config(&cfg).expect("execute_config failed");
        assert!(res.max_rhat() < 1.02);
        assert!((res.summaries[0].mean - 1.0).abs() < 0.10);
        assert!((res.summaries[1].mean + 2.0).abs() < 0.15);
    }
}
