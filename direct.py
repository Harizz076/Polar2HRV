# research_hrv_whole_with_prsa_fix.py
import numpy as np
import pandas as pd
import warnings
from scipy import signal, interpolate
import neurokit2 as nk
import antropy as ant
import nolds
import os

warnings.filterwarnings("ignore")

# ---------------------------
# CONFIG
# ---------------------------
INPUT_CSV = "/home/haris/COGSCI/Soundbr/Data/Justin.CSV"
RR_COLUMN = "duration"         # column in CSV (ms)
FS_INTERP = 4.0                # Hz for interpolated tachogram
WELCH_NPERSEG = 256

VLF_BAND = (0.0033, 0.04)
LF_BAND  = (0.04,   0.15)
HF_BAND  = (0.15,   0.40)

# ---------------------------
# UTILITIES / CLEANING
# ---------------------------
def clean_rr_ms(rr_ms):
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[np.isfinite(rr)]
    rr = rr[(rr > 200) & (rr < 3000)]
    if rr.size >= 3:
        med = np.median(rr)
        rr = rr[(rr > 0.5*med) & (rr < 1.5*med)]
    return rr

def successive_diff_ms(rr_ms):
    return np.diff(rr_ms)

def nn50(rr_ms):
    return int(np.sum(np.abs(successive_diff_ms(rr_ms)) > 50.0))

def pnn50(rr_ms):
    return 100.0 * nn50(rr_ms) / (len(rr_ms) - 1) if len(rr_ms) > 1 else np.nan

def hr_from_rr_ms(rr_ms):
    return 60000.0 / rr_ms

# ---------------------------
# PRSA (robust windowed implementation)
# ---------------------------
def prsa_windowed(rr_ms, anchors_type="deceleration", k=2):
    """
    Windowed PRSA-like DC/AC computation.
      - rr_ms: array of RR intervals (ms)
      - anchors_type: "deceleration" (diff>0) or "acceleration" (diff<0)
      - k: number of beats to average before and after anchor
    Returns a single scalar: 0.5 * (mean(pre_means) - mean(post_means))
    """
    rr = np.asarray(rr_ms, dtype=float)
    n = len(rr)
    if n < (2*k + 3):  # require at least space for one window
        return np.nan

    diff = rr[1:] - rr[:-1]
    if anchors_type == "deceleration":
        idx = np.where(diff > 0)[0] + 1
    else:
        idx = np.where(diff < 0)[0] + 1

    # Keep anchors that have a full k-beat window on both sides
    idx = idx[(idx - k >= 0) & (idx + k < n)]

    # Fallback: if anchors too few, use interior beats as pseudo-anchors
    if len(idx) < 2:
        idx = np.arange(k, n - k)

    # Compute pre/post means for each anchor
    pre_means = []
    post_means = []
    for a in idx:
        pre = rr[a - k : a]        # k values before anchor
        post = rr[a + 1 : a + 1 + k]  # k values after anchor
        if len(pre) == k and len(post) == k:
            pre_means.append(np.mean(pre))
            post_means.append(np.mean(post))

    if len(pre_means) == 0 or len(post_means) == 0:
        return np.nan

    return 0.5 * (np.mean(pre_means) - np.mean(post_means))

def moving_average(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x.copy()
    return np.convolve(x, np.ones(w)/w, mode="same")

def compute_dc_ac_and_mod(rr_ms, k_dc=2, k_mod=5, mod_window=5):
    """
    Compute DC, AC with small window k_dc (fast response),
    and DCmod/ACmod by smoothing RR and using window k_mod.
    Returns (dc, ac, dcmod, acmod).
    """
    rr = np.asarray(rr_ms, dtype=float)
    # DC / AC
    dc = prsa_windowed(rr, anchors_type="deceleration", k=k_dc)
    ac = prsa_windowed(rr, anchors_type="acceleration", k=k_dc)
    # DCmod / ACmod: smooth then compute with larger window
    rr_sm = moving_average(rr, mod_window)
    dcmod = prsa_windowed(rr_sm, anchors_type="deceleration", k=k_mod)
    acmod = prsa_windowed(rr_sm, anchors_type="acceleration", k=k_mod)
    return dc, ac, dcmod, acmod

# ---------------------------
# other helpers (histogram, stress, PSD, nonlinear) — unchanged but included
# ---------------------------
def triangular_index(rr_ms):
    if len(rr_ms) < 3:
        return np.nan
    counts, _ = np.histogram(rr_ms, bins="auto")
    return len(rr_ms) / counts.max() if counts.max() > 0 else np.nan

def tinn(rr_ms):
    if len(rr_ms) < 20:
        return np.nan
    counts, edges = np.histogram(rr_ms, bins="auto")
    zero_bins = np.where(counts == 0)[0]
    if len(zero_bins) < 2:
        return np.nan
    left = edges[zero_bins[0]]
    right = edges[zero_bins[-1]+1]
    return right - left

def baevsky_stress_index(rr_ms):
    if len(rr_ms) < 5:
        return np.nan
    counts, edges = np.histogram(rr_ms, bins=50)
    idx = np.argmax(counts)
    Mo = 0.5 * (edges[idx] + edges[idx+1])
    AMo = 100.0 * counts[idx] / counts.sum()
    MxDMn = rr_ms.max() - rr_ms.min()
    return AMo / (2 * Mo * (MxDMn / 1000.0)) if MxDMn > 0 else np.nan

def resample_tachogram(rr_ms, fs=FS_INTERP):
    t_beats = np.cumsum(rr_ms) / 1000.0
    if len(t_beats) < 3 or t_beats[-1] - t_beats[0] < 1.0:
        return None, None
    f = interpolate.interp1d(t_beats, rr_ms, kind="cubic", fill_value="extrapolate")
    t_uniform = np.arange(t_beats[0], t_beats[-1], 1.0/fs)
    if len(t_uniform) < 8:
        return None, None
    x_uniform = signal.detrend(f(t_uniform), type="linear")
    return t_uniform, x_uniform

def band_power_welch(x, fs, band, nperseg=WELCH_NPERSEG):
    if x is None:
        return np.nan, np.nan, np.nan
    nperseg = min(nperseg, len(x))
    if nperseg < 8:
        return np.nan, np.nan, np.nan
    f, Pxx = signal.welch(x, fs=fs, nperseg=nperseg, detrend=False, window='hann')
    lo, hi = band
    idx = np.logical_and(f >= lo, f < hi)
    if not np.any(idx):
        return np.nan, np.nan, np.nan
    power = np.trapz(Pxx[idx], f[idx])
    logp = np.log(power) if power > 0 else np.nan
    cfreq = np.trapz(f[idx]*Pxx[idx], f[idx]) / power if power > 0 else np.nan
    return power, logp, cfreq

def approximate_entropy(x, m=2, r=None):
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N <= m+1:
        return np.nan
    if r is None:
        r = 0.2 * np.std(x, ddof=1) if np.std(x, ddof=1) > 0 else 0.0
    if r <= 0:
        return np.nan
    def _phi(m_local):
        M = N - m_local + 1
        X = np.array([x[i:i+m_local] for i in range(M)])
        C = np.sum(np.max(np.abs(X[:, None] - X[None, :]), axis=2) <= r, axis=0) / M
        C = np.clip(C, 1e-12, None)
        return np.sum(np.log(C)) / M
    return abs(_phi(m) - _phi(m+1))

def mse_series(rr_ms, max_scale=20):
    out = {}
    x = np.asarray(rr_ms, dtype=float)
    for s in range(1, max_scale+1):
        L = len(x) // s
        if L < 10:
            out[f"MSE({s})"] = np.nan
            continue
        cg = x[:L*s].reshape(L, s).mean(axis=1)
        try:
            out[f"MSE({s})"] = ant.sample_entropy(cg, order=2)
        except Exception:
            out[f"MSE({s})"] = np.nan
    return out

def recurrence_measures(rr_ms, m=2, tau=1, eps_scale=0.1):
    x = np.asarray(rr_ms, dtype=float)
    N = len(x) - (m-1)*tau
    if N <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    Y = np.column_stack([x[i:i+N] for i in range(0, m*tau, tau)])
    D = np.sqrt(((Y[:, None] - Y[None, :])**2).sum(axis=2))
    eps = eps_scale * np.std(D[np.isfinite(D)])
    if not np.isfinite(eps) or eps <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    R = (D <= eps).astype(int)
    np.fill_diagonal(R, 0)
    rec_rate = 100.0 * R.sum() / (R.size)
    lengths = []
    for i in range(R.shape[0]-1):
        j = 0
        while j < R.shape[1]-1:
            if R[i,j]==1 and R[i+1,j+1]==1:
                L = 1
                a, b = i+1, j+1
                while a < R.shape[0]-1 and b < R.shape[1]-1 and R[a,b]==1 and R[a+1,b+1]==1:
                    L += 1; a += 1; b += 1
                lengths.append(L)
                j = b + 1
            else:
                j += 1
    if len(lengths) == 0:
        return rec_rate, 0.0, 0.0, 0.0, 0.0
    meanL = float(np.mean(lengths))
    maxL = float(np.max(lengths))
    det = 100.0 * sum(lengths) / (R.sum() + 1e-12)
    vals, cnts = np.unique(lengths, return_counts=True)
    p = cnts / cnts.sum()
    shannon = float(-np.sum(p * np.log(p + 1e-12)))
    return float(rec_rate), float(det), shannon, meanL, maxL

# ---------------------------
# HRV compute (whole-session)
# ---------------------------
def compute_hrv_metrics_whole(rr_ms):
    rr_ms = np.asarray(rr_ms, dtype=float)
    if len(rr_ms) < 5:
        raise ValueError("Not enough RR intervals to compute HRV metrics reliably.")

    mean_rr = float(np.mean(rr_ms))
    sdnn = float(np.std(rr_ms, ddof=1)) if len(rr_ms) > 1 else np.nan
    diffs = successive_diff_ms(rr_ms)
    rmssd = float(np.sqrt(np.mean(diffs**2))) if len(diffs) > 0 else np.nan
    nn50_val = nn50(rr_ms)
    pnn50_val = pnn50(rr_ms)

    hr_inst = hr_from_rr_ms(rr_ms)
    mean_hr = float(np.mean(hr_inst))
    sd_hr = float(np.std(hr_inst, ddof=1)) if len(hr_inst) > 1 else np.nan
    min_hr = float(np.min(hr_inst))
    max_hr = float(np.max(hr_inst))

    # SDANN & SDNN index (5-min segmentation)
    def segment_5min_stats(rr_ms_local):
        times = np.cumsum(rr_ms_local) / 1000.0
        segs = []
        start = 0
        while start < len(rr_ms_local):
            end_time = times[start] + 5*60.0
            end = np.searchsorted(times, end_time)
            if end - start >= 2:
                segs.append(rr_ms_local[start:end])
            start = end
        if len(segs) < 1:
            return np.nan, np.nan
        means = [np.mean(s) for s in segs if len(s) >= 2]
        sds = [np.std(s, ddof=1) for s in segs if len(s) >= 2]
        sdann = float(np.std(means, ddof=1)) if len(means) >= 2 else np.nan
        sdnn_index = float(np.mean(sds)) if len(sds) > 0 else np.nan
        return sdann, sdnn_index

    sdann, sdnn_index = segment_5min_stats(rr_ms)

    rr_tri = float(triangular_index(rr_ms))
    tinn_val = float(tinn(rr_ms)) if not np.isnan(tinn(rr_ms)) else np.nan

    # NEW: DC/AC and DCmod/ACmod (robust)
    dc, ac, dcmod, acmod = compute_dc_ac_and_mod(rr_ms, k_dc=2, k_mod=5, mod_window=5)

    # Frequency domain
    t_u, x_u = resample_tachogram(rr_ms, fs=FS_INTERP)
    if x_u is None:
        vlf_power = lf_power = hf_power = total_power = np.nan
        vlf_log = lf_log = hf_log = np.nan
        vlf_cfreq = lf_cfreq = hf_cfreq = np.nan
        vlf_perc = lf_perc = hf_perc = np.nan
        lf_nu = hf_nu = np.nan
        lf_hf_ratio = np.nan
        resp_hz = np.nan
    else:
        vlf_power, vlf_log, vlf_cfreq = band_power_welch(x_u, FS_INTERP, VLF_BAND, nperseg=WELCH_NPERSEG)
        lf_power, lf_log, lf_cfreq = band_power_welch(x_u, FS_INTERP, LF_BAND, nperseg=WELCH_NPERSEG)
        hf_power, hf_log, hf_cfreq = band_power_welch(x_u, FS_INTERP, HF_BAND, nperseg=WELCH_NPERSEG)
        if any(np.isnan([vlf_power, lf_power, hf_power])):
            total_power = np.nan
        else:
            total_power = vlf_power + lf_power + hf_power
        if np.isfinite(total_power) and total_power > 0:
            vlf_perc = 100.0 * vlf_power / total_power if np.isfinite(vlf_power) else np.nan
            lf_perc  = 100.0 * lf_power  / total_power if np.isfinite(lf_power) else np.nan
            hf_perc  = 100.0 * hf_power  / total_power if np.isfinite(hf_power) else np.nan
        else:
            vlf_perc = lf_perc = hf_perc = np.nan
        lf_nu = 100.0 * lf_power / (lf_power + hf_power) if np.isfinite(lf_power) and np.isfinite(hf_power) and (lf_power + hf_power) > 0 else np.nan
        hf_nu = 100.0 * hf_power / (lf_power + hf_power) if np.isfinite(lf_power) and np.isfinite(hf_power) and (lf_power + hf_power) > 0 else np.nan
        lf_hf_ratio = (lf_power / hf_power) if np.isfinite(lf_power) and np.isfinite(hf_power) and hf_power > 0 else np.nan
        resp_hz = float(hf_cfreq) if np.isfinite(hf_cfreq) else np.nan

    # Nonlinear metrics
    sd1 = float(rmssd / np.sqrt(2)) if np.isfinite(rmssd) else np.nan
    sd2 = float(np.sqrt(max(2 * (sdnn**2) - (rmssd**2) / 2.0, 0.0))) if np.isfinite(sdnn) and np.isfinite(rmssd) else np.nan
    sd2sd1 = float(sd2 / sd1) if np.isfinite(sd2) and np.isfinite(sd1) and sd1 != 0 else np.nan

    r_apen = 0.2 * np.std(rr_ms, ddof=1) if np.std(rr_ms, ddof=1) > 0 else 0.0
    ApEn = approximate_entropy(rr_ms, m=2, r=r_apen) if r_apen > 0 else np.nan
    try:
        SampEn = float(ant.sample_entropy(rr_ms, order=2))
    except Exception:
        SampEn = np.nan

    try:
        alpha1 = float(nolds.dfa(rr_ms, nvals=list(range(4, min(16, len(rr_ms)//2))))) if len(rr_ms) >= 16 else np.nan
    except Exception:
        alpha1 = np.nan
    try:
        alpha2 = float(nolds.dfa(rr_ms, nvals=list(range(16, min(64, len(rr_ms)//2))))) if len(rr_ms) >= 64 else np.nan
    except Exception:
        alpha2 = np.nan

    try:
        D2 = float(nolds.corr_dim(rr_ms, emb_dim=10)) if len(rr_ms) >= 200 else np.nan
    except Exception:
        D2 = np.nan

    REC, DET, Shannon, MeanLine, MaxLine = recurrence_measures(rr_ms)

    PNS_index = float(np.log(rmssd)) if np.isfinite(rmssd) and rmssd > 0 else np.nan
    SNS_index = float((mean_hr - 100.0) / 12.0) if np.isfinite(mean_hr) else np.nan

    mse_vals = mse_series(rr_ms, max_scale=20)

    metrics = {
        "PNS index": PNS_index,
        "SNS index": SNS_index,
        "Stress index": float(baevsky_stress_index(rr_ms)),

        "Mean RR (ms)": mean_rr,
        "SDNN (ms)": sdnn,
        "Mean HR (beats/min)": mean_hr,
        "SD HR (beats/min)": sd_hr,
        "Min HR (beats/min)": min_hr,
        "Max HR (beats/min)": max_hr,
        "RMSSD (ms)": rmssd,
        "NN50 (beats)": nn50_val,
        "pNN50 (%)": pnn50_val,
        "SDANN (ms)": sdann,
        "SDNN index (ms)": sdnn_index,
        "RR Triangular Index": rr_tri,
        "TINN (ms)": tinn_val,

        "DC (ms)": float(dc) if np.isfinite(dc) else np.nan,
        "DCmod (ms)": float(dcmod) if np.isfinite(dcmod) else np.nan,
        "AC (ms)": float(ac) if np.isfinite(ac) else np.nan,
        "ACmod (ms)": float(acmod) if np.isfinite(acmod) else np.nan,

        "VLF (Hz)": float(vlf_cfreq) if 'vlf_cfreq' in locals() else np.nan,
        "LF (Hz)": float(lf_cfreq) if 'lf_cfreq' in locals() else np.nan,
        "HF (Hz)": float(hf_cfreq) if 'hf_cfreq' in locals() else np.nan,

        "VLF (ms^2)": float(vlf_power) if 'vlf_power' in locals() else np.nan,
        "LF (ms^2)": float(lf_power) if 'lf_power' in locals() else np.nan,
        "HF (ms^2)": float(hf_power) if 'hf_power' in locals() else np.nan,

        "VLF (log)": float(vlf_log) if 'vlf_log' in locals() else np.nan,
        "LF (log)": float(lf_log) if 'lf_log' in locals() else np.nan,
        "HF (log)": float(hf_log) if 'hf_log' in locals() else np.nan,

        "VLF (%)": vlf_perc,
        "LF (%)": lf_perc,
        "HF (%)": hf_perc,
        "LF (n.u.)": lf_nu,
        "HF (n.u.)": hf_nu,

        "Total power (ms^2)": total_power,
        "LF/HF ratio": lf_hf_ratio,
        "RESP (Hz)": resp_hz,

        "SD1 (ms)": sd1,
        "SD2 (ms)": sd2,
        "SD2/SD1 Ratio": sd2sd1,

        "Approximate entropy (ApEn)": ApEn,
        "Sample entropy (SampEn)": SampEn,
        "alpha 1": alpha1,
        "alpha 2": alpha2,
        "Correlation Dimension (D2)": D2,

        "Mean line length (beats)": MeanLine,
        "Max line length (beats)": MaxLine,
        "REC (%)": REC,
        "DET (%)": DET,
        "Shannon Entropy": Shannon,
    }

    metrics.update(mse_vals)
    return metrics

def compute_hrv(rr_ms):
    """
    Compute HRV metrics using only the custom math functions defined in this script.
    Input:
        rr_ms : array of RR intervals in ms
    Output:
        metrics : dict of HRV features
    """
    rr_ms = clean_rr_ms(rr_ms)
    if len(rr_ms) < 5:
        return {}

    # Time-domain
    mean_rr = float(np.mean(rr_ms))
    sdnn = float(np.std(rr_ms, ddof=1))
    diffs = successive_diff_ms(rr_ms)
    rmssd = float(np.sqrt(np.mean(diffs**2))) if len(diffs) > 0 else np.nan
    nn50_val = nn50(rr_ms)
    pnn50_val = pnn50(rr_ms)
    hr_inst = hr_from_rr_ms(rr_ms)
    mean_hr = float(np.mean(hr_inst))
    sd_hr = float(np.std(hr_inst, ddof=1)) if len(hr_inst) > 1 else np.nan
    min_hr = float(np.min(hr_inst))
    max_hr = float(np.max(hr_inst))

    # 5-min segment stats
    def segment_5min_stats(rr_ms_local):
        times = np.cumsum(rr_ms_local) / 1000.0
        segs = []
        start = 0
        while start < len(rr_ms_local):
            end_time = times[start] + 5*60.0
            end = np.searchsorted(times, end_time)
            if end - start >= 2:
                segs.append(rr_ms_local[start:end])
            start = end
        if len(segs) < 1:
            return np.nan, np.nan
        means = [np.mean(s) for s in segs]
        sds = [np.std(s, ddof=1) for s in segs]
        sdann = float(np.std(means, ddof=1)) if len(means) >= 2 else np.nan
        sdnn_index = float(np.mean(sds)) if len(sds) > 0 else np.nan
        return sdann, sdnn_index
    sdann, sdnn_index = segment_5min_stats(rr_ms)

    # Histogram-based
    rr_tri = float(triangular_index(rr_ms))
    tinn_val = float(tinn(rr_ms))

    # PRSA based
    dc, ac, dcmod, acmod = compute_dc_ac_and_mod(rr_ms, k_dc=2, k_mod=5, mod_window=5)

    # Frequency domain
    t_u, x_u = resample_tachogram(rr_ms, fs=FS_INTERP)
    if x_u is None:
        vlf_power = lf_power = hf_power = total_power = np.nan
        vlf_log = lf_log = hf_log = np.nan
        vlf_cfreq = lf_cfreq = hf_cfreq = np.nan
        vlf_perc = lf_perc = hf_perc = np.nan
        lf_nu = hf_nu = np.nan
        lf_hf_ratio = np.nan
        resp_hz = np.nan
    else:
        vlf_power, vlf_log, vlf_cfreq = band_power_welch(x_u, FS_INTERP, VLF_BAND)
        lf_power, lf_log, lf_cfreq = band_power_welch(x_u, FS_INTERP, LF_BAND)
        hf_power, hf_log, hf_cfreq = band_power_welch(x_u, FS_INTERP, HF_BAND)
        total_power = vlf_power + lf_power + hf_power
        if total_power > 0:
            vlf_perc = 100.0 * vlf_power / total_power
            lf_perc  = 100.0 * lf_power  / total_power
            hf_perc  = 100.0 * hf_power  / total_power
            lf_nu = 100.0 * lf_power / (lf_power + hf_power)
            hf_nu = 100.0 * hf_power / (lf_power + hf_power)
        else:
            vlf_perc = lf_perc = hf_perc = np.nan
            lf_nu = hf_nu = np.nan
        lf_hf_ratio = lf_power / hf_power if hf_power > 0 else np.nan
        resp_hz = float(hf_cfreq)

    # Nonlinear
    sd1 = rmssd / np.sqrt(2)
    sd2 = np.sqrt(max(2*(sdnn**2) - (rmssd**2)/2.0, 0.0))
    sd2sd1 = sd2 / sd1 if sd1 > 0 else np.nan
    ApEn = approximate_entropy(rr_ms, m=2)
    try:
        SampEn = float(ant.sample_entropy(rr_ms, order=2))
    except Exception:
        SampEn = np.nan
    REC, DET, Shannon, MeanLine, MaxLine = recurrence_measures(rr_ms)

    # Stress & indices
    stress_idx = float(baevsky_stress_index(rr_ms))
    PNS_index = float(np.log(rmssd)) if rmssd > 0 else np.nan
    SNS_index = float((mean_hr - 100.0) / 12.0)

    # Multiscale entropy
    mse_vals = mse_series(rr_ms, max_scale=20)

    metrics = {
        "Mean RR (ms)": mean_rr,
        "SDNN (ms)": sdnn,
        "RMSSD (ms)": rmssd,
        "NN50": nn50_val,
        "pNN50 (%)": pnn50_val,
        "Mean HR": mean_hr,
        "SD HR": sd_hr,
        "Min HR": min_hr,
        "Max HR": max_hr,
        "SDANN": sdann,
        "SDNN index": sdnn_index,
        "RR Triangular Index": rr_tri,
        "TINN": tinn_val,
        "DC": dc, "AC": ac,
        "DCmod": dcmod, "ACmod": acmod,
        "VLF power": vlf_power, "LF power": lf_power, "HF power": hf_power,
        "Total power": total_power,
        "VLF %": vlf_perc, "LF %": lf_perc, "HF %": hf_perc,
        "LF/HF ratio": lf_hf_ratio,
        "RESP Hz": resp_hz,
        "SD1": sd1, "SD2": sd2, "SD2/SD1": sd2sd1,
        "Approx Entropy": ApEn, "Sample Entropy": SampEn,
        "REC": REC, "DET": DET, "Shannon": Shannon,
        "Mean line length": MeanLine, "Max line length": MaxLine,
        "Stress index": stress_idx,
        "PNS index": PNS_index, "SNS index": SNS_index
    }
    metrics.update(mse_vals)
    return metrics

# ---------------------------
# MAIN
# ---------------------------
def main():
    # Ask for file name
    file_name = input("Enter the CSV filename (e.g., verify.csv): ").strip()

    # Load Polar Flow RR CSV
    df = pd.read_csv(file_name)

    # Rename duration → rr_interval
    df = df.rename(columns={"duration": "rr_interval"})

    # Convert RR to ms if not already, and make timestamps
    df["timestamp"] = np.cumsum(df["rr_interval"].values) / 1000.0

    # Ask user for durations
    baseline_dur = float(input("Enter baseline duration (s): "))
    session_dur = float(input("Enter session duration (s): "))
    new_baseline_dur = float(input("Enter new baseline duration (s): "))

    durations = [baseline_dur, session_dur, new_baseline_dur]
    labels = ["baseline", "session", "new_baseline"]

    results = []
    start_time = df["timestamp"].iloc[0]

    for duration, label in zip(durations, labels):
        end_time = start_time + duration
        segment = df[(df["timestamp"] >= start_time) & (df["timestamp"] < end_time)]

        if len(segment) > 0:
            rr = segment["rr_interval"].values
            hrv_metrics = compute_hrv(rr)  # your function
            hrv_metrics["phase"] = label
            results.append(hrv_metrics)

        start_time = end_time

    out = pd.DataFrame(results)
    out.to_csv("HRV_results_by_phase.csv", index=False)
    print("\n✅ HRV results saved to HRV_results_by_phase.csv")
    print(out)

if __name__ == "__main__":
    main()