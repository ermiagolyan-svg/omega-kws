"""
Pure-NumPy 16 kHz Linear Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF) AEC.

Design specifications:
  - Sample rate        : 16,000 Hz mono float32
  - Block size (B)     : 256 samples (16 ms)
  - FFT size (N_fft)   : 512 samples (50% overlap-save)
  - Partitions (M)     : 12 partitions (192 ms adaptive tail)
  - Double-Talk Detect : Normalized echo correlation + residual energy DTD
  - Silent-ref bypass  : Exact near-end pass-through when far-end ref < -55 dBFS
  - Coarse alignment   : FFT cross-correlation delay tracker (up to 250 ms)
  - Target performance : < 2.0 ms per 1,280-sample (80 ms) hop, ERLE >= 15 dB
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.fft import irfft, rfft


class LinearPBFDAFAEC:
    """
    Pure-NumPy 16 kHz Linear PBFDAF Acoustic Echo Canceller.

    Cancels linear acoustic echo from a far-end playback reference (e.g., Windows
    WASAPI loopback) while preserving near-end speech during double-talk and
    passing near-end audio untouched when the reference is silent (< -55 dBFS).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 256,
        n_fft: int = 512,
        n_partitions: int = 12,
        step_size: float = 0.65,
        silent_ref_dbfs: float = -55.0,
        max_delay_samples: int = 4000,
        coarse_align_enabled: bool = True,
    ) -> None:
        if int(n_fft) != 2 * int(block_size):
            raise ValueError(f"Overlap-save PBFDAF requires n_fft == 2 * block_size, got {n_fft} vs {block_size}")
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.n_fft = int(n_fft)
        self.n_partitions = int(n_partitions)
        self.n_bins = self.n_fft // 2 + 1
        self.step_size = float(step_size)
        self.silent_ref_dbfs = float(silent_ref_dbfs)
        self.silent_ref_rms = float(10.0 ** (self.silent_ref_dbfs / 20.0))
        self.silent_ref_pow = self.silent_ref_rms * self.silent_ref_rms
        self.max_delay_samples = max(0, int(max_delay_samples))
        self.coarse_align_enabled = bool(coarse_align_enabled)

        self._reg = np.float32(1e-6)
        self._power_smooth_alpha = np.float32(0.85)
        self._corr_win_len = 2048
        self._align_interval_blocks = 40  # ~640 ms

        self.reset()

    def reset(self) -> None:
        """Reset adaptive filter weights, delay buffers, and DTD state."""
        b = self.block_size
        m = self.n_partitions
        k = self.n_bins

        self._w = np.zeros((m, k), dtype=np.complex64)
        self._x_buf = np.zeros((m, k), dtype=np.complex64)
        self._x_prev = np.zeros(b, dtype=np.float32)
        self._power = np.full(k, 1e-4, dtype=np.float32)

        # Far-end delay ring for coarse delay compensation
        self._far_delay_hist = np.zeros(self.max_delay_samples + b, dtype=np.float32)
        self._coarse_delay_samples = 0

        # Rolling time-domain buffers for coarse cross-correlation alignment
        self._align_near_hist = np.zeros(self._corr_win_len, dtype=np.float32)
        self._align_far_hist = np.zeros(self._corr_win_len + self.max_delay_samples, dtype=np.float32)
        self._blocks_since_align = 0

        # Smoothed energies & DTD state
        self._p_near = 0.0
        self._p_y = 0.0
        self._p_e = 0.0
        self._p_far = 0.0
        self._far_span_pow = np.zeros(m, dtype=np.float32)
        self._converged_blocks = 0
        self._dtd_hangover = 0
        self._total_blocks = 0

        # Diagnostics from most recent block/hop
        self.last_erle_db = 0.0
        self.last_double_talk = False
        self.last_silent_bypass = True
        self.last_coarse_delay_samples = 0

    def _update_coarse_delay(self) -> None:
        if not self.coarse_align_enabled or self.max_delay_samples <= 0:
            return
        near_seg = self._align_near_hist
        far_seg = self._align_far_hist
        n_pow = float(np.mean(near_seg * near_seg))
        f_pow = float(np.mean(far_seg * far_seg))
        if n_pow < self.silent_ref_pow or f_pow < self.silent_ref_pow:
            return

        # Cross-correlate near_seg (len L) against far_seg (len L + D) via FFT
        l_near = len(near_seg)
        l_far = len(far_seg)
        n_corr = 1 << (l_far + l_near - 1).bit_length()
        spec_n = rfft(near_seg, n=n_corr)
        spec_f = rfft(far_seg, n=n_corr)
        cc = irfft(spec_n * np.conj(spec_f), n=n_corr)

        # Lag d >= 0 means near[t] aligns with far[t - d]
        # far_seg ends at the same time t as near_seg, so far_seg[L_far - L_near - d : L_far - d]
        # corresponds to lag d in [0, max_delay_samples].
        offset = l_far - l_near
        if offset <= 0:
            return
        max_d = min(self.max_delay_samples, offset)
        # In linear correlation cc[k] = sum_j near[j] * far[j - k] -> lag d = k - offset?
        # Compute cc_lag[d] = sum_j near[j] * far[offset - d + j]:
        # Using indices: rfft(near) * conj(rfft(far)) gives R[m] = sum_j near[j] * far[j - m].
        # Wait: near[j] corresponds to far[offset + j] when d = 0, i.e., m = -offset.
        # For lag d >= 0, we want m = -(offset - d) = d - offset.
        indices = (np.arange(max_d + 1) - offset) % n_corr
        lags_cc = cc[indices]

        peak_d = int(np.argmax(np.abs(lags_cc)))
        peak_val = float(np.abs(lags_cc[peak_d]))

        f_slice = far_seg[offset - peak_d : offset - peak_d + l_near]
        denom = math.sqrt(float(np.sum(near_seg * near_seg)) * float(np.sum(f_slice * f_slice)) + 1e-12)
        ncc = peak_val / denom

        # Only apply coarse shift if echo peak sits beyond ~1.5 blocks and NCC is confident
        if ncc >= 0.35:
            target_delay = max(0, peak_d - self.block_size) if peak_d > int(1.5 * self.block_size) else 0
            if abs(target_delay - self._coarse_delay_samples) >= 2 * self.block_size:
                self._coarse_delay_samples = target_delay
                self.last_coarse_delay_samples = target_delay
                self._w.fill(0.0)
                self._x_buf.fill(0.0)
                self._converged_blocks = 0

    def _get_aligned_far_block(self, far_blk: np.ndarray) -> np.ndarray:
        b = self.block_size
        if self.max_delay_samples <= 0:
            return far_blk
        self._far_delay_hist[:-b] = self._far_delay_hist[b:]
        self._far_delay_hist[-b:] = far_blk
        d = self._coarse_delay_samples
        if d == 0:
            return far_blk
        end_idx = len(self._far_delay_hist) - d
        start_idx = end_idx - b
        return np.ascontiguousarray(self._far_delay_hist[start_idx:end_idx], dtype=np.float32)

    def _process_block(self, near_blk: np.ndarray, far_blk: np.ndarray) -> np.ndarray:
        b = self.block_size
        m = self.n_partitions

        # Update coarse alignment rolling history with unshifted signals
        self._align_near_hist[:-b] = self._align_near_hist[b:]
        self._align_near_hist[-b:] = near_blk
        self._align_far_hist[:-b] = self._align_far_hist[b:]
        self._align_far_hist[-b:] = far_blk
        self._blocks_since_align += 1
        if self._blocks_since_align >= self._align_interval_blocks:
            self._blocks_since_align = 0
            self._update_coarse_delay()

        far_aligned = self._get_aligned_far_block(far_blk)
        far_blk_pow = float(np.mean(far_aligned * far_aligned))
        self._far_span_pow[1:] = self._far_span_pow[:-1]
        self._far_span_pow[0] = np.float32(far_blk_pow)
        far_span_active_pow = float(np.max(self._far_span_pow))

        # Silent-ref pass-through when reference < -55 dBFS
        if far_span_active_pow < self.silent_ref_pow:
            self._x_prev[:] = far_aligned
            self._x_buf[1:] = self._x_buf[:-1]
            self._x_buf[0].fill(0.0)
            self.last_silent_bypass = True
            self.last_double_talk = False
            self.last_erle_db = 0.0
            return near_blk.copy()

        self.last_silent_bypass = False

        # Overlap-save input framing: [x_prev (B), far_aligned (B)] -> 512-pt rfft
        x_frame = np.empty(self.n_fft, dtype=np.float32)
        x_frame[:b] = self._x_prev
        x_frame[b:] = far_aligned
        self._x_prev[:] = far_aligned

        x_cur = rfft(x_frame, n=self.n_fft).astype(np.complex64, copy=False)
        self._x_buf[1:] = self._x_buf[:-1]
        self._x_buf[0] = x_cur

        # Frequency-domain convolution across M partitions
        y_spec = np.sum(self._w * self._x_buf, axis=0)
        y_time = irfft(y_spec, n=self.n_fft)[b:].astype(np.float32, copy=False)
        e_time = (near_blk - y_time).astype(np.float32, copy=False)

        near_pow = float(np.mean(near_blk * near_blk))
        y_pow = float(np.mean(y_time * y_time))
        e_pow = float(np.mean(e_time * e_time))

        # Smoothed power trackers
        self._p_near = 0.85 * self._p_near + 0.15 * near_pow
        self._p_y = 0.85 * self._p_y + 0.15 * y_pow
        self._p_e = 0.85 * self._p_e + 0.15 * e_pow
        self._p_far = 0.85 * self._p_far + 0.15 * far_blk_pow

        # Double-Talk Detector (DTD)
        # 1) Once echo estimate has nontrivial energy, check correlation between near and y
        #    and compare residual error energy against predicted echo energy.
        is_double_talk = False
        if self._converged_blocks >= 8 and self._p_y > 1e-8:
            corr_ny = float(np.dot(near_blk, y_time)) / (
                math.sqrt(float(np.dot(near_blk, near_blk)) * float(np.dot(y_time, y_time))) + 1e-12
            )
            # If near-end contains uncorrelated speech, corr_ny drops and residual exceeds modeled echo
            if (corr_ny < 0.72 and e_pow > 0.35 * near_pow and near_pow > 1.35 * y_pow) or (
                near_pow > 3.0 * max(self._p_y, y_pow, 1e-8) and corr_ny < 0.85
            ):
                is_double_talk = True
        elif far_span_active_pow > self.silent_ref_pow and near_pow > 3.5 * far_span_active_pow:
            # Geigel guard during early startup if strong near-end speech occurs first
            is_double_talk = True

        if is_double_talk:
            self._dtd_hangover = 8  # ~128 ms hangover
        elif self._dtd_hangover > 0:
            self._dtd_hangover -= 1

        dtd_active = is_double_talk or self._dtd_hangover > 0
        self.last_double_talk = dtd_active

        # Update far-end bin power estimate
        inst_power = np.sum(
            self._x_buf.real * self._x_buf.real + self._x_buf.imag * self._x_buf.imag,
            axis=0,
        ).astype(np.float32, copy=False)
        self._power = (
            self._power_smooth_alpha * self._power
            + (np.float32(1.0) - self._power_smooth_alpha) * inst_power
        )

        # Freeze adaptation if far-end block is silent or double-talk is active
        if far_blk_pow >= self.silent_ref_pow and not dtd_active:
            e_frame = np.zeros(self.n_fft, dtype=np.float32)
            e_frame[b:] = e_time
            e_spec = rfft(e_frame, n=self.n_fft).astype(np.complex64, copy=False)

            denom = np.maximum(self._power, inst_power) + self._reg
            mu_norm = (np.float32(self.step_size) / denom).astype(np.float32, copy=False)
            grad_spec = (e_spec * mu_norm)[None, :] * np.conj(self._x_buf)

            # Constrained overlap-save gradient projection
            grad_time = irfft(grad_spec, n=self.n_fft, axis=1)
            grad_time[:, b:] = 0.0
            self._w += rfft(grad_time, n=self.n_fft, axis=1).astype(np.complex64, copy=False)

            if y_pow > 0.15 * near_pow and e_pow < 0.7 * near_pow:
                self._converged_blocks += 1

        if near_pow > 1e-10 and e_pow > 1e-12:
            self.last_erle_db = float(10.0 * math.log10(max(near_pow, 1e-12) / max(e_pow, 1e-12)))
        else:
            self.last_erle_db = 0.0

        self._total_blocks += 1
        return np.clip(e_time, -1.0, 1.0).astype(np.float32, copy=False)

    def process_hop(self, near_1280: np.ndarray, far_1280: np.ndarray) -> np.ndarray:
        """Process one aligned 1,280-sample (80 ms @ 16 kHz) hop through the PBFDAF AEC."""
        near = np.asarray(near_1280, dtype=np.float32).reshape(-1)
        far = np.asarray(far_1280, dtype=np.float32).reshape(-1)
        if near.shape != far.shape:
            raise ValueError(f"near and far lengths must match, got {len(near)} vs {len(far)}")
        if len(near) % self.block_size != 0:
            raise ValueError(f"process_hop expects a multiple of {self.block_size} samples, got {len(near)}")

        out = np.empty_like(near)
        for s in range(0, len(near), self.block_size):
            e = s + self.block_size
            out[s:e] = self._process_block(near[s:e], far[s:e])
        return out

    def process(self, near_16k: np.ndarray, far_16k: np.ndarray) -> np.ndarray:
        """Process arbitrary-length 16 kHz mono near/far buffers; returns cleaned audio of exact length."""
        near = np.asarray(near_16k, dtype=np.float32).reshape(-1)
        far = np.asarray(far_16k, dtype=np.float32).reshape(-1)
        if near.shape != far.shape:
            raise ValueError(f"near and far lengths must match, got {len(near)} vs {len(far)}")
        n = len(near)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        b = self.block_size
        n_full = (n // b) * b
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n_full, b):
            out[s : s + b] = self._process_block(near[s : s + b], far[s : s + b])

        rem = n - n_full
        if rem > 0:
            near_pad = np.zeros(b, dtype=np.float32)
            far_pad = np.zeros(b, dtype=np.float32)
            near_pad[:rem] = near[n_full:]
            far_pad[:rem] = far[n_full:]
            out[n_full:] = self._process_block(near_pad, far_pad)[:rem]
        return out

    def get_stats(self) -> dict[str, Any]:
        """Return recent AEC telemetry."""
        return {
            "erle_db": float(self.last_erle_db),
            "double_talk": bool(self.last_double_talk),
            "silent_bypass": bool(self.last_silent_bypass),
            "coarse_delay_samples": int(self._coarse_delay_samples),
            "total_blocks": int(self._total_blocks),
        }
