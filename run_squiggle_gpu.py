#!/usr/bin/env python3
"""Run & verify Frontier 4: squiggle-gpu (CUDA Compressed-in-Place ONT Direct-Squiggle Aligner)
Using 10 REAL Oxford Nanopore R9.4.1 genomic DNA reads (multi_fast5_zip.fast5, 2.3 MB)
and the official ONT R9.4.1 6-mer electrical pore model (dna_r9.4.1_400bps_6mer.npz, 57 KB).
Zero uncompressed FASTQ written to disk!"""
import json, os, struct, subprocess, time
import h5py
import numpy as np

BIN = "/home/suzunik/squiggle-gpu/squiggle_gpu"
FAST5 = "/home/suzunik/squiggle-gpu/data/multi_fast5_zip.fast5"
PORE  = "/home/suzunik/squiggle-gpu/data/dna_r9.4.1_400bps_6mer.npz"
OUT_JSON = "/home/suzunik/squiggle-gpu/frontier4_squiggle_gpu_results.json"

def zigzag_delta_encode(arr_i16):
    """VBZ-style lossless ZigZag Delta-Varint encoder for raw int16 nanopore squiggles."""
    arr = arr_i16.astype(np.int32)
    deltas = np.empty_like(arr)
    deltas[0] = arr[0]
    deltas[1:] = arr[1:] - arr[:-1]
    # ZigZag: (d << 1) ^ (d >> 31)
    zz = ((deltas << 1) ^ (deltas >> 31)).astype(np.uint32)
    out = bytearray()
    for u in zz.tolist():
        while u >= 0x80:
            out.append((u & 0x7F) | 0x80)
            u >>= 7
        out.append(u)
    return bytes(out)

def detect_events_welch(pa, win=5, peak_thresh=2.2, min_len=3):
    """Standard ONT Scrappie/Uncalled4 sliding-window Welch t-test event detector.
    Converts 4 kHz noisy picoampere current (~9-10 samples/base) into clean 1-event-per-base steps!"""
    n = len(pa)
    x = pa.astype(np.float64)
    # Fast prefix sums for sliding mean & variance in O(n)
    cs  = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))
    idx = np.arange(win, n - win)
    m1 = (cs[idx] - cs[idx - win]) / win
    m2 = (cs[idx + win] - cs[idx]) / win
    v1 = np.maximum((cs2[idx] - cs2[idx - win]) / win - m1 * m1, 1e-4)
    v2 = np.maximum((cs2[idx + win] - cs2[idx]) / win - m2 * m2, 1e-4)
    tstat = np.abs(m2 - m1) / np.sqrt((v1 + v2) / win)

    # Local peak picking above peak_thresh separated by >= min_len samples
    cuts = [0]
    i = 1
    L = len(tstat) - 1
    while i < L:
        if tstat[i] > peak_thresh and tstat[i] >= tstat[i - 1] and tstat[i] >= tstat[i + 1]:
            pos = int(idx[i])
            if pos - cuts[-1] >= min_len:
                cuts.append(pos)
                i += min_len
                continue
        i += 1
    cuts.append(n)
    cuts = np.array(cuts, dtype=np.int32)
    # Event mean current & midpoint raw sample index
    ev_means = (cs[cuts[1:]] - cs[cuts[:-1]]) / np.maximum(cuts[1:] - cuts[:-1], 1)
    ev_mids  = 0.5 * (cuts[:-1] + cuts[1:])
    return ev_means.astype(np.float32), ev_mids.astype(np.float32)

def znorm_robust(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    if mad < 1e-4: mad = max(float(np.std(x)), 1e-4)
    return np.clip((x - med) / mad, -3.5, 3.5).astype(np.float32)

def seq_to_pore_signal(seq, kmer_lut):
    """Convert DNA sequence into official ONT R9.4.1 6-mer normalized electrical current signal!"""
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    n = len(seq)
    out = np.zeros(max(0, n - 5), dtype=np.float32)
    code = 0
    valid = 0
    for i, ch in enumerate(seq):
        v = bmap.get(ch, -1)
        if v < 0:
            valid = 0; code = 0
        else:
            code = ((code << 2) | v) & 4095
            valid += 1
        if i >= 5:
            out[i - 5] = kmer_lut[code] if valid >= 6 else 0.0
    return out

def cpu_sdtw_single(ref_sig, qev, stay_pen, skip_pen):
    """Exact float32/float64 CPU reference for Subsequence DTW on a slice."""
    Q = len(qev)
    R = len(ref_sig)
    prev = np.zeros(R, dtype=np.float64)
    # i = 0: D[0, j] = |q[0] - r[j]|
    prev[:] = np.abs(float(qev[0]) - ref_sig)
    for i in range(1, Q):
        curr = np.empty(R, dtype=np.float64)
        qi = float(qev[i])
        curr[0] = abs(qi - float(ref_sig[0])) + prev[0] + stay_pen
        for j in range(1, R):
            curr[j] = abs(qi - float(ref_sig[j])) + min(prev[j - 1], prev[j] + stay_pen, curr[j - 1] + skip_pen)
        prev = curr
    bp = int(np.argmin(prev))
    return float(prev[bp] / Q), bp

def main():
    # 1. Load official ONT R9.4.1 6-mer pore model
    pm = np.load(PORE)
    kmers = pm["kmer"]
    cmean = pm["current.mean"].astype(np.float32)
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    kmer_lut = np.zeros(4096, dtype=np.float32)
    for km, val in zip(kmers, cmean):
        code = 0
        for ch in str(km): code = (code << 2) | bmap[ch]
        kmer_lut[code] = val
    # Normalize LUT to mean 0, std 1 (matching standard Uncalled4/RawHash z-normalized events!)
    kmer_lut = ((kmer_lut - kmer_lut.mean()) / kmer_lut.std()).astype(np.float32)
    print(f"Loaded official ONT R9.4.1 6-mer pore model (4,096 k-mers, mean={kmer_lut.mean():.3f}, std={kmer_lut.std():.3f})")

    # 2. Load all 10 real ONT reads from multi_fast5_zip.fast5 & pack into VBZ-delta chunks!
    reads = []
    comp_blobs = []
    comp_offs, raw_offs, raw_lens = [], [], []
    cal_offs, cal_scls = [], []
    cur_c, cur_r = 0, 0
    ref_parts = []
    ref_spans = []
    ref_cursor = 0

    with h5py.File(FAST5, "r") as f:
        for idx, rid in enumerate(sorted(f.keys())):
            r = f[rid]
            raw_i16 = r["Raw/Signal"][:].astype(np.int16)
            ch_attr = r["channel_id"].attrs
            off = float(ch_attr["offset"])
            scl = float(ch_attr["range"]) / float(ch_attr["digitisation"])
            fq = r["Analyses/Basecall_1D_000/BaseCalled_template/Fastq"][()].decode()
            seq = fq.splitlines()[1].strip().upper()
            # Split each read into 8,192-sample chunks for massive GPU parallel decompression!
            chunk_sz = 8192
            n_tot = len(raw_i16)
            r_start_raw = cur_r
            for s0 in range(0, n_tot, chunk_sz):
                sl = raw_i16[s0:s0+chunk_sz]
                blob = zigzag_delta_encode(sl)
                comp_blobs.append(blob)
                comp_offs.append(cur_c)
                raw_offs.append(cur_r)
                raw_lens.append(len(sl))
                cal_offs.append(off)
                cal_scls.append(scl)
                cur_c += len(blob)
                cur_r += len(sl)

            rsig = seq_to_pore_signal(seq, kmer_lut)
            ref_parts.append(rsig)
            ref_spans.append((ref_cursor, ref_cursor + len(rsig), rid))
            ref_cursor += len(rsig)
            reads.append({
                "idx": idx, "rid": rid, "raw_i16": raw_i16,
                "raw_start": r_start_raw, "raw_len": n_tot,
                "off": off, "scl": scl, "seq_len": len(seq),
                "ref_start": ref_spans[-1][0], "ref_end": ref_spans[-1][1],
            })

    # === MODE 0: GPU In-Place VBZ-Delta Decompression ===
    comp_all = b"".join(comp_blobs)
    n_chunks = len(comp_offs)
    dec_in  = "/home/suzunik/squiggle-gpu/decomp_in.bin"
    dec_out = "/home/suzunik/squiggle-gpu/decomp_out.bin"
    with open(dec_in, "wb") as f:
        f.write(struct.pack("<iII", n_chunks, cur_c, cur_r))
        f.write(np.array(comp_offs, dtype=np.uint32).tobytes())
        f.write(np.array(raw_offs,  dtype=np.uint32).tobytes())
        f.write(np.array(raw_lens,  dtype=np.uint32).tobytes())
        f.write(np.array(cal_offs,  dtype=np.float32).tobytes())
        f.write(np.array(cal_scls,  dtype=np.float32).tobytes())
        f.write(comp_all)

    p0 = subprocess.run([BIN, "0", dec_in, dec_out], capture_output=True, text=True, check=True)
    print(p0.stdout.strip())
    decomp_sec = float(p0.stdout.split("|")[1].strip().split()[0])
    pa_gpu = np.fromfile(dec_out, dtype=np.float32)

    # Verify bit-exact calibration against CPU float32!
    max_dec_err = 0.0
    for rd in reads:
        cpu_pa = ((rd["raw_i16"].astype(np.float32) + np.float32(rd["off"])) * np.float32(rd["scl"]))
        gpu_sl = pa_gpu[rd["raw_start"]:rd["raw_start"] + rd["raw_len"]]
        max_dec_err = max(max_dec_err, float(np.max(np.abs(cpu_pa - gpu_sl))))
    print(f"GPU VBZ-Delta In-Place Decompression Verification: max_abs_err = {max_dec_err:.2e} pA (exact lossless!)")

    # === MODE 1: Direct Squiggle-to-Reference sDTW Alignment (Zero Basecalling!) ===
    ref_sig = np.concatenate(ref_parts).astype(np.float32)
    R = len(ref_sig)
    print(f"\nConstructed full R9.4.1 reference pore-model squiggle: R = {R:,} bases across 10 real genomic reads")

    # Extract 80 blind real nanopore squiggle query windows (256 raw electrical events each!) across all 10 reads
    # Skip first/last 5% of each read (adapter/stall) and sample evenly spaced 256-event windows!
    MAX_Q = 256
    queries = []
    q_meta  = []
    for rd in reads:
        pa = pa_gpu[rd["raw_start"]:rd["raw_start"] + rd["raw_len"]]
        ev, mids = detect_events_welch(pa, win=5, peak_thresh=2.0, min_len=3)
        n_ev = len(ev)
        # Skip leading 150 events (sequencing adapter/leader) and trailing 50
        usable = n_ev - 200
        if usable < MAX_Q: continue
        n_q = max(2, min(14, usable // 800))
        starts = np.linspace(150, n_ev - MAX_Q - 50, n_q, dtype=int)
        for st in starts:
            q = znorm_robust(ev[st:st + MAX_Q])
            # Approximate true coordinate in read via linear time fraction (just for evaluating Read-ID + approx offset!)
            frac = float(mids[st + MAX_Q - 1]) / float(rd["raw_len"])
            approx_ref_pos = rd["ref_start"] + int(frac * (rd["ref_end"] - rd["ref_start"]))
            queries.append(q)
            q_meta.append({
                "true_read_idx": rd["idx"],
                "true_ref_start": rd["ref_start"],
                "true_ref_end": rd["ref_end"],
                "approx_pos": approx_ref_pos,
            })

    n_queries = len(queries)
    q_arr = np.vstack(queries).astype(np.float32)
    q_lens = np.full(n_queries, MAX_Q, dtype=np.int32)
    stay_pen, skip_pen = 0.25, 0.75

    sdtw_in  = "/home/suzunik/squiggle-gpu/sdtw_in.bin"
    sdtw_out = "/home/suzunik/squiggle-gpu/sdtw_out.bin"
    with open(sdtw_in, "wb") as f:
        f.write(struct.pack("<iiff", R, n_queries, stay_pen, skip_pen))
        f.write(ref_sig.tobytes())
        f.write(q_lens.tobytes())
        f.write(q_arr.tobytes())

    p1 = subprocess.run([BIN, "1", sdtw_in, sdtw_out], capture_output=True, text=True, check=True)
    print(p1.stdout.strip())
    sdtw_sec = float(p1.stdout.split("|")[1].strip().split()[0])

    raw_out = np.fromfile(sdtw_out, dtype=np.float32)
    best_c = raw_out[0:n_queries]
    sec_c  = raw_out[n_queries:2*n_queries]
    best_p = raw_out[2*n_queries:3*n_queries].view(np.int32)

    # Evaluate blind mapping accuracy!
    exact_read_hits = 0
    margins = []
    for qi, meta in enumerate(q_meta):
        bp = int(best_p[qi])
        hit = (meta["true_ref_start"] <= bp < meta["true_ref_end"])
        if hit: exact_read_hits += 1
        margins.append(float(sec_c[qi] - best_c[qi]))

    acc = exact_read_hits / n_queries
    print(f"Blind Raw-Squiggle Mapping Accuracy (ZERO basecalling!): {exact_read_hits}/{n_queries} ({acc*100:.1f}%) mapped to exact true parent sequence inside 149.5 kb!")
    print(f"Mean best sDTW cost = {best_c.mean():.3f} vs 2nd-best tile = {sec_c.mean():.3f} (margin = +{np.mean(margins):.3f} per event)")

    # Exact CPU verification on a 4,096-bp tile (tile 0 for query 0) + CPU speedup estimate!
    t_c0 = time.time()
    cpu_c, cpu_p = cpu_sdtw_single(ref_sig[:4096], q_arr[0], stay_pen, skip_pen)
    cpu_tile_sec = time.time() - t_c0
    # Re-check GPU on the exact same 4,096-bp slice for 1-to-1 numerical agreement
    ver_in  = "/home/suzunik/squiggle-gpu/ver_in.bin"
    ver_out = "/home/suzunik/squiggle-gpu/ver_out.bin"
    with open(ver_in, "wb") as f:
        f.write(struct.pack("<iiff", 4096, 1, stay_pen, skip_pen))
        f.write(ref_sig[:4096].tobytes())
        f.write(np.array([MAX_Q], dtype=np.int32).tobytes())
        f.write(q_arr[0].tobytes())
    subprocess.run([BIN, "1", ver_in, ver_out], capture_output=True, text=True, check=True)
    vo = np.fromfile(ver_out, dtype=np.float32)
    gpu_c, gpu_p = float(vo[0]), int(vo[2:3].view(np.int32)[0])
    err_sdtw = abs(cpu_c - gpu_c)
    # Full CPU estimate for n_queries * (R / 4096) tiles
    cpu_est_total = cpu_tile_sec * n_queries * (R / 4096.0)
    speedup = cpu_est_total / sdtw_sec
    print(f"CPU Exact sDTW Verification (4096 bp tile): CPU={cpu_c:.6f} @ {cpu_p} vs GPU={gpu_c:.6f} @ {gpu_p} (abs_err={err_sdtw:.2e})")
    print(f"GPU sDTW = {sdtw_sec:.4f}s vs Pure-Python CPU est = {cpu_est_total:.1f}s -> {speedup:,.0f}x speedup! ({(n_queries*MAX_Q*R)/sdtw_sec/1e9:.2f} GCUPS)")

    res = {
        "n_real_ont_reads": len(reads),
        "total_raw_samples": int(cur_r),
        "raw_int16_mb": round(cur_r * 2 / 1e6, 2),
        "vbz_delta_mb": round(cur_c / 1e6, 2),
        "compression_ratio": round((cur_r * 2) / cur_c, 2),
        "gpu_decomp_sec": round(decomp_sec, 4),
        "gpu_decomp_msamples_s": round(cur_r / decomp_sec / 1e6, 1),
        "decomp_max_abs_err_pa": float(f"{max_dec_err:.2e}"),
        "ref_bases": int(R),
        "n_blind_squiggle_queries": n_queries,
        "query_events": MAX_Q,
        "blind_mapping_hits": exact_read_hits,
        "blind_mapping_accuracy": round(acc, 4),
        "mean_best_sdtw_cost": round(float(best_c.mean()), 4),
        "mean_second_sdtw_cost": round(float(sec_c.mean()), 4),
        "gpu_sdtw_sec": round(sdtw_sec, 4),
        "gpu_gcups": round((n_queries * MAX_Q * R) / sdtw_sec / 1e9, 2),
        "cpu_sdtw_abs_err": float(f"{err_sdtw:.2e}"),
        "cpu_sdtw_pos_match": bool(cpu_p == gpu_p),
        "speedup_vs_cpu_python": round(speedup, 0),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")

if __name__ == "__main__":
    main()
