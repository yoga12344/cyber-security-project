"""
src/simulator/attack_templates.py

Generates synthetic flows using ALL 78 features the StandardScaler was
fitted on (from preprocess.py).  After scaling, attack_generator.py slices
to the 35 selected features used by LightGBM.

Full 78-column order (as stored in scaler.feature_names_in_):
  dst_port, protocol, flow_duration, tot_fwd_pkts, tot_bwd_pkts,
  totlen_fwd_pkts, totlen_bwd_pkts, fwd_pkt_len_max, fwd_pkt_len_min,
  fwd_pkt_len_mean, fwd_pkt_len_std, bwd_pkt_len_max, bwd_pkt_len_min,
  bwd_pkt_len_mean, bwd_pkt_len_std, flow_byts/s, flow_pkts/s,
  flow_iat_mean, flow_iat_std, flow_iat_max, flow_iat_min, fwd_iat_tot,
  fwd_iat_mean, fwd_iat_std, fwd_iat_max, fwd_iat_min, bwd_iat_tot,
  bwd_iat_mean, bwd_iat_std, bwd_iat_max, bwd_iat_min, fwd_psh_flags,
  bwd_psh_flags, fwd_urg_flags, bwd_urg_flags, fwd_header_len,
  bwd_header_len, fwd_pkts/s, bwd_pkts/s, pkt_len_min, pkt_len_max,
  pkt_len_mean, pkt_len_std, pkt_len_var, fin_flag_cnt, syn_flag_cnt,
  rst_flag_cnt, psh_flag_cnt, ack_flag_cnt, urg_flag_cnt,
  cwe_flag_count, ece_flag_cnt, down/up_ratio, pkt_size_avg,
  fwd_seg_size_avg, bwd_seg_size_avg, fwd_byts/b_avg, fwd_pkts/b_avg,
  fwd_blk_rate_avg, bwd_byts/b_avg, bwd_pkts/b_avg, bwd_blk_rate_avg,
  subflow_fwd_pkts, subflow_fwd_byts, subflow_bwd_pkts, subflow_bwd_byts,
  init_fwd_win_byts, init_bwd_win_byts, fwd_act_data_pkts,
  fwd_seg_size_min, active_mean, active_std, active_max, active_min,
  idle_mean, idle_std, idle_max, idle_min
"""

import random

r  = random.uniform
ri = random.randint


def _base_flow(
    dst_port, protocol,
    fwd_pkts, bwd_pkts,
    pmean_fwd, pmean_bwd,
    flow_duration,
    flow_pkts_s, flow_byts_s,
    fwd_iat_tot, bwd_iat_tot,
    fwd_iat_mean, bwd_iat_mean,
    fwd_iat_std, bwd_iat_std,
    fwd_iat_max, bwd_iat_max,
    fwd_iat_min, bwd_iat_min,
    flow_iat_mean, flow_iat_std, flow_iat_max, flow_iat_min,
    rst_flag_cnt=0, ack_flag_cnt=0, syn_flag_cnt=0,
    fin_flag_cnt=0, psh_flag_cnt=0,
    fwd_psh=0, bwd_psh=0,
    fwd_header_len=200, bwd_header_len=100,
    init_fwd_win=65535, init_bwd_win=65535,
    active_mean=0, idle_mean=0,
):
    """Build a complete 78-feature dict from simplified parameters."""
    fpmax = pmean_fwd * r(1.5, 2.5)
    fpmin = pmean_fwd * r(0.1, 0.4)
    fpstd = pmean_fwd * r(0.1, 0.5)
    bpmax = pmean_bwd * r(1.5, 2.5)
    bpmin = pmean_bwd * r(0.05, 0.3)
    bpstd = pmean_bwd * r(0.1, 0.5)
    pmean = (pmean_fwd * fwd_pkts + pmean_bwd * bwd_pkts) / max(fwd_pkts + bwd_pkts, 1)
    pstd  = r(pmean * 0.1, pmean * 0.6)
    pvar  = pstd ** 2
    pmin  = max(0, pmean - 2 * pstd)
    pmax  = pmean + 2 * pstd
    sfwdb = fwd_pkts * pmean_fwd
    sbwdb = bwd_pkts * pmean_bwd

    return {
        "dst_port":          dst_port,
        "protocol":          protocol,
        "flow_duration":     flow_duration,
        "tot_fwd_pkts":      fwd_pkts,
        "tot_bwd_pkts":      bwd_pkts,
        "totlen_fwd_pkts":   sfwdb,
        "totlen_bwd_pkts":   sbwdb,
        "fwd_pkt_len_max":   fpmax,
        "fwd_pkt_len_min":   fpmin,
        "fwd_pkt_len_mean":  pmean_fwd,
        "fwd_pkt_len_std":   fpstd,
        "bwd_pkt_len_max":   bpmax,
        "bwd_pkt_len_min":   bpmin,
        "bwd_pkt_len_mean":  pmean_bwd,
        "bwd_pkt_len_std":   bpstd,
        "flow_byts/s":       flow_byts_s,
        "flow_pkts/s":       flow_pkts_s,
        "flow_iat_mean":     flow_iat_mean,
        "flow_iat_std":      flow_iat_std,
        "flow_iat_max":      flow_iat_max,
        "flow_iat_min":      flow_iat_min,
        "fwd_iat_tot":       fwd_iat_tot,
        "fwd_iat_mean":      fwd_iat_mean,
        "fwd_iat_std":       fwd_iat_std,
        "fwd_iat_max":       fwd_iat_max,
        "fwd_iat_min":       fwd_iat_min,
        "bwd_iat_tot":       bwd_iat_tot,
        "bwd_iat_mean":      bwd_iat_mean,
        "bwd_iat_std":       bwd_iat_std,
        "bwd_iat_max":       bwd_iat_max,
        "bwd_iat_min":       bwd_iat_min,
        "fwd_psh_flags":     fwd_psh,
        "bwd_psh_flags":     bwd_psh,
        "fwd_urg_flags":     0,
        "bwd_urg_flags":     0,
        "fwd_header_len":    fwd_header_len,
        "bwd_header_len":    bwd_header_len,
        "fwd_pkts/s":        flow_pkts_s * (fwd_pkts / max(fwd_pkts + bwd_pkts, 1)),
        "bwd_pkts/s":        flow_pkts_s * (bwd_pkts / max(fwd_pkts + bwd_pkts, 1)),
        "pkt_len_min":       pmin,
        "pkt_len_max":       pmax,
        "pkt_len_mean":      pmean,
        "pkt_len_std":       pstd,
        "pkt_len_var":       pvar,
        "fin_flag_cnt":      fin_flag_cnt,
        "syn_flag_cnt":      syn_flag_cnt,
        "rst_flag_cnt":      rst_flag_cnt,
        "psh_flag_cnt":      psh_flag_cnt,
        "ack_flag_cnt":      ack_flag_cnt,
        "urg_flag_cnt":      0,
        "cwe_flag_count":    0,
        "ece_flag_cnt":      0,
        "down/up_ratio":     (bwd_pkts / max(fwd_pkts, 1)),
        "pkt_size_avg":      pmean,
        "fwd_seg_size_avg":  pmean_fwd,
        "bwd_seg_size_avg":  pmean_bwd,
        "fwd_byts/b_avg":    0,
        "fwd_pkts/b_avg":    0,
        "fwd_blk_rate_avg":  0,
        "bwd_byts/b_avg":    0,
        "bwd_pkts/b_avg":    0,
        "bwd_blk_rate_avg":  0,
        "subflow_fwd_pkts":  fwd_pkts,
        "subflow_fwd_byts":  sfwdb,
        "subflow_bwd_pkts":  bwd_pkts,
        "subflow_bwd_byts":  sbwdb,
        "init_fwd_win_byts": init_fwd_win,
        "init_bwd_win_byts": init_bwd_win,
        "fwd_act_data_pkts": max(0, fwd_pkts - 2),
        "fwd_seg_size_min":  fpmin,
        "active_mean":       active_mean,
        "active_std":        active_mean * r(0, 0.3),
        "active_max":        active_mean * r(1.0, 1.5),
        "active_min":        active_mean * r(0, 0.8),
        "idle_mean":         idle_mean,
        "idle_std":          idle_mean * r(0, 0.3),
        "idle_max":          idle_mean * r(1.0, 1.5),
        "idle_min":          idle_mean * r(0, 0.9),
    }


# ── Attack-specific generators ────────────────────────────────────────────

def _gen_botnet_c2():
    fwd, bwd, pm = ri(15, 40), ri(8, 20), r(200, 600)
    d = ri(500, 2000)
    return _base_flow(
        dst_port=ri(4444, 8080), protocol=6,
        fwd_pkts=fwd, bwd_pkts=bwd,
        pmean_fwd=pm, pmean_bwd=pm * 0.6,
        flow_duration=d,
        flow_pkts_s=r(20, 100), flow_byts_s=r(80_000, 250_000),
        fwd_iat_tot=r(200, 1200), bwd_iat_tot=r(200, 800),
        fwd_iat_mean=r(80, 400), bwd_iat_mean=r(60, 300),
        fwd_iat_std=r(10, 60),   bwd_iat_std=r(10, 50),
        fwd_iat_max=r(300, 1200), bwd_iat_max=r(200, 900),
        fwd_iat_min=r(5, 30),    bwd_iat_min=r(5, 20),
        flow_iat_mean=r(100, 500), flow_iat_std=r(20, 80),
        flow_iat_max=r(400, 1600), flow_iat_min=r(5, 30),
        ack_flag_cnt=ri(10, 30),  syn_flag_cnt=ri(1, 3),
        fwd_header_len=ri(200, 400), bwd_header_len=ri(100, 250),
        init_fwd_win=ri(8192, 65535), init_bwd_win=ri(4096, 32767),
        active_mean=r(0, 50), idle_mean=r(100, 500),
    )


def _gen_dos_hulk():
    fwd, bwd, pm = ri(800, 2000), ri(0, 5), r(50, 200)
    d = max(1, ri(1, 10))
    return _base_flow(
        dst_port=80, protocol=6,
        fwd_pkts=fwd, bwd_pkts=bwd,
        pmean_fwd=pm, pmean_bwd=pm * 0.1,
        flow_duration=d,
        flow_pkts_s=r(800, 3000), flow_byts_s=r(5_000_000, 20_000_000),
        fwd_iat_tot=r(1, 20),   bwd_iat_tot=r(0, 5),
        fwd_iat_mean=r(0.5, 3), bwd_iat_mean=r(0, 3),
        fwd_iat_std=r(0, 1),    bwd_iat_std=r(0, 1),
        fwd_iat_max=r(1, 10),   bwd_iat_max=r(0, 5),
        fwd_iat_min=0,          bwd_iat_min=0,
        flow_iat_mean=r(0.5, 5), flow_iat_std=r(0.1, 2),
        flow_iat_max=r(2, 15),   flow_iat_min=0,
        rst_flag_cnt=ri(0, 2),   psh_flag_cnt=ri(0, 3),
        fwd_header_len=ri(3000, 8000), bwd_header_len=ri(0, 50),
        init_fwd_win=ri(1024, 65535),  init_bwd_win=ri(0, 512),
        active_mean=r(0, 5), idle_mean=0,
    )


def _gen_port_scan():
    fwd, bwd, pm = ri(1, 3), 0, r(40, 70)
    return _base_flow(
        dst_port=ri(1, 65535), protocol=6,
        fwd_pkts=fwd, bwd_pkts=bwd,
        pmean_fwd=pm, pmean_bwd=0,
        flow_duration=ri(0, 5),
        flow_pkts_s=r(500, 3000), flow_byts_s=r(5000, 30_000),
        fwd_iat_tot=0,   bwd_iat_tot=0,
        fwd_iat_mean=0,  bwd_iat_mean=0,
        fwd_iat_std=0,   bwd_iat_std=0,
        fwd_iat_max=0,   bwd_iat_max=0,
        fwd_iat_min=0,   bwd_iat_min=0,
        flow_iat_mean=r(0, 5), flow_iat_std=0,
        flow_iat_max=r(1, 8),  flow_iat_min=0,
        rst_flag_cnt=ri(0, 1), syn_flag_cnt=1,
        fwd_header_len=ri(20, 60), bwd_header_len=0,
        init_fwd_win=0, init_bwd_win=0,
        active_mean=0, idle_mean=0,
    )


def _gen_brute_force():
    fwd, bwd, pm = ri(5, 20), ri(3, 10), r(100, 350)
    d = ri(10, 200)
    return _base_flow(
        dst_port=ri(22, 443), protocol=6,
        fwd_pkts=fwd, bwd_pkts=bwd,
        pmean_fwd=pm, pmean_bwd=pm * 0.7,
        flow_duration=d,
        flow_pkts_s=r(100, 800), flow_byts_s=r(50_000, 500_000),
        fwd_iat_tot=r(10, 150),  bwd_iat_tot=r(5, 100),
        fwd_iat_mean=r(5, 40),   bwd_iat_mean=r(5, 35),
        fwd_iat_std=r(1, 15),    bwd_iat_std=r(1, 12),
        fwd_iat_max=r(15, 180),  bwd_iat_max=r(10, 120),
        fwd_iat_min=r(1, 8),     bwd_iat_min=r(1, 8),
        flow_iat_mean=r(5, 50),  flow_iat_std=r(2, 20),
        flow_iat_max=r(20, 200), flow_iat_min=r(1, 10),
        rst_flag_cnt=ri(1, 4), ack_flag_cnt=ri(3, 15),
        syn_flag_cnt=ri(1, 3), fin_flag_cnt=ri(0, 2),
        fwd_psh=ri(0, 2), bwd_psh=ri(0, 2),
        fwd_header_len=ri(100, 400), bwd_header_len=ri(60, 250),
        init_fwd_win=ri(4096, 32767), init_bwd_win=ri(2048, 16383),
        active_mean=r(10, 100), idle_mean=r(50, 300),
    )


def _gen_infiltration():
    fwd, bwd, pm = ri(20, 80), ri(5, 20), r(800, 1400)
    d = ri(5000, 30_000)
    return _base_flow(
        dst_port=ri(443, 8443), protocol=6,
        fwd_pkts=fwd, bwd_pkts=bwd,
        pmean_fwd=pm, pmean_bwd=r(200, 600),
        flow_duration=d,
        flow_pkts_s=r(5, 50), flow_byts_s=r(20_000, 100_000),
        fwd_iat_tot=r(2000, 15_000), bwd_iat_tot=r(500, 5000),
        fwd_iat_mean=r(200, 1500),   bwd_iat_mean=r(100, 1000),
        fwd_iat_std=r(30, 400),      bwd_iat_std=r(20, 300),
        fwd_iat_max=r(800, 6000),    bwd_iat_max=r(400, 3000),
        fwd_iat_min=r(20, 100),      bwd_iat_min=r(10, 80),
        flow_iat_mean=r(300, 2000),  flow_iat_std=r(50, 500),
        flow_iat_max=r(1000, 8000),  flow_iat_min=r(20, 100),
        ack_flag_cnt=ri(15, 60), fin_flag_cnt=ri(0, 2),
        fwd_psh=ri(0, 3), bwd_psh=ri(0, 1),
        fwd_header_len=ri(400, 1600), bwd_header_len=ri(50, 300),
        init_fwd_win=ri(16384, 65535), init_bwd_win=ri(8192, 32767),
        active_mean=r(100, 1000), idle_mean=r(500, 5000),
    )


# ── Public registry ───────────────────────────────────────────────────────

ATTACK_GENERATORS = {
    "Botnet C2":    _gen_botnet_c2,
    "DoS Hulk":     _gen_dos_hulk,
    "Port Scan":    _gen_port_scan,
    "Brute Force":  _gen_brute_force,
    "Infiltration": _gen_infiltration,
}


def get_attack_names():
    return list(ATTACK_GENERATORS.keys())


def get_generator(attack_type: str):
    return ATTACK_GENERATORS.get(attack_type, _gen_botnet_c2)
