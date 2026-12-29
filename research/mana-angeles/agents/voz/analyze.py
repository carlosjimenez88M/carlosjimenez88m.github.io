"""Per-stanza vocal register / syllable density for the 5 tracks with audio, LRC validation, and the
pre-registered tests in ../voz/HYPOTHESES.md. Outputs (no lyrics, no audio) go to out/."""
import json, re, itertools, pathlib, unicodedata
import numpy as np, pandas as pd, scipy.ndimage as ndi
from scipy import stats

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".research-cache/mana-angeles"
OUT = HERE / "out"
TR = {1: "Como Un Perro Enloquecido", 2: "Selva Negra", 3: "Hundido en Un Rincón", 4: "El Reloj Cucú", 9: "Déjame Entrar"}
ALB = "Cuando los ángeles lloran"
rng = np.random.default_rng(20261223)

# ---------------------------------------------------------------- syllables (Spanish, simple rules + sinalefa)
STRONG = set("aeoáéóíú")  # accented i/u break diphthongs -> behave as strong
WEAK = set("iuüy")
VOW = STRONG | WEAK


def word_syl(w):
    w = re.sub(r"(?<=[qg])u(?=[eiéí])", "", w)  # que, gui: silent u
    w = re.sub(r"y(?=[aeiouáéíóú])", "j", w)  # consonantal y
    n, prev = 0, None
    for ch in w:
        if ch in VOW:
            if prev is None:
                n += 1
            elif prev in STRONG and ch in STRONG:
                n += 1  # hiatus
            prev = ch
        else:
            prev = None
    return max(n, 1) if any(c in VOW for c in w) else 0


def line_syl(line):
    ws = [w for w in re.findall(r"[a-záéíóúüñ]+", line.lower())]
    n = sum(word_syl(w) for w in ws)
    for a, b in zip(ws, ws[1:]):  # sinalefa
        if a[-1] in VOW and (b[0] in VOW or (b[0] == "h" and len(b) > 1 and b[1] in VOW)):
            n -= 1
    return n


# ---------------------------------------------------------------- LRC parse
lyr = json.load(open(CACHE / "lyrics.json"))
st = [s for s in json.load(open(CACHE / "stanzas.json")) if s["album"] == ALB and s["n"] in TR]


def parse_lrc(txt):
    out = []
    for ln in txt.splitlines():
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", ln)
        if m:
            out.append((int(m[1]) * 60 + float(m[2]), m[3].strip()))
    return out


lrc = {}
for k, v in lyr.items():
    if v["album"] == ALB and v["n"] in TR:
        lrc[v["n"]] = parse_lrc(v["synced"])

# ---------------------------------------------------------------- f0 cleaning
def clean(raw, mode):
    t = raw["times"]; pm = raw["pyin_midi"]; cm = raw["crepe_midi"]
    rms_db = 20 * np.log10(raw["rms"] + 1e-9); rms_db -= np.percentile(rms_db, 99)
    energy = rms_db > -30
    vad = raw["vflag"] & energy  # "voice present" (used for voiced share, syllable rate, LRC check)
    if mode == "agree":  # pYIN and CREPE within 1 semitone, CREPE periodicity >= .3
        keep = vad & np.isfinite(pm) & (np.abs(pm - cm) < 1.0) & (raw["crepe_per"] >= 0.3)
    elif mode.startswith("vprob"):
        keep = vad & np.isfinite(pm) & (raw["vprob"] >= float(mode[5:]))
    s = np.where(keep, pm, np.nan)
    hop = t[1] - t[0]
    w = int(1.5 / hop)
    filled = np.nan_to_num(s, nan=0.0)
    med = ndi.generic_filter(filled, lambda a: np.median(a[a > 0]) if (a > 0).sum() > 5 else 0.0, size=w, mode="nearest")
    fix = np.isfinite(s) & (med > 0)
    up = fix & (s - med > 9); dn = fix & (s - med < -9)
    s[up] -= 12; s[dn] += 12
    lab, nl = ndi.label(np.isfinite(s))
    sizes = ndi.sum(np.ones_like(s), lab, index=np.arange(1, nl + 1))
    for i, sz in enumerate(sizes, 1):
        if sz * hop < 0.06:
            s[lab == i] = np.nan
    return t, s, vad, int(up.sum() + dn.sum())


raws = {n: dict(np.load(CACHE / f"stems/f0raw_{TR[n]}.npz")) for n in TR}

# ---------------------------------------------------------------- stanza windows (sung lines only)
def windows(n):
    L = lrc[n]
    res = {}
    for s in [x for x in st if x["n"] == n]:
        i0 = min(range(len(L)), key=lambda i: abs(L[i][0] - s["start"]))
        assert abs(L[i0][0] - s["start"]) < 0.05, (n, s["stanza"])
        lines, i = [], i0
        while len(lines) < s["n_lines"] and i < len(L):
            if L[i][1]:
                end = L[i + 1][0] if i + 1 < len(L) else L[i][0] + 6
                lines.append((L[i][0], min(end, L[i][0] + 10)))
            i += 1
        res[s["stanza"]] = lines
    return res


def stanza_table(mode):
    rows = []
    for n in TR:
        t, s, vad, _ = clean(raws[n], mode)
        W = windows(n)
        ss = [x for x in st if x["n"] == n]
        nst = len(ss)
        sources = {x["repeat_of"] for x in ss if x["repeat_of"] is not None}
        for x in ss:
            m = np.zeros_like(t, bool)
            for a, b in W[x["stanza"]]:
                m |= (t >= a) & (t < b)
            f = s[m]; f = f[np.isfinite(f)]
            dur = m.sum() * (t[1] - t[0]); vsec = (m & vad).sum() * (t[1] - t[0])
            syl = sum(line_syl(l) for l in x["text"].split("\n"))
            blk = x["repeat_of"] if x["repeat_of"] is not None else x["stanza"]
            rows.append(dict(n=n, title=TR[n], stanza=x["stanza"], pos=x["stanza"] / max(nst - 1, 1),
                             repeat_of=x["repeat_of"], block=blk,
                             chorus=bool(x["repeat_of"] is not None or x["stanza"] in sources),
                             n_lines=x["n_lines"], sung_sec=round(dur, 2), voiced_share=round(vsec / dur, 3) if dur else np.nan,
                             pitched_sec=round(len(f) * (t[1] - t[0]), 2),
                             med=np.median(f) if len(f) > 20 else np.nan, p95=np.percentile(f, 95) if len(f) > 20 else np.nan,
                             p05=np.percentile(f, 5) if len(f) > 20 else np.nan, p99=np.percentile(f, 99) if len(f) > 20 else np.nan,
                             syl=syl, syl_per_sung_sec=syl / dur if dur else np.nan,
                             syl_per_voiced_sec=syl / vsec if vsec > 0.5 else np.nan))
    df = pd.DataFrame(rows)
    df["range"] = df.p95 - df.p05
    return df


# ---------------------------------------------------------------- tests
def block_perm_diff(df, col, nperm=20000):
    """mean over songs of [mean(col|chorus) - mean(col|verse)]; null shuffles chorus label across blocks
    within song (copies move with their source)."""
    d = df.dropna(subset=[col])
    songs = [g for _, g in d.groupby("n") if g.chorus.any() and (~g.chorus).any()]

    def stat(labels):
        out = []
        for g, lab in zip(songs, labels):
            c = g.block.map(lab).astype(bool)
            if c.all() or (~c).all():
                return np.nan
            out.append(g[col][c].mean() - g[col][~c].mean())
        return np.mean(out)

    obs_lab = [g.groupby("block").chorus.first().to_dict() for g in songs]
    obs = stat(obs_lab)
    null = []
    for _ in range(nperm):
        lab = []
        for l in obs_lab:
            ks = list(l); v = np.array(list(l.values())); rng.shuffle(v)
            lab.append(dict(zip(ks, v)))
        null.append(stat(lab))
    null = np.array(null); null = null[np.isfinite(null)]
    per_song = {TR[g.n.iloc[0]]: round(g[col][g.chorus].mean() - g[col][~g.chorus].mean(), 3) for g in songs}
    # bootstrap CI over blocks within song
    boots = []
    for _ in range(2000):
        out = []
        for g in songs:
            bl = g.groupby("block")
            keys = list(bl.groups)
            pick = rng.choice(keys, len(keys))
            gg = pd.concat([bl.get_group(k) for k in pick])
            if gg.chorus.all() or (~gg.chorus).all():
                continue
            out.append(gg[col][gg.chorus].mean() - gg[col][~gg.chorus].mean())
        if out:
            boots.append(np.mean(out))
    return dict(obs=round(obs, 3), p_greater=float((null >= obs).mean()), p_less=float((null <= obs).mean()),
                n_null=len(null), ci95=[round(float(x), 3) for x in np.percentile(boots, [2.5, 97.5])],
                per_song=per_song, songs=len(songs))


def resid_within(df, y, x="pos"):
    r = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("n"):
        g = g.dropna(subset=[y])
        if len(g) < 3:
            continue
        b = np.polyfit(g[x], g[y], 1)
        r[g.index] = g[y] - np.polyval(b, g[x])
    return r


def sem_test(df, axis, ycol="med", nperm=20000):
    sc = pd.read_csv(HERE.parent / "literary/out/emb_stanza_scores.csv")
    sc = sc[sc.tag == "ang"][["n", "stanza", f"rel_{axis}"]]
    d = df[df.repeat_of.isna()].merge(sc, on=["n", "stanza"]).dropna(subset=[ycol]).copy()
    d["ry"] = resid_within(d, ycol); d["rx"] = resid_within(d, f"rel_{axis}")
    d = d.dropna(subset=["ry", "rx"])
    obs = stats.spearmanr(d.rx, d.ry)[0]
    null = []
    for _ in range(nperm):
        rx = d.groupby("n").rx.transform(lambda v: rng.permutation(v.values))
        null.append(stats.spearmanr(rx, d.ry)[0])
    null = np.array(null)
    per = {TR[k]: round(stats.spearmanr(g.rx, g.ry)[0], 3) for k, g in d.groupby("n") if len(g) >= 4}
    return dict(rho=round(obs, 3), p_greater=float((null >= obs).mean()), n=len(d), null_95=round(float(np.percentile(null, 97.5)), 3), per_song=per)


# ---------------------------------------------------------------- LRC vs detected voice
def lrc_check(mode="agree"):
    rows, glob = [], {}
    lags = np.arange(-3, 3.001, 0.05)
    for n in TR:
        t, s, vad, _ = clean(raws[n], mode)
        hop = t[1] - t[0]
        v = ndi.binary_closing(vad, iterations=int(0.15 / hop))  # bridge consonant gaps
        on = t[1:][v[1:] & ~v[:-1]]
        # keep onsets preceded by >= .3 s silence
        prev_off = t[1:][~v[1:] & v[:-1]]
        on = np.array([o for o in on if not len(prev_off[(prev_off < o) & (prev_off > o - 0.3)])])
        lines = [a for a, txt in lrc[n] if txt]
        for a in lines:
            d = on - a
            dd = d[np.abs(d) <= 2]
            rows.append(dict(n=n, t=a, off=float(dd[np.argmin(np.abs(dd))]) if len(dd) else np.nan,
                             voiced_next1s=float(vad[(t >= a) & (t < a + 1)].mean())))
        # global lag: fraction of LRC lines with an onset within +-0.25 s, vs lag
        sc = [np.mean([np.any(np.abs(on - (a + L)) <= 0.25) for a in lines]) for L in lags]
        glob[TR[n]] = dict(best_lag=round(float(lags[int(np.argmax(sc))]), 2), hit_at_best=round(float(max(sc)), 3),
                           hit_at_0=round(float(sc[len(lags) // 2]), 3))
        # random-time baseline
        rt = rng.uniform(t[0] + 5, t[-1] - 5, 2000)
        glob[TR[n]]["random_hit_0.25"] = round(float(np.mean([np.any(np.abs(on - a) <= 0.25) for a in rt])), 3)
        glob[TR[n]]["random_voiced_next1s"] = round(float(np.mean([vad[(t >= a) & (t < a + 1)].mean() for a in rt])), 3)
    d = pd.DataFrame(rows)
    per = {TR[k]: dict(n_lines=len(g), matched=int(g.off.notna().sum()), median_off=round(float(g.off.median()), 3),
                       mean_abs_off=round(float(g.off.abs().mean()), 3), within_0_5=round(float((g.off.abs() <= 0.5).mean()), 3),
                       voiced_next1s=round(float(g.voiced_next1s.mean()), 3)) for k, g in d.groupby("n")}
    allr = dict(n_lines=len(d), median_off=round(float(d.off.median()), 3), mean_abs_off=round(float(d.off.abs().mean()), 3),
                within_0_5=round(float((d.off.abs() <= 0.5).mean()), 3))
    return dict(per_song=per, all=allr, global_lag=glob)


if __name__ == "__main__":
    res = {"tests_run": []}
    tabs = {m: stanza_table(m) for m in ["agree", "vprob0.1", "vprob0.5"]}
    for m, df in tabs.items():
        df.drop(columns=[]).round(3).to_csv(OUT / f"stanza_voice_{m}.csv", index=False)
    df = tabs["agree"]
    q = {}
    for n in TR:
        t, s, vad, nfix = clean(raws[n], "agree")
        q[TR[n]] = dict(vad_share=round(float(vad.mean()), 3), pitched_share_of_vad=round(float(np.isfinite(s).sum() / vad.sum()), 3),
                        octave_fixes=nfix, median=round(float(np.nanmedian(s)), 2), p05=round(float(np.nanpercentile(s, 5)), 2),
                        p95=round(float(np.nanpercentile(s, 95)), 2),
                        pyin_crepe_agree_share_of_vad=round(float(np.mean(np.abs(raws[n]["pyin_midi"] - raws[n]["crepe_midi"])[vad] < 1)), 3),
                        vprob_median_vad=round(float(np.median(raws[n]["vprob"][vad])), 3))
    res["quality"] = q
    res["H_a_p95"] = {m: block_perm_diff(tabs[m], "p95") for m in tabs}
    res["H_a_p95_block_level"] = block_perm_diff(df.groupby(["n", "block"], as_index=False).agg(
        p95=("p95", "mean"), chorus=("chorus", "first"), title=("title", "first")), "p95")
    res["H_a_median"] = block_perm_diff(df, "med")
    res["H_c_syl_per_voiced_sec"] = {m: block_perm_diff(tabs[m], "syl_per_voiced_sec") for m in ["agree"]}
    res["H_c_syl_per_sung_sec"] = block_perm_diff(df, "syl_per_sung_sec")
    # dumb predictor: position
    d2 = df.copy(); d2["p95_r"] = resid_within(d2, "p95")
    res["H_a_p95_after_position"] = block_perm_diff(d2, "p95_r")
    res["position_vs_p95"] = {TR[k]: round(stats.spearmanr(g.pos, g.p95, nan_policy="omit")[0], 3) for k, g in df.groupby("n")}
    res["H_b"] = {ax: {m: sem_test(tabs[m], ax) for m in tabs} for ax in ["perdida", "deseo"]}
    res["H_b_p95"] = {ax: sem_test(df, ax, "p95") for ax in ["perdida", "deseo"]}
    res["lrc_check"] = lrc_check()
    res["tests_run"] = ["H_a p95 x3 gating", "H_a block-level", "H_a median", "H_a after position", "H_c x2",
                        "H_b perdida/deseo x3 gating", "H_b p95 x2"]
    json.dump(res, open(OUT / "results.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
