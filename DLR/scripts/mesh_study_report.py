"""Build DLR/meshStudy/report.html from the coarse/medium/fine runs (whatever exists so far).

usage: mesh_study_report.py DLR/meshStudy
"""
import base64, io, math, re, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY = Path(sys.argv[1])
RUNS = [("coarse", 2.0), ("medium", 1.0), ("fine", 0.5)]
PROBES = ["upstream (control)", "front of building", "between buildings", "wake 2 m", "wake 5 m",
          "wake 10 m", "wake 15 m", "wake 25 m", "above campus z=60 (control)"]
WAKE = [3, 4, 5, 6, 7]; WAKE_H = [2, 5, 10, 15, 25]


def grab(pat, text, cast=float, last=True):
    m = re.findall(pat, text)
    return cast(m[-1] if last else m[0]) if m else None


def read_probe(case, field):
    f = case / "postProcessing/probes/0" / field
    if not f.exists():
        return None
    rows = []
    for line in f.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", line)]
        rows.append(nums)
    a = np.array(rows)
    t = a[:, 0]
    if field == "U":
        v = a[:, 1:].reshape(len(t), -1, 3)
        return t, v
    return t, a[:, 1:]


def metrics(case):
    d = {}
    cm = (case / "log.checkMesh").read_text() if (case / "log.checkMesh").exists() else ""
    d["cells"] = grab(r"cells:\s+(\d+)", cm, int, last=False)
    d["skew"] = grab(r"Max skewness = ([0-9.eE+-]+)", cm)
    d["skew_bad"] = grab(r"(\d+) highly skew faces", cm, int) or 0
    d["nonorth"] = grab(r"non-orthogonality Max: ([0-9.eE+-]+)", cm)
    d["nonorth_avg"] = grab(r"average: ([0-9.eE+-]+)", cm)
    d["ar"] = grab(r"Max aspect ratio = ([0-9.eE+-]+)", cm)
    d["neg"] = grab(r"(\d+) (?:negative|zero or negative) (?:cell )?volume", cm, int) or 0
    d["failed"] = grab(r"Failed (\d+) mesh checks", cm, int) or 0
    sf = (case / "log.simpleFoam").read_text() if (case / "log.simpleFoam").exists() else ""
    d["iters"] = grab(r"\nTime = (\d+)", sf, int)
    d["cont"] = grab(r"continuity errors : sum local = ([0-9.eE+-]+)", sf)
    for fld in ("Ux", "p", "k"):
        d["res_" + fld] = grab(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", sf)
    d["clock"] = grab(r"ClockTime = (\d+)", sf, int)
    U = read_probe(case, "U"); P = read_probe(case, "p")
    if U is not None and len(U[0]) > 100:
        t, v = U
        spd = np.linalg.norm(v, axis=2)
        d["t"], d["spd_hist"] = t, spd
        d["spd"] = spd[-1]
        d["drift"] = np.abs(spd[-1] - spd[-101]) / np.maximum(np.abs(spd[-1]), 1e-9) * 100  # % over last 100 it
        d["ux"] = v[-1, :, 0]
    if P is not None and len(P[0]):
        d["p"] = P[1][-1]
        d["dp"] = P[1][-1][1] - P[1][-1][3]          # front minus wake-2 m, kinematic (m2/s2)
    return d


def fmt(x, f="{:.3g}"):
    return "–" if x is None else f.format(x)


def gci(f1, f2, f3, r=2.0):
    """Roache GCI. f1 = fine, f2 = medium, f3 = coarse. Returns (p, GCI_fine %)."""
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0:
        return None, 0.0
    if e32 == 0 or e32 / e21 <= 0:      # oscillatory: no observed order; use p = 2 (formal order)
        p = 2.0
    else:
        p = abs(math.log(abs(e32 / e21)) / math.log(r))
        p = min(max(p, 0.5), 4.0)
    return p, 1.25 * abs(e21 / f1) / (r**p - 1) * 100 if f1 else None


def img(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=90, bbox_inches="tight"); plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


runs = [(n, h, STUDY / n) for n, h in RUNS]
done = [(n, h, metrics(c)) for n, h, c in runs if (c / "DONE").exists()]
pending = [n for n, h, c in runs if not (c / "DONE").exists()]

ok = lambda cond: "✅" if cond else "❌"
rows_q = ""
for n, h, d in done:
    rows_q += (f"<tr><td>{n} ({h:g} m)</td><td>{fmt(d['cells'], '{:,}')}</td>"
               f"<td>{fmt(d['skew'])} ({d['skew_bad']} faces) {ok((d['skew'] or 0) <= 4)}</td>"
               f"<td>{fmt(d['nonorth'])} / {fmt(d['nonorth_avg'])} {ok((d['nonorth'] or 0) < 70)}</td>"
               f"<td>{fmt(d['ar'])} {ok((d['ar'] or 0) < 100)}</td>"
               f"<td>{d['neg']} {ok(d['neg'] == 0)}</td>"
               f"<td>{fmt(d.get('res_Ux'))} / {fmt(d.get('res_p'))} / {fmt(d.get('res_k'))}</td>"
               f"<td>{fmt(d['cont'])}</td>"
               f"<td>{fmt(max(d['drift']) if 'drift' in d else None, '{:.2f}')} %</td>"
               f"<td>{fmt((d['clock'] or 0) / 60, '{:.0f}')} min</td></tr>")

rows_p = ""
if done:
    for i, name in enumerate(PROBES):
        vals = [d["spd"][i] if "spd" in d else None for _, _, d in done]
        cells = "".join(f"<td>{fmt(v, '{:.3f}')}</td>" for v in vals)
        ch = ""
        if len(vals) >= 2 and None not in vals[-2:]:
            ch = f"{(vals[-1] - vals[-2]) / vals[-2] * 100:+.1f} %"
        g = ""
        if len(vals) == 3 and None not in vals:
            p, G = gci(vals[2], vals[1], vals[0])
            g = f"{G:.1f} % (p={p:.1f})" if G is not None else "–"
        rows_p += f"<tr><td>{i}</td><td>{name}</td>{cells}<td>{ch}</td><td>{g}</td></tr>"
    vals = [d.get("dp") for _, _, d in done]
    ch = f"{(vals[-1] - vals[-2]) / vals[-2] * 100:+.1f} %" if len(vals) >= 2 and None not in vals[-2:] and vals[-2] else ""
    rows_p += ("<tr><td>Δp</td><td>pressure drop front → wake 2 m (m²/s², kinematic)</td>"
               + "".join(f"<td>{fmt(v, '{:.3f}')}</td>" for v in vals) + f"<td>{ch}</td><td></td></tr>")

plots = ""
if done:
    fig, ax = plt.subplots(figsize=(5, 4))
    for n, h, d in done:
        if "spd" in d:
            ax.plot([d["spd"][i] for i in WAKE], WAKE_H, "o-", label=f"{n} ({h:g} m)")
    ax.set_xlabel("wind speed |U| (m/s)"); ax.set_ylabel("height above ground (m)")
    ax.set_title("Vertical profile in the wake (probe 3–7)"); ax.grid(alpha=.3); ax.legend()
    plots += img(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    for n, h, d in done:
        if "spd_hist" in d:
            ax.plot(d["t"], d["spd_hist"][:, 2], label=f"between bldgs, {n}")
            ax.plot(d["t"], d["spd_hist"][:, 4], "--", label=f"wake 5 m, {n}")
    ax.set_xlabel("SIMPLE iteration"); ax.set_ylabel("|U| (m/s)"); ax.set_ylim(bottom=0)
    ax.set_title("Iterative convergence: probes must go flat"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    plots += img(fig)

status = ("All three meshes done." if not pending else
          f"Done: {', '.join(n for n, _, _ in done) or 'none yet'}. Still running/queued: {', '.join(pending)}.")

html = f"""<!doctype html><meta charset="utf-8"><title>DLR mesh study</title>
<style>body{{font:14px/1.45 -apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}
td:first-child,td:nth-child(2),th{{text-align:left}}th{{background:#f3f3f3}}.box{{background:#f6f8fa;padding:10px 14px;border-radius:6px}}
img{{margin-right:12px}}</style>
<h1>DLR campus: mesh-independence study</h1>
<p><b>Status:</b> {status}</p>
<div class="box"><b>Why we do this.</b> Each cell stores <i>one averaged value</i>, so a coarse mesh smears out the flow.
We halve the cell size around a few buildings (2 m → 1 m → 0.5 m) and watch the probes.
When halving again barely changes them, the remaining error comes from the physics model (RANS k-ε, inflow),
not from the grid. The <b>change medium → fine</b> column is the key number. GCI is the standard
error band on the fine result (Roache): below about 5 % is usually accepted.
The <b>controls</b> (upstream, above campus) are outside the refined box: they should not move. If they do, something else changed.</div>

<h2>1. Mesh quality and convergence</h2>
<table><tr><th>Mesh</th><th>Cells</th><th>Max skewness (limit 4)</th><th>Non-orth max / avg (limit 70°)</th>
<th>Max aspect ratio</th><th>Invalid cells</th><th>Final residuals Ux / p / k</th><th>Continuity error</th>
<th>Probe drift, last 100 it</th><th>Solve time</th></tr>{rows_q}</table>
<p>Probe drift = the largest change of any probe over the last 100 iterations. Below about 0.5 % means the run had converged.
Residuals alone don't prove that.</p>

<h2>2. Mesh independence: wind speed |U| at the probes (m/s)</h2>
<table><tr><th>#</th><th>Probe</th>{''.join(f'<th>{n} ({h:g} m)</th>' for n, h, _ in done)}
<th>Change medium → fine</th><th>GCI fine</th></tr>{rows_p}</table>
{plots}
<p style="color:#777">Generated by DLR/scripts/mesh_study_report.py. Focus box: x −90…−15, y −55…25, up to z 45 m. West wind 5 m/s at 10 m, steady RANS k-ε, 800 iterations.</p>
"""
(STUDY / "report.html").write_text(html)
print("wrote", STUDY / "report.html", "|", status)
