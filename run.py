import argparse
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink = "#163350"
accent = "#007f80"
gold = "#d35c32"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "text.color": ink,
        "axes.labelcolor": ink,
        "figure.dpi": 150,
        "axes.titleweight": "bold",
    }
)


def save(fig, path, title):
    fig.suptitle(title, fontsize=16, fontweight="bold", x=0.08, ha="left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def segments(t, y, dt, n):
    good = np.isfinite(t) & np.isfinite(y)
    cut = (abs(np.diff(t) - dt) > 0.05 * dt) | ~good[1:] | ~good[:-1]
    rows = []
    for block in np.split(y, np.flatnonzero(cut) + 1):
        if len(block) >= n:
            rows.extend(block[: len(block) // n * n].reshape(-1, n))
    rows = np.asarray(rows)
    if len(rows) < 2:
        raise ValueError("Too few contiguous segments")
    rows = rows[rows.mean(axis=1) > 0]
    if len(rows) < 2:
        raise ValueError("Too few positive mean segments")
    return rows


def spectrum(rows, dt):
    n = rows.shape[1]
    fractional = rows / rows.mean(axis=1, keepdims=True) - 1
    power = 2 * dt / n * abs(np.fft.rfft(fractional)) ** 2
    power[:, -1] /= 2
    return np.fft.rfftfreq(n, dt)[1:], power[:, 1:]


def profile(f, A, index, C, *peaks):
    value = A * f ** (-index) + C
    for area, center, width in np.reshape(peaks, (-1, 3)):
        value = value + area * width / (2 * np.pi) / (
            (f - center) ** 2 + (width / 2) ** 2
        )
    return value


def analyze(path, args):
    with fits.open(path) as h:
        t, y = [h[1].data[k].astype(float) for k in ("TIME", "RATE")]
        dt = h[1].header["TIMEDEL"]
        name = h[1].header["OBJECT"]
    rows = segments(t, y, dt, args.length)
    freq, power = spectrum(rows, dt)
    groups = np.floor(60 * np.log10(freq[:-1] / freq[0]))
    bins = []
    for group in np.unique(groups):
        mask = groups == group
        v = power[:, :-1][:, mask].mean(axis=1)
        bins.append(
            (freq[:-1][mask].mean(), v.mean(), v.std(ddof=1) / np.sqrt(len(rows)))
        )
    f, p, e = np.array(bins).T
    keep = (f >= args.low) & (f <= args.high) & (e > 0)
    f, p, e = f[keep], p[keep], e[keep]
    if len(f) <= 9:
        raise ValueError("Select a wider band")
    out = Path("results") / path.stem
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out / "spectrum.csv",
        np.c_[f, p, e],
        delimiter=",",
        header="Hz,power,sem",
        comments="",
    )
    fig, (a, b, c) = plt.subplots(
        3, 1, figsize=(9, 7), layout="constrained", height_ratios=[1, 3, 1]
    )
    a.scatter(t - t[0], y, s=0.05, color=ink)
    a.set(xlabel="Elapsed time (s)", ylabel="Rate")
    b.errorbar(f, p, e, fmt=".", ms=3, color=ink, alpha=0.65)
    b.set(xscale="log", yscale="log", ylabel="Fractional rms² / Hz")
    c.set(xscale="log", xlabel="Frequency (Hz)", ylabel="Δ / SEM")
    c.axhline(0, color=ink, lw=0.7)
    initial = [p[0] * f[0], 1, p[-1]]
    lower = [0, 0, 0]
    upper = [np.inf, 8, np.inf]
    table = ["peaks,chi2,dof,parameter,value,local_se"]
    names = ["A", "index", "floor"]
    for count, color in enumerate(["#898890", accent, gold]):
        if count:
            j = np.argmax((p - profile(f, *initial)) / e)
            width = max(2 * freq[0], 0.12 * f[j])
            initial.extend([p[j] * width, f[j], width])
            lower.extend([0, f[0], freq[0]])
            upper.extend([np.inf, f[-1], 2 * f[-1]])
            names.extend([f"area{count}", f"Hz{count}", f"FWHM{count}"])
        opt, cov = curve_fit(
            profile,
            f,
            p,
            p0=initial,
            bounds=(lower, upper),
            sigma=e,
            absolute_sigma=True,
            x_scale="jac",
            max_nfev=5000,
        )
        initial = list(opt)
        model = profile(f, *opt)
        resid = (p - model) / e
        prefix = f"{count},{resid @ resid:.6g},{len(f) - len(opt)}"
        for key, v, se in zip(names, opt, np.sqrt(cov.diagonal())):
            table.append(f"{prefix},{key},{v:.8g},{se:.6g}")
        for i in range(count):
            j = 4 + 3 * i
            table.append(f"{prefix},Q{i + 1},{opt[j] / opt[j + 1]:.6g},")
        b.plot(f, model, color=color, label=f"{count} peaks", lw=1.6)
        c.plot(f, resid, color=color, lw=0.9)
    b.legend(frameon=False)
    (out / "fits.csv").write_text("\n".join(table) + "\n")
    print(path, name, len(rows), dt)
    save(
        fig,
        out / "timing.png",
        f"{name}    |    {len(rows)} segments    •    {dt * 1000:.2f} ms cadence",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--low", type=float, default=0)
    parser.add_argument("--high", type=float, default=np.inf)
    args = parser.parse_args()
    if args.length < 32 or args.length % 2:
        parser.error("Choose an even segment length ≥32")
    for path in args.files or sorted(Path("data").glob("*.lc")):
        analyze(path, args)
