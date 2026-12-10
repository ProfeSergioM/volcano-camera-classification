#!/usr/bin/env python3
"""Figure: location of the 20 camera views with respect to their volcanoes (figures/fig_map_cameras.pdf).

(a) Overview of the Southern Andes (35-43.5°S) on Natural Earth "Cross Blended Hypso with Shaded Relief and
    Water" (HYP_HR_SR_W, 1:10m), same relief window and style as Fig. 1 of the RQA paper, with the
    Peru-Chile Trench (PB2002; Bird 2003, G3 4(3) 1027); inset: South America.
(b)-(f) One zoom per volcano on SRTM1 (1 arc-second) elevation with a hypsometric tint and hillshade
    (matplotlib LightSource), cameras numbered as in Table 1 and dashed lines of sight to the target vent.
(a) is exactly as tall as the three rows of zooms: the layout is computed in inches from the Mercator aspect.

Sources: camera coordinates from the OVDAS camera metadata (metadata_camIP.json; Contrafuerte from its
installation sheet); vent coordinates from the OVDAS volcano list, plus Puyehue summit (GVP); lakes, coastlines
and borders from Natural Earth 1:10m via cartopy; SRTM1 tiles from the public AWS terrain bucket (skadi).

Data in figures/src/data: ne_relief_{main,inset}.tif (Natural Earth windows), trench_PB2002.csv.
SRTM tiles are downloaded on first use to figures/src/data/srtm/ (not tracked by git).

Run from the repo root (needs cartopy, rasterio, scipy, matplotlib, pandas):
  python figures/src/fig_map_cameras.py            # writes figures/fig_map_cameras.pdf and .png
"""
import gzip, functools, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, LightSource, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
SRTM = DATA / "srtm"
SRTM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"
NE_MAIN = DATA / "ne_relief_main.tif"
NE_INSET = DATA / "ne_relief_inset.tif"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "fig_map_cameras"
DPI = 300

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
PC = ccrs.PlateCarree()
WATER, WATER_EDGE = "#b9d4e8", "#5f8fb3"

# ── Vents and cameras (numbers follow Table 1, north to south) ───────────────
VENTS = {"NCh": ("Nevados de Chillán", -36.867108, -71.377839),
         "LLA": ("Llaima", -38.690000, -71.730000),
         "VIL": ("Villarrica", -39.420000, -71.940000),
         "CC": ("Cordón Caulle", -40.522667, -72.145401),
         "PUY": ("Puyehue", -40.590000, -72.117000),
         "CAL": ("Calbuco", -41.330000, -72.610000)}
CAMS = [  # num, name, panel, lat, lon, target vent, label offset (pt)
    (1, "Andarivel", "b", -36.88596, -71.39883, "NCh", (5, -5)),
    (2, "Arauco", "b", -36.89488, -71.66670, "NCh", (0, 7)),
    (3, "Portezuelo", "b", -36.85517, -71.37444, "NCh", (5, 5)),
    (4, "La Cruz", "c", -38.70893, -71.79949, "LLA", (-6, 0)),
    (5, "Lave", "c", -38.70475, -71.64853, "LLA", (6, 0)),
    (6, "Paile", "c", -38.87140, -71.65234, "LLA", (6, 0)),
    (7, "Coñaripe", "d", -39.57460, -71.99941, "VIL", (-6, 0)),
    (8, "CVV", "d", -39.30920, -72.16171, "VIL", (-6, 0)),
    (9, "Cuevas Volcánicas", "d", -39.37375, -71.94199, "VIL", (-6, 3)),
    (10, "Llafenco", "d", -39.33305, -71.78896, "VIL", (6, 0)),
    (11, "Nevados", "d", -39.40336, -71.82767, "VIL", (6, 0)),
    (12, "Pucón", "d", -39.27532, -71.98619, "VIL", (6, 0)),
    (13, "VN2", "d", -39.39858, -71.96372, "VIL", (-6, 0)),
    (14, "Contrafuerte", "e", -40.527017, -72.112669, "CC", (6, -2)),
    (15, "Entrelagos (Cordón Caulle)", "e", -40.73912, -72.59997, "CC", None),
    (16, "Entrelagos (Puyehue)", "e", -40.73912, -72.59997, "PUY", None),
    (17, "Futangue", "e", -40.37833, -72.30030, "CC", (-6, 0)),
    (18, "T-Puyehue", "e", -40.71097, -72.32984, "CC", (6, -3)),
    (19, "Llanquihue", "f", -41.25907, -73.00340, "CAL", (0, 7)),
    (20, "Ulmo", "f", -41.28849, -72.57050, "CAL", (6, 3)),
]
PANELS = {"b": ("Nevados de Chillán", ["NCh"]), "c": ("Llaima", ["LLA"]), "d": ("Villarrica", ["VIL"]),
          "e": ("PuyehueCCaulle", ["CC", "PUY"]), "f": ("Calbuco", ["CAL"])}
SCALE_KM = {"b": 5, "c": 5, "d": 10, "e": 10, "f": 10}
OVERVIEW = [-75.8, -70.8, -43.5, -35.0]          # W, E, S, N


# ── SRTM ─────────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=None)
def tile(tlat, tlon):
    name = f"S{abs(tlat):02d}W{abs(tlon):03d}"
    p = SRTM / f"{name}.hgt.gz"
    if not p.exists():
        import urllib.request
        SRTM.mkdir(parents=True, exist_ok=True)
        print("downloading SRTM tile", name)
        urllib.request.urlretrieve(f"{SRTM_URL}/{name[:3]}/{name}.hgt.gz", p)
    a = np.frombuffer(gzip.decompress(p.read_bytes()), ">i2").astype(np.float32).reshape(3601, 3601)
    a[a < -1000] = 0
    return a


def dem_window(w, e, s, n, res):
    lons = np.arange(w, e, res); lats = np.arange(n, s, -res)
    out = np.zeros((len(lats), len(lons)), np.float32)
    for tlat in range(int(np.floor(s)), int(np.ceil(n))):
        for tlon in range(int(np.floor(w)), int(np.ceil(e))):
            mi = (lats >= tlat) & (lats <= tlat + 1); mj = (lons >= tlon) & (lons <= tlon + 1)
            if not mi.any() or not mj.any():
                continue
            r = np.round((tlat + 1 - lats[mi]) * 3600).astype(int)
            c = np.round((lons[mj] - tlon) * 3600).astype(int)
            out[np.ix_(mi, mj)] = tile(tlat, tlon)[np.ix_(r, c)]
    return out


# Hypsometric tint close to Natural Earth's cross-blended hypsometry
HYPSO = LinearSegmentedColormap.from_list("hypso", [
    (0.00, "#9fbf8a"), (0.08, "#b3cb92"), (0.20, "#d3d9a2"), (0.33, "#e6d9ad"),
    (0.50, "#d8c2a0"), (0.67, "#c8b4a2"), (0.83, "#e2ded9"), (1.00, "#ffffff")])
ZMAX = 3600


def shaded(dem, res, lat0):
    ls = LightSource(azdeg=315, altdeg=40)
    dx = res * 111320 * np.cos(np.radians(lat0)); dy = res * 110540
    rgb = ls.shade(dem, cmap=HYPSO, norm=Normalize(0, ZMAX), blend_mode="soft", vert_exag=1.3, dx=dx, dy=dy)
    rgb[dem <= 0, :3] = matplotlib.colors.to_rgb(WATER)
    return rgb


# ── Helpers ──────────────────────────────────────────────────────────────────
def square_extent(points, pad=0.24, min_km=14):
    lats = np.array([p[0] for p in points]); lons = np.array([p[1] for p in points])
    lat0 = (lats.min() + lats.max()) / 2; lon0 = (lons.min() + lons.max()) / 2
    kx = 111.32 * np.cos(np.radians(lat0)); ky = 110.574
    side = max((lons.max() - lons.min()) * kx, (lats.max() - lats.min()) * ky, min_km) * (1 + 2 * pad)
    return [lon0 - side / 2 / kx, lon0 + side / 2 / kx, lat0 - side / 2 / ky, lat0 + side / 2 / ky]


def scale_bar(ax, ext, km, right=False):
    w, e, s, n = ext
    lat = s + 0.07 * (n - s)
    dlon = km / (111.32 * np.cos(np.radians(lat)))
    lon = e - 0.06 * (e - w) - dlon if right else w + 0.06 * (e - w)
    for i in range(2):
        ax.add_patch(Rectangle((lon + i * dlon / 2, lat), dlon / 2, 0.012 * (n - s),
                               fc="black" if i == 0 else "white", ec="black", lw=0.6, transform=PC, zorder=20))
    ax.text(lon + dlon / 2, lat + 0.03 * (n - s), f"{km} km", ha="center", va="bottom", fontsize=7,
            path_effects=HALO, transform=PC, zorder=20)


def frame(ax):
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(1.0)


def lakes(ax, scale="10m"):
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", scale), fc=WATER, ec=WATER_EDGE, lw=0.4,
                   zorder=3)


def panel_label(ax, txt):
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold",
            zorder=30, bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="black", lw=0.6))


def ne_relief(ax, path, ext):
    import rasterio
    from rasterio.windows import from_bounds
    w, e, s, n = ext
    with rasterio.open(path) as r:
        win = from_bounds(w, s, e, n, r.transform).round_offsets().round_lengths()
        img = np.moveaxis(r.read(window=win)[:3], 0, -1)
        b = rasterio.windows.bounds(win, r.transform)
    ax.imshow(img, extent=[b[0], b[2], b[1], b[3]], origin="upper", transform=PC, zorder=0,
              interpolation="bilinear")


# ── Figure ───────────────────────────────────────────────────────────────────
TRENCH = DATA / "trench_PB2002.csv"


def zoom_ticks(ax, ext, lat_side):
    w, e, s, n = ext
    def nice(span):
        for st in (0.05, 0.1, 0.2, 0.25, 0.5):
            if span / st <= 3.2:
                return st
        return 0.5
    for lo_, hi_, setter, fmt in ((w, e, ax.set_xticks, LongitudeFormatter), (s, n, ax.set_yticks, LatitudeFormatter)):
        st = nice(hi_ - lo_)
        t = np.arange(np.ceil((lo_ + 0.08 * (hi_ - lo_)) / st) * st, hi_ - 0.08 * (hi_ - lo_), st)
        setter(np.round(t, 3), crs=PC)
        nf = ".2f" if st < 0.1 else ".1f"
        (ax.xaxis if setter == ax.set_xticks else ax.yaxis).set_major_formatter(
            fmt(number_format=nf, degree_symbol="°"))
    if lat_side == "right":
        ax.yaxis.tick_right()
    ax.tick_params(labelsize=6, length=2, pad=1.5, direction="out")


def draw_trench(ax, proj, ext, box_w_in):
    import pandas as pd
    from matplotlib.patches import Polygon
    w, e, s, n = ext
    t = pd.read_csv(TRENCH); t = t[(t.lat <= n + 1) & (t.lat >= s - 1)].sort_values("lat", ascending=False)
    p = np.array([proj.transform_point(lo, la, PC) for lo, la in zip(t.lon, t.lat)])
    (xw, _), (xe, _) = proj.transform_point(w, (s + n) / 2, PC), proj.transform_point(e, (s + n) / 2, PC)
    k = (xe - xw) / (box_w_in * 72)                         # projected units per point
    ax.plot(p[:, 0], p[:, 1], color="black", lw=1.5, transform=proj, zorder=6, solid_capstyle="butt")
    seg = np.diff(p, axis=0); L = np.r_[0, np.cumsum(np.hypot(*seg.T))]
    spacing, half, height = 13 * k, 2.8 * k, 4.8 * k
    for d in np.arange(spacing / 2, L[-1], spacing):
        i = min(np.searchsorted(L, d) - 1, len(seg) - 1)
        u = seg[i] / np.hypot(*seg[i]); c = p[i] + u * (d - L[i])
        nrm = np.array([u[1], -u[0]]); nrm = nrm if nrm[0] > 0 else -nrm
        ax.add_patch(Polygon([c - u * half, c + u * half, c + nrm * height], closed=True, fc="black", ec="none",
                             transform=proj, zorder=6))
    # label along the trace, on the upper-plate side
    la1, la2 = -38.2, -39.6
    q1 = np.array(proj.transform_point(np.interp(la1, t.lat[::-1], t.lon[::-1]), la1, PC))
    q2 = np.array(proj.transform_point(np.interp(la2, t.lat[::-1], t.lon[::-1]), la2, PC))
    ang = np.degrees(np.arctan2(*(q2 - q1)[::-1])); ang = ang + 180 if ang < -90 else ang
    u = (q2 - q1) / np.hypot(*(q2 - q1)); nrm = np.array([u[1], -u[0]]); nrm = nrm if nrm[0] > 0 else -nrm
    m = (q1 + q2) / 2 + nrm * 11 * k
    ax.text(m[0], m[1], "Peru–Chile Trench", rotation=ang - 180 if ang > 90 else ang, rotation_mode="anchor",
            ha="center", va="center", fontsize=7.5, style="italic", path_effects=HALO, transform=proj, zorder=7)


def main():
    proj = ccrs.Mercator(central_longitude=-72)
    # Explicit layout (inches): square zooms of side c in two columns and three rows; (a) is exactly as tall
    # as the three rows and as wide as its Mercator aspect requires
    W = 7.0
    Lm, g1, g2, Rm, Tm, Bm, gv = 0.40, 0.44, 0.10, 0.44, 0.04, 0.24, 0.26
    w0, e0, s0, n0 = OVERVIEW
    (xw, ys), (xe, yn) = proj.transform_point(w0, s0, PC), proj.transform_point(e0, n0, PC)
    r_a = (yn - ys) / (xe - xw)
    side = (W - Lm - g1 - g2 - Rm - 2 * gv / r_a) / (3 / r_a + 2)
    Ha = 3 * side + 2 * gv; wa = Ha / r_a
    H = Tm + Ha + Bm
    fig = plt.figure(figsize=(W, H))
    rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
    x1 = Lm + wa + g1; x2 = x1 + side + g2
    yrow = [Bm + 2 * (side + gv), Bm + side + gv, Bm]
    cells = {"b": (x1, yrow[0]), "c": (x2, yrow[0]), "d": (x1, yrow[1]), "e": (x2, yrow[1]), "f": (x1, yrow[2])}
    print(f"layout: W={W} H={H:.2f} in, zoom side={side:.2f} in, overview {wa:.2f}x{Ha:.2f} in")

    extents, zax = {}, {}
    for key, (title, vents) in PANELS.items():
        pts = [VENTS[v][1:] for v in vents] + [(cc[3], cc[4]) for cc in CAMS if cc[2] == key and cc[3] is not None]
        ext = square_extent(pts); extents[key] = ext
        ax = fig.add_axes(rect(cells[key][0], cells[key][1], side, side), projection=proj); zax[key] = ax
        ax.set_extent(ext, crs=PC)
        ax.set_adjustable("datalim"); ax.set_autoscale_on(False)
        pad = 0.04 * (ext[1] - ext[0])
        res = (ext[1] - ext[0]) / 700
        lat0 = (ext[2] + ext[3]) / 2
        dem = dem_window(ext[0] - pad, ext[1] + pad, ext[2] - pad, ext[3] + pad, res)
        ax.imshow(shaded(dem, res, lat0), extent=[ext[0] - pad, ext[0] - pad + dem.shape[1] * res,
                                                 ext[3] + pad - dem.shape[0] * res, ext[3] + pad],
                  origin="upper", transform=PC, zorder=0, interpolation="bilinear")
        lakes(ax)
        ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "10m"),
                       fc="none", ec="#444444", lw=0.6, ls=(0, (3, 2)), zorder=4)
        for c in CAMS:
            if c[2] != key or c[3] is None:
                continue
            v = VENTS[c[5]]
            ax.plot([c[4], v[2]], [c[3], v[1]], ls=(0, (3, 2)), color="#222222", lw=0.8, transform=PC, zorder=8)
        for v in vents:
            name, la, lo = VENTS[v]
            ax.plot(lo, la, "^", ms=8, mfc="#d62728", mec="black", mew=0.8, transform=PC, zorder=12)
            if len(vents) > 1:
                ax.annotate(name, (lo, la), xycoords=PC._as_mpl_transform(ax), xytext=(-7, 3),
                            textcoords="offset points", ha="right", fontsize=6.5, style="italic",
                            path_effects=HALO, zorder=13)
        done = set()
        for c in CAMS:
            if c[2] != key or c[3] is None or (c[3], c[4]) in done:
                continue
            same = [d for d in CAMS if d[3] == c[3] and d[4] == c[4]]
            done.add((c[3], c[4]))
            ax.plot(c[4], c[3], "o", ms=5.5, mfc="white", mec="black", mew=1.0, transform=PC, zorder=14)
            off = c[6] or (0, 7)
            ha = "left" if off[0] > 0 else "right" if off[0] < 0 else "center"
            va = "bottom" if off[1] > 0 else "top" if off[1] < 0 else "center"
            ax.annotate(", ".join(str(d[0]) for d in same), (c[4], c[3]), xycoords=PC._as_mpl_transform(ax),
                        xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=7.5, fontweight="bold",
                        path_effects=HALO, zorder=15)
        scale_bar(ax, ext, SCALE_KM[key], right=key == "e")
        zoom_ticks(ax, ext, "right" if key in ("c", "e") else "left")
        panel_label(ax, f"({key}) {title}")
        frame(ax)

    # (a) overview
    box_w = wa
    ov = list(OVERVIEW)
    print("overview extent", np.round(ov, 2))
    axa = fig.add_axes(rect(Lm, Bm, wa, Ha), projection=proj)
    axa.set_extent(ov, crs=PC)
    axa.set_adjustable("datalim"); axa.set_autoscale_on(False)
    ne_relief(axa, NE_MAIN, [ov[0] - 0.5, ov[1] + 0.5, ov[2] - 0.5, ov[3] + 0.5])
    axa.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), fc="none", ec="black", lw=0.5,
                    zorder=4)
    lakes(axa)
    axa.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "10m"),
                    fc="none", ec="#444444", lw=0.6, ls=(0, (3, 2)), zorder=4)
    draw_trench(axa, proj, ov, box_w)
    for key, ext in extents.items():
        w, e, s, n = ext
        axa.add_patch(Rectangle((w, s), e - w, n - s, fc="none", ec="black", lw=0.9, transform=PC, zorder=9))
        axa.text(w - 0.04, (s + n) / 2, f"({key})", ha="right", va="center", fontsize=7.5, fontweight="bold",
                 path_effects=HALO, transform=PC, zorder=10)
    for v, (name, la, lo) in VENTS.items():
        if v == "PUY":
            continue
        axa.plot(lo, la, "^", ms=7, mfc="#d62728", mec="black", mew=0.8, transform=PC, zorder=12)
        if v == "CC":                      # centred above its zoom box (no room to the east)
            w, e, s, n = extents["e"]
            axa.annotate("PuyehueCCaulle", ((w + e) / 2, n), xycoords=PC._as_mpl_transform(axa), xytext=(0, 2),
                         textcoords="offset points", ha="center", va="bottom", fontsize=7.5, path_effects=HALO,
                         zorder=13)
            continue
        label = {"NCh": "Nevados de\nChillán"}.get(v, name)
        off, ha, va = ((9, -11), "right", "top") if v == "NCh" else ((7, 0), "left", "center")
        axa.annotate(label, (lo, la), xycoords=PC._as_mpl_transform(axa), xytext=off,
                     textcoords="offset points", ha=ha, va=va, fontsize=7.5, path_effects=HALO,
                     zorder=13, linespacing=0.95)
    xt = list(range(int(np.ceil(ov[0])), int(np.floor(ov[1])) + 1))
    axa.set_xticks(xt, crs=PC); axa.set_yticks(range(-43, -34), crs=PC)
    axa.xaxis.set_major_formatter(LongitudeFormatter(degree_symbol="°"))
    axa.yaxis.set_major_formatter(LatitudeFormatter(degree_symbol="°"))
    axa.tick_params(labelsize=7, length=2.5, direction="out")
    axa.gridlines(crs=PC, xlocs=xt, ylocs=range(-44, -34), lw=0.35, color="#666666", alpha=0.5, zorder=2)
    axa.text(-74.45, -40.55, "Pacific\nOcean", ha="center", va="center", fontsize=7.5, style="italic",
             color="#2f5d80", transform=PC, zorder=6)
    axa.text(-71.1, -42.15, "ARGENTINA", ha="center", va="center", fontsize=6.5, rotation=90, color="#444444",
             path_effects=HALO, transform=PC, zorder=6)
    axa.text(-72.6, -37.75, "CHILE", ha="center", va="center", fontsize=6.5, color="#444444",
             path_effects=HALO, transform=PC, zorder=6)
    axa.text(0.97, 0.985, "(a)", transform=axa.transAxes, ha="right", va="top", fontsize=8, fontweight="bold",
             zorder=30, bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="black", lw=0.6))
    frame(axa)

    # Inset: South America, upper-left corner of (a) (open ocean west of the trench)
    fig.canvas.draw()
    bb = axa.get_position()
    iw = 0.21 * bb.width
    ext_i = [-82.0, -34.0, -56.0, 13.0]
    ih = iw * 1.62 * W / H
    axi = fig.add_axes([bb.x0 + 0.008, bb.y1 - ih - 0.008, iw, ih], projection=PC)
    axi.set_extent(ext_i, crs=PC)
    ne_relief(axi, NE_INSET, ext_i)
    axi.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "110m"), fc="none", ec="black", lw=0.4,
                    zorder=3)
    w, e, s, n = ov
    axi.add_patch(Rectangle((w, s), e - w, n - s, fc="none", ec="#d62728", lw=1.2, transform=PC, zorder=4))
    frame(axi)

    # Legend panel: same box as (f), in the column of (e)
    axl = fig.add_axes(rect(x2, yrow[2], side, side))
    axl.set_xticks([]); axl.set_yticks([]); frame(axl)
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.patches import Polygon

    class TrenchHandler(HandlerBase):
        def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
            y = y0 + height * 0.3
            arts = [Line2D([x0, x0 + width], [y, y], color="black", lw=1.5, transform=trans)]
            for xc_ in np.linspace(x0 + width * 0.2, x0 + width * 0.8, 3):
                arts.append(Polygon([[xc_ - 2.3, y], [xc_ + 2.3, y], [xc_, y + 4]], closed=True, fc="black",
                                    transform=trans))
            return arts

    h = [Line2D([], [], ls="none", marker="^", ms=8, mfc="#d62728", mec="black", mew=0.8, label="Volcanic vent"),
         Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec="black", mew=1.0,
                label="Camera (number as\nin Table 1)"),
         Line2D([], [], ls=(0, (3, 2)), color="#222222", lw=0.8, label="Line of sight"),
         Patch(fc=WATER, ec=WATER_EDGE, lw=0.4, label="Lake / ocean"),
         Line2D([], [], ls=(0, (3, 2)), color="#444444", lw=0.6, label="International border"),
         Line2D([], [], label="Peru–Chile Trench")]
    axl.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.0, 1.0, 0.0), mode="expand", frameon=False,
               fontsize=7, handlelength=2.0, labelspacing=0.5, borderaxespad=0.5,
               handler_map={h[-1]: TrenchHandler()})
    cax = axl.inset_axes([0.08, 0.21, 0.84, 0.06])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, ZMAX), cmap=HYPSO), cax=cax,
                      orientation="horizontal", ticks=[0, 1000, 2000, 3000])
    cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.6)
    cb.set_label("Elevation (m a.s.l.), (b)–(f)", fontsize=6.5, labelpad=2)


    fig.savefig(OUT.with_suffix(".pdf"), dpi=DPI)
    fig.savefig(OUT.with_suffix(".png"), dpi=170)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
