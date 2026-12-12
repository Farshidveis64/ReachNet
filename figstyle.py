"""One visual system for every data figure of the paper, modelled on the figures of recent ICLR/NeurIPS papers:
a full thin frame, a light dashed grid, one framed legend per figure, a colour plus a marker plus a line style for
every series (so that overlapping lines stay distinguishable and the figures read in greyscale), annotated heatmaps
for parameter grids, and panel labels set by LaTeX under the panels (subcaptions) instead of inside the plots.

Colours: a validated categorical palette (all-pairs CVD and normal-vision checks pass, contrast >= 3:1) with
ReachNet in violet, plus a neutral grey for simple references; sequential heatmaps use one hue (violet), diverging
heatmaps two opposite hues (orange, violet) around a neutral grey. No bold type anywhere."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

W = 430 / 72                                    # printed text width of the ACM manuscript format, inches
INK, INK2, MUTED = '#1f1f1f', '#3f3f3f', '#6b6b6b'
FRAME, GRID, SURF = '#5a5a5a', '#d4d4d4', '#ffffff'
VIOLET, ORANGE, GREEN, GREY = '#5b4bc4', '#e8682f', '#16a374', '#7f7f7f'   # validated: all pairs pass
VIOLET_L = '#a397dd'                            # second shade of ReachNet's hue (a second quantity of the same model)

DASH = (0, (4.2, 1.8)); DASHDOT = (0, (4.0, 1.5, 1.2, 1.5)); DOT = (0, (1.1, 1.5)); SOLID = '-'
SER = {   # series -> label, colour, marker, line style; fixed for the whole paper
    'ReachNet':      ('ReachNet', VIOLET, 'o', SOLID),
    'RIS-hi':        ('RIS-large', ORANGE, 's', DASH),          # sampling family (orange), as in the result figures
    'RIS':           ('RIS (OPIM-C)', ORANGE, '^', DASHDOT),
    'Degree':        ('Degree', GREY, 'D', DOT),
    'ReachNet-L':    ('ReachNet-L', VIOLET, 'o', SOLID),
    'ReachNet-L+co': ('ReachNet-L + co-adoption', VIOLET_L, 's', DASH),   # a variant of ours: second shade of ReachNet's hue
    'per-edge':      ('free gate per edge', ORANGE, '^', DASHDOT),
    'constant':      ('one constant gate', GREY, None, SOLID),
}

CM_SEQ = LinearSegmentedColormap.from_list('violet_seq', ['#f7f6fc', '#d9d3f2', '#a99ee0', '#7464cc', '#4a3aa8', '#2d2270'])
CM_DIV = LinearSegmentedColormap.from_list('orange_grey_violet', ['#c4501a', '#ee9b6c', '#f6d9c6', '#eeeeee', '#d6d1f0', '#9e92dc', '#5b4bc4'])


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
        'mathtext.bf': 'Liberation Sans',
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'axes.titlesize': 7.5, 'axes.titleweight': 'normal', 'axes.titlelocation': 'center', 'axes.titlepad': 3,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': FRAME, 'ytick.color': FRAME,
        'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
        'axes.edgecolor': FRAME, 'axes.linewidth': 0.6, 'axes.spines.top': True, 'axes.spines.right': True,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'grid.linestyle': (0, (3, 2)), 'axes.axisbelow': True,
        'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'axes.labelpad': 2.5,
        'lines.linewidth': 1.25, 'lines.markersize': 4.0,
        'legend.frameon': True, 'legend.fancybox': True, 'legend.framealpha': 1.0, 'legend.edgecolor': '#c8c8c8',
        'legend.borderpad': 0.35, 'legend.handlelength': 2.4, 'legend.handletextpad': 0.5, 'legend.columnspacing': 1.3,
        'legend.labelspacing': 0.3, 'patch.linewidth': 0.5,
        'pdf.fonttype': 42, 'savefig.pad_inches': 0.0})


OPEN = {'RIS-hi', 'ReachNet-L+co'}               # open, slightly larger markers: they stay visible around a coinciding filled one


def _mk(key):
    col = SER[key][1]
    if key in OPEN:
        return dict(markerfacecolor=SURF, markeredgecolor=col, markeredgewidth=0.9, markersize=4.2)
    return dict(markeredgecolor=SURF, markeredgewidth=0.6)


def line(ax, x, y, key, yerr=None, zorder=3, **kw):
    lab, col, mk, ls = SER[key]
    style = dict(color=col, marker=mk, linestyle=ls, label=lab, zorder=zorder, **_mk(key))
    style.update(kw)
    if yerr is None:
        return ax.plot(x, y, **style)
    return ax.errorbar(x, y, yerr=yerr, capsize=1.6, elinewidth=0.7, capthick=0.7, **style)


def handle(key):
    lab, col, mk, ls = SER[key]
    return Line2D([0], [0], color=col, marker=mk, linestyle=ls, label=lab, **_mk(key))


def axes_in(fig, x, y, w, h):
    """Axes placed in inches (left, bottom, width, height) of a figure, so that panels align exactly."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def _lum(rgb):
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def heatmap(ax, M, rows, cols, cmap, norm, fmt, groups=None, fontsize=6.0):
    """Annotated heatmap: white gaps between cells, values in dark or white ink by cell lightness, no frame."""
    M = np.asarray(M, dtype=float)
    ax.imshow(M, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
    ax.grid(False)
    ax.set_xticks(np.arange(M.shape[1])); ax.set_xticklabels(cols)
    ax.set_yticks(np.arange(M.shape[0])); ax.set_yticklabels(rows)
    ax.set_xticks(np.arange(-0.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-0.5, M.shape[0]), minor=True)
    ax.grid(which='minor', color=SURF, linewidth=1.1, linestyle='-')
    ax.tick_params(which='both', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if groups:                                   # wider white gap between groups of rows
        for g in groups:
            ax.axhline(g - 0.5, color=SURF, linewidth=2.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            c = cmap(norm(M[i, j]))
            ax.text(j, i, fmt(M[i, j]), ha='center', va='center', fontsize=fontsize,
                    color=SURF if _lum(c) < 0.33 else INK)


def save_panels(fig, cuts, paths, axes):
    """Saves the figure column by column: panel i is the strip between cuts[i] and cuts[i+1] (inches), full height,
    so that the panels can be set as LaTeX subfigures and still line up exactly. Only the axes of panel i are drawn
    into its file (no hidden content of the other panels)."""
    fh = fig.get_size_inches()[1]
    for i, ((x0, x1), p) in enumerate(zip(zip(cuts[:-1], cuts[1:]), paths)):
        for j, a in enumerate(axes):
            a.set_visible(i == j)
        fig.savefig(p, bbox_inches=Bbox.from_extents(x0, 0, x1, fh))
    for a in axes:
        a.set_visible(True)


def fmt_num(d):
    def f(v):
        s = f'{v:.{d}f}'
        return s.replace('-', '−') if s.strip('-0.') else s.lstrip('-')    # no "-0.0"; true minus sign
    return f


def save_grid(fig, axes, name, caps, rows, out, pad=None, pad_left=None, handles=None, labels=None,
              lncol=None, subfont='footnotesize'):
    """Layout of recent ML papers (ICLR, NeurIPS): every panel becomes its own PDF, set as a LaTeX subfigure with an
    '(a) name' subcaption in the paper's font; one frameless legend above the panels. Panel i is the rectangle around
    its axes extended by the pads (inches: left, bottom, right, top; pad_left[i] overrides the left pad), so panels of a
    row line up. Writes <out><name>_<i>.pdf, <out><name>_legend.pdf and <out><name>_grid.tex (rows: panels per row)."""
    fig.canvas.draw()
    W, H = fig.get_size_inches(); R = fig.canvas.get_renderer(); dpi = fig.dpi
    rc = [(r, c) for r, n in enumerate(rows) for c in range(n)]
    ext = []                                                    # ink beyond each axes rectangle (inches: l, b, r, t)
    for ax in axes:
        p = ax.get_position(); t = ax.get_tightbbox(R)
        ext.append((p.x0 * W - t.x0 / dpi, p.y0 * H - t.y0 / dpi, t.x1 / dpi - p.x1 * W, t.y1 / dpi - p.y1 * H))
    m = 0.02                                                    # pads: max per column (l, r) and per row (b, t)
    cols = sorted({c for _, c in rc})
    colpad = {c: (max(ext[i][0] for i, (_, cc) in enumerate(rc) if cc == c) + m,
                  max(ext[i][2] for i, (_, cc) in enumerate(rc) if cc == c) + m) for c in cols}
    rowpad = {r: (max(ext[i][1] for i, (rr, _) in enumerate(rc) if rr == r) + m,
                  max(ext[i][3] for i, (rr, _) in enumerate(rc) if rr == r) + m) for r in range(len(rows))}
    widths = []
    for i, ax in enumerate(axes):
        p = ax.get_position(); r, c = rc[i]
        if pad is None:
            pl, pr = colpad[c]; pb, pt = rowpad[r]
        else:
            pl = pad[0] if pad_left is None else pad_left[i]; pb, pr, pt = pad[1], pad[2], pad[3]
        box = Bbox.from_extents(p.x0 * W - pl, p.y0 * H - pb, p.x1 * W + pr, p.y1 * H + pt)
        for a in axes:
            a.set_visible(a is ax)
        fig.savefig(f'{out}{name}_{i}.pdf', bbox_inches=box); widths.append(box.width)
    for a in axes:
        a.set_visible(True)
    if handles:
        lf = plt.figure(figsize=(W, 0.4))
        lf.legend(handles, labels, loc='center', ncol=lncol or len(labels), frameon=False, handlelength=1.8, columnspacing=0.9,
                  handletextpad=0.4, borderaxespad=0.0)
        lf.savefig(f'{out}{name}_legend.pdf', bbox_inches='tight', pad_inches=0.01); plt.close(lf)
    L = ['\\centering', f'\\captionsetup[subfigure]{{font={subfont},skip=1pt}}']
    if handles:
        L.append(f'\\includegraphics{{figs/{name}_legend.pdf}}\\par\\vspace{{2pt}}')
    i = 0
    for r, n in enumerate(rows):
        cells = []
        for _ in range(n):
            cells.append(f'\\begin{{subfigure}}[t]{{{widths[i]:.3f}in}}\\centering\\includegraphics{{figs/{name}_{i}.pdf}}'
                         f'\\caption{{{caps[i].replace("_", chr(92) + "_")}}}\\end{{subfigure}}'); i += 1
        L.append('\\hfill'.join(cells) + ('\\par\\vspace{3pt}' if r < len(rows) - 1 else ''))
    open(f'{out}{name}_grid.tex', 'w').write('\n'.join(L) + '\n')
