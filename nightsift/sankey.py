"""'Cull summary' dialog: a Sankey diagram of how every frame flows from the project, through its
filter and NightSift's verdict (or yours), to where it ends up: the project folder that gets
stacked, or the reject folder. Pure drawing from in-memory frames: no disk I/O."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QToolTip, QVBoxLayout, QWidget)

from .engine import fmt_duration
from .timeline import filter_color

OUTCOME_COLORS = {'ok': QColor(90, 170, 110), 'suspect': QColor(240, 190, 30), 'kept_you': QColor(90, 150, 230),
                  'reject': QColor(220, 70, 60), 'reject_you': QColor(200, 90, 160)}
DEST_COLORS = {'wbpp': QColor(90, 170, 110), 'out': QColor(150, 60, 55), 'move': QColor(230, 120, 40),
               'restore': QColor(90, 150, 230)}


def _filter(f):
    return f['metrics'].get('filter') or '?'


def _secs(fs):
    return sum(f['metrics'].get('exptime') or 0 for f in fs)


def _tip(title, fs, proj):
    """Tooltip text: name, frames and time, share of the whole project's time."""
    return (f'<b>{title}</b><br>{len(fs)} frames · {fmt_duration(_secs(fs))}<br>'
            f'{100 * _secs(fs) / (proj or 1):.0f}% of the project\'s time')


def _reason_bucket(reasons):
    """The first (decisive) reason of an automatic reject, in a few plain-language groups."""
    r = (reasons or ['?'])[0]
    if r.startswith('rule: '):
        return 'your expressions'
    if r.startswith('trail'):
        return 'trailed stars (guiding)'
    if r.startswith('weight'):
        return 'low signal (clouds, sky, haze)'
    if r.startswith(('FWHM', 'HFR')):
        return 'bloated / defocused stars'
    if r.startswith('ecc'):
        return 'elongated stars'
    if r.startswith('no stars'):
        return 'no stars'
    return r


def flows(store, frames):
    """[(column, node, color) ...] nodes and {(src, dst): [frames]} links for the four columns:
    filter -> verdict -> destination."""
    links = {}
    nodes = {}

    def link(a, b, f):
        links.setdefault((a, b), []).append(f)

    for f in frames:
        flt = _filter(f)
        d = store.decisions.get(f['name'])
        rej = store.is_rejected(f)
        if d == 'reject':
            verdict = ('rejected by you', 'reject_you')
        elif rej:
            verdict = ('rejected: ' + _reason_bucket(f['reasons']), 'reject')
        elif f['tier'] == 'reject':
            verdict = ('kept by you (was reject)', 'kept_you')
        elif f['tier'] == 'suspect':
            verdict = ('suspect, kept', 'suspect')
        else:
            verdict = ('ok', 'ok')
        moved = store.in_reject_dir(f['path'])
        if rej:
            dest = ('reject folder', 'out') if moved else ('rejected, still in project (Move rejects…)', 'move')
        else:
            dest = ('kept, in reject folder (Restore…)', 'restore') if moved else ('Project Folder (Ready for stacking)', 'wbpp')
        nodes[(0, flt)] = filter_color(flt)
        nodes[(1, verdict[0])] = OUTCOME_COLORS[verdict[1]]
        nodes[(2, dest[0])] = DEST_COLORS[dest[1]]
        link((0, flt), (1, verdict[0]), f)
        link((1, verdict[0]), (2, dest[0]), f)
    return nodes, links


class SankeyView(QWidget):
    HEADERS = ['Filter', 'Verdict', 'Ends up in']

    def __init__(self, store, frames):
        super().__init__()
        self.nodes, self.links = flows(store, frames)
        self.by_time = True
        self.setMinimumSize(900, 520)
        self.setMouseTracking(True)
        self._hits = []    # (QPainterPath, tooltip)

    def value(self, fs):
        return sum(f['metrics'].get('exptime') or 0 for f in fs) if self.by_time else len(fs)

    def label(self, fs):
        n = len(fs)
        t = fmt_duration(sum(f['metrics'].get('exptime') or 0 for f in fs))
        return f'{n} · {t}'

    def _order(self, col, totals):
        names = [n for (c, n) in self.nodes if c == col]
        if col == 0:
            return sorted(names)
        if col == 1:   # good outcomes on top, rejects below
            rank = {'ok': 0, 'suspect, kept': 1, 'kept by you (was reject)': 2, 'rejected by you': 4}
            return sorted(names, key=lambda n: (rank.get(n, 3), -totals[(col, n)]))
        if col == 2:
            rank = {'Project Folder (Ready for stacking)': 0, 'kept, in reject folder (Restore…)': 1}
            return sorted(names, key=lambda n: rank.get(n, 2))

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), self.palette().window())
        self._hits = []
        frames_of = {}
        for (a, b), fs in self.links.items():
            if a[0] == 0:                       # the first column has no incoming links
                frames_of.setdefault(a, []).extend(fs)
            frames_of.setdefault(b, []).extend(fs)
        totals = {k: self.value(fs) for k, fs in frames_of.items()}
        proj = sum(_secs(fs) for (c, _n), fs in frames_of.items() if c == 0)   # project total, seconds
        if not totals:
            return
        W, H = self.width(), self.height()
        top, bottom, left, right = 34, 14, 20, 330
        nodew, gap = 14, 12
        ncol = 3
        colx = [left + i * (W - left - right - nodew) / (ncol - 1) for i in range(ncol)]
        cols = [self._order(c, totals) for c in range(ncol)]
        maxn = max(len(c) for c in cols)
        scale = (H - top - bottom - gap * (maxn - 1)) / max(sum(totals[(0, n)] for n in cols[0]), 1e-9)
        rect = {}
        for c, names in enumerate(cols):
            used = sum(totals[(c, n)] for n in names) * scale + gap * (len(names) - 1)
            y = top
            for n in names:
                h = max(totals[(c, n)] * scale, 1.5)
                rect[(c, n)] = QRectF(colx[c], y, nodew, h)
                y += h + gap
        # bands. Filter -> verdict: one band per pair, in the verdict's colour. Verdict -> destination:
        # split by filter and drawn in the filter's colour, arriving grouped by filter, so each
        # destination shows how much of every filter ends up there.
        order = {k: i for c, names in enumerate(cols) for i, k in enumerate((c, n) for n in names)}
        fidx = {n: i for i, n in enumerate(cols[0])}
        bands = []                                   # (source, target, filter or None, frames)
        for (a, b), fs in self.links.items():
            if a[0] == 0:
                bands.append((a, b, None, fs))
            else:
                by = {}
                for f in fs:
                    by.setdefault(_filter(f), []).append(f)
                bands += [(a, b, flt, sub) for flt, sub in by.items()]
        fk = lambda flt: -1 if flt is None else fidx.get(flt, len(fidx))
        out_y = {k: r.top() for k, r in rect.items()}
        in_y = dict(out_y)
        y0s, y1s = {}, {}
        for i in sorted(range(len(bands)), key=lambda i: (order[bands[i][0]], order[bands[i][1]], fk(bands[i][2]))):
            a = bands[i][0]
            y0s[i] = out_y[a]
            out_y[a] += self.value(bands[i][3]) * scale
        for i in sorted(range(len(bands)), key=lambda i: (order[bands[i][1]], fk(bands[i][2]), order[bands[i][0]])):
            b = bands[i][1]
            y1s[i] = in_y[b]
            in_y[b] += self.value(bands[i][3]) * scale
        for i, (a, b, flt, fs) in enumerate(bands):
            h = self.value(fs) * scale
            if h <= 0:
                continue
            x0, x1 = rect[a].right(), rect[b].left()
            y0, y1 = y0s[i], y1s[i]
            mx = (x0 + x1) / 2
            path = QPainterPath(QPointF(x0, y0))
            path.cubicTo(mx, y0, mx, y1, x1, y1)
            path.lineTo(x1, y1 + h)
            path.cubicTo(mx, y1 + h, mx, y0 + h, x0, y0 + h)
            path.closeSubpath()
            col = QColor(self.nodes[b] if flt is None else filter_color(flt))
            col.setAlpha(95 if flt is None else 120)
            p.fillPath(path, col)
            what = f'{a[1]} → {b[1]}' if flt is None else f'{flt}: {a[1]} → {b[1]}'
            of = (f'<br>{100 * _secs(fs) / (_secs(frames_of[(0, flt)]) or 1):.0f}% of the {flt} time'
                  if flt is not None else '')
            self._hits.append((path, _tip(what, fs, proj) + of))
        # nodes + labels
        p.setPen(Qt.NoPen)
        fm = p.fontMetrics()
        ink = self.palette().windowText().color()
        for k, r in rect.items():
            p.setPen(Qt.NoPen)
            tip = _tip(k[1], frames_of[k], proj)
            if k[0] == 2:      # destinations: one block per filter, a line per filter beside it
                self._draw_tally(p, fm, ink, r, k[1], frames_of[k], cols[0], scale)
                by = {}
                for f in frames_of[k]:
                    by.setdefault(_filter(f), []).append(f)
                tip += ''.join(f'<br>&nbsp;&nbsp;{n}: {self.label(by[n])} '
                               f'({100 * _secs(by[n]) / (_secs(frames_of[k]) or 1):.0f}%)'
                               for n in sorted(by, key=lambda n: fidx.get(n, len(fidx))))
            else:
                p.setBrush(self.nodes[k])
                p.drawRect(r)
            hit = QPainterPath()             # a node is easier to hover with a little margin
            hit.addRect(r.adjusted(-3, -3, 3, 3))
            self._hits.append((hit, tip))
        # labels of the first two columns last, on a backing box so bands never run through the text,
        # and pushed down where small neighbouring nodes would make them overlap
        lh = fm.height()
        for c in (0, 1):
            below = -1e9
            for n in cols[c]:
                r, fs_k = rect[(c, n)], frames_of[(c, n)]
                two = r.height() > lh * 2                 # tall nodes: count on a 2nd line
                text = f'{n}\n{self.label(fs_k)}' if two else f'{n}  ({self.label(fs_k)})'
                hgt = lh * (2 if two else 1)
                y = max(r.center().y() - hgt / 2, below + 1)
                box = self._text(p, QRectF(r.right() + 6, y, 420, hgt), text, ink)
                below = box.bottom()
        p.setPen(QColor(150, 150, 150))
        hf = QFont(self.font())
        hf.setBold(True)
        p.setFont(hf)
        for c, x in enumerate(colx):
            p.drawText(QPointF(x, 18), self.HEADERS[c])
        p.setFont(self.font())

    def _draw_tally(self, p, fm, ink, r, name, fs, filters, scale):
        """A destination node as stacked filter-coloured blocks (same order as the arriving bands),
        labelled with the destination's total and, when there is room, one line per filter with
        its frames, time and share of that destination."""
        by = {}
        for f in fs:
            by.setdefault(_filter(f), []).append(f)
        names = [n for n in filters if n in by] + sorted(n for n in by if n not in filters)
        total = self.value(fs) or 1
        y = r.top()
        for n in names:
            h = self.value(by[n]) * scale
            p.setBrush(filter_color(n))
            p.setPen(Qt.NoPen)
            p.drawRect(QRectF(r.left(), y, r.width(), max(h, 0.5)))
            y += h
        lh = fm.height()
        lines = 1 + len(names) if r.height() >= lh * (1.4 + len(names)) and len(names) > 1 else 1
        y = r.center().y() - lines * lh / 2
        self._text(p, QRectF(r.right() + 6, y, 420, lh), f'{name}  ({self.label(fs)})', ink)
        if lines == 1:
            return
        for n in names:
            y += lh
            self._text(p, QRectF(r.right() + 24, y, 400, lh),
                       f'{n}  {self.label(by[n])}  ({100 * self.value(by[n]) / total:.0f}%)', ink)
            p.setBrush(filter_color(n))
            p.setPen(Qt.NoPen)
            p.drawRect(QRectF(r.right() + 10, y + lh / 2 - 4, 8, 8))

    def _text(self, p, area, text, ink):
        """Left-aligned text on a rounded box in the window colour; returns the box."""
        flags = Qt.AlignLeft | Qt.AlignVCenter
        box = p.boundingRect(area, flags, text).adjusted(-3, -1, 3, 1)
        bg = QColor(self.palette().window().color())
        bg.setAlpha(225)
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(box, 3, 3)
        p.setPen(ink)
        p.drawText(area, flags, text)
        return box

    def mouseMoveEvent(self, ev):
        """Tooltip for the band or node under the mouse, shown at once and updated as it moves."""
        for path, tip in reversed(self._hits):       # nodes were added last: they win over bands
            if path.contains(ev.position()):
                QToolTip.showText(ev.globalPosition().toPoint(), tip, self)
                return
        QToolTip.hideText()


def show(parent, store, frames):
    dlg = QDialog(parent)
    dlg.setWindowTitle('Cull summary: where every frame ends up')
    view = SankeyView(store, frames)
    chk = QCheckBox('Size by integration time (otherwise by frame count)')
    chk.setChecked(True)

    def toggled(on):
        view.by_time = on
        view.update()

    chk.toggled.connect(toggled)
    exps = {f['metrics'].get('exptime') or 0 for f in frames}
    if len(exps) == 1:     # one exposure length: time and count draw the very same picture
        chk.setEnabled(False)
        chk.setText(f'Sized by frame count = integration time (every frame is {next(iter(exps)):g} s)')
    kept = [f for f in frames if not store.is_rejected(f)]
    t = fmt_duration(sum(f['metrics'].get('exptime') or 0 for f in kept))
    total = fmt_duration(sum(f['metrics'].get('exptime') or 0 for f in frames))
    note = QLabel(f'Project: {len(frames)} frames ({total}). <b>{len(kept)}</b> of them (<b>{t}</b>) stay in the '
                  'project for stacking once the rejects are moved out. Hover over a band for its numbers. '
                  'Whole project, all groups.')
    note.setWordWrap(True)
    btns = QDialogButtonBox(QDialogButtonBox.Close)
    copy = btns.addButton('Copy image', QDialogButtonBox.ActionRole)
    copy.clicked.connect(lambda: QApplication.clipboard().setPixmap(view.grab()))
    btns.rejected.connect(dlg.reject)
    row = QHBoxLayout()
    row.addWidget(chk)
    row.addStretch(1)
    lay = QVBoxLayout(dlg)
    lay.addLayout(row)
    lay.addWidget(view, 1)
    lay.addWidget(note)
    lay.addWidget(btns)
    dlg.resize(1250, 680)
    dlg.exec()
