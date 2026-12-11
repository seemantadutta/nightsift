"""'Cull summary' dialog: a Sankey diagram of how every frame flows from the project, through its
filter and NightSift's verdict (or yours), to where it ends up: the project folder that gets
stacked, or the reject folder. Pure drawing from in-memory frames: no disk I/O.

Only the filter column is labelled on the chart (its nodes are tall). Verdicts and destinations
have their own colours and are explained in a legend beside the chart, with the numbers."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QScrollArea, QToolTip, QVBoxLayout, QWidget)

from .engine import fmt_duration
from .timeline import filter_color

STACK = 'Project Folder (Ready for stacking)'
VERDICT_COLORS = {
    'ok': QColor(90, 170, 110),
    'suspect, kept': QColor(240, 190, 30),
    'kept by you (was reject)': QColor(90, 150, 230),
    'rejected: trailed stars (guiding)': QColor(235, 60, 60),
    'rejected: low signal (clouds, sky, haze)': QColor(245, 135, 50),
    'rejected: bloated / defocused stars': QColor(180, 110, 75),
    'rejected: elongated stars': QColor(240, 120, 170),
    'rejected: no stars': QColor(140, 40, 40),
    'rejected by you': QColor(190, 80, 220),
}
OTHER_REJECT = QColor(200, 70, 60)
DEST_COLORS = {STACK: QColor(90, 170, 110), 'reject folder': QColor(150, 60, 55),
               'rejected, still in project (Move rejects…)': QColor(205, 165, 95),
               'kept, in reject folder (Restore…)': QColor(90, 150, 230)}
VERDICT_RANK = ['ok', 'suspect, kept', 'kept by you (was reject)']   # then automatic rejects, then yours
DEST_RANK = [STACK, 'kept, in reject folder (Restore…)', 'rejected, still in project (Move rejects…)',
             'reject folder']


def _filter(f):
    return f['metrics'].get('filter') or '?'


def _secs(fs):
    return sum(f['metrics'].get('exptime') or 0 for f in fs)


def _reason_bucket(reasons):
    """The first (decisive) reason of an automatic reject, in a few plain-language groups."""
    r = (reasons or ['?'])[0]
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
    """{(column, name): color} nodes and {(src, dst): [frames]} links: filter -> verdict -> destination."""
    links, nodes = {}, {}
    for f in frames:
        flt = _filter(f)
        d = store.decisions.get(f['name'])
        rej = store.is_rejected(f)
        if d == 'reject':
            verdict = 'rejected by you'
        elif rej:
            verdict = 'rejected: ' + _reason_bucket(f['reasons'])
        elif f['tier'] == 'reject':
            verdict = 'kept by you (was reject)'
        elif f['tier'] == 'suspect':
            verdict = 'suspect, kept'
        else:
            verdict = 'ok'
        moved = store.in_reject_dir(f['path'])
        if rej:
            dest = 'reject folder' if moved else 'rejected, still in project (Move rejects…)'
        else:
            dest = 'kept, in reject folder (Restore…)' if moved else STACK
        nodes[(0, flt)] = filter_color(flt)
        nodes[(1, verdict)] = VERDICT_COLORS.get(verdict, OTHER_REJECT)
        nodes[(2, dest)] = DEST_COLORS[dest]
        links.setdefault(((0, flt), (1, verdict)), []).append(f)
        links.setdefault(((1, verdict), (2, dest)), []).append(f)
    return nodes, links


def _frames_of(links):
    out = {}
    for (a, b), fs in links.items():
        if a[0] == 0:                       # the first column has no incoming links
            out.setdefault(a, []).extend(fs)
        out.setdefault(b, []).extend(fs)
    return out


def _order(nodes, col, totals=None):
    names = [n for (c, n) in nodes if c == col]
    if col == 0:
        return sorted(names)
    if col == 1:   # good outcomes on top, automatic rejects (largest first), then yours
        def key(n):
            if n in VERDICT_RANK:
                return (VERDICT_RANK.index(n), 0)
            return (4 if n == 'rejected by you' else 3, -(totals or {}).get((1, n), 0))
        return sorted(names, key=key)
    return sorted(names, key=lambda n: DEST_RANK.index(n) if n in DEST_RANK else len(DEST_RANK))


class SankeyView(QWidget):
    HEADERS = ['Filter', 'Verdict', 'Ends up in']

    def __init__(self, store, frames):
        super().__init__()
        self.nodes, self.links = flows(store, frames)
        self.by_time = True
        self.setMinimumSize(560, 420)
        self.setMouseTracking(True)
        self._hits = []    # (QPainterPath, tooltip)

    def value(self, fs):
        return _secs(fs) if self.by_time else len(fs)

    @staticmethod
    def label(fs):
        return f'{len(fs)} · {fmt_duration(_secs(fs))}'

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), self.palette().window())
        self._hits = []
        frames_of = _frames_of(self.links)
        totals = {k: self.value(fs) for k, fs in frames_of.items()}
        proj = sum(_secs(fs) for (c, _n), fs in frames_of.items() if c == 0)   # project total, seconds
        if not totals:
            return
        W, H = self.width(), self.height()
        top, bottom, left, right = 34, 10, 16, 16
        nodew, gap, strip = 14, 10, 5
        colx = [left + i * (W - left - right - nodew - strip) / 2 for i in range(3)]
        cols = [_order(self.nodes, c, totals) for c in range(3)]
        maxn = max(len(c) for c in cols)
        scale = (H - top - bottom - gap * (maxn - 1)) / max(sum(totals[(0, n)] for n in cols[0]), 1e-9)
        rect = {}
        for c, names in enumerate(cols):
            y = top
            for n in names:
                h = max(totals[(c, n)] * scale, 2.0)
                rect[(c, n)] = QRectF(colx[c], y, nodew, h)
                y += h + gap
        # bands. Filter -> verdict: one band per pair, in the verdict's colour. Verdict -> destination:
        # split by filter, in the filter's colour, arriving grouped by filter, so each destination
        # shows how much of every filter ends up there.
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
            y0s[i] = out_y[bands[i][0]]
            out_y[bands[i][0]] += self.value(bands[i][3]) * scale
        for i in sorted(range(len(bands)), key=lambda i: (order[bands[i][1]], fk(bands[i][2]), order[bands[i][0]])):
            y1s[i] = in_y[bands[i][1]]
            in_y[bands[i][1]] += self.value(bands[i][3]) * scale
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
            col.setAlpha(110 if flt is None else 120)
            p.fillPath(path, col)
            what = f'{a[1]} → {b[1]}' if flt is None else f'{flt}: {a[1]} → {b[1]}'
            of = (f'<br>{100 * _secs(fs) / (_secs(frames_of[(0, flt)]) or 1):.0f}% of the {flt} time'
                  if flt is not None else '')
            self._hits.append((path, self._tip(what, fs, proj) + of))
        # nodes. Destinations: stacked filter blocks, plus a strip in the destination's own colour
        # (the one in the legend) on their right
        p.setPen(Qt.NoPen)
        for k, r in rect.items():
            if k[0] < 2:
                p.setBrush(self.nodes[k])
                p.drawRect(r)
                path = QPainterPath()
                path.addRect(r.adjusted(-3, -3, 3, 3))
                self._hits.append((path, self._tip(k[1], frames_of[k], proj)))
                continue
            by = {}
            for f in frames_of[k]:
                by.setdefault(_filter(f), []).append(f)
            y = r.top()
            for n in sorted(by, key=lambda n: fidx.get(n, len(fidx))):
                h = self.value(by[n]) * scale
                p.setBrush(filter_color(n))
                p.drawRect(QRectF(r.left(), y, r.width(), max(h, 0.5)))
                y += h
            p.setBrush(self.nodes[k])
            p.drawRect(QRectF(r.right() + 1, r.top(), strip, r.height()))
            path = QPainterPath()
            path.addRect(r.adjusted(-3, -3, strip + 4, 3))
            per = ''.join(f'<br>&nbsp;&nbsp;{n}: {self.label(by[n])} '
                          f'({100 * _secs(by[n]) / (_secs(frames_of[k]) or 1):.0f}%)'
                          for n in sorted(by, key=lambda n: fidx.get(n, len(fidx))))
            self._hits.append((path, self._tip(k[1], frames_of[k], proj) + per))
        # filter labels: their nodes are tall, so the text fits beside them on a backing box
        fm = p.fontMetrics()
        ink = self.palette().windowText().color()
        bg = QColor(self.palette().window().color())
        bg.setAlpha(225)
        for n in cols[0]:
            r = rect[(0, n)]
            two = r.height() > fm.height() * 2.2
            text = f'{n}\n{self.label(frames_of[(0, n)])}' if two else n
            area = QRectF(r.right() + 6, r.center().y() - fm.height() * (1 if two else 0.5), 300,
                          fm.height() * (2 if two else 1))
            box = p.boundingRect(area, Qt.AlignLeft | Qt.AlignVCenter, text).adjusted(-3, -1, 3, 1)
            p.setPen(Qt.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(box, 3, 3)
            p.setPen(ink)
            p.drawText(area, Qt.AlignLeft | Qt.AlignVCenter, text)
        p.setPen(QColor(150, 150, 150))
        hf = QFont(self.font())
        hf.setBold(True)
        p.setFont(hf)
        for c, x in enumerate(colx):    # the last header ends at the right edge, never cut off
            if c == 2:
                p.drawText(QRectF(0, 4, W - right, 18), Qt.AlignRight | Qt.AlignVCenter, self.HEADERS[c])
            else:
                p.drawText(QPointF(x, 18), self.HEADERS[c])

    @staticmethod
    def _tip(title, fs, proj):
        return (f'<b>{title}</b><br>{len(fs)} frames · {fmt_duration(_secs(fs))}<br>'
                f'{100 * _secs(fs) / (proj or 1):.0f}% of the project\'s time')

    def mouseMoveEvent(self, ev):
        """Tooltip for the band or node under the mouse, updated as the mouse moves."""
        for path, tip in reversed(self._hits):       # nodes were added last: they win over bands
            if path.contains(ev.position()):
                QToolTip.showText(ev.globalPosition().toPoint(), tip, self)
                return
        QToolTip.hideText()


def _swatch(color, size=12):
    s = QLabel()
    s.setFixedSize(size, size)
    s.setStyleSheet(f'background:{color.name()}; border-radius:2px;')
    return s


def legend(view):
    """Colour key with the numbers: every verdict and destination, and per destination its filters."""
    frames_of = _frames_of(view.links)
    total = _secs([f for (c, _n), fs in frames_of.items() if c == 0 for f in fs]) or 1
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(6, 0, 6, 0)
    g.setHorizontalSpacing(8)
    g.setVerticalSpacing(3)
    row = 0

    def header(text):
        nonlocal row
        lab = QLabel(f'<b>{text}</b>')
        lab.setStyleSheet('color:#aaa; margin-top:8px;')
        g.addWidget(lab, row, 0, 1, 5)
        row += 1

    def line(color, name, fs, share, indent=False):
        nonlocal row
        sw = _swatch(color, 9 if indent else 12)
        g.addWidget(sw, row, 1 if indent else 0, Qt.AlignRight if indent else Qt.AlignLeft)
        lab = QLabel(name)
        if indent:
            lab.setStyleSheet('color:#ccc;')
        g.addWidget(lab, row, 2 if indent else 1, 1, 1 if indent else 2)
        for c, text in enumerate((str(len(fs)), fmt_duration(_secs(fs)), f'{share:.0f}%')):
            v = QLabel(text)
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if indent:
                v.setStyleSheet('color:#ccc;')
            g.addWidget(v, row, 3 + c)
        row += 1

    for c, title in ((1, 'Verdict'), (2, 'Ends up in')):
        header(title)
        for n in _order(view.nodes, c, {k: len(v) for k, v in frames_of.items()}):
            fs = frames_of[(c, n)]
            line(view.nodes[(c, n)], n, fs, 100 * _secs(fs) / total)
            if c == 2:      # what each filter contributes to this destination
                by = {}
                for f in fs:
                    by.setdefault(_filter(f), []).append(f)
                for flt in sorted(by):
                    line(filter_color(flt), flt, by[flt], 100 * _secs(by[flt]) / (_secs(fs) or 1), indent=True)
    note = QLabel('frames · time · share of the time (filters: share of that destination)')
    note.setStyleSheet('color:#888; margin-top:8px;')
    note.setWordWrap(True)
    g.addWidget(note, row, 0, 1, 6)
    g.setRowStretch(row + 1, 1)
    g.setColumnStretch(2, 1)
    return w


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
    note = QLabel(f'Project: {len(frames)} frames ({fmt_duration(_secs(frames))}). <b>{len(kept)}</b> of them '
                  f'(<b>{fmt_duration(_secs(kept))}</b>) stay in the project for stacking once the rejects are '
                  'moved out. Hover over a band for its numbers. Whole project, all groups.')
    note.setWordWrap(True)
    key = QScrollArea()
    key.setWidget(legend(view))
    key.setWidgetResizable(True)
    key.setFrameShape(QFrame.NoFrame)
    key.setMinimumWidth(key.widget().sizeHint().width() + 24)
    body = QWidget()
    hb = QHBoxLayout(body)
    hb.setContentsMargins(0, 0, 0, 0)
    hb.addWidget(view, 1)
    hb.addWidget(key)
    btns = QDialogButtonBox(QDialogButtonBox.Close)
    copy = btns.addButton('Copy image', QDialogButtonBox.ActionRole)
    copy.clicked.connect(lambda: QApplication.clipboard().setPixmap(body.grab()))
    btns.rejected.connect(dlg.reject)
    row = QHBoxLayout()
    row.addWidget(chk)
    row.addStretch(1)
    lay = QVBoxLayout(dlg)
    lay.addLayout(row)
    lay.addWidget(body, 1)
    lay.addWidget(note)
    lay.addWidget(btns)
    dlg.resize(1300, 680)
    dlg.exec()
