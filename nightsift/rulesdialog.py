"""Editor for the user's own rules (see rules.py): two boxes, a list of variables with the values they
have in this project, and a live count of what the rules would flag. Works on measurements already in
memory: no disk I/O."""
import json
from html import escape

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
                               QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .rules import KINDS, NUMBERS, TEXTS, Group, RuleSet
from .scoring import evaluate, group_key, night_of

PRESETS_KEY = 'expression_presets'
HELP = ('One condition per line; any line that is true flags the frame. Combine with <b>&amp;&amp;</b> (and), '
        '<b>||</b> (or), <b>!</b> (not) and brackets; calculate with + − * / ^, abs, min, max, sqrt. '
        'Start a comment with #.<br>Add <b>Sigma</b>, <b>Median</b>, <b>Min</b> or <b>Max</b> to a number to '
        'compare with the same night + filter + exposure: <b>FWHMSigma &gt; 3</b> means more than 3 sigmas '
        'above the group median. These rules say which frames are <i>bad</i>; a PixInsight approval '
        'expression says which are good, so put it in <b>!( … )</b>.')


def load_presets(settings):
    try:
        p = json.loads(settings.value(PRESETS_KEY) or '{}')
        return p if isinstance(p, dict) else {}
    except (TypeError, ValueError):
        return {}


def _fmt(v):
    return '-' if not np.isfinite(v) else f'{v:.0f}' if abs(v) >= 100 else f'{v:.2f}'.rstrip('0').rstrip('.')


class _Box(QPlainTextEdit):
    def __init__(self, placeholder):
        super().__init__()
        self.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.setPlaceholderText(placeholder)
        self.setTabChangesFocus(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)

    def sizeHint(self):
        return QSize(520, 110)


class RulesDialog(QDialog):
    def __init__(self, parent, store, frames, strictness, settings):
        super().__init__(parent)
        self.setWindowTitle('Expressions: flag frames with your own rules')
        self.store, self.frames, self.strictness, self.settings = store, frames, strictness, settings
        self.ms = [f['metrics'] for f in frames]
        self.groups = {}
        for m in self.ms:
            self.groups.setdefault(group_key(m), []).append(m)
        self.stats = evaluate(self.ms, strictness)[1]
        self._now = self._tally(RuleSet(store.config.get('rules')))
        self.presets = load_presets(settings)

        self.box = {'reject': _Box('e.g.  FWHM > 5.5 || Trail > 2'),
                    'suspect': _Box('e.g.  EccentricitySigma > 3 && Filter == "H"')}
        self.last_box = self.box['reject']
        self.chk_builtin = QCheckBox("Also use NightSift's own checks (weight, FWHM, HFR, eccentricity, trail)")
        self.chk_builtin.setToolTip('On: your rules can only flag more frames. Off: only your rules decide, and the '
                                    'strictness slider has no effect. Frames without any stars are always rejected.')
        self.cmb = QComboBox()
        self.cmb.setMinimumWidth(180)
        self.btn_save, self.btn_del = QPushButton('Save as preset…'), QPushButton('Delete preset')
        self.btn_save.setToolTip('Keep these expressions under a name, to use them in other projects')
        self.cmb.activated.connect(self._preset_chosen)
        self.btn_save.clicked.connect(self._save_preset)
        self.btn_del.clicked.connect(self._delete_preset)

        self.lbl = QLabel()
        self.lbl.setTextFormat(Qt.RichText)
        self.lbl.setWordWrap(True)
        self.lbl.setAlignment(Qt.AlignTop)
        self.lbl.setContentsMargins(6, 4, 6, 4)
        results = QScrollArea()
        results.setWidget(self.lbl)
        results.setWidgetResizable(True)
        hlp = QLabel(HELP)
        hlp.setWordWrap(True)

        self.btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.btns.accepted.connect(self.accept)
        self.btns.rejected.connect(self.reject)

        left = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel('Preset'))
        row.addWidget(self.cmb, 1)
        row.addWidget(self.btn_save)
        row.addWidget(self.btn_del)
        left.addLayout(row)
        left.addWidget(QLabel('<b>Reject if</b>'))
        left.addWidget(self.box['reject'])
        left.addWidget(QLabel('<b>Suspect if</b>'))
        left.addWidget(self.box['suspect'])
        left.addWidget(self.chk_builtin)
        left.addWidget(results, 1)
        right = QVBoxLayout()
        right.addWidget(QLabel('<b>Variables</b> (double-click to insert; values are from this project)'))
        right.addWidget(self._variables(), 1)
        right.addWidget(hlp)
        body = QHBoxLayout()
        body.addLayout(left, 5)
        body.addLayout(right, 6)
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addWidget(self.btns)
        self.resize(1180, 640)

        self.timer = QTimer(self, interval=200, singleShot=True, timeout=self._check)
        self._set_spec(store.config.get('rules') or {})
        self._fill_presets()
        for b in self.box.values():
            b.textChanged.connect(self._edited)
            b.installEventFilter(self)
        self.chk_builtin.toggled.connect(self._edited)
        self._check()

    def eventFilter(self, obj, ev):
        if ev.type() == ev.Type.FocusIn and obj in self.box.values():
            self.last_box = obj          # double-clicked variables go where the cursor was last
        return super().eventFilter(obj, ev)

    # -- variables ----------------------------------------------------------------------------
    def _variables(self):
        rows = []
        for name, (get, what) in NUMBERS.items():
            a = np.array([get(m, self.stats[g]) for g, ms in self.groups.items() for m in ms], dtype=float)
            a = a[np.isfinite(a)]
            rows.append([name] + ([_fmt(v) for v in (a.min(), np.median(a), a.max())] if len(a) else ['-'] * 3) + [what])
        for name, what in TEXTS.items():
            vals = sorted({(m.get('filter') or '?') if name == 'Filter' else night_of(m) for m in self.ms})
            rows.append([name, '', ', '.join(vals[:6]) + (' …' if len(vals) > 6 else '') if name == 'Filter' else
                         f'{len(vals)} night(s)', '', what])
        t = QTableWidget(len(rows), 5)
        t.setHorizontalHeaderLabels(['Name', 'Lowest', 'Median', 'Highest', 'Meaning'])
        t.verticalHeader().hide()
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                it = QTableWidgetItem(v)
                it.setToolTip(row[4] + (f'\nAlso: {", ".join(f"{row[0]}{k} ({d})" for k, d in KINDS.items())}'
                                        if row[0] in NUMBERS else ''))
                if 1 <= c <= 3:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        t.cellDoubleClicked.connect(lambda r, _c: self._insert(rows[r][0]))
        return t

    def _insert(self, name):
        self.last_box.insertPlainText(name + ' ')
        self.last_box.setFocus()

    # -- rules --------------------------------------------------------------------------------
    def spec(self):
        return dict(reject=self.box['reject'].toPlainText().strip(), suspect=self.box['suspect'].toPlainText().strip(),
                    builtin=self.chk_builtin.isChecked())

    def _set_spec(self, spec):
        for t, b in self.box.items():
            b.setPlainText(str(spec.get(t) or ''))
        self.chk_builtin.setChecked(bool(spec.get('builtin', True)))

    def _tally(self, rules):
        """(rejected, suspect) frames with these rules, the user's own choices included, as in the status bar."""
        res, _ = evaluate(self.ms, self.strictness, rules)
        rej = sus = 0
        for f in self.frames:
            tier = res[f['name']][0]
            r = self.store.is_rejected(dict(name=f['name'], tier=tier))
            rej += r
            sus += tier == 'suspect' and not r
        return rej, sus

    def _edited(self, *_):
        self.btns.button(QDialogButtonBox.Ok).setEnabled(False)      # until checked
        self.timer.start()

    def _check(self):
        self.timer.stop()
        rules = RuleSet(self.spec())
        groups = [Group(ms, self.stats[g], night_of(ms[0])) for g, ms in self.groups.items()]
        out = []
        for t, title in (('reject', 'Reject'), ('suspect', 'Suspect')):
            for n, src, f, err in rules.lines[t]:
                if err:
                    at = f'{escape(src[:err.pos])}<span style="background:#8c2828">' \
                         f'{escape(src[err.pos:err.pos + 1]) or "&nbsp;"}</span>{escape(src[err.pos + 1:])}'
                    out.append(f'<p style="color:#ff9a8c">✗ {title}, line {n}: {escape(str(err))}<br>'
                               f'<code>{at}</code></p>')
                else:
                    vals = [f(m, g) for g in groups for m in g.ms]
                    k, unknown = sum(v is True for v in vals), sum(v is None for v in vals)
                    out.append(f'<p>✓ {title}, line {n}: matches <b>{k}</b> of {len(vals)} frames'
                               + (f' <span style="color:#e0b040">({unknown} have no value for it and are not '
                                  'flagged)</span>' if unknown else '') + '</p>')
        if rules.errors:
            out.insert(0, '<p><b>Fix the line(s) marked ✗ to use these expressions.</b></p>')
        else:
            rej, sus = self._tally(rules)
            out.insert(0, f'<p><b>With these settings: {rej} reject, {sus} suspect</b> of {len(self.frames)} frames '
                          f'(now: {self._now[0]} reject, {self._now[1]} suspect). Frames you rejected or kept by '
                          'hand stay as you set them.</p>')
            if not rules.builtin and not rules.count:
                out.append('<p style="color:#e0b040">No checks are active: only frames without stars are flagged.</p>')
        self.lbl.setText(''.join(out))
        self.btns.button(QDialogButtonBox.Ok).setEnabled(not rules.errors)

    def accept(self):
        self._check()          # Enter right after typing: never accept unchecked text
        if self.btns.button(QDialogButtonBox.Ok).isEnabled():
            super().accept()

    # -- presets ------------------------------------------------------------------------------
    def _fill_presets(self, current=None):
        self.cmb.clear()
        self.cmb.addItem('(choose a preset)' if self.presets else '(none saved yet)')
        self.cmb.addItems(sorted(self.presets, key=str.lower))
        self.cmb.setCurrentIndex(max(self.cmb.findText(current), 0) if current else 0)
        self.btn_del.setEnabled(self.cmb.currentIndex() > 0)

    def _preset_chosen(self, i):
        self.btn_del.setEnabled(i > 0)
        if i > 0:
            self._set_spec(self.presets[self.cmb.currentText()])

    def _save_preset(self):
        cur = self.cmb.currentText() if self.cmb.currentIndex() > 0 else ''
        name, ok = QInputDialog.getText(self, 'Save as preset', 'Name:', text=cur)
        name = name.strip()
        if not ok or not name:
            return
        if name in self.presets and QMessageBox.question(
                self, 'Save as preset', f'Replace the preset "{name}"?') != QMessageBox.Yes:
            return
        self.presets[name] = self.spec()
        self._store_presets(name)

    def _delete_preset(self):
        name = self.cmb.currentText()
        if self.cmb.currentIndex() > 0 and QMessageBox.question(
                self, 'Delete preset', f'Delete the preset "{name}"?\nProjects that use it keep their expressions.') \
                == QMessageBox.Yes:
            del self.presets[name]
            self._store_presets()

    def _store_presets(self, current=None):
        self.settings.setValue(PRESETS_KEY, json.dumps(self.presets))
        self._fill_presets(current)
