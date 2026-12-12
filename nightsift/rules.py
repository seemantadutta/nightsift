"""Your own rules: expressions such as  FWHM > 5.5 || EccentricitySigma > 3  that flag frames.

Text is parsed here into a small tree of functions. Python's eval() is never used, so an expression can
only compare and calculate with the variables below, whatever was typed or pasted.

One condition per line; a frame is flagged if ANY line is true. '#' starts a comment.
Names follow PixInsight's SubframeSelector where both have the same thing, upper / lower case ignored:
  FWHM         the frame's value
  FWHMSigma    how many sigmas it is above (+) or below (-) the median of its group
  FWHMMedian, FWHMMin, FWHMMax   of its group (night + filter + exposure)

A value that could not be measured makes a comparison 'unknown', and unknown never flags a frame."""
import difflib
import math
import re

import numpy as np


class RuleError(ValueError):
    """A mistake in an expression. pos: character index in the line."""
    def __init__(self, msg, pos=0):
        super().__init__(msg)
        self.pos = pos


def _num(v, k=1.0):
    return float(v) * k if v is not None and np.isfinite(v) else math.nan


def _weight(m, med):
    return (m['snr'] / med['snr']) ** 2 * 100 if med.get('snr') and m.get('snr') is not None else math.nan


# name -> (getter(metrics, group medians, night), what it is). Same units as the frame table.
NUMBERS = {
    'FWHM': (lambda m, med: _num(m.get('fwhm')) * _num(m.get('scale')),
             'Star FWHM in arcseconds (needs focal length and pixel size in the FITS header)'),
    'FWHMPx': (lambda m, med: _num(m.get('fwhm')), 'Star FWHM in pixels'),
    'HFR': (lambda m, med: _num(m.get('hfr')), 'Half-flux radius in pixels'),
    'Eccentricity': (lambda m, med: _num(m.get('ecc')), 'Star shape: 0 = round, above 0.55 clearly elongated'),
    'Trail': (lambda m, med: _num(m.get('trail'), 100), 'Guiding failure: % of the star light outside its round shape'),
    'Stars': (lambda m, med: _num(m.get('nstars')), 'Number of stars'),
    'SNR': (lambda m, med: _num(m.get('snr')), 'Signal to noise of a typical bright star'),
    'Weight': (lambda m, med: _num(_weight(m, med)), "% of the group's typical frame weight: (SNR / median SNR)²"),
    'Median': (lambda m, med: _num(m.get('bg')), 'Sky background in ADU'),
    'Altitude': (lambda m, med: _num(m.get('alt')), 'Altitude of the target in degrees (CENTALT header)'),
    'Exposure': (lambda m, med: _num(m.get('exptime')), 'Exposure time in seconds'),
}
TEXTS = {'Filter': 'Filter name, e.g. Filter == "H"', 'Night': 'Date the night started, e.g. Night == "2026-11-27"'}
ALIASES = {'ecc': 'Eccentricity', 'sky': 'Median', 'background': 'Median'}
KINDS = {'Sigma': 'sigmas above (+) or below (-) the group median', 'Median': 'median of the group',
         'Min': 'lowest in the group', 'Max': 'highest in the group'}


def _variables():
    """lower-case name -> (variable, kind or None)"""
    out = {}
    for base in list(NUMBERS) + list(ALIASES):
        v = ALIASES.get(base, base)
        out[base.lower()] = (v, None)
        for k in KINDS:
            out.setdefault((base + k).lower(), (v, k))
    for t in TEXTS:
        out[t.lower()] = (t, None)
    return out


VARIABLES = _variables()
FUNCTIONS = {'abs': (1, 1, abs), 'sqrt': (1, 1, lambda x: math.sqrt(x) if x >= 0 else math.nan),
             'min': (2, 9, min), 'max': (2, 9, max)}


class Group:
    """The frames of one night + filter + exposure, for the Median / Sigma / Min / Max variables."""
    def __init__(self, ms, med, night):
        self.ms, self.med, self.night = ms, med, night
        self._stats = {}

    def stats(self, var):
        if var not in self._stats:
            get = NUMBERS[var][0]
            a = np.array([get(m, self.med) for m in self.ms], dtype=float)
            a = a[np.isfinite(a)]
            if len(a):
                c = float(np.median(a))
                # robust sigma: the bad frames we are looking for must not widen it
                self._stats[var] = dict(Median=c, Sigma=1.4826 * float(np.median(np.abs(a - c))),
                                        Min=float(a.min()), Max=float(a.max()))
            else:
                self._stats[var] = dict.fromkeys(KINDS, math.nan)
        return self._stats[var]

    def value(self, m, var, kind):
        if var == 'Filter':
            return m.get('filter') or '?'
        if var == 'Night':
            return self.night
        if kind in (None, 'Sigma'):
            v = NUMBERS[var][0](m, self.med)
            if kind is None:
                return v
            s = self.stats(var)
            return (v - s['Median']) / s['Sigma'] if s['Sigma'] > 0 else math.nan
        return self.stats(var)[kind]


# -- parser -------------------------------------------------------------------------------------
_TOKEN = re.compile(r'\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_]\w*)|'
                    r'(?P<str>"[^"]*"|\'[^\']*\')|(?P<op>\|\||&&|==|!=|<=|>=|[<>!+\-*/^(),]))')
_WORDS = {'and': '&&', 'or': '||', 'not': '!'}
_CMP = {'<': lambda a, b: a < b, '<=': lambda a, b: a <= b, '>': lambda a, b: a > b, '>=': lambda a, b: a >= b,
        '==': lambda a, b: a == b, '!=': lambda a, b: a != b}
MAX_DEPTH = 50


def _tokens(text):
    out, i = [], 0
    while text[i:].strip():
        m = _TOKEN.match(text, i)
        if not m:
            j = i + len(text[i:]) - len(text[i:].lstrip())
            hint = {'=': 'use == to compare', '&': 'use && for "and"', '|': 'use || for "or"',
                    '%': 'leave out the %: Weight and Trail are already in percent',
                    '"': 'the closing " is missing', "'": "the closing ' is missing"}.get(text[j])
            raise RuleError(hint or f'unexpected "{text[j]}"', j)
        kind = m.lastgroup
        v, pos = m.group(kind), m.start(kind)
        if kind == 'name' and v.lower() in _WORDS:
            kind, v = 'op', _WORDS[v.lower()]
        out.append((kind, v, pos))
        i = m.end()
    out.append(('end', '', len(text)))
    return out


def _arith(op):
    def f(a, b):
        try:
            r = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a / b if op == '/' else a ** b
            return r if isinstance(r, float) else math.nan      # e.g. (-2) ^ 0.5 is complex
        except (ZeroDivisionError, OverflowError):
            return math.nan
    return f


class _Parser:
    """Each method returns (type, function(m, group)); types: 'number', 'text', 'condition'.
    A condition gives True, False or None (unknown)."""
    def __init__(self, text):
        self.t, self.i, self.depth = _tokens(text), 0, 0

    def peek(self, *ops):
        k, v, _ = self.t[self.i]
        return k == 'op' and v in ops

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    def need(self, node, kind, pos, where):
        if node[0] != kind:
            what = {'condition': 'a condition such as FWHM > 5', 'number': 'a number'}[kind]
            raise RuleError(f'{where} needs {what}', pos)
        return node[1]

    def parse(self):
        node = self.either()
        k, v, pos = self.t[self.i]
        if k != 'end':
            raise RuleError(f'unexpected "{v}"' + (': chain comparisons with &&' if v in _CMP else ''), pos)
        return self.need(node, 'condition', 0, 'a rule')

    def either(self):
        return self._logic('||', self.both, True)

    def both(self):
        return self._logic('&&', self.negated, False)

    def _logic(self, op, sub, decisive):
        pos = self.t[self.i][2]
        node = sub()
        if not self.peek(op):
            return node
        parts = [self.need(node, 'condition', pos, op)]
        while self.peek(op):
            self.next()
            pos = self.t[self.i][2]
            parts.append(self.need(sub(), 'condition', pos, op))

        def f(m, g):                     # true || unknown = true, false && unknown = false, else unknown
            vals = [x(m, g) for x in parts]
            return decisive if decisive in vals else None if None in vals else not decisive
        return 'condition', f

    def negated(self):
        if not self.peek('!'):
            return self.compared()
        self.next()
        self._deeper()
        pos = self.t[self.i][2]
        f = self.need(self.negated(), 'condition', pos, '!')
        self.depth -= 1
        return 'condition', lambda m, g: None if (v := f(m, g)) is None else not v

    def compared(self):
        pos = self.t[self.i][2]
        a = self.sum()
        if not self.peek(*_CMP):
            return a
        op, oppos = self.next()[1:]
        pos_b = self.t[self.i][2]
        b = self.sum()
        if 'text' in (a[0], b[0]):
            if a[0] != b[0]:
                raise RuleError('text can only be compared with text, e.g. Filter == "H"', oppos)
            if op not in ('==', '!='):
                raise RuleError('text can only be compared with == or !=', oppos)
            fa, fb, same = a[1], b[1], op == '=='
            return 'condition', lambda m, g: (fa(m, g).strip().lower() == fb(m, g).strip().lower()) == same
        fa, fb, cmp = self.need(a, 'number', pos, op), self.need(b, 'number', pos_b, op), _CMP[op]

        def f(m, g):
            x, y = fa(m, g), fb(m, g)
            return None if math.isnan(x) or math.isnan(y) else cmp(x, y)
        return 'condition', f

    def _binary(self, ops, sub):
        pos = self.t[self.i][2]
        node = sub()
        while self.peek(*ops):
            op = self.next()[1]
            fa = self.need(node, 'number', pos, op)
            pos_b = self.t[self.i][2]
            fb, do = self.need(sub(), 'number', pos_b, op), _arith(op)
            node = 'number', lambda m, g, fa=fa, fb=fb, do=do: do(fa(m, g), fb(m, g))
        return node

    def sum(self):
        return self._binary(('+', '-'), self.product)

    def product(self):
        return self._binary(('*', '/'), self.signed)

    def signed(self):
        if not self.peek('-', '+'):
            return self.power()
        op = self.next()[1]
        self._deeper()
        pos = self.t[self.i][2]
        f = self.need(self.signed(), 'number', pos, op)
        self.depth -= 1
        return 'number', (lambda m, g: -f(m, g)) if op == '-' else f

    def power(self):
        pos = self.t[self.i][2]
        a = self.atom()
        if not self.peek('^'):
            return a
        self.next()
        self._deeper()
        pos_b = self.t[self.i][2]
        fa, fb, do = self.need(a, 'number', pos, '^'), self.need(self.signed(), 'number', pos_b, '^'), _arith('^')
        self.depth -= 1
        return 'number', lambda m, g: do(fa(m, g), fb(m, g))

    def _deeper(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise RuleError('too many nested brackets', self.t[self.i][2])

    def atom(self):
        kind, v, pos = self.next()
        if kind == 'num':
            x = float(v)
            return 'number', lambda m, g: x
        if kind == 'str':
            s = v[1:-1]
            return 'text', lambda m, g: s
        if kind == 'op' and v == '(':
            self._deeper()
            node = self.either()
            self._close()
            self.depth -= 1
            return node
        if kind == 'name' and self.peek('('):
            return self._call(v, pos)
        if kind == 'name':
            if v.lower() not in VARIABLES:
                near = difflib.get_close_matches(v.lower(), VARIABLES, 1, 0.6)
                name = _spelled(*VARIABLES[near[0]]) if near else ''
                raise RuleError(f'unknown name "{v}"' + (f', did you mean {name}?' if name else ''), pos)
            var, stat = VARIABLES[v.lower()]
            return 'text' if var in TEXTS else 'number', lambda m, g: g.value(m, var, stat)
        self.i -= 1
        raise RuleError('something is missing at the end' if kind == 'end' else f'unexpected "{v}"', pos)

    def _close(self):
        if not self.peek(')'):
            raise RuleError('a closing ) is missing', self.t[self.i][2])
        self.next()

    def _call(self, name, pos):
        if name.lower() not in FUNCTIONS:
            raise RuleError(f'unknown function "{name}" (there are: {", ".join(FUNCTIONS)})', pos)
        lo, hi, fn = FUNCTIONS[name.lower()]
        self.next()
        self._deeper()
        args = []
        while True:
            p = self.t[self.i][2]
            args.append(self.need(self.sum(), 'number', p, name))
            if not self.peek(','):
                break
            self.next()
        self._close()
        self.depth -= 1
        if not lo <= len(args) <= hi:
            raise RuleError(f'{name} takes {lo if lo == hi else f"{lo} or more"} value(s)', pos)

        def f(m, g):
            vals = [a(m, g) for a in args]
            return math.nan if any(math.isnan(x) for x in vals) else fn(*vals)
        return 'number', f


def _spelled(var, kind):
    return var + (kind or '')


# -- rule sets ----------------------------------------------------------------------------------
def compile_lines(text):
    """[(line number, text, function or None, RuleError or None)] for every line with an expression."""
    out = []
    for i, line in enumerate((text or '').splitlines(), 1):
        src = line.split('#', 1)[0].strip()
        if src:
            try:
                out.append((i, src, _Parser(src).parse(), None))
            except RuleError as e:
                out.append((i, src, None, e))
    return out


class RuleSet:
    """The rules of a project. spec: {'reject': text, 'suspect': text, 'builtin': bool}; lines with a
    mistake are left out and listed in .errors as (box, line number, line, RuleError)."""
    def __init__(self, spec=None):
        spec = spec if isinstance(spec, dict) else {}
        self.builtin = bool(spec.get('builtin', True))
        self.lines = {t: compile_lines(str(spec.get(t) or '')) for t in ('reject', 'suspect')}
        self.errors = [(t, n, src, e) for t, ls in self.lines.items() for n, src, _f, e in ls if e]
        self.count = sum(f is not None for ls in self.lines.values() for _n, _s, f, _e in ls)

    def matches(self, m, group, tier):
        return [src for _n, src, f, _e in self.lines[tier] if f is not None and f(m, group) is True]

    def apply(self, m, group, tier, reasons):
        """Combine the verdict of the built-in checks with these rules: the worse one counts."""
        if not self.builtin and reasons != ['no stars']:     # a frame without stars is never usable
            tier, reasons = 'ok', []
        for t in ('reject', 'suspect'):
            if tier == 'reject' and t == 'suspect':
                break
            hit = [f'rule: {s}' for s in self.matches(m, group, t)]
            if hit:
                return t, reasons + hit if tier == t else hit + reasons
        return tier, reasons
