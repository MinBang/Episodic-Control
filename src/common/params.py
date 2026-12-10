"""Experiment parameters with descriptions.

Every config (algorithm, environment, trainer, display) is a dataclass whose
fields are declared with :func:`param`. The metadata (description, where the
default comes from, allowed values) is used to build the GUI parameter page and
the command line arguments, so a new algorithm only has to declare its config.
"""
import argparse
import dataclasses
import math
from dataclasses import MISSING

# Where a default value comes from. Shown next to the value in the GUI.
PAPER = 'paper'        # stated in the algorithm's paper (MFEC: Blundell et al. 2016, NEC: Pritzel et al. 2017)
ORIGINAL = 'original'  # not in the paper; value of the original code (DQN conventions)
REIMPL = 'reimpl'      # tuned but not published by the paper; value of later reimplementations
OPTION = 'option'      # run option, does not change the algorithm

SOURCE_LABELS = {
    'ko': {PAPER: '논문', ORIGINAL: '기존 코드', REIMPL: '재현 연구', OPTION: '옵션'},
    'en': {PAPER: 'paper', ORIGINAL: 'original code', REIMPL: 'reimplementation', OPTION: 'option'},
}


def param(default, *, ko, en, name_ko=None, name_en=None, source=OPTION, choices=None, minimum=None, maximum=None,
          widget=None, special=None, continue_ok=False, per_run=False):
    """Declare a config field.

    ko / en      short description shown in the GUI and in ``--help``
    name_ko / name_en   short name shown in the GUI, e.g. '이웃 수 k' -> "이웃 수 k (knn)"
    special      values with a meaning of their own, {value: (ko, en)}, e.g. {-1: ('게임별 자동',
                 'per game')}; the GUI offers them by name in a drop-down (plus "enter a number")
    source       PAPER, ORIGINAL or OPTION
    choices      allowed values (shown as a drop-down)
    minimum / maximum   inclusive bounds for numbers
    widget       GUI hint for str fields: 'file' or 'dir' adds a browse button
    continue_ok  may differ from the trained run's value when a run is continued
                 (e.g. the number of epochs); every other field must stay the same
    per_run      belongs to one start of a run, not to the settings (e.g. the
                 checkpoint to continue): not on the parameter page, never saved
                 with a game's settings, not compared when continuing
    """
    return dataclasses.field(default=default, metadata={
        'desc_ko': ko, 'desc_en': en, 'name_ko': name_ko, 'name_en': name_en, 'source': source, 'choices': choices,
        'min': minimum, 'max': maximum, 'widget': widget, 'special': special, 'continue_ok': continue_ok,
        'per_run': per_run})


def fields_of(config_cls):
    return [f for f in dataclasses.fields(config_cls) if f.init]


def setting_fields(config_cls):
    """Fields that are settings (shown on the parameter page, saved per game)."""
    return [f for f in fields_of(config_cls) if not f.metadata.get('per_run')]


def same_value(a, b):
    """Equal, with a tolerance for floats (0.1 typed vs 0.1 read from JSON)."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return a == b


def field_type(f):
    """bool / int / float / str of a field (annotations may be strings)."""
    t = f.type
    if isinstance(t, str):
        t = {'bool': bool, 'int': int, 'float': float, 'str': str}.get(t, str)
    return t


def default_of(f):
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:
        return f.default_factory()
    raise ValueError('field %s has no default' % f.name)


def description(f, lang='ko'):
    return f.metadata.get('desc_' + lang) or f.metadata.get('desc_en', '')


def short_name(f, lang='ko'):
    """The field's name in words ('이웃 수 k'), or its variable name."""
    return f.metadata.get('name_' + lang) or f.metadata.get('name_en') or f.name


def display_name(f, lang='ko'):
    """'이웃 수 k (knn)': readable name with the variable name (used on the command line)."""
    name = short_name(f, lang)
    return f.name if name == f.name else '%s (%s)' % (name, f.name)


def value_label(f, value, lang='ko'):
    """A special value by its name ('게임별 자동' for -1), else None."""
    special = f.metadata.get('special') or {}
    for v, labels in special.items():
        if same_value(v, value):
            return labels[0] if lang == 'ko' else labels[1]
    return None


def parse_value(f, value):
    """Convert ``value`` (str from a text box / command line, or already typed)
    to the field's type and check its bounds. Raises ValueError."""
    t = field_type(f)
    if t is bool:
        if isinstance(value, bool):
            out = value
        else:
            text = str(value).strip().lower()
            if text in ('true', 't', 'yes', 'y', '1', 'on'):
                out = True
            elif text in ('false', 'f', 'no', 'n', '0', 'off'):
                out = False
            else:
                raise ValueError('%s: expected true/false, got %r' % (f.name, value))
    elif t is int:
        if isinstance(value, str):
            value = value.strip().replace('_', '').replace(',', '')
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            raise ValueError('%s: expected an integer, got %r' % (f.name, value))
        if as_float != int(as_float):
            raise ValueError('%s: expected an integer, got %r' % (f.name, value))
        out = int(as_float)
    elif t is float:
        try:
            out = float(value)
        except (TypeError, ValueError):
            raise ValueError('%s: expected a number, got %r' % (f.name, value))
    else:
        out = '' if value is None else str(value)

    meta = f.metadata
    if meta.get('choices') is not None and out not in meta['choices']:
        raise ValueError('%s: must be one of %s, got %r' % (f.name, meta['choices'], out))
    if meta.get('min') is not None and out < meta['min']:
        raise ValueError('%s: must be >= %s, got %r' % (f.name, meta['min'], out))
    if meta.get('max') is not None and out > meta['max']:
        raise ValueError('%s: must be <= %s, got %r' % (f.name, meta['max'], out))
    return out


def from_dict(config_cls, values):
    """Build a config from a {name: value} dict. Missing names get defaults,
    unknown names raise ValueError."""
    values = dict(values or {})
    known = {f.name: f for f in fields_of(config_cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError('unknown parameter(s) for %s: %s' % (config_cls.__name__, sorted(unknown)))
    kwargs = {name: parse_value(f, values[name]) for name, f in known.items() if name in values}
    return config_cls(**kwargs)


def to_dict(config):
    return dataclasses.asdict(config)


def validate(config):
    """Check every field's type and bounds, and the config's own ``check()``
    (rules between fields) if it has one; returns the config."""
    for f in fields_of(type(config)):
        parse_value(f, getattr(config, f.name))
    check = getattr(config, 'check', None)
    if callable(check):
        check()
    return config


# ---------------------------------------------------------------- command line
def cli_name(f):
    return '--' + f.name.replace('_', '-')


def add_arguments(parser, config_cls, title=None, lang='en'):
    """Add one ``--name`` option per field. Values stay None unless given,
    see :func:`config_from_args`."""
    group = parser.add_argument_group(title or config_cls.__name__)
    for f in fields_of(config_cls):
        meta = f.metadata
        help_text = ('%s [%s, default: %s]' % (description(f, lang), meta.get('source', OPTION), default_of(f))
                     ).replace('%', '%%')   # argparse formats help texts with %
        kwargs = dict(dest=f.name, default=None, help=help_text)
        if meta.get('choices') is not None:
            kwargs['choices'] = meta['choices']
        if field_type(f) is bool:
            kwargs['metavar'] = 'true|false'
        group.add_argument(cli_name(f), **kwargs)
    return group


def given_args(config_cls, args):
    """{field: value} of the options of ``config_cls`` given on the command line."""
    return {f.name: getattr(args, f.name) for f in fields_of(config_cls)
            if getattr(args, f.name, None) is not None}


def config_from_args(config_cls, args, base=None):
    """Config from defaults <- ``base`` ({field: value}) <- command line options."""
    values = dict(base or {})
    values.update(given_args(config_cls, args))
    try:
        return from_dict(config_cls, values)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
