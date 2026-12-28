#!/usr/bin/env python3
"""Expected outputs of the renderer extensions (the b70 minja patches), from Jinja2 itself.

    dump_minja_ext.py

The b70 patches to third_party/minja (third_party/VERSIONS lists them) exist because
chat templates use Jinja that minja did not render as Jinja does. Each case
below is a small template exercising one patch; this renders it with Jinja2 configured as
transformers' chat-template renderer is (ImmutableSandboxedEnvironment, trim_blocks,
lstrip_blocks, the tojson filter with ensure_ascii=False) and writes
tests/tokenizer/minja_ext_cases.json, which tests/tokenizer/minja_ext_test.cc renders with
minja and compares. Run in the oracle image:
  docker run --rm -v "$PWD:/ws" -w /ws --entrypoint python3 b70-oracle:latest \
      tools/tokenizer/dump_minja_ext.py
"""
import json
import os

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "tokenizer")

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

ctx = {"n": None, "t": True, "f": False, "one": 1, "s": "text", "e": {}, "l": [],
       "d": {"k": "v", "n": None, "z": 0}, "pairs": [["a", 1], ["b", 2], ["a", 3]],
       "fl": [1.0, 2.5, 1e20, 1e-07, 0.1, 123456789.125, 1e16, 1e15, 0.0001, 0.00001, -0.0, -3.75, 100.0, 5e-324,
              1.7976931348623157e308, 0.30000000000000004, 12345678901234567.0, 0.5],
       "u": {"b": 1, "B": 2, "a": {"z": [1, {"y": "ü\"<", "x": 0.5}], "A": None}, "_": "x"},
       "w": {"p": 3, "q": 1, "r": 2, "P": 1}}

cases = [
    # undefined is not None: `defined` holds for a None value, fails for a missing one.
    ("defined", "{{ n is defined }} {{ d.n is defined }} {{ d.k is defined }} {{ d.missing is defined }} "
                "{{ missing is defined }} {{ d['n'] is not defined }} {{ d.get('missing') is defined }}"),
    # `undefined` is the same test negated (Qwen's templates write `enable_thinking is undefined`).
    ("undefined", "{{ n is undefined }} {{ d.n is undefined }} {{ d.k is undefined }} {{ d.missing is undefined }} "
                  "{{ missing is undefined }} {{ d['n'] is not undefined }} {{ d.get('missing') is undefined }}"),
    # (Printing None itself differs - Jinja writes "None", minja nothing - and is left alone:
    # changing it would move the Qwen3.8 renders.)
    ("defined_none", "{{ n is none }} {{ d.n is none }} {% if d.n is defined %}[{{ d.n is none }}]{% endif %}"
                     "{% set ns = namespace(v=d.missing) %}{{ ns.v is defined }}"),
    # is sameas: True / False / None are singletons.
    ("sameas", "{{ t is sameas true }} {{ f is sameas false }} {{ t is sameas false }} {{ one is sameas true }} "
               "{{ n is sameas none }} {{ s is sameas true }} {{ t is not sameas false }} {{ f is not sameas false }}"),
    ("sameas_if", "{% if t is sameas true %}T{% elif f is sameas false %}F{% else %}-{% endif %}"
                  "{% if f is sameas true %}T{% elif f is sameas false %}F{% endif %}"),
    # str.split() without a separator: whitespace runs, Unicode spaces included, no empty parts.
    ("split", "{{ '  a \t b\n\nc  '.split() | join('|') }}/{{ ''.split() | length }}/"
              "{{ 'x y　z w'.split() | join('|') }}/{{ 'a-b'.split('-') | join('|') }}"),
    # the replace filter, and its precedence over +.
    ("replace", "{{ 'a-b-c' | replace('-', '+') }} {{ 'a-b-c' | replace('-', '+', 1) }} "
                "{{ '[' + 'x\ny' | replace('\n', '\\\\n') + ']' }} {{ 'aaa' | replace('a', 'aa') }}"),
    # dict(): pairs, a mapping, keywords; a repeated key keeps its first position.
    ("dict", "{{ dict(pairs) | tojson }} {{ dict(d) | tojson }} {{ dict(x=1) | tojson }} {{ dict() | tojson }} "
             "{{ dict((d | items | list) + [['w', 9]]) | tojson }}"),
    # attribute getters with an all-digit part index (what `| items` pairs need).
    ("rejectattr_index", "{{ d | items | rejectattr('0', 'equalto', 'n') | list | tojson }} "
                         "{{ d | items | selectattr('0', 'equalto', 'z') | list | tojson }}"),
    ("dict_merge", "{% set m = dict((d | items | list) + (dict(k='w', q=1) | items | rejectattr('0', 'equalto', 'q') | list)) %}"
                   "{{ m | tojson }}"),
    # b70 patch: `in` over a list is plain equality - a falsy item ('' 0 false none) matches itself.
    ("in_falsy", "{{ '' in [''] }} {{ 0 in [0] }} {{ false in [false] }} {{ none in [none] }} {{ '' not in [''] }} "
                 "{{ 1 in [0, 1] }} {{ 'x' in ['', 'y'] }} {{ ('  ' | trim) not in ['', '{}', 'null'] }} "
                 "{{ ('{}' | trim) not in ['', '{}', 'null'] }} {{ 'x' not in ['', '{}', 'null'] }}"),
    # b70 patch: str(float) is Python's repr, and a float printed directly or through tojson alike.
    ("float_str", "{% for x in fl %}{{ x | string }} {% endfor %}| {% for x in fl %}{{ x }} {% endfor %}| "
                  "{{ 'a=' + (2.5 | string) + ',' + (1.0 | string) }}"),
    ("float_tojson", "{{ fl | tojson }}"),
    # b70 patch: dictsort's case_sensitive / by / reverse (Inkling 2's template sorts call arguments with
    # case_sensitive=true; Jinja's default folds case).
    ("dictsort", "{% for k, v in u | dictsort %}{{ k }},{% endfor %}|{% for k, v in u | dictsort(case_sensitive=true) %}"
                 "{{ k }},{% endfor %}|{% for k, v in u | dictsort(reverse=true) %}{{ k }},{% endfor %}|"
                 "{% for k, v in w | dictsort(by='value') %}{{ k }}{% endfor %}|"
                 "{% for k, v in w | dictsort(false, 'value', true) %}{{ k }}{% endfor %}"),
    # b70 patch: tojson's separators and sort_keys (Inkling 2's tool declarations and call arguments).
    ("tojson_sort_separators", "{{ u | tojson(sort_keys=true, separators=(',', ':')) }} {{ u | tojson(separators=(',', ':')) }} "
                               "{{ u | tojson(sort_keys=true) }} {{ 'k\"x' | tojson(sort_keys=true, separators=(',', ':')) }} "
                               "{{ fl[1:3] | tojson(separators=(',', ':')) }} {{ u | tojson }}"),
    # b70 patch: a trailing comma in a dict or list literal.
    ("trailing_comma", "{{ {'a': 1, 'b': [1, 2,],} | tojson }} {{ [3,] | length }}"),
    # b70 patch: the float filter.
    ("float_filter", "{{ 1 | float }} {{ 0.45 | float }} {{ ' 2.5 ' | float }} {{ 'x' | float }} {{ 'x' | float(1.5) }} "
                     "{{ true | float }} {{ (0 | float) == 0.0 }}"),
    # b70 patch: the unique and sort filters (Muse Glimmer 1.5's template lists a request's recipients with
    # `names | unique(case_sensitive=true) | sort(case_sensitive=true)`).
    ("unique_sort", "{{ ['zeta.*', 'Alpha.*', 'f', 'alpha.*', 'zeta.*'] | unique(case_sensitive=true) | "
                    "sort(case_sensitive=true) | join(',') }}|{{ ['b', 'A', 'a', 'b', 'B'] | unique | join(',') }}|"
                    "{{ ['b', 'A', 'a', 'B'] | sort | join(',') }}|{{ [3, 1, 2] | sort(reverse=true) | join(',') }}"),
    # an empty mapping is falsy.
    ("empty_mapping", "{% if e %}T{% else %}F{% endif %}{% if d %}T{% else %}F{% endif %}"
                      "{{ 'yes' if e else 'no' }}{{ (e or 'fallback') }}"),
]

out = []
for name, source in cases:
    expected = env.from_string(source).render(**ctx)
    out.append({"name": name, "template": source, "expected": expected})
    print(f"{name}: {expected!r}")
spec = {"comment": "tools/tokenizer/dump_minja_ext.py: Jinja2 " + jinja2.__version__ +
                   " renders; minja_ext_test.cc renders each template with minja and compares",
        "context": ctx, "cases": out}
open(os.path.join(here, "minja_ext_cases.json"), "w", encoding="utf-8", newline="\n").write(
    json.dumps(spec, ensure_ascii=False, indent=1) + "\n")
