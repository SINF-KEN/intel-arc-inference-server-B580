"""Tokenise text files into a 2048-id prompt for probe_w4a8 --capture[-down].

usage: python mk_ids.py '<snapshot glob>' <out.ids> <text file>...
The snapshot's own tokenizer.json is used; the first 2048 ids are written.
"""
import sys, glob
from tokenizers import Tokenizer
snap = glob.glob(sys.argv[1])[0]
tok = Tokenizer.from_file(snap + "/tokenizer.json")
# A tokenizer.json may carry truncation / padding (a quantised repo has shipped truncation at 2048 ids);
# the engine never applies them (src/tokenizer/rs/src/lib.rs), so neither does this tool.
tok.no_truncation()
tok.no_padding()
text = "".join(open(p).read() for p in sys.argv[3:])
ids = tok.encode(text, add_special_tokens=False).ids
assert len(ids) >= 2048, len(ids)
open(sys.argv[2], "w").write(" ".join(map(str, ids[:2048])) + "\n")
print(len(ids), "tokens; wrote first 2048")
