"""same.py exported_dir ours.safetensors: does the importer make what ours.py makes, and which config does it write"""
import glob, sys, torch
from safetensors.torch import load_file
a = {}
for f in glob.glob(sys.argv[1] + "/**/*.safetensors", recursive=True): a.update(load_file(f))
b = load_file(sys.argv[2]); print("IMPORT", len(a), "tensors of", len(b), sorted(set(b) ^ set(a))[:8])
bad = [k for k in b if k in a and not (a[k].shape == b[k].shape and torch.equal(a[k].float(), b[k].float()))]
print("IMPORT different:", len(bad), bad[:5])
for f in glob.glob(sys.argv[1] + "/**/*.json", recursive=True): print("IMPORT", f, open(f).read()[:700].replace("\n", " "))
