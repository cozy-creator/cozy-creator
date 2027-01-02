p = 'crates/models/minimax-h3/src/lib.rs'
s = open(p).read()
old = '        bind_cuda_plan(&g, plan).expect("H3 DiT block (Sol'
assert s.count(old) == 1
open(p, 'w').write(s.replace(old, '        println!("FINGERPRINT {:?}", g.compute_fingerprint());\n        println!("PLAN {plan:?}");\n' + old))
