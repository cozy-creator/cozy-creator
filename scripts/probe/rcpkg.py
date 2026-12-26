# The RC's installer under the same kill test: its files lie beside the kernels.
p='crates/engine/src/machine/local_sidecars.rs'; s=open(p).read(); new=open(__import__('sys').argv[1]).read()
a=new.index("    /// Killed before each change it makes to the disk"); b=new.index("    /// Every version here uses the package",a); t=new[a:b]
t=t.replace('put_flat(&dirs, "a", &CUDA_FILES)','continue').replace('["none", "earlier", "flat"]','["none", "earlier"]')
i=t.index('                let package = cuda_runtime('); j=t.index('                let says =',i); t=t[:i]+'                let _ = pins;\n                let package = dirs.lib_dir.clone();\n'+t[j:]
i=t.index('                assert!(says =='); j=t.index('                if done {',i)
t=t[:i]+'''                if says != ["a"; 6] && says != ["b"; 6] { println!("FAULT {at}: {says:?}"); faults += 1; }
'''+t[j:]
t=t.replace('        let changes = [','        let mut faults = 0;\n        let changes = [').replace('''                    break;
                }
            }
        }
    }
''','''                    break;
                }
            }
        }
        assert_eq!(faults, 0);
    }
''',1)
h='''    const RUNTIME_URL: &str = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-1234/cuda-runtime-1234.tar.gz";
    const CUDA_FILES: [&str; 6] = ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcudnn.so.9", "libcudnn_engines_tensor_ir.so.9", "libcudnn_ops.so.9"];
    fn version(home: &Path, name: &str) -> SidecarDirs {
        let own = home.join(name);
        fs::create_dir_all(&own).unwrap();
        SidecarDirs { bin_dir: own.clone(), lib_dir: own, extra_bin_dirs: vec![], extra_lib_dirs: vec![] }
    }
    fn start_with(dirs: &SidecarDirs, says: &str, force: bool, transport: &MockTransport) -> KernelPinsReport {
        let target = "x86_64-unknown-linux-gnu";
        let files = CUDA_FILES.map(|name| (name, says.as_bytes()));
        let bundle = make_zip(&files);
        let pins = runtime_pins(target, RUNTIME_URL, sha256_bytes(&bundle));
        transport.set_blob(RUNTIME_URL, bundle);
        let staging = dirs.lib_dir.with_file_name("staging");
        provision_cuda_runtime(target, &GpuBackend::Cuda(vec![]), &pins, force, None, false, dirs, &staging, transport, |_, _| Ok(())).unwrap();
        pins
    }

    /// A new version of Cozy with the same package.
    #[test]
    fn a_second_version_downloads_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        start_with(&version(tmp.path(), "v1"), "a", false, &MockTransport::new());
        let quiet = MockTransport::new();
        start_with(&version(tmp.path(), "v2"), "a", false, &quiet);
        assert!(quiet.downloads().is_empty(), "{:?}", quiet.downloads());
    }

'''
k=s.index('    /// The process is killed with half of the bundle here.'); s=s[:k]+h+t+s[k:]
s=s.replace('SimpleFileOptions::default())','SimpleFileOptions::default().last_modified_time(zip::DateTime::default()))',1)
open(p,'w').write(s)
