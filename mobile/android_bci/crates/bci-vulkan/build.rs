//! Compile the workspace GLSL sources into Cargo's target-specific OUT_DIR.
use std::{env, fs, path::PathBuf, process::Command};

// Index bits are FORCE_VIRTUAL_SUBGROUP_16, PORTABLE_SHARED and BCI_FP16_RTE
// from least to most significant. See shaders/SHADER_CONTRACT.md.
const VARIANTS: [&str; 8] = [
    "normal",
    "forced",
    "portable",
    "portable16",
    "rte_normal",
    "rte_forced",
    "rte_portable",
    "rte_portable16",
];

fn main() {
    let shaders = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders")
        .canonicalize()
        .expect("workspace GLSL sources");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // The Homebrew layer JSON names the dylib by basename. Cargo adds
    // build-local search directories to the test loader's fallback path.
    // Keep the manifest and process-wide environment untouched.
    #[cfg(target_os = "macos")]
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let name = "libVkLayer_khronos_validation.dylib";
        let library = PathBuf::from("/opt/homebrew/lib").join(name);
        let link = out.join(name);
        if library.is_file() {
            if !link.exists() {
                std::os::unix::fs::symlink(library, link).unwrap();
            }
            println!("cargo:rustc-link-search=native={}", out.display());
        }
    }
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=PATH");
    let compiler = env::var_os("GLSLC")
        .map(PathBuf::from)
        .or_else(|| {
            env::split_paths(&env::var_os("PATH")?)
                .map(|p| p.join("glslc"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| PathBuf::from("/opt/homebrew/bin/glslc"));
    println!("cargo:rerun-if-changed={}", compiler.display());
    println!("cargo:rustc-env=BCI_TEST_GLSLC={}", compiler.display());
    let glslc = || {
        let mut cmd = Command::new(&compiler);
        cmd.args([
            "--target-env=vulkan1.3",
            "--target-spv=spv1.5",
            "-std=460",
            "-Werror",
        ]);
        cmd
    };
    let probe = out.join("probe_coop.comp");
    fs::write(&probe, "#version 460\n#extension GL_KHR_cooperative_matrix : require\nlayout(local_size_x=1) in;\nvoid main() {}\n").unwrap();
    let check = glslc()
        .arg(probe)
        .arg("-o")
        .arg(out.join("probe_coop.spv"))
        .output()
        .expect("run glslc");
    if !check.status.success() {
        let diagnostic = String::from_utf8_lossy(&check.stderr);
        assert!(
            diagnostic.contains("extension not supported")
                && diagnostic.contains("GL_KHR_cooperative_matrix"),
            "glslc probe failed: {diagnostic}"
        );
        println!("cargo:warning=glslc does not support optional cooperative matrices");
    }
    let mut sources = fs::read_dir(&shaders)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect::<Vec<_>>();
    sources.sort();
    let mut generated = String::from("static SHADERS: &[(&str, [&[u8]; 8])] = &[\n");
    let mut entries = Vec::new();
    for source in &sources {
        if source.extension().and_then(|s| s.to_str()) != Some("glsl") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", source.display());
        let name = source.file_stem().unwrap().to_str().unwrap();
        if name.starts_with("common_") || (name == "coopmat" && !check.status.success()) {
            continue;
        }
        entries.push((name, source, None));
        // StorageBuffer16BitAccess is a module capability, even when the
        // corresponding specialization is dead. Keep it out of the default.
        if name == "gemv_gemm" {
            entries.push(("gemv_gemm_half_in", source, Some("-DBCI_FP16_INPUT=1")));
            entries.push(("gemv_gemm_half_out", source, Some("-DBCI_FP16_OUTPUT=1")));
        }
    }
    for (name, source, activation) in entries {
        generated.push_str(&format!("({name:?}, [\n"));
        for (index, variant) in VARIANTS.iter().enumerate() {
            let mut cmd = glslc();
            cmd.arg("-fshader-stage=compute");
            cmd.args(activation);
            for (bit, flag) in [
                "-DFORCE_VIRTUAL_SUBGROUP_16=1",
                "-DPORTABLE_SHARED=1",
                "-DBCI_FP16_RTE=1",
            ]
            .iter()
            .enumerate()
            {
                if index & (1 << bit) != 0 {
                    cmd.arg(flag);
                }
            }
            let file = format!("{name}_{variant}.spv");
            let status = cmd
                .arg("-I")
                .arg(&shaders)
                .arg(source)
                .arg("-o")
                .arg(out.join(&file))
                .status()
                .expect("compile embedded shader");
            assert!(status.success(), "glslc failed for {file}");
            generated.push_str(&format!("include_bytes!({file:?}),\n"));
        }
        generated.push_str("]),\n");
    }
    generated.push_str("];\n");
    fs::write(out.join("shaders.rs"), generated).unwrap();
}
