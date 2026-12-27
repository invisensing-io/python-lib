//! Builds the HDF5 plugin of inviCodec, which the wheel ships as
//! `invisensing/hdf5_plugin/` (`include` in pyproject.toml).
//!
//! The plugin is the crate `invicodecs-hdf5` of
//! <https://github.com/invisensing-io/inviCodecs> at [`REVISION`]: fetched
//! with git and built with the compiler and for the target of this crate, so
//! that wheels, `pip install` from the source distribution and `maturin
//! develop` all get it the same way. `INVICODECS_DIR=<folder>` in the
//! environment builds a local copy of that repository instead.
//!
//! It is a library of its own, not a part of `_core`: MATLAB, HDFView and
//! h5dump load it too, and `_core` only loads in Python.
//!
//! Without network, git or a recent enough compiler, the package is built
//! without the plugin: a warning here, `README.txt` in the folder, and the
//! reason and the remedy in the error of `invisensing.File` when it opens a
//! file that needs it. The release workflow refuses such a wheel
//! (`tools/check_wheel.py`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

const REPOSITORY: &str = "https://github.com/invisensing-io/inviCodecs";
/// The commit of inviCodecs the plugin is built from.
const REVISION: &str = "4bf51c6703c33130980881dbd883816ec234b78d";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=INVICODECS_DIR");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo"));
    let folder = out.join("hdf5_plugin");
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder).expect("OUT_DIR is writable");

    let note = match build(&out, &folder) {
        Ok(source) => format!(
            "HDF5 plugin of inviCodec Raw and inviCodec Phase (filter 48213), built from\n{source}\n\n\
             invisensing registers it with h5py. For any other program that uses HDF5 1.10\n\
             or newer (MATLAB, HDFView, h5dump), put this folder in the environment\n\
             variable HDF5_PLUGIN_PATH before starting it.\n"
        ),
        Err(reason) => {
            println!("cargo:warning=invisensing is built WITHOUT the inviCodec HDF5 plugin: {reason}");
            println!("cargo:warning=files recorded with INVICODEC_RAW or INVICODEC_PHASE will not open");
            // Tried again by the next build: this file never exists.
            println!("cargo:rerun-if-changed={}", out.join("no-plugin").display());
            format!("This copy of invisensing was built without the HDF5 plugin of inviCodec:\n{reason}\n")
        }
    };
    fs::write(folder.join("README.txt"), note).expect("OUT_DIR is writable");
}

/// Builds the plugin into `folder`; returns what it was built from.
fn build(out: &Path, folder: &Path) -> Result<String, String> {
    let (sources, name) = match env::var_os("INVICODECS_DIR") {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            for part in ["Cargo.lock", "invicodecs", "invicodecs-hdf5"] {
                println!("cargo:rerun-if-changed={}", dir.join(part).display());
            }
            (dir, format!("{REPOSITORY} (a local copy)"))
        }
        None => (fetch(out)?, format!("{REPOSITORY}\ncommit {REVISION}")),
    };
    let target = env::var("TARGET").expect("set by cargo");
    let build = out.join("plugin-target");
    let mut cargo = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo
        .args(["build", "--release", "--locked", "--package", "invicodecs-hdf5", "--target", &target])
        .arg("--manifest-path")
        .arg(sources.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(&build)
        .env("CARGO_PROFILE_RELEASE_STRIP", "symbols")
        // Set by `cargo clippy` for this crate only.
        .env_remove("RUSTC_WORKSPACE_WRAPPER");
    run(&mut cargo)?;

    let library = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("windows") => "invicodecs_hdf5.dll",
        Ok("macos") => "libinvicodecs_hdf5.dylib",
        _ => "libinvicodecs_hdf5.so",
    };
    let built = build.join(&target).join("release").join(library);
    fs::copy(&built, folder.join(library)).map_err(|e| format!("{}: {e}", built.display()))?;
    Ok(name)
}

/// inviCodecs at [`REVISION`], in `out`.
fn fetch(out: &Path) -> Result<PathBuf, String> {
    let sources = out.join("inviCodecs");
    let _ = fs::remove_dir_all(&sources);
    let git = |args: &[&str]| run(Command::new("git").arg("-C").arg(&sources).args(args));
    run(Command::new("git").args(["init", "--quiet"]).arg(&sources))?;
    git(&["fetch", "--quiet", "--depth", "1", REPOSITORY, REVISION])?;
    git(&["checkout", "--quiet", "--detach", REVISION])?;
    Ok(sources)
}

/// Runs a command; on failure, says which and the first error it wrote.
fn run(command: &mut Command) -> Result<(), String> {
    let name = command.get_program().to_string_lossy().into_owned();
    let output = command.output().map_err(|e| format!("{name}: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    let text = String::from_utf8_lossy(&output.stderr);
    eprintln!("{text}");
    let error = text.lines().map(str::trim).find(|l| l.starts_with("error") || l.starts_with("fatal"));
    Err(format!("{name}: {}", error.unwrap_or("failed")))
}
