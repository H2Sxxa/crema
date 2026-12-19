//! Copies `resources/` into `target/generated-resources/` for `mocha pack`.
//! Only the files below have `${version}` expanded; everything else is copied
//! byte-for-byte.

use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

const VERSION_PLACEHOLDER: &str = "${version}";
const VERSIONED_FILES: &[&str] = &[
    "fabric.mod.json",
    "META-INF/mods.toml",
    "META-INF/neoforge.mods.toml",
    "META-INF/MANIFEST.MF",
    "assets/crema/lang/en_us.json",
    "assets/crema/lang/zh_cn.json",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let version = env::var("CARGO_PKG_VERSION")?;

    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");
    println!("cargo:rerun-if-changed=resources");
    println!("cargo::rustc-check-cfg=cfg(mocha_runtime)");

    let source = manifest_dir.join("resources");
    let output = manifest_dir.join("target/generated-resources");

    if output.exists() {
        fs::remove_dir_all(&output)?;
    }

    copy_dir(&source, &output, &source, &version)?;
    Ok(())
}

fn copy_dir(source: &Path, output: &Path, root: &Path, version: &str) -> io::Result<()> {
    fs::create_dir_all(output)?;

    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let path = entry.path();
        let target = output.join(entry.file_name());

        if path.is_dir() {
            copy_dir(&path, &target, root, version)?;
        } else if path.is_file() {
            let relative = path
                .strip_prefix(root)
                .map_err(io::Error::other)?
                .to_string_lossy()
                .replace('\\', "/");

            if VERSIONED_FILES.contains(&relative.as_str()) {
                let text = fs::read_to_string(&path)?;
                fs::write(&target, text.replace(VERSION_PLACEHOLDER, version))?;
            } else {
                fs::copy(&path, &target)?;
            }
        }
    }

    Ok(())
}
