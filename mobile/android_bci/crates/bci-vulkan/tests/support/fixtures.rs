use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub fn checked(path: &Path, expected: &Value) -> Vec<u8> {
    let data = fs::read(path).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&data)),
        expected.as_str().unwrap()
    );
    data
}
pub fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
pub fn fixtures(pipeline: &str) -> Vec<(PathBuf, Value, Value, PathBuf)> {
    let Some(root) = std::env::var_os("BCI_VULKAN_FIXTURES") else {
        eprintln!("No external fixtures. Set BCI_VULKAN_FIXTURES to replay the exported validation suite.");
        return vec![];
    };
    let root = PathBuf::from(root);
    let suite = read(&root.join("fixtures.json"));
    assert_eq!(suite["split"], "val");
    assert_eq!(suite["is_architecture_stub"], true);
    let cases = suite["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["pipeline"] == pipeline)
        .map(|c| {
            assert_eq!(c["split"], "val");
            let path = |key: &str| root.join(c[key].as_str().unwrap());
            let expected: Value =
                serde_json::from_slice(&checked(&path("golden"), &c["golden_sha256"])).unwrap();
            assert_eq!(expected["split"], "val");
            assert_eq!(expected["is_architecture_stub"], true);
            assert_eq!(expected["pipeline"], pipeline);
            assert_eq!(expected["val_index_sha256"], c["val_index_sha256"]);
            let corpus: Value =
                serde_json::from_slice(&checked(&path("corpus"), &expected["corpus_sha256"]))
                    .unwrap();
            assert_eq!(corpus["split"], "val");
            assert_eq!(corpus["val_index_sha256"], c["val_index_sha256"]);
            let name = if pipeline == "sirloin" {
                "bundle"
            } else {
                pipeline
            };
            checked(
                &path("pack").join(format!("{name}_manifest.json")),
                &expected["manifest_sha256"],
            );
            (
                path("pack"),
                corpus,
                expected,
                path("corpus").parent().unwrap().to_path_buf(),
            )
        })
        .collect::<Vec<_>>();
    assert!(
        !cases.is_empty(),
        "Missing {pipeline} reference cases under {root:?}"
    );
    cases
}
