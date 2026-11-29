use super::{external_contract as external, source_contract as source};
use flate2::{write::GzEncoder, Compression};
use std::{fs, path::Path};

fn windows_fixture(
    root: &Path,
) -> (
    source::SourceLock,
    source::WindowsSourcePatch,
    std::path::PathBuf,
) {
    let (mut lock, directory, _) = fixture(root);
    let file = "ggml/src/ggml-backend-reg.cpp";
    let path = directory.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let before = "ggml_backend_reg_t ggml_backend_load(const char * path) {\n    return get_reg().load_backend(path, false);\n}\n";
    let after = before.replace(
        "load_backend(path, false)",
        "load_backend(fs::u8path(path), false)",
    );
    fs::write(&path, before).unwrap();
    lock.tree_sha256 = source::tree_sha256(&directory).unwrap();
    let original_sha256 = external::sha256(&path).unwrap();
    fs::write(&path, after).unwrap();
    let patched_sha256 = external::sha256(&path).unwrap();
    let tree_sha256 = source::tree_sha256(&directory).unwrap();
    fs::write(&path, before).unwrap();
    let patch = source::WindowsSourcePatch {
        id: "ggml-backend-load-utf8-v1".into(),
        base_revision: lock.revision.clone(),
        file: file.into(),
        original_sha256,
        patched_sha256,
        tree_sha256,
    };
    (lock, patch, directory)
}

#[test]
fn windows_patch_is_private_reentrant_and_does_not_share_file_contents() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, patch, original) = windows_fixture(temp.path());
    fs::write(original.join(".git"), b"gitdir: never copied or changed\n").unwrap();
    let original_file = original.join(&patch.file);
    let permissions = fs::metadata(&original_file).unwrap().permissions();
    let mut readonly = permissions.clone();
    readonly.set_readonly(true);
    fs::set_permissions(&original_file, readonly).unwrap();
    let out = temp.path().join("build");
    fs::create_dir(&out).unwrap();
    let copied = source::prepare_windows_source(&lock, &patch, &original, &out).unwrap();
    fs::set_permissions(&original_file, permissions).unwrap();
    assert_ne!(copied, original);
    assert_eq!(source::tree_sha256(&copied).unwrap(), patch.tree_sha256);
    assert_eq!(
        external::sha256(&original_file).unwrap(),
        patch.original_sha256
    );
    assert!(!copied.join(".git").exists());
    assert_eq!(
        source::prepare_windows_source(&lock, &patch, &original, &out).unwrap(),
        copied
    );
    fs::write(copied.join("CMakeLists.txt"), b"private modification").unwrap();
    assert_eq!(
        fs::read(original.join("CMakeLists.txt")).unwrap(),
        b"fixture"
    );
    source::verify_tree(&lock, &original).unwrap();
    assert!(
        source::prepare_windows_source(&lock, &patch, &original, &out)
            .unwrap_err()
            .to_string()
            .contains("patched source tree SHA-256 mismatch")
    );
}

#[test]
fn windows_patch_rejects_wrong_pins_without_publishing_a_partial_copy() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, patch, original) = windows_fixture(temp.path());
    for field in [
        "base_revision",
        "file",
        "original_sha256",
        "patched_sha256",
        "tree_sha256",
    ] {
        let mut wrong = patch.clone();
        match field {
            "base_revision" => wrong.base_revision = "2".repeat(40),
            "file" => wrong.file = "../outside".into(),
            "original_sha256" => wrong.original_sha256 = "0".repeat(64),
            "patched_sha256" => wrong.patched_sha256 = "0".repeat(64),
            "tree_sha256" => wrong.tree_sha256 = "0".repeat(64),
            _ => unreachable!(),
        }
        let out = temp.path().join(field);
        fs::create_dir(&out).unwrap();
        assert!(
            source::prepare_windows_source(&lock, &wrong, &original, &out).is_err(),
            "{field}"
        );
        if out.exists() {
            assert!(fs::read_dir(&out)
                .unwrap()
                .all(|entry| entry.unwrap().file_name() == ".windows-source.lock"));
        }
        source::verify_tree(&lock, &original).unwrap();
    }
}

#[test]
fn windows_patch_requires_one_exact_statement_and_clean_original_on_reentry() {
    for count in [0, 2] {
        let temp = tempfile::tempdir().unwrap();
        let (mut lock, mut patch, original) = windows_fixture(temp.path());
        fs::write(
            original.join(&patch.file),
            "return get_reg().load_backend(path, false);\n".repeat(count),
        )
        .unwrap();
        lock.tree_sha256 = source::tree_sha256(&original).unwrap();
        patch.original_sha256 = external::sha256(&original.join(&patch.file)).unwrap();
        assert!(
            source::prepare_windows_source(&lock, &patch, &original, &temp.path().join("out"))
                .unwrap_err()
                .to_string()
                .contains("exactly one")
        );
    }
    let temp = tempfile::tempdir().unwrap();
    let (lock, patch, original) = windows_fixture(temp.path());
    let out = temp.path().join("out");
    fs::create_dir(&out).unwrap();
    let copied = source::prepare_windows_source(&lock, &patch, &original, &out).unwrap();
    fs::write(
        original.join("untracked.cpp"),
        b"unexpected original source",
    )
    .unwrap();
    assert!(
        source::prepare_windows_source(&lock, &patch, &original, &out)
            .unwrap_err()
            .to_string()
            .contains("source tree SHA-256 mismatch")
    );
    assert_eq!(source::tree_sha256(&copied).unwrap(), patch.tree_sha256);
}

#[test]
fn concurrent_windows_copies_are_locked_and_atomic() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, patch, original) = windows_fixture(temp.path());
    let out = temp.path().join("out");
    fs::create_dir(&out).unwrap();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    source::prepare_windows_source(&lock, &patch, &original, &out).unwrap()
                })
            })
            .collect();
        let paths: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert!(paths.iter().all(|path| path == &paths[0]));
    });
    source::verify_tree(&lock, &original).unwrap();
    assert!(fs::read_dir(out).unwrap().all(|entry| !entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".windows-source-")));
}

#[test]
fn windows_patch_rejects_nested_output_without_creating_source_directories() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, patch, original) = windows_fixture(temp.path());
    let missing_output = original.join("new-build");
    assert!(source::prepare_windows_source(&lock, &patch, &original, &missing_output).is_err());
    assert!(!missing_output.exists());
    let existing_output = original.join("ggml");
    assert!(
        source::prepare_windows_source(&lock, &patch, &original, &existing_output)
            .unwrap_err()
            .to_string()
            .contains("outside the original source")
    );
    assert!(!existing_output.join(".windows-source.lock").exists());
    source::verify_tree(&lock, &original).unwrap();
}

#[test]
#[ignore = "requires LLAMA_CPP_TEST_SOURCE_DIR with the actual pinned source tree"]
fn real_windows_patch_matches_pinned_tree_without_changing_upstream() {
    let original =
        std::env::var_os("LLAMA_CPP_TEST_SOURCE_DIR").expect("set LLAMA_CPP_TEST_SOURCE_DIR");
    let lock = source::source_lock().unwrap();
    let patch = source::windows_source_patch().unwrap();
    let out = tempfile::tempdir().unwrap();
    let copied =
        source::prepare_windows_source(&lock, &patch, Path::new(&original), out.path()).unwrap();
    assert_eq!(source::tree_sha256(&copied).unwrap(), patch.tree_sha256);
    assert_eq!(
        external::sha256(&copied.join(&patch.file)).unwrap(),
        patch.patched_sha256
    );
    source::verify_tree(&lock, Path::new(&original)).unwrap();
    assert_eq!(
        source::prepare_windows_source(&lock, &patch, Path::new(&original), out.path()).unwrap(),
        copied
    );
}

#[test]
fn compiler_paths_normalize_only_windows_dos_and_unc_namespaces() {
    for (input, expected) in [
        (r"\\?\D:\work\源码 with spaces", r"D:\work\源码 with spaces"),
        (r"\\?\UNC\server\share\source", r"\\server\share\source"),
        (r"D:\work\source", r"D:\work\source"),
        (r"\\?\Volume{abc}\source", r"\\?\Volume{abc}\source"),
        (r"\\.\pipe\name", r"\\.\pipe\name"),
        (r"/tmp/\\?\source", r"/tmp/\\?\source"),
    ] {
        assert_eq!(source::compiler_path(Path::new(input)), Path::new(expected));
    }
}

#[cfg(windows)]
#[test]
fn compiler_path_preserves_the_verified_directory_on_windows() {
    let temp = tempfile::tempdir().unwrap();
    let canonical = temp.path().canonicalize().unwrap();
    let compatible = source::compiler_path(&canonical);
    assert!(!compatible.to_str().unwrap().starts_with(r"\\?\"));
    assert_eq!(compatible.canonicalize().unwrap(), canonical);
}

fn archive(path: &Path, entries: &[(&str, tar::EntryType, &[u8])]) {
    let mut tar = tar::Builder::new(GzEncoder::new(
        fs::File::create(path).unwrap(),
        Compression::default(),
    ));
    for (name, kind, content) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(content.len() as u64);
        header.set_mode(0o755);
        header.set_entry_type(*kind);
        header.as_mut_bytes()[..100].fill(0);
        header.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
        header.set_cksum();
        tar.append(&header, *content).unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap();
}

fn fixture(root: &Path) -> (source::SourceLock, std::path::PathBuf, std::path::PathBuf) {
    let directory = root.join("local");
    fs::create_dir_all(directory.join("src")).unwrap();
    fs::write(directory.join("CMakeLists.txt"), b"fixture").unwrap();
    fs::write(directory.join("src/llama.cpp"), b"pinned source\n").unwrap();
    let revision = "1111111111111111111111111111111111111111";
    let prefix = format!("llama.cpp-{revision}");
    let file = root.join("source.tar.gz");
    archive(
        &file,
        &[
            (&format!("{prefix}/"), tar::EntryType::Directory, b""),
            (
                &format!("{prefix}/CMakeLists.txt"),
                tar::EntryType::Regular,
                b"fixture",
            ),
            (
                &format!("{prefix}/src/llama.cpp"),
                tar::EntryType::Regular,
                b"pinned source\n",
            ),
        ],
    );
    (
        source::SourceLock {
            revision: revision.into(),
            archive_sha256: external::sha256(&file).unwrap(),
            tree_sha256: source::tree_sha256(&directory).unwrap(),
        },
        directory,
        file,
    )
}

#[test]
fn local_and_legacy_sources_are_verified_without_modifying_git_or_cache() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, local, _) = fixture(temp.path());
    fs::write(local.join(".git"), b"gitdir: untouched\n").unwrap();
    let cache = temp.path().join("cache");
    for (directory, legacy) in [(Some(local.as_path()), None), (None, Some(local.as_path()))] {
        assert_eq!(
            source::select(&lock, &cache, directory, legacy, None, true).unwrap(),
            local.canonicalize().unwrap()
        );
        assert!(!cache.exists());
        assert_eq!(
            fs::read(local.join(".git")).unwrap(),
            b"gitdir: untouched\n"
        );
    }
    fs::write(local.join("src/llama.cpp"), b"modified\r\n").unwrap();
    let error = source::select(&lock, &cache, Some(&local), None, None, true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("tree SHA-256 mismatch"));
    assert_eq!(
        fs::read(local.join("src/llama.cpp")).unwrap(),
        b"modified\r\n"
    );
    assert!(!cache.exists());
}

#[test]
fn source_offline_miss_cold_archive_warm_reuse_and_corruption() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, _, archive) = fixture(temp.path());
    let cache = temp.path().join("cache");
    let error = source::acquire(&lock, &cache, None, true)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&lock.revision)
            && error.contains("downloads are disabled")
            && error.contains("LLAMA_CPP_SOURCE_DIR")
    );
    let root = source::acquire(&lock, &cache, Some(&archive), true).unwrap();
    fs::remove_file(archive).unwrap();
    assert_eq!(root, source::acquire(&lock, &cache, None, true).unwrap());
    fs::write(root.join("src/llama.cpp"), b"corrupt").unwrap();
    assert!(source::acquire(&lock, &cache, None, true)
        .unwrap_err()
        .to_string()
        .contains("tree SHA-256 mismatch"));
    assert_eq!(fs::read(root.join("src/llama.cpp")).unwrap(), b"corrupt");
    assert!(fs::read_dir(root.parent().unwrap())
        .unwrap()
        .all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".fetch-")));
}

#[test]
fn source_archive_digest_failure_never_publishes_partial_cache() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, _, file) = fixture(temp.path());
    fs::write(&file, b"wrong archive").unwrap();
    let cache = temp.path().join("cache");
    assert!(source::acquire(&lock, &cache, Some(&file), true)
        .unwrap_err()
        .to_string()
        .contains("archive SHA-256 mismatch"));
    let entry = cache.join(&lock.archive_sha256);
    assert!(!entry.join("source").exists());
    assert!(fs::read_dir(entry).unwrap().all(|entry| !entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".fetch-")));
}

#[test]
fn source_cache_rejects_git_metadata_even_when_the_source_files_match() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, _, file) = fixture(temp.path());
    let cache = temp.path().join("cache");
    let root = source::acquire(&lock, &cache, Some(&file), true).unwrap();
    fs::write(root.join(".git"), b"gitdir: unexpected").unwrap();
    assert!(source::acquire(&lock, &cache, None, true)
        .unwrap_err()
        .to_string()
        .contains("Git metadata is not allowed"));
}

#[test]
fn explicit_archive_can_bypass_a_dirty_legacy_checkout_without_changing_it() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, legacy, file) = fixture(temp.path());
    fs::write(legacy.join("src/llama.cpp"), b"user changes").unwrap();
    let root = source::select(
        &lock,
        &temp.path().join("cache"),
        None,
        Some(&legacy),
        Some(&file),
        true,
    )
    .unwrap();
    source::verify_tree(&lock, &root).unwrap();
    assert_eq!(
        fs::read(legacy.join("src/llama.cpp")).unwrap(),
        b"user changes"
    );
}

#[test]
fn concurrent_source_acquisition_is_locked_and_atomic() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, _, file) = fixture(temp.path());
    let cache = temp.path().join("cache");
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| source::acquire(&lock, &cache, Some(&file), true).unwrap()))
            .collect();
        let paths: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert!(paths.iter().all(|path| path == &paths[0]));
    });
}

#[test]
fn source_extraction_rejects_unsafe_paths_links_metadata_and_duplicates() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, _, _) = fixture(temp.path());
    let prefix = format!("llama.cpp-{}", lock.revision);
    for (name, kind) in [
        (format!("{prefix}/../outside"), tar::EntryType::Regular),
        (format!("/{prefix}/outside"), tar::EntryType::Regular),
        (format!("{prefix}/C:bad"), tar::EntryType::Regular),
        (format!("{prefix}/bad\\name"), tar::EntryType::Regular),
        (format!("{prefix}/.git/config"), tar::EntryType::Regular),
        (format!("{prefix}/link"), tar::EntryType::Symlink),
        (format!("{prefix}/hard"), tar::EntryType::Link),
        ("wrong-revision/file".into(), tar::EntryType::Regular),
        (format!("{prefix}/repeat"), tar::EntryType::Regular),
    ] {
        let attempt = tempfile::tempdir_in(temp.path()).unwrap();
        let file = attempt.path().join("bad.tar.gz");
        let entries = if name.ends_with("/repeat") {
            vec![(name.as_str(), kind, b"".as_slice()); 2]
        } else {
            vec![(name.as_str(), kind, b"".as_slice())]
        };
        archive(&file, &entries);
        assert!(
            source::extract(&lock, &file, &attempt.path().join("out")).is_err(),
            "{name}"
        );
    }
}

#[test]
fn extra_source_files_and_symlinks_are_not_trusted() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, local, _) = fixture(temp.path());
    fs::write(local.join("untracked.h"), b"extra").unwrap();
    assert!(source::verify_tree(&lock, &local).is_err());
    fs::remove_file(local.join("untracked.h")).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("src/llama.cpp", local.join("link")).unwrap();
        assert!(source::verify_tree(&lock, &local)
            .unwrap_err()
            .to_string()
            .contains("non-regular"));
    }
}

#[test]
fn source_extractor_skips_bounded_global_pax_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let (lock, _, file) = fixture(temp.path());
    archive(
        &file,
        &[
            (
                "pax_global_header",
                tar::EntryType::XGlobalHeader,
                b"metadata",
            ),
            (
                &format!("llama.cpp-{}/file", lock.revision),
                tar::EntryType::Regular,
                b"source",
            ),
        ],
    );
    let out = temp.path().join("out");
    source::extract(&lock, &file, &out).unwrap();
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
    assert_eq!(fs::read(out.join("file")).unwrap(), b"source");
    archive(
        &file,
        &[(
            "pax_global_header",
            tar::EntryType::XGlobalHeader,
            &vec![b'x'; 65537],
        )],
    );
    assert!(
        source::extract(&lock, &file, &temp.path().join("too-large"))
            .unwrap_err()
            .to_string()
            .contains("PAX metadata exceeds")
    );
}

#[test]
#[ignore = "requires LLAMA_CPP_TEST_SOURCE_ARCHIVE with the real pinned upstream archive"]
fn real_pinned_source_archive_populates_and_reuses_offline_cache() {
    let archive = std::env::var_os("LLAMA_CPP_TEST_SOURCE_ARCHIVE")
        .expect("set LLAMA_CPP_TEST_SOURCE_ARCHIVE");
    let lock = source::source_lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let root = source::acquire(&lock, temp.path(), Some(Path::new(&archive)), true).unwrap();
    assert_eq!(
        root,
        source::acquire(&lock, temp.path(), None, true).unwrap()
    );
    source::verify_tree(&lock, &root).unwrap();
}

#[test]
#[ignore = "requires LLAMA_CPP_TEST_SOURCE_DIR with an existing clean pinned checkout"]
fn real_pinned_local_checkout_is_used_read_only() {
    let directory =
        std::env::var_os("LLAMA_CPP_TEST_SOURCE_DIR").expect("set LLAMA_CPP_TEST_SOURCE_DIR");
    let lock = source::source_lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let cache = temp.path().join("unused-cache");
    let root =
        source::select(&lock, &cache, Some(Path::new(&directory)), None, None, true).unwrap();
    assert_eq!(root, Path::new(&directory).canonicalize().unwrap());
    assert!(!cache.exists());
}
