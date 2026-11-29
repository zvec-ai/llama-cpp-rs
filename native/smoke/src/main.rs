//! Small real inference consumer, rebuilt in external mode before release.
use llama_cpp_2::{
    context::params::{LlamaContextParams, LlamaPoolingType},
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, LlamaModel},
};
use std::{
    ffi::{CStr, CString},
    num::NonZeroU32,
    path::PathBuf,
};

#[cfg(feature = "cuda")]
fn load_cpu_file(bundle: &std::path::Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut paths = std::fs::read_dir(bundle.join("lib"))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    for path in paths {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if !(name.starts_with("ggml-cpu-") && name.ends_with(".dll")) {
            continue;
        }
        let encoded = CString::new(path.to_str().ok_or("non UTF-8 CPU plugin path")?)?;
        // The native loader rejects unsupported CPU variants before registering
        // them. Exercise its single-file UTF-8 entry point, not the directory API.
        let reg = unsafe { llama_cpp_sys_2::ggml_backend_load(encoded.as_ptr()) };
        if reg.is_null() {
            continue;
        }
        assert_eq!(unsafe { llama_cpp_sys_2::ggml_backend_reg_count() }, 1);
        assert_eq!(
            unsafe { CStr::from_ptr(llama_cpp_sys_2::ggml_backend_reg_name(reg)) },
            c"CPU"
        );
        return Ok(path);
    }
    Err("No CPU plugin loaded through the single-file UTF-8 API".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: native-smoke BUNDLE MODEL cpu|cpu-file|cuda13|cuda12|metal".into());
    }
    let bundle = PathBuf::from(&args[1]);
    let mode = &args[3];
    if !["cpu", "cpu-file", "cuda13", "cuda12", "metal"].contains(&mode.as_str()) {
        return Err("unknown backend".into());
    }
    let cpu_only = mode == "cpu" || mode == "cpu-file";
    let cpu_backend_file: Option<PathBuf>;
    #[cfg(feature = "cuda")]
    {
        cpu_backend_file = if mode == "cpu-file" {
            Some(load_cpu_file(&bundle)?)
        } else {
            None
        };
        // Match zg's primary-then-fallback loading, but require the requested
        // CUDA generation to actually load for this test.
        if cpu_backend_file.is_none() {
            llama_cpp_2::llama_backend::load_backends_from_path(&bundle.join("lib"));
        }
        if mode == "cuda12" {
            let name = if cfg!(windows) {
                "ggml-cuda.dll"
            } else {
                "libggml-cuda.so"
            };
            let path = CString::new(
                bundle
                    .join("lib/cuda12")
                    .join(name)
                    .to_str()
                    .ok_or("non UTF-8 path")?,
            )?;
            if unsafe { llama_cpp_sys_2::ggml_backend_load(path.as_ptr()) }.is_null() {
                return Err("CUDA 12 plugin did not load".into());
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        if mode == "cpu-file" {
            return Err("cpu-file requires a dynamic Windows CUDA SDK".into());
        }
        cpu_backend_file = None;
    }
    let _ = &bundle;
    // Exercise the packaged C++ wrapper as well as core inference. Otherwise
    // an unused static wrapper could hide missing common libraries at link time.
    let schema = CString::new(r#"{"type":"string"}"#)?;
    let mut grammar = std::ptr::null_mut();
    let status = unsafe {
        llama_cpp_sys_2::llama_rs_json_schema_to_grammar(schema.as_ptr(), false, &mut grammar)
    };
    if status != llama_cpp_sys_2::LLAMA_RS_STATUS_OK || grammar.is_null() {
        return Err("common wrapper schema conversion failed".into());
    }
    let valid_grammar = !unsafe { CStr::from_ptr(grammar) }.to_bytes().is_empty();
    unsafe { llama_cpp_sys_2::llama_rs_string_free(grammar) };
    assert!(valid_grammar);
    let backend = LlamaBackend::init()?;
    if cpu_backend_file.is_some() {
        assert_eq!(unsafe { llama_cpp_sys_2::ggml_backend_reg_count() }, 1);
    }
    let mut gpu = None;
    for index in 0..unsafe { llama_cpp_sys_2::ggml_backend_dev_count() } {
        let device = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(index) };
        let name =
            unsafe { CStr::from_ptr(llama_cpp_sys_2::ggml_backend_dev_name(device)) }.to_str()?;
        eprintln!("available device: {index} {name}");
        if (mode.starts_with("cuda") && name.starts_with("CUDA"))
            || (mode == "metal" && (name.starts_with("Metal") || name.starts_with("MTL")))
        {
            gpu = Some(index);
        }
    }
    let mut params = LlamaModelParams::default().with_n_gpu_layers(0);
    if !cpu_only {
        params = params
            .with_n_gpu_layers(1000)
            .with_devices(&[gpu.ok_or("required GPU device not found")?])?;
    }
    let model = LlamaModel::load_from_file(&backend, &args[2], &params)?;
    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(512))
        .with_n_batch(512)
        .with_n_ubatch(512)
        .with_n_threads(2)
        .with_n_threads_batch(2)
        .with_embeddings(true)
        .with_pooling_type(LlamaPoolingType::Mean)
        .with_offload_kqv(!cpu_only)
        .with_op_offload(!cpu_only);
    let mut context = model.new_context(&backend, ctx_params)?;
    let tokens = model.vocab().tokenize(
        b"task: search result | query: native runtime compatibility",
        true,
        true,
    );
    let mut batch = LlamaBatch::new(512, 1);
    batch.add_sequence(&tokens, 0, false)?;
    context.decode(&mut batch)?;
    let embedding = context.embeddings_seq_ith(0)?;
    assert_eq!(embedding.len(), 768, "EmbeddingGemma embedding dimension");
    assert!(embedding.iter().all(|v| v.is_finite()));
    let norm = embedding
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(norm > 0.0);
    println!(
        "{}",
        serde_json::json!({"mode": mode, "dimension": embedding.len(), "norm": norm,
                          "embedding": embedding, "cpu_backend_file": cpu_backend_file})
    );
    Ok(())
}
