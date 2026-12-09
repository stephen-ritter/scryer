//! Build script: compiles the vendored `vizMessage.proto` into Rust types
//! with protox + prost. protox is a pure-Rust `protoc` stand-in, so the
//! workspace builds without a system protobuf compiler.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=proto/vizMessage.proto");
    let descriptors = protox::compile(["vizMessage.proto"], ["proto"])?;
    prost_build::compile_fds(descriptors)?;
    Ok(())
}
