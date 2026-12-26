fn main() {
    // Lets a plain `cargo build` link on macOS, as maturin does.
    pyo3_build_config::add_extension_module_link_args();
}
