// SPDX-FileCopyrightText: 2026 Qingcheng.AI
//
// SPDX-License-Identifier: Apache-2.0

//! The Rust side of the `chitu_rs` module.
//!
//! `frontend` and `parse` are separate crates, but both modules are exposed
//! from this one cdylib. Loading them from the same file keeps their statics
//! in one copy, which the in-process frame path will rely on. The Python
//! submodules are created and registered here, so no Python package file is
//! needed.

#[cfg(feature = "python")]
mod py {
    use pyo3::prelude::*;

    #[pymodule]
    fn chitu_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        let sys = py.import_bound("sys")?;
        let modules = sys.getattr("modules")?;

        let frontend = PyModule::new_bound(py, "chitu_rs.frontend")?;
        chitu_rs_frontend::python::register(&frontend)?;
        m.add("frontend", &frontend)?;
        modules.set_item("chitu_rs.frontend", &frontend)?;

        let parse = PyModule::new_bound(py, "chitu_rs.parse")?;
        chitu_rs_parse::python::register(&parse)?;
        m.add("parse", &parse)?;
        modules.set_item("chitu_rs.parse", &parse)?;

        Ok(())
    }
}
