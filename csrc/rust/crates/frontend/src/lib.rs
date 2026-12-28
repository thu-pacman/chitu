// SPDX-FileCopyrightText: 2026 Qingcheng.AI
//
// SPDX-License-Identifier: Apache-2.0

//! Empty `chitu_rs.frontend` implementation.
//!
//! It exists so the image build compiles a real Rust extension, puts it in the
//! chitu_rs package, and a pytest in the image can import it. The native
//! frontend lands in a later change.

#[cfg(feature = "python")]
pub mod python {
    use pyo3::prelude::*;

    pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
        Ok(())
    }
}
