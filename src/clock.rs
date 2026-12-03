//! A clock that also works in a browser, where the standard one does not.
#[cfg(not(target_family = "wasm"))]
pub use std::time::Instant;

#[cfg(target_family = "wasm")]
pub use browser::Instant;

#[cfg(target_family = "wasm")]
mod browser {
    use std::time::Duration;

    #[link(wasm_import_module = "env")]
    extern "C" {
        /// Milliseconds, from the page.
        fn now() -> f64;
    }

    #[derive(Clone, Copy)]
    pub struct Instant(f64);

    impl Instant {
        pub fn now() -> Self {
            // SAFETY: the page provides `now`, which takes no arguments and
            // only reads a clock.
            Instant(unsafe { now() })
        }
        pub fn elapsed(&self) -> Duration {
            Duration::from_secs_f64((Self::now().0 - self.0).max(0.0) / 1000.0)
        }
    }
}
