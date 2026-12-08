//! Rocket Lander core: the simulator, route maps, level generators and learning, ported from the Python app.
//! The Python code in rocketlander/ is the reference; the tests in tests/ check this crate against it.

pub mod brain;
pub mod creatures;
pub mod es;
pub mod files;
#[cfg(not(target_arch = "wasm32"))]
pub mod gpu;
pub mod levels;
pub mod nn;
pub mod npz;
pub mod ppo;
pub mod route;
pub mod sac;
pub mod sim;
pub mod trainer;

/// Run each job on its own thread and return the results in order. One job runs inline, and so does everything
/// in a browser, where these threads aren't available.
pub(crate) fn run_all<'a, R: Send>(jobs: Vec<Box<dyn FnOnce() -> R + Send + 'a>>) -> Vec<R> {
    if jobs.len() <= 1 || cfg!(target_arch = "wasm32") {
        return jobs.into_iter().map(|j| j()).collect();
    }
    std::thread::scope(|s| {
        let hs: Vec<_> = jobs.into_iter().map(|j| s.spawn(j)).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}
