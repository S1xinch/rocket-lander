//! Rocket Lander core: the simulator, route maps and level generators, ported from the Python app.
//! The Python code in rocketlander/ is the reference; tests/parity.rs checks this crate against it.

pub mod levels;
pub mod route;
pub mod sim;
