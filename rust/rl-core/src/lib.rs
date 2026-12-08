//! Rocket Lander core: the simulator, route maps, level generators and learning, ported from the Python app.
//! The Python code in rocketlander/ is the reference; the tests in tests/ check this crate against it.

pub mod brain;
pub mod creatures;
pub mod es;
pub mod levels;
pub mod nn;
pub mod npz;
pub mod ppo;
pub mod route;
pub mod sac;
pub mod sim;
pub mod trainer;
