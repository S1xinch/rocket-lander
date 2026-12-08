//! Small fully connected networks with hand-written backprop and Adam, ported from rocketlander/ppo.py.
//! All maths is float32 like the Python version; Python float constants enter as float32 (NumPy 2's rule).

use crate::levels::Rng;

/// A float32 array: a weight matrix [in, out], a bias [out], or a batch [rows, cols].
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Self {
        Tensor { shape: shape.to_vec(), data: vec![0.0; shape.iter().product()] }
    }
    pub fn new(shape: &[usize], data: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "shape {shape:?}");
        Tensor { shape: shape.to_vec(), data }
    }
    pub fn rows(&self) -> usize {
        self.shape[0]
    }
    pub fn cols(&self) -> usize {
        if self.shape.len() > 1 { self.shape[1] } else { 1 }
    }
    pub fn row(&self, i: usize) -> &[f32] {
        let c = self.cols();
        &self.data[i * c..(i + 1) * c]
    }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor { shape: self.shape.clone(), data: self.data.iter().map(|&v| f(v)).collect() }
    }
    pub fn zip(&self, o: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        assert_eq!(self.data.len(), o.data.len());
        Tensor { shape: self.shape.clone(), data: self.data.iter().zip(&o.data).map(|(&a, &b)| f(a, b)).collect() }
    }
    /// Rows picked by index (a minibatch).
    pub fn take_rows(&self, idx: &[usize]) -> Tensor {
        let c = self.cols();
        let mut shape = self.shape.clone();
        shape[0] = idx.len();
        Tensor { shape, data: idx.iter().flat_map(|&i| self.data[i * c..(i + 1) * c].iter().copied()).collect() }
    }
}

/// C = op(A) @ op(B) with A [m, k] and B [k, n] after the optional transposes.
fn gemm(a: &Tensor, ta: bool, b: &Tensor, tb: bool) -> Tensor {
    let (ar, ac) = (a.rows(), a.cols());
    let (br, bc) = (b.rows(), b.cols());
    let (m, k) = if ta { (ac, ar) } else { (ar, ac) };
    let (k2, n) = if tb { (bc, br) } else { (br, bc) };
    assert_eq!(k, k2, "matmul {:?} x {:?}", a.shape, b.shape);
    if k == 0 {
        return Tensor::zeros(&[m, n]);
    }
    // matrixmultiply never reads C when beta is 0, so skip zeroing it first
    let mut data = Vec::with_capacity(m * n);
    let (rsa, csa) = if ta { (1, ac as isize) } else { (ac as isize, 1) };
    let (rsb, csb) = if tb { (1, bc as isize) } else { (bc as isize, 1) };
    // SAFETY: strides and sizes describe the buffers exactly; data doesn't alias a or b, and with beta = 0 and
    // k > 0 sgemm writes all m * n values before set_len exposes them
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.data.as_ptr(),
            rsa,
            csa,
            b.data.as_ptr(),
            rsb,
            csb,
            0.0,
            data.as_mut_ptr(),
            n as isize,
            1,
        );
        data.set_len(m * n);
    }
    Tensor { shape: vec![m, n], data }
}

/// tanh in a form the compiler can vectorise (std's calls libm one value at a time, which made forward passes
/// 3x slower than numpy). Cephes tanhf: a polynomial near zero, 1 - 2/(e^2x + 1) further out; within 2 ulp.
#[inline]
pub(crate) fn tanh(x: f32) -> f32 {
    let ax = x.abs();
    let z = x * x;
    let near = x + x
        * z
        * ((((-5.704_988_7e-3 * z + 2.063_909e-2) * z - 5.373_971_6e-2) * z + 1.333_144_2e-1) * z - 3.333_328e-1);
    let far = 1.0 - 2.0 / (exp(2.0 * ax.min(20.0)) + 1.0);
    if ax < 0.625 { near } else { far.copysign(x) }
}

/// e^x for x in [0, 40] (Cephes expf: 2^n times a polynomial for the remainder), vectorisable.
#[inline]
fn exp(x: f32) -> f32 {
    // round to nearest by adding and taking away 1.5 * 2^23 (exact for |v| < 2^22): f32::round is a library call
    // on base x86-64 (no SSE4.1), which stopped the tanh loops from vectorising. Halves go to even, not away
    // from zero; either way r stays within [-0.5, 0.5] ln 2, where the polynomial holds.
    const MAGIC: f32 = 12_582_912.0;
    let n = (x * std::f32::consts::LOG2_E + MAGIC) - MAGIC;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4; // ln 2 split in two for precision
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r + 1.666_666_5e-1)
        * r
        + 5e-1;
    let e = p * r * r + r + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Fully connected network with tanh hidden layers and a linear output. `params` = [w0, b0, w1, b1, ...].
pub fn forward(params: &[Tensor], x: &Tensor) -> (Tensor, Vec<Tensor>) {
    let mut acts = vec![x.clone()];
    let n = params.len() / 2;
    for i in 0..n {
        let mut y = gemm(&acts[i], false, &params[2 * i], false);
        let b = &params[2 * i + 1].data;
        for row in y.data.chunks_exact_mut(b.len()) {
            for (v, bias) in row.iter_mut().zip(b) {
                *v += bias;
            }
            if i < n - 1 {
                row.iter_mut().for_each(|v| *v = tanh(*v));
            }
        }
        acts.push(y);
    }
    (acts.last().unwrap().clone(), acts)
}

/// Gradients for every weight, given the gradient of the loss at the output.
pub fn backward(params: &[Tensor], acts: &[Tensor], grad_out: &Tensor) -> Vec<Tensor> {
    backward_full(params, acts, grad_out, false).0
}

/// Weight gradients and the gradient for the input (MLP.backward with input_grad=True).
pub fn backward_input(params: &[Tensor], acts: &[Tensor], grad_out: &Tensor) -> (Vec<Tensor>, Tensor) {
    let (g, x) = backward_full(params, acts, grad_out, true);
    (g, x.unwrap())
}

fn backward_full(params: &[Tensor], acts: &[Tensor], grad_out: &Tensor, input: bool) -> (Vec<Tensor>, Option<Tensor>) {
    let n = params.len() / 2;
    let mut grads = vec![Tensor::zeros(&[0]); params.len()];
    let mut g = grad_out.clone();
    for i in (0..n).rev() {
        grads[2 * i] = gemm(&acts[i], true, &g, false);
        let mut gb = vec![0.0f32; g.cols()];
        for r in 0..g.rows() {
            for (s, v) in gb.iter_mut().zip(g.row(r)) {
                *s += v;
            }
        }
        grads[2 * i + 1] = Tensor::new(&[g.cols()], gb);
        if i > 0 {
            g = gemm(&g, false, &params[2 * i], true).zip(&acts[i], |gv, a| gv * (1.0 - a * a));
        }
    }
    let x = input.then(|| gemm(&g, false, &params[0], true));
    (grads, x)
}

/// Weights like MLP.__init__: He-scaled normal hidden layers, a small output layer, zero biases.
pub fn init_mlp(sizes: &[usize], rng: &mut Rng, out_scale: f32) -> Vec<Tensor> {
    let mut p = vec![];
    for i in 0..sizes.len() - 1 {
        let scale = if i < sizes.len() - 2 { (2.0 / sizes[i] as f64).sqrt() as f32 } else { out_scale };
        let n = sizes[i] * sizes[i + 1];
        p.push(Tensor::new(&[sizes[i], sizes[i + 1]], (0..n).map(|_| rng.normal() as f32 * scale).collect()));
        p.push(Tensor::zeros(&[sizes[i + 1]]));
    }
    p
}

pub struct Adam {
    pub lr: f64,
    pub b1: f64,
    pub b2: f64,
    pub eps: f64,
    pub m: Vec<Tensor>,
    pub v: Vec<Tensor>,
    pub t: i64,
}

impl Adam {
    pub fn new(params: &[Tensor], lr: f64) -> Self {
        let z: Vec<Tensor> = params.iter().map(|p| Tensor::zeros(&p.shape)).collect();
        Adam { lr, b1: 0.9, b2: 0.999, eps: 1e-8, m: z.clone(), v: z, t: 0 }
    }

    pub fn step(&mut self, params: &mut [Tensor], grads: &[Tensor]) {
        self.t += 1;
        let (b1, b2) = (self.b1 as f32, self.b2 as f32);
        let (c1, c2) = ((1.0 - self.b1) as f32, (1.0 - self.b2) as f32);
        // Python divides float32 arrays by Python floats, so the corrections round to float32 first
        let (bc1, bc2) = ((1.0 - self.b1.powi(self.t as i32)) as f32, (1.0 - self.b2.powi(self.t as i32)) as f32);
        let (lr, eps) = (self.lr as f32, self.eps as f32);
        for (((p, g), m), v) in params.iter_mut().zip(grads).zip(&mut self.m).zip(&mut self.v) {
            for i in 0..p.data.len() {
                let gi = g.data[i];
                m.data[i] = m.data[i] * b1 + c1 * gi;
                v.data[i] = v.data[i] * b2 + c2 * gi * gi;
                let mh = m.data[i] / bc1;
                let vh = v.data[i] / bc2;
                p.data[i] -= lr * mh / (vh.sqrt() + eps);
            }
        }
    }
}

pub const GROW_SCALE: f32 = 0.2; // a new layer starts as tanh(0.2 x) / 0.2, within 1.3% of passing x straight through

/// A bigger network that computes (nearly) the same thing: wider layers get new neurons with zero outgoing
/// weights; extra layers go in just before the output and start out passing signals straight through.
pub fn grow_mlp(params: &[Tensor], old_hidden: &[usize], new_hidden: &[usize], rng: &mut Rng) -> Vec<Tensor> {
    let mut p = params.to_vec();
    for (i, (&old, &new)) in old_hidden.iter().zip(new_hidden).enumerate() {
        if new > old {
            let (rows, extra) = (p[2 * i].rows(), new - old);
            let scale = (2.0 / rows as f64).sqrt() as f32;
            let w = &p[2 * i];
            let mut data = Vec::with_capacity(rows * new);
            for r in 0..rows {
                data.extend_from_slice(w.row(r));
                data.extend((0..extra).map(|_| rng.normal() as f32 * scale));
            }
            p[2 * i] = Tensor::new(&[rows, new], data);
            p[2 * i + 1].data.resize(new, 0.0);
            p[2 * i + 1].shape = vec![new];
            let w_out = &mut p[2 * i + 2];
            w_out.data.resize(new * w_out.cols(), 0.0);
            w_out.shape[0] = new;
        }
    }
    for &new in &new_hidden[old_hidden.len()..] {
        let last = p.len() - 2;
        let prev = p[last].rows();
        let scale = (2.0 / prev as f64).sqrt() as f32;
        let mut w = Tensor::zeros(&[prev, new]);
        for r in 0..prev {
            w.data[r * new + r] = GROW_SCALE;
            for c in prev..new {
                w.data[r * new + c] = rng.normal() as f32 * scale;
            }
        }
        let old_out = &p[last];
        let mut w_out = Tensor::zeros(&[new, old_out.cols()]);
        for (o, &v) in w_out.data.iter_mut().zip(&old_out.data) {
            *o = v / GROW_SCALE;
        }
        p.splice(last..last + 1, [w, Tensor::zeros(&[new]), w_out]);
    }
    p
}

pub fn can_grow(old: &[usize], new: &[usize]) -> bool {
    new.len() >= old.len()
        && old.iter().zip(new).all(|(o, n)| n >= o)
        && (old.len()..new.len()).all(|i| i == 0 || new[i] >= new[i - 1])
}

#[cfg(test)]
mod tests {
    #[test]
    fn fast_tanh_matches_std() {
        let mut worst = 0.0f64;
        for i in -2_000_000..2_000_000 {
            let x = i as f32 * 1e-5;
            let (a, b) = (super::tanh(x) as f64, (x as f64).tanh());
            worst = worst.max((a - b).abs() / b.abs().max(1e-30));
        }
        assert!(worst < 3e-7, "worst relative error {worst}");
        assert_eq!(super::tanh(1e4), 1.0);
        assert_eq!(super::tanh(-1e4), -1.0);
        assert_eq!(super::tanh(0.0), 0.0);
    }

    use super::*;

    fn rand_t(shape: &[usize], rng: &mut Rng) -> Tensor {
        Tensor::new(shape, (0..shape.iter().product()).map(|_| rng.normal() as f32).collect())
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(1);
        let mut p = init_mlp(&[5, 7, 4, 2], &mut rng, 0.5);
        let x = rand_t(&[6, 5], &mut rng);
        let target = rand_t(&[6, 2], &mut rng);
        let loss = |p: &[Tensor]| -> f64 {
            let (y, _) = forward(p, &x);
            y.data.iter().zip(&target.data).map(|(a, b)| 0.5 * ((a - b) as f64).powi(2)).sum()
        };
        let (y, acts) = forward(&p, &x);
        let g = backward(&p, &acts, &y.zip(&target, |a, b| a - b));
        for (pi, k) in [(0, 3), (1, 2), (2, 5), (4, 1), (5, 0)] {
            let orig = p[pi].data[k];
            p[pi].data[k] = orig + 1e-2;
            let up = loss(&p);
            p[pi].data[k] = orig - 1e-2;
            let down = loss(&p);
            p[pi].data[k] = orig;
            let num = (up - down) / 2e-2;
            assert!(
                (num - g[pi].data[k] as f64).abs() < 2e-3 * (1.0 + num.abs()),
                "param {pi}[{k}]: {num} vs {}",
                g[pi].data[k]
            );
        }
    }

    #[test]
    fn growing_keeps_what_the_brain_does() {
        let mut rng = Rng::new(2);
        let p = init_mlp(&[6, 8, 8, 3], &mut rng, 0.3);
        let x = rand_t(&[10, 6], &mut rng);
        let (before, _) = forward(&p, &x);
        let grown = grow_mlp(&p, &[8, 8], &[12, 16, 16], &mut rng);
        assert_eq!(
            grown.iter().map(|t| t.shape.clone()).collect::<Vec<_>>(),
            vec![vec![6, 12], vec![12], vec![12, 16], vec![16], vec![16, 16], vec![16], vec![16, 3], vec![3]]
        );
        let (after, _) = forward(&grown, &x);
        let worst = before.data.iter().zip(&after.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.05, "grown brain differs by {worst}"); // the new layer is tanh(0.2x)/0.2, not exactly x
        let wider = grow_mlp(&p, &[8, 8], &[12, 16], &mut rng);
        let (w, _) = forward(&wider, &x);
        assert!(before.data.iter().zip(&w.data).all(|(a, b)| (a - b).abs() < 1e-5), "wider layers change nothing");
        assert!(can_grow(&[128, 128], &[128, 256, 256]) && !can_grow(&[128, 128], &[64, 128]));
        assert!(!can_grow(&[128], &[128, 256, 128]));
    }
}
