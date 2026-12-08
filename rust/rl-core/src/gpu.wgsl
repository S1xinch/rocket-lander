// PPO learning on the graphics card (rl-core/src/gpu.rs). Everything lives in one big f32 buffer; each dispatch
// gets its offsets (counted in f32s) and sizes from a uniform slot.

struct P {
    u: array<vec4<u32>, 6>,
    f: vec4<f32>,
}

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<uniform> p: P;

fn U(i: u32) -> u32 {
    return p.u[i / 4u][i % 4u];
}

// tanh that stays finite for big inputs on every backend
fn tanh_(x: f32) -> f32 {
    let e = exp(-2.0 * min(abs(x), 20.0));
    return sign(x) * (1.0 - e) / (1.0 + e);
}

// ---- C[m, n] = alpha * op(A) op(B) + beta * C, then an optional epilogue
// u: 0 m, 1 n, 2 k, 3 flags (1 = A transposed, 2 = B transposed, 4..: epilogue 0 none, 1 bias + tanh, 2 bias,
//    3 times (1 - aux^2)), 4 a, 5 b, 6 c, 7 aux; f: 0 alpha, 1 beta
// Each workgroup makes a 64 x 64 block of C; each thread a 4 x 4 piece of it, from 16-wide slices of A and B
// staged in workgroup memory.
var<workgroup> SA: array<f32, 1024>; // [64 rows][16]
var<workgroup> SB: array<f32, 1024>; // [16][64 cols]

fn a_at(i: u32, l: u32) -> f32 {
    if ((U(3) & 1u) != 0u) {
        return X[U(4) + l * U(0) + i];
    }
    return X[U(4) + i * U(2) + l];
}

fn b_at(l: u32, j: u32) -> f32 {
    if ((U(3) & 2u) != 0u) {
        return X[U(5) + j * U(2) + l];
    }
    return X[U(5) + l * U(1) + j];
}

@compute @workgroup_size(16, 16)
fn gemm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let m = U(0);
    let n = U(1);
    let k = U(2);
    let tid = lid.y * 16u + lid.x;
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;
    var acc: array<f32, 16>;
    for (var t = 0u; t < k; t += 16u) {
        for (var q = 0u; q < 4u; q++) {
            let e = tid + q * 256u;
            let ar = row0 + e / 16u;
            let ac = t + e % 16u;
            var av = 0.0;
            if (ar < m && ac < k) {
                av = a_at(ar, ac);
            }
            SA[e] = av;
            let bk = t + e / 64u;
            let bc = col0 + e % 64u;
            var bv = 0.0;
            if (bk < k && bc < n) {
                bv = b_at(bk, bc);
            }
            SB[e] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {
            var av: array<f32, 4>;
            var bv: array<f32, 4>;
            for (var i = 0u; i < 4u; i++) {
                av[i] = SA[(lid.y * 4u + i) * 16u + kk];
                bv[i] = SB[kk * 64u + lid.x * 4u + i];
            }
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    acc[i * 4u + j] += av[i] * bv[j];
                }
            }
        }
        workgroupBarrier();
    }
    let epi = U(3) >> 2u;
    for (var i = 0u; i < 4u; i++) {
        let r = row0 + lid.y * 4u + i;
        for (var j = 0u; j < 4u; j++) {
            let c = col0 + lid.x * 4u + j;
            if (r < m && c < n) {
                let at = U(6) + r * n + c;
                var v = p.f.x * acc[i * 4u + j];
                if (p.f.y != 0.0) {
                    v += p.f.y * X[at];
                }
                if (epi == 1u || epi == 2u) {
                    v += X[U(7) + c];
                }
                if (epi == 1u) {
                    v = tanh_(v);
                }
                if (epi == 3u) {
                    let a = X[U(7) + r * n + c];
                    v *= 1.0 - a * a;
                }
                X[at] = v;
            }
        }
    }
}

// ---- out[c] = beta * out[c] + sum over rows of src[r * stride + c]
// u: 0 rows, 1 cols, 2 stride, 3 src, 4 dst; f: 1 beta
@compute @workgroup_size(64)
fn colsum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= U(1)) {
        return;
    }
    var s = 0.0;
    for (var r = 0u; r < U(0); r++) {
        s += X[U(3) + r * U(2) + c];
    }
    var v = s;
    if (p.f.y != 0.0) {
        v += p.f.y * X[U(4) + c];
    }
    X[U(4) + c] = v;
}

// ---- dst[r, c] = src[idx[r], c] (+ noise[r, c] when u5 != 0)
// u: 0 rows, 1 cols, 2 src, 3 idx (u32 bits), 4 dst, 5 use noise, 6 noise
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let e = gid.x + gid.y * nw.x * 256u;
    let cols = U(1);
    if (e >= U(0) * cols) {
        return;
    }
    let r = e / cols;
    let c = e % cols;
    let src = bitcast<u32>(X[U(3) + r]);
    var v = X[U(2) + src * cols + c];
    if (U(5) != 0u) {
        v += X[U(6) + e];
    }
    X[U(4) + e] = v;
}

// ---- PPO clipped loss, value loss and the CAPS smoothness terms, one row each (ppo.rs losses_and_grads).
// u: 0 rows, 1 act dim, 2 mu, 3 act, 4 old logp, 5 adv, 6 ret, 7 value, 8 log_std, 9 d_mu, 10 S (per-row sums,
//    width act dim + 6), 11 d_value, 12 caps on, 13 mu_next, 14 mu_nudged, 15 has_next, 16 d_mu_next,
//    17 d_mu_nudged, 18 clip as f32 bits, 19 caps time weight bits, 20 caps space weight bits
const LOG_2PI: f32 = 1.8378770664093453;

@compute @workgroup_size(64)
fn ppo_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let b = U(0);
    if (r >= b) {
        return;
    }
    let n = U(1);
    let bf = f32(b);
    let w = n + 6u;
    let s = U(10) + r * w;
    var z2 = 0.0;
    var ls_sum = 0.0;
    for (var k = 0u; k < n; k++) {
        let ls = X[U(8) + k];
        let z = (X[U(3) + r * n + k] - X[U(2) + r * n + k]) / exp(ls);
        z2 += z * z;
        ls_sum += ls;
    }
    let logp = -0.5 * z2 - ls_sum - 0.5 * f32(n) * LOG_2PI;
    let ratio = exp(logp - X[U(4) + r]);
    let clip = bitcast<f32>(U(18));
    let adv = X[U(5) + r];
    let s1 = ratio * adv;
    let s2 = clamp(ratio, 1.0 - clip, 1.0 + clip) * adv;
    var use_ = 0.0;
    if (s1 <= s2) {
        use_ = 1.0;
    }
    let d_logp = -(use_ * adv * ratio) / bf;
    for (var k = 0u; k < n; k++) {
        let sd = exp(X[U(8) + k]);
        let z = (X[U(3) + r * n + k] - X[U(2) + r * n + k]) / sd;
        X[U(9) + r * n + k] = d_logp * z / sd;
        X[s + k] = d_logp * (z * z - 1.0);
    }
    X[s + n] = min(s1, s2);
    X[s + n + 1u] = select(0.0, 1.0, abs(ratio - 1.0) > clip);
    X[s + n + 2u] = (ratio - 1.0) - log(ratio);
    let dv = X[U(7) + r] - X[U(6) + r];
    X[s + n + 3u] = dv * dv;
    X[U(11) + r] = 0.5 * dv / bf;
    var t2 = 0.0;
    var n2 = 0.0;
    if (U(12) != 0u) {
        let ct = bitcast<f32>(U(19));
        let cs = bitcast<f32>(U(20));
        let hn = X[U(15) + r];
        for (var k = 0u; k < n; k++) {
            let mu = X[U(2) + r * n + k];
            let d = (mu - X[U(13) + r * n + k]) * hn;
            let ds = X[U(14) + r * n + k] - mu;
            t2 += d * d;
            n2 += ds * ds;
            let g = 2.0 * ct * d / bf;
            let gs = 2.0 * cs * ds / bf;
            X[U(9) + r * n + k] += g - gs;
            X[U(16) + r * n + k] = -g;
            X[U(17) + r * n + k] = gs;
        }
    }
    X[s + n + 4u] = t2;
    X[s + n + 5u] = n2;
}

// ---- whole-gradient norm, then the clip factor at X[u2] (one workgroup)
// u: 0 start, 1 length, 2 out; f: 0 max norm
var<workgroup> SQ: array<f32, 256>;

@compute @workgroup_size(256)
fn grad_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
    var s = 0.0;
    for (var i = lid.x; i < U(1); i += 256u) {
        let g = X[U(0) + i];
        s += g * g;
    }
    SQ[lid.x] = s;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lid.x < h) {
            SQ[lid.x] += SQ[lid.x + h];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let norm = sqrt(SQ[0]);
        X[U(2)] = select(1.0, p.f.x / norm, norm > p.f.x);
    }
}

// ---- Adam step on every weight (nn.rs Adam::step), gradients scaled by the clip factor
// u: 0 params, 1 grads, 2 m, 3 v, 4 length, 5 clip factor, 6 b1 bits, 7 b2 bits, 8 eps bits;
// f: 0 lr, 1 1 - b1^t, 2 1 - b2^t
@compute @workgroup_size(256)
fn adam(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= U(4)) {
        return;
    }
    let b1 = bitcast<f32>(U(6));
    let b2 = bitcast<f32>(U(7));
    let g = X[U(1) + i] * X[U(5)];
    let m = X[U(2) + i] * b1 + (1.0 - b1) * g;
    let v = X[U(3) + i] * b2 + (1.0 - b2) * g * g;
    X[U(2) + i] = m;
    X[U(3) + i] = v;
    X[U(0) + i] -= p.f.x * (m / p.f.y) / (sqrt(v / p.f.z) + bitcast<f32>(U(8)));
}

// ---- one layer for Evolution's rockets, each with its own nudged weights (gpu.rs Population)
// u: 0 rockets, 1 in, 2 out, 3 x, 4 y, 5 weights, 6 weight nudges [half][in * out], 7 biases, 8 bias nudges
//    [half][out], 9 half, 10 tanh; f: 0 sigma
@compute @workgroup_size(256)
fn pop_layer(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let e = gid.x + gid.y * nw.x * 256u;
    let din = U(1);
    let dout = U(2);
    if (e >= U(0) * dout) {
        return;
    }
    let j = e / dout;
    let o = e % dout;
    let half = U(9);
    var s = 0.0;
    var kj = 0u;
    if (j < 2u * half) {
        kj = j % half;
        s = select(-p.f.x, p.f.x, j < half);
    }
    var acc = X[U(7) + o] + s * X[U(8) + kj * dout + o];
    let ew = U(6) + kj * din * dout;
    for (var i = 0u; i < din; i++) {
        let w = X[U(5) + i * dout + o] + s * X[ew + i * dout + o];
        acc += X[U(3) + j * din + i] * w;
    }
    if (U(10) != 0u) {
        acc = tanh_(acc);
    }
    X[U(4) + e] = acc;
}
