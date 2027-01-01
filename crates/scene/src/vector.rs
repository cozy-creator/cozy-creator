pub(crate) type V = [f64; 3];

pub(crate) fn add(a: V, b: V, k: f64) -> V {
    [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
}

pub(crate) fn sub(a: V, b: V) -> V {
    add(a, b, -1.)
}

pub(crate) fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(crate) fn length(a: V) -> f64 {
    dot(a, a).sqrt()
}

/// Nothing stays nothing.
pub(crate) fn unit(a: V) -> V {
    let l = length(a);
    if l > 0. { a.map(|v| v / l) } else { a }
}

pub(crate) fn mix(a: f64, b: f64, k: f64) -> f64 {
    a + (b - a) * k
}

pub(crate) fn mix3(a: V, b: V, k: f64) -> V {
    std::array::from_fn(|i| mix(a[i], b[i], k))
}

pub(crate) fn ease(k: f64) -> f64 {
    k * k * (3. - 2. * k)
}

/// Somebody turned by `turn`: ahead of them, and to their left.
pub(crate) fn ways(turn: f64) -> (V, V) {
    let (s, c) = turn.to_radians().sin_cos();
    ([s, -c, 0.], [c, s, 0.])
}
