use crate::draw::{Drawing, View};
use crate::figures::Mesh;
use crate::seen::What;
use crate::{Camera, Checked};

/// Who or what each point of a small picture shows: for who chooses a camera by what it would show.
pub struct Glance {
    pub width: usize,
    pub height: usize,
    shows: Vec<Option<What>>,
    near: Vec<f32>,
}

impl Checked {
    /// A room, one of the Scene's, at second `t`, glanced at.
    pub fn glance(&self, room: usize, t: f64, camera: &Camera, width: usize, height: usize) -> Glance {
        let mesh = Mesh::of(self, &self.now(room, t), room, camera.pos);
        let drawing = Drawing::of(&mesh, View::new(camera, width, height));
        let shows = (0..width * height).map(|point| drawing.shows(point, &mesh).map(|front| front.part.of())).collect();
        Glance { width, height, shows, near: drawing.near }
    }
}

impl Glance {
    /// None: nothing is there, or it's outside of the picture.
    pub fn at(&self, across: i64, down: i64) -> Option<What> {
        self.shows[self.point(across, down)?]
    }

    /// How far away what's seen there is, in metres.
    pub fn far(&self, across: i64, down: i64) -> f64 {
        self.point(across, down).map_or(f64::INFINITY, |point| 1. / f64::from(self.near[point]))
    }

    /// What each point shows, row by row.
    pub fn all(&self) -> impl Iterator<Item = Option<What>> {
        self.shows.iter().copied()
    }

    fn point(&self, across: i64, down: i64) -> Option<usize> {
        let (x, y) = (usize::try_from(across).ok()?, usize::try_from(down).ok()?);
        (x < self.width && y < self.height).then_some(y * self.width + x)
    }
}

impl Camera {
    /// Where a point of the room is in this camera's picture, across and down, and how many metres ahead: behind the camera it's below 0.
    pub fn point(&self, p: [f64; 3], width: usize, height: usize) -> [f64; 3] {
        let view = View::new(self, width, height);
        let seen = view.seen(p);
        let [x, y, _] = view.point(seen);
        [x, y, seen[2]]
    }
}
