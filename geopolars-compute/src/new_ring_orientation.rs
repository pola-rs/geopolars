const_enum!(
    /// Which way a kernel turns the rings it makes.
    /// Implements `new_ring_orientation`, which `geopolars/docs/source/reference/common_arguments.rst` documents.
    #[derive(Default)]
    pub enum NewRingOrientation {
        #[default]
        Keep,
        Ccw,
        Cw,
    }
);

const_enum!(
    /// Whether the holes that [enum@NewRingOrientation] orients run against the exterior or along it.
    /// Implements `new_holes`, which `geopolars/docs/source/reference/common_arguments.rst` documents.
    #[derive(Default)]
    pub enum NewHoles {
        #[default]
        Opposite,
        Same,
    }
);

/// Which way a ring runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Orientation {
    Cw,
    Ccw,
}

/// Which way the exteriors and the holes of polygons run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GeometryOrientation {
    pub outer: Orientation,
    pub holes: Orientation,
}

impl NewRingOrientation {
    /// The orientation `self` and `new_holes` ask for.
    /// `None` for [NewRingOrientation::Keep], which keeps the rings as they are.
    pub fn target(self, new_holes: NewHoles) -> Option<GeometryOrientation> {
        let (outer, opposite) = match self {
            NewRingOrientation::Keep => return None,
            NewRingOrientation::Ccw => (Orientation::Ccw, Orientation::Cw),
            NewRingOrientation::Cw => (Orientation::Cw, Orientation::Ccw),
        };
        let holes = match new_holes {
            NewHoles::Opposite => opposite,
            NewHoles::Same => outer,
        };
        Some(GeometryOrientation { outer, holes })
    }
}
