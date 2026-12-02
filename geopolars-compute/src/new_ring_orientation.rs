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
    pub enum NewHoles {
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
    /// The way `self` asks the new rings to run.
    /// `None` for [NewRingOrientation::Keep], which keeps the rings as they are.
    pub fn orientation(self) -> Option<Orientation> {
        match self {
            NewRingOrientation::Keep => None,
            NewRingOrientation::Ccw => Some(Orientation::Ccw),
            NewRingOrientation::Cw => Some(Orientation::Cw),
        }
    }

    /// The way `self` and `new_holes` ask the exteriors and holes to run.
    /// `None` for [NewRingOrientation::Keep].
    pub fn target(self, new_holes: NewHoles) -> Option<GeometryOrientation> {
        let outer = self.orientation()?;
        let holes = match (new_holes, outer) {
            (NewHoles::Same, _) => outer,
            (NewHoles::Opposite, Orientation::Ccw) => Orientation::Cw,
            (NewHoles::Opposite, Orientation::Cw) => Orientation::Ccw,
        };
        Some(GeometryOrientation { outer, holes })
    }
}
