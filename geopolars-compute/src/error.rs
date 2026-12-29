use std::convert::Infallible;
use std::fmt;

use geopolars_views::MIN_RING_VERTICES;
use proj::ProjError;
#[cfg(feature = "native")]
use traj_dist_rs::{TrajDistError, TrajectoryLocation};

#[cfg(any(feature = "native", feature = "geos", feature = "rsgeo"))]
use crate::OnRowError;

/// An error from one of the kernels of this crate.
#[derive(Debug)]
pub enum GeoComputeError {
    /// A coordinate PROJ could not reproject.
    Reproject {
        position: (f64, f64),
        /// Whether PROJ failed as the best operation of an [`Accuracy::Best`](crate::proj::Accuracy::Best) transformation could not be used.
        best_unavailable: bool,
        source: ProjError,
    },
    /// A transformation PROJ could not create.
    Transformation {
        from: String,
        to: String,
        message: String,
    },
    /// A transformation with [`Accuracy::Best`](crate::proj::Accuracy::Best), whose best operation needs grids PROJ cannot find.
    MissingGrids {
        from: String,
        to: String,
        /// The file name of each grid, as PROJ knows it.
        grids: Vec<String>,
    },
    /// A transformation with [`Accuracy::Best`](crate::proj::Accuracy::Best), for which PROJ only has ballpark operations.
    NoAccurateOperation {
        from: String,
        to: String,
    },
    /// A linestring that has to be a ring, but is not one.
    NotARing {
        vertices: usize,
    },
    /// A ring that has to be closed or empty, but is neither.
    NotClosed {
        vertices: usize,
    },
    /// A coordinate with a NaN or infinite x or y, which GEOS cannot take.
    GeosNotFinite {
        position: (f64, f64),
    },
    /// A ring whose ends at `position` are the same in x and y only because a NaN equals a NaN.
    /// GEOS compares them with `==`, so it does not take the ring as closed.
    GeosNanRingEnds {
        position: (f64, f64),
    },
    /// A coordinate with a NaN or infinite value where a native kernel needs a finite one.
    NotFiniteCoordinate {
        x: f64,
        y: f64,
        z: Option<f64>,
        m: Option<f64>,
    },
    NotFiniteDistance {
        distance: f64,
    },
    /// A negative distance for a buffer of one side, whose side is not given by the sign.
    NegativeOneSidedDistance {
        distance: f64,
    },
    /// A result in several parts, where only one fits.
    Split {
        parts: usize,
    },
    /// A hole with vertices for a polygon with an empty exterior.
    HoleInEmptyExterior,
    /// A convex hull that encloses nothing.
    HullEnclosesNothing,
    /// A coordinate at `position` outside `bounds`, the `[xmin, ymin, xmax, ymax]` of its CRS.
    OutOfBounds {
        position: (f64, f64),
        bounds: [f64; 4],
    },
    /// A geometry with vertices but without the length or area its centroid is weighted by,
    /// or with one that rounds to 0 as an `f64`.
    CentroidWithoutWeight {
        weighed_by: CentroidWeight,
        /// Whether it has a z that `weighing_method="footprint"` ignores,
        /// so that `weighing_method="3d"` might give it a weight.
        suggest_3d: bool,
    },
    /// A polygon whose holes take out more area than its exterior holds.
    HolesExceedExterior,
    /// A trajectory distance row failed.
    #[cfg(feature = "native")]
    TrajectoryDistance {
        /// The zero-based row within the output chunk the kernel was given.
        row: usize,
        /// The wrapped row failure, with input-side labels preserved.
        source: TrajectoryDistanceError,
    },
    /// A trajectory distance configuration the kernel refuses.
    #[cfg(feature = "native")]
    InvalidTrajectoryDistanceConfig {
        message: String,
    },
    #[cfg(feature = "geos")]
    Geos(geos::Error),
}

pub type GeoComputeResult<T> = Result<T, GeoComputeError>;

/// The detail of a failed trajectory distance row, owned by GeoPolars.
///
/// The trajectory distance library's error stays private to this crate, while
/// [`Display`](fmt::Display) and [`Error::source`](std::error::Error::source)
/// forward it and preserve input-side labels.
#[cfg(feature = "native")]
#[derive(Debug)]
pub struct TrajectoryDistanceError {
    inner: TrajDistError,
}

#[cfg(feature = "native")]
impl TrajectoryDistanceError {
    /// Wraps a trajectory distance library error.
    pub(crate) fn new(inner: TrajDistError) -> Self {
        Self { inner }
    }

    /// Swaps the input-side labels when a right-hand broadcast measured the
    /// single second input as the first trajectory.
    pub(crate) fn swapped_inputs(self) -> Self {
        let inner = match self.inner {
            TrajDistError::InvalidTrajectory { location, issue } => {
                let location = match location {
                    TrajectoryLocation::FirstInput => TrajectoryLocation::SecondInput,
                    TrajectoryLocation::SecondInput => TrajectoryLocation::FirstInput,
                    other => other,
                };
                TrajDistError::InvalidTrajectory { location, issue }
            }
            other => other,
        };
        Self { inner }
    }

    #[cfg(test)]
    pub(crate) fn upstream(&self) -> &TrajDistError {
        &self.inner
    }

    #[cfg(test)]
    pub(crate) fn into_upstream(self) -> TrajDistError {
        self.inner
    }
}

#[cfg(feature = "native")]
impl fmt::Display for TrajectoryDistanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

#[cfg(feature = "native")]
impl std::error::Error for TrajectoryDistanceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(&self.inner)
    }
}

/// The length of a linestring or the area of a polygon, which its centroid is weighted by.
#[derive(Clone, Copy, Debug)]
pub enum CentroidWeight {
    Length,
    Area,
}

impl CentroidWeight {
    fn name(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Area => "area",
        }
    }
}

/// The result of one row, or `None` if it failed and `on_row_error=`[OnRowError::Null].
#[cfg(any(feature = "native", feature = "geos", feature = "rsgeo"))]
#[inline(always)]
pub(crate) fn row_or_null<T, E>(
    result: Result<Option<T>, E>,
    on_row_error: OnRowError,
) -> Result<Option<T>, E> {
    match result {
        Err(_) if on_row_error == OnRowError::Null => Ok(None),
        result => result,
    }
}

impl fmt::Display for GeoComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reproject {
                position: (x, y),
                best_unavailable,
                source,
            } => {
                write!(f, "failed to reproject ({x}, {y}): {source}")?;
                if *best_unavailable {
                    // TODO: Name the grid, and say why it cannot be read.
                    // PROJ only logs that, so it needs a log handler on the context.
                    write!(
                        f,
                        "; with `accuracy=\"best\"`, this may be a grid PROJ found but cannot read, \
                        such as a GeoTIFF one, which GeoPolars cannot read yet. \
                        Pass `accuracy=\"any\"` to accept a less accurate operation"
                    )?;
                }
                Ok(())
            }
            Self::Transformation { from, to, message } => {
                write!(f, "cannot reproject from {from} to {to}: {message}")
            }
            // Once grids can be used (see the TODO in `check_best_usable` in `proj.rs`),
            // this should point to how to get them, such as downloading them or putting them on `PROJ_DATA`.
            Self::MissingGrids { from, to, grids } => write!(
                f,
                "cannot reproject from {from} to {to} as accurately as PROJ knows how: \
                that needs the grids {}, which PROJ cannot find. \
                GeoPolars cannot read GeoTIFF grids (.tif) yet; \
                a grid in an older format (such as .gsb or .gtx) does work from a directory on `PROJ_DATA`, \
                under its old name. \
                Pass `accuracy=\"any\"` to accept a less accurate operation, \
                which may ignore part of the datum shift, or a geoid in z",
                grids.join(", ")
            ),
            Self::NoAccurateOperation { from, to } => write!(
                f,
                "cannot reproject from {from} to {to} accurately: \
                PROJ only knows a ballpark operation, which ignores any datum shift. \
                Pass `accuracy=\"any\"` to accept it"
            ),
            Self::NotARing { vertices } => write!(
                f,
                "expects rings (at least {MIN_RING_VERTICES} vertices, the last at the first), \
                got a linestring of {vertices} vertices that is not one"
            ),
            Self::NotClosed { vertices } => write!(
                f,
                "expects closed rings (the last vertex at the first) or empty ones, \
                got a ring of {vertices} vertices that is not closed"
            ),
            Self::GeosNotFinite { position: (x, y) } => write!(
                f,
                "GEOS expects finite x and y, got ({x}, {y}). \
                GEOS does not support empty points inside a geometry"
            ),
            Self::GeosNanRingEnds { position: (x, y) } => write!(
                f,
                "GEOS cannot close a ring whose ends are ({x}, {y}). \
                GeoPolars takes these ends as the same in x and y, \
                as a NaN is equal to a NaN in Polars."
            ),
            Self::NotFiniteCoordinate { x, y, z, m } => {
                write!(f, "expects finite coordinates, got ({x}, {y}")?;
                for value in [z, m].into_iter().flatten() {
                    write!(f, ", {value}")?;
                }
                write!(f, ")")
            }
            Self::NotFiniteDistance { distance } => {
                write!(f, "expects a finite distance, got: {distance}")
            }
            Self::NegativeOneSidedDistance { distance } => write!(
                f,
                "a buffer of one side expects a distance of at least 0, got: {distance}"
            ),
            Self::Split { parts } => write!(
                f,
                "the result split into {parts} parts, which a single geometry cannot hold; \
                set `promote_to_multi` to \"auto\" or \"always\" to get a multi kind"
            ),
            Self::HoleInEmptyExterior => write!(
                f,
                "a polygon with an empty exterior got a hole with vertices, which is not valid OGC; \
                set `empty_polygon_exterior` to \"null\", \"empty\" or \"keep\" not to raise"
            ),
            Self::HullEnclosesNothing => write!(
                f,
                "the convex hull encloses nothing, as every vertex is on one point or one line! \
                set `degenerate_hulls` to \"null\" or \"empty\" not to raise"
            ),
            Self::OutOfBounds {
                position: (x, y),
                bounds: [xmin, ymin, xmax, ymax],
            } => write!(
                f,
                "({x}, {y}) lies outside the bounds of the CRS, \
                x from {xmin} to {xmax} and y from {ymin} to {ymax}; \
                set `on_out_of_bounds` to \"null\" or \"ignore\" not to raise"
            ),
            Self::CentroidWithoutWeight {
                weighed_by,
                suggest_3d,
            } => {
                let weight = weighed_by.name();
                let degenerate = match weighed_by {
                    CentroidWeight::Length => "every vertex on one spot",
                    CentroidWeight::Area => "every vertex on one line",
                };
                write!(
                    f,
                    "a centroid needs a geometry with {weight}, \
                    got one without (such as one with {degenerate}, \
                    or one too small for its {weight} to be held by a float)"
                )?;
                if *suggest_3d {
                    write!(
                        f,
                        "; a vertical geometry only has {weight} with `weighing_method=\"3d\"`"
                    )?;
                }
                Ok(())
            }
            Self::HolesExceedExterior => write!(
                f,
                "a centroid needs a geometry with area, got one whose holes take out more area \
                than its exterior holds, which is not valid OGC"
            ),
            #[cfg(feature = "native")]
            Self::TrajectoryDistance { row, source } => write!(
                f,
                "trajectory distance failed on row {row} within the output chunk: {source}"
            ),
            #[cfg(feature = "native")]
            Self::InvalidTrajectoryDistanceConfig { message } => write!(
                f,
                "invalid trajectory distance configuration: {message}"
            ),
            #[cfg(feature = "geos")]
            Self::Geos(source) => write!(f, "{source}"),
        }
    }
}

impl std::error::Error for GeoComputeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Reproject { source, .. } => Some(source),
            Self::Transformation { .. }
            | Self::MissingGrids { .. }
            | Self::NoAccurateOperation { .. }
            | Self::NotARing { .. }
            | Self::NotClosed { .. }
            | Self::GeosNotFinite { .. }
            | Self::GeosNanRingEnds { .. }
            | Self::NotFiniteCoordinate { .. }
            | Self::NotFiniteDistance { .. }
            | Self::NegativeOneSidedDistance { .. }
            | Self::Split { .. }
            | Self::HoleInEmptyExterior
            | Self::HullEnclosesNothing
            | Self::OutOfBounds { .. }
            | Self::CentroidWithoutWeight { .. }
            | Self::HolesExceedExterior => None,
            #[cfg(feature = "native")]
            Self::TrajectoryDistance { source, .. } => Some(source),
            #[cfg(feature = "native")]
            Self::InvalidTrajectoryDistanceConfig { .. } => None,
            #[cfg(feature = "geos")]
            Self::Geos(source) => Some(source),
        }
    }
}

impl From<Infallible> for GeoComputeError {
    fn from(never: Infallible) -> Self {
        match never {}
    }
}

#[cfg(feature = "geos")]
impl From<geos::Error> for GeoComputeError {
    fn from(source: geos::Error) -> Self {
        Self::Geos(source)
    }
}
