const_enum!(
    /// What happens with an empty part added to a geometry.
    /// Implements `empty_parts` of the Python `add_parts`.
    pub enum EmptyParts {
        Keep,
        Drop,
    }
);
