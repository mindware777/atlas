use ash::vk;
use std::fmt;

#[derive(Debug)]
pub enum GpuError {
    Vk { what: &'static str, result: vk::Result },
    Msg(String),
}

pub type Result<T, E = GpuError> = std::result::Result<T, E>;

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Vk { what, result } => write!(f, "{what} failed: {result}"),
            GpuError::Msg(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<String> for GpuError {
    fn from(s: String) -> Self {
        GpuError::Msg(s)
    }
}

/// Attaches the failing call's name to a `vk::Result` error.
pub trait VkResultExt<T> {
    fn ctx(self, what: &'static str) -> Result<T>;
}

impl<T> VkResultExt<T> for std::result::Result<T, vk::Result> {
    fn ctx(self, what: &'static str) -> Result<T> {
        self.map_err(|result| GpuError::Vk { what, result })
    }
}
