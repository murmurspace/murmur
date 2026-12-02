//! Выбор бэкенда Burn.
//!
//! Приоритет фич: `cuda` > `wgpu` > `ndarray` (SPEC §13.1: CUDA через CubeCL,
//! при этом CubeCL — alpha, поэтому версия пинится в workspace, а не здесь).
//! Ровно один бэкенд выбирается `cfg`, остальные ветки не компилируются, поэтому
//! в бинаре нет «мёртвых» типов устройств.
//!
//! Всё остальное в CLI параметризовано двумя алиасами:
//!
//! * [`Inner`] — бэкенд без autodiff (инференс, оценка, загрузка чекпоинтов);
//! * [`Train`] — `Autodiff<Inner>` (обучение).
//!
//! `Autodiff<B>` в Burn сохраняет `Device` внутреннего бэкенда, поэтому одно и
//! то же значение [`Device`] годится и для обучения, и для валидации.

use anyhow::{bail, Result};
use burn::tensor::backend::Backend;

#[cfg(feature = "cuda")]
/// Бэкенд инференса: CUDA (CubeCL).
pub type Inner = burn::backend::Cuda;

#[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
/// Бэкенд инференса: WGPU (переносимый GPU-путь).
pub type Inner = burn::backend::Wgpu;

#[cfg(all(not(feature = "cuda"), not(feature = "wgpu"), feature = "ndarray"))]
/// Бэкенд инференса: NdArray (CPU).
pub type Inner = burn::backend::NdArray;

#[cfg(all(
    not(feature = "cuda"),
    not(feature = "wgpu"),
    not(feature = "ndarray")
))]
compile_error!(
    "не выбран ни один бэкенд Burn: используйте --features ndarray | wgpu | cuda"
);

/// Бэкенд обучения: autodiff поверх выбранного.
pub type Train = burn::backend::Autodiff<Inner>;

/// Устройство выбранного бэкенда.
pub type Device = <Inner as Backend>::Device;

/// Имя выбранного бэкенда для логов и отчётов.
pub const BACKEND_NAME: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "wgpu") {
    "wgpu"
} else {
    "ndarray"
};

/// Тип устройства из командной строки.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum DeviceKind {
    /// CPU-устройство.
    Cpu,
    /// GPU-устройство (первое доступное).
    Gpu,
}

impl std::fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Gpu => write!(f, "gpu"),
        }
    }
}

/// Получить устройство выбранного бэкенда.
///
/// Для `ndarray` GPU не существует — это ошибка, а не молчаливый откат на CPU:
/// иначе отчёт об эффективности (SPEC §12) был бы измерен не на том железе.
#[cfg(all(not(feature = "cuda"), not(feature = "wgpu"), feature = "ndarray"))]
pub fn device(kind: DeviceKind) -> Result<Device> {
    match kind {
        DeviceKind::Cpu => Ok(burn::backend::ndarray::NdArrayDevice::Cpu),
        DeviceKind::Gpu => bail!(
            "бэкенд ndarray не имеет GPU-устройства: соберите с --features wgpu или --features cuda"
        ),
    }
}

#[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
pub fn device(_kind: DeviceKind) -> Result<Device> {
    // WGPU сам выбирает адаптер; `Cpu` здесь означает «программный адаптер по
    // умолчанию», а не отдельное устройство Burn.
    Ok(burn::backend::wgpu::WgpuDevice::default())
}

#[cfg(feature = "cuda")]
pub fn device(_kind: DeviceKind) -> Result<Device> {
    Ok(burn::backend::cuda::CudaDevice::default())
}
