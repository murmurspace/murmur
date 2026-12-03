//! Выбор бэкенда Burn 0.22.
//!
//! В Burn 0.22 бэкенд больше **не** является generic-параметром тензора: тип
//! `Tensor<D>` не знает о железе, а выбор бэкенда живёт в рантаймовом
//! [`Device`] (`burn-tensor-0.22.1/src/device.rs:37-41`, `:97`). Поэтому весь CLI
//! работает с одним типом [`Device`], а не с алиасами `<Inner as Backend>::Device`.
//!
//! Приоритет фич (как и раньше): `cuda` > `wgpu` > `cpu` > `flex`. Ровно один
//! бэкенд выбирается `cfg`, остальные ветки не компилируются, поэтому в бинаре
//! нет «мёртвых» конструкторов устройств.
//!
//! Autodiff тоже переехал на устройство: обучение идёт на
//! `device.autodiff()` ([`train_device`]), а инференс/оценка — на обычном
//! устройстве. Тип у них один и тот же (`Autodiff` не меняет `Device`,
//! `burn-autodiff-0.22.1/src/backend.rs:29-31`), поэтому одно значение `Device`
//! годится и для обучения, и для валидации.

use anyhow::Result;
pub use burn::tensor::Device;

/// Имя выбранного бэкенда для логов и отчётов.
pub const BACKEND_NAME: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "wgpu") {
    "wgpu"
} else if cfg!(feature = "cpu") {
    "cpu"
} else if cfg!(feature = "flex") {
    "flex"
} else {
    "none"
};

#[cfg(not(any(
    feature = "cuda",
    feature = "wgpu",
    feature = "cpu",
    feature = "flex"
)))]
compile_error!(
    "не выбран ни один бэкенд Burn: используйте --features flex | cpu | wgpu | cuda"
);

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

/// Получить устройство выбранного бэкенда (без autodiff).
///
/// Для CPU-бэкендов `Gpu` — это ошибка, а не молчаливый откат: иначе отчёт об
/// эффективности (SPEC §12) был бы измерен не на том железе.
#[cfg(all(
    not(feature = "cuda"),
    not(feature = "wgpu"),
    not(feature = "cpu"),
    feature = "flex"
))]
pub fn device(kind: DeviceKind) -> Result<Device> {
    match kind {
        // `flex` — чистый Rust CPU-бэкенд, официальная замена `ndarray`
        // (`burn-tensor-0.22.1/src/device.rs:362-366`).
        DeviceKind::Cpu => Ok(Device::flex()),
        DeviceKind::Gpu => anyhow::bail!(
            "бэкенд flex не имеет GPU-устройства: соберите с --features cpu | wgpu | cuda"
        ),
    }
}

#[cfg(all(
    not(feature = "cuda"),
    not(feature = "wgpu"),
    feature = "cpu"
))]
pub fn device(kind: DeviceKind) -> Result<Device> {
    match kind {
        // CPU через CubeCL-рантайм (`burn-tensor-0.22.1/src/device.rs:334-337`).
        DeviceKind::Cpu => Ok(Device::cpu()),
        DeviceKind::Gpu => anyhow::bail!(
            "бэкенд cpu не имеет GPU-устройства: соберите с --features wgpu | cuda"
        ),
    }
}

#[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
pub fn device(_kind: DeviceKind) -> Result<Device> {
    // WGPU сам выбирает адаптер; `Cpu` здесь означает «программный/лучший
    // доступный адаптер по умолчанию», а не отдельное устройство Burn
    // (`burn-tensor-0.22.1/src/device.rs:433-444`).
    Ok(Device::wgpu(burn::tensor::DeviceKind::DefaultDevice))
}

#[cfg(feature = "cuda")]
pub fn device(kind: DeviceKind) -> Result<Device> {
    match kind {
        // Индекс 0 — первая CUDA-карта (`burn-tensor-0.22.1/src/device.rs:340-348`).
        DeviceKind::Gpu => Ok(Device::cuda(0)),
        // В cuda-сборке CPU-устройства нет вовсе: ветки выбираются `cfg`, и
        // единственный скомпилированный конструктор — `Device::cuda`. Молча
        // отдать GPU вместо `--device cpu` нельзя: замер «на CPU» оказался бы
        // замером на GPU, а такие числа в отчётах (SPEC §12: MFU, токены/с,
        // пик памяти) невозможно отличить от настоящих. Поэтому — ошибка с
        // точной инструкцией, что пересобрать.
        DeviceKind::Cpu => anyhow::bail!(
            "cpu недоступен в cuda-сборке, пересоберите без --features cuda \
             (например --no-default-features --features flex); \
             cuda-сборка содержит только GPU-устройство, а подмена его на --device cpu \
             сделала бы замеры на другом железе"
        ),
    }
}

/// Получить устройство обучения: то же устройство, но с включённым autodiff.
///
/// `Device::autodiff` идемпотентен и не даёт производных второго порядка
/// (`burn-tensor-0.22.1/src/device.rs:485-511`). Без этой функции
/// `require_grad`/`backward` паникуют в рантайме, а не падают на компиляции.
pub fn train_device(kind: DeviceKind) -> Result<Device> {
    let dev = device(kind)?;
    if !dev.is_autodiff() {
        tracing::debug!(backend = BACKEND_NAME, "включаю autodiff на устройстве");
    }
    Ok(dev.autodiff())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_name_is_known() {
        assert!(
            matches!(BACKEND_NAME, "cuda" | "wgpu" | "cpu" | "flex"),
            "BACKEND_NAME должен быть одним из известных бэкендов, получено: {BACKEND_NAME}"
        );
    }

    #[test]
    fn train_device_enables_autodiff() {
        // На CPU-бэкендах (flex/cpu) устройство создаётся без GPU.
        if cfg!(any(feature = "cuda", feature = "wgpu")) {
            return;
        }
        let dev = train_device(DeviceKind::Cpu).expect("CPU-устройство должно создаваться");
        assert!(dev.is_autodiff(), "train_device обязан включать autodiff");
    }
}
