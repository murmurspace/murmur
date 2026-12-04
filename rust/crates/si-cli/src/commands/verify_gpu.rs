//! Запуск `#[cube]`-ядер `si-kernels` на реальном устройстве (фича `cuda`).
//!
//! Этот модуль — вторая половина ворот G3 (`si verify-math`). Первая половина
//! сверяет SIMT-эталоны с `si-core` на CPU; здесь те же уравнения исполняются
//! PTX-кодом и сверяются с тем же эталоном. Транзитивность цепочки
//!
//! ```text
//! si_core (f64)  ==  simt (f32)  ==  cuda (CubeCL/f32)
//! ```
//!
//! и есть смысл разделения: если `simt` зелёный, а `cuda` — нет, виноват порт
//! ядра, а не формулы.
//!
//! ## Контракт запуска CubeCL 0.11.4 (то, что дороже всего выяснять заново)
//!
//! * `Client` берётся у рантайма: `cubecl::Device::default().client()`
//!   (`cubecl-0.11.4/src/device.rs:331-346`). В сборке с `cubecl/cuda`
//!   `Device::default()` — это CUDA-вариант;
//! * глобальные буферы передаются как `TensorArg`
//!   (`Tensor<F>: LaunchArg`, `RuntimeArg = TensorArg`); `TensorArg` строится
//!   из `Handle` + `Strides` + `Shape` небезопасной
//!   `TensorArg::from_raw_parts` (`frontend/container/tensor/launch.rs:161-174`) —
//!   контракт безопасности (совпадение раскладки с тем, как ядро индексирует
//!   память) держится здесь: все буферы — плотные row-major, индекс — плоский;
//! * длины (`dk`, `dv`, `c`) — обычные `u32`-аргументы, одна голова (`bh`)
//!   живёт в `ABSOLUTE_POS_Z`, поэтому буферы упакованы как `[BH, …]`;
//! * `Client::empty(size)` принимает **байты**, `Client::create_from_slice`
//!   принимает байты и возвращает `Handle`; чтение — `read_one(handle)`
//!   (`cubecl-runtime-0.11.4/src/client.rs:577-588, 338-340, 820-824`).
//!
//! ## Чего здесь нет
//!
//! `chunk_wu` и `chunk_out` не имеют `#[cube]`-реализации (в `cuda/mod.rs` их
//! нет: `W`/`E` не materialize-ятся, а выхода чанка на GPU не считает ни одно
//! ядро). Поэтому GPU-сверки для них нет — это осознанный SKIP с WARN, а не
//! «зелёная галочка»; закрывается вместе с ядром выхода (задача K-T2/K1).

use anyhow::{Context, Result};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::zspace::{Shape, Strides};

use si_kernels::cuda;

/// Тайл блока по осям `(i, j)`: та же раскладка `(i, j, bh)`, что в ядрах.
const TILE: u32 = 16;

/// Клиент CUDA и упаковка буферов для ядер `si-kernels`.
///
/// `Debug` не выводится: у `cubecl::client::Client` его нет (внутри — дескриптор
/// сервера), а печатать вместо имени устройства `{:?}` незачем — есть [`Gpu::name`].
pub struct Gpu {
    client: Client,
}

impl Gpu {
    /// Поднять клиент CUDA.
    ///
    /// Паника драйвера/рантайма (нет карты, нет nvrtc) превращается в `Err`,
    /// чтобы `verify-math` сказал «нет GPU» и продолжил CPU-часть, а не упал
    /// стектрейсом. В release-профиле стоит `panic = "abort"` (корневой
    /// `Cargo.toml`), поэтому там паника всё же оборвёт процесс — сообщение
    /// драйвера при этом видно, тихого отказа нет.
    pub fn open() -> Result<Self> {
        let client =
            std::panic::catch_unwind(|| cubecl::Device::default().client()).map_err(|_| {
                anyhow::anyhow!("рантайм CubeCL не поднялся (паника при создании клиента)")
            })?;
        Ok(Self { client })
    }

    /// Имя устройства (для отчёта).
    pub fn name(&self) -> String {
        self.client.name().to_string()
    }

    /// Загрузить плоский `f32`-буфер на устройство.
    fn upload(&self, data: &[f32]) -> Handle {
        self.client.create_from_slice(&to_bytes(data))
    }

    /// Выделить `n` неинициализированных `f32` на устройстве.
    fn alloc(&self, n: usize) -> Handle {
        self.client.empty(n * core::mem::size_of::<f32>())
    }

    /// Прочитать `n` элементов `f32` обратно.
    fn download(&self, handle: Handle, n: usize) -> Result<Vec<f32>> {
        let bytes = self
            .client
            .read_one(handle)
            .context("чтение буфера с устройства")?;
        Ok(from_bytes(&bytes, n))
    }

    /// Аргумент-тензор для launcher'а: плотный row-major, `len` элементов.
    ///
    /// # Safety-контракт `from_raw_parts`
    ///
    /// `Handle` выделен ровно под `len` элементов `f32`, раскладка плоская,
    /// strides — единичные: именно так ядра `si-kernels` индексируют память
    /// (`Tensor<F>: Deref<Target = [F]>`).
    fn arg(&self, handle: Handle, len: usize) -> TensorArg {
        unsafe { TensorArg::from_raw_parts(handle, Strides::new(&[1]), Shape::new([len])) }
    }

    /// `recurrent_step`: новое состояние и выход шага.
    ///
    /// Буферы: `q, k, u` — `[BH, dk]`, `wv` — `[BH, dv]`, `g` — `[BH]`,
    /// `state` — `[BH, dk, dv]` (только чтение). Возвращает `(next, out)`:
    /// `next` — `[BH, dk, dv]`, `out` — `[BH, dv]`. Ядро пишет новое состояние
    /// в отдельный буфер (см. документацию ядра: иначе гонка по столбцу).
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_step(
        &self,
        bh: usize,
        dk: usize,
        dv: usize,
        q: &[f32],
        k: &[f32],
        u: &[f32],
        wv: &[f32],
        g: &[f32],
        state: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let h_q = self.upload(q);
        let h_k = self.upload(k);
        let h_u = self.upload(u);
        let h_wv = self.upload(wv);
        let h_g = self.upload(g);
        let h_state = self.upload(state);
        let h_next = self.alloc(bh * dk * dv);
        let h_out = self.alloc(bh * dv);

        let (bh_a, dk_a, dv_a) = (bh as u32, dk as u32, dv as u32);
        cuda::recurrent_step::launch::<f32>(
            &self.client,
            CubeCount::new_3d(dk_a.div_ceil(TILE), dv_a.div_ceil(TILE), bh_a),
            CubeDim::new_2d(TILE, TILE),
            self.arg(h_q, bh * dk),
            self.arg(h_k, bh * dk),
            self.arg(h_u, bh * dk),
            self.arg(h_wv, bh * dv),
            self.arg(h_g, bh),
            self.arg(h_state, bh * dk * dv),
            self.arg(h_next.clone(), bh * dk * dv),
            self.arg(h_out.clone(), bh * dv),
            dk_a,
            dv_a,
        );

        let next = self.download(h_next, bh * dk * dv)?;
        let out = self.download(h_out, bh * dv)?;
        Ok((next, out))
    }

    /// `chunk_kkt`: `A` (`[BH, c, c]`) из `k`, `u` (`[BH, c, dk]`) и `sigma`.
    pub fn chunk_kkt(
        &self,
        bh: usize,
        c: usize,
        dk: usize,
        k: &[f32],
        u: &[f32],
        sigma: &[f32],
    ) -> Result<Vec<f32>> {
        let h_k = self.upload(k);
        let h_u = self.upload(u);
        let h_sigma = self.upload(sigma);
        let h_a = self.alloc(bh * c * c);

        let (c_a, dk_a) = (c as u32, dk as u32);
        cuda::chunk_kkt::launch::<f32>(
            &self.client,
            CubeCount::new_3d(c_a.div_ceil(TILE), c_a.div_ceil(TILE), bh as u32),
            CubeDim::new_2d(TILE, TILE),
            self.arg(h_k, bh * c * dk),
            self.arg(h_u, bh * c * dk),
            self.arg(h_sigma, bh * c),
            self.arg(h_a.clone(), bh * c * c),
            c_a,
            dk_a,
        );

        self.download(h_a, bh * c * c)
    }

    /// `solve_tril`: `T = (I + N)^{-1}` (`[BH, c, c]`) прямым ходом по столбцам.
    pub fn solve_tril(&self, bh: usize, c: usize, a: &[f32]) -> Result<Vec<f32>> {
        let h_a = self.upload(a);
        let h_t = self.alloc(bh * c * c);

        let c_a = c as u32;
        cuda::solve_tril::launch::<f32>(
            &self.client,
            // Один поток на столбец `j`: ось `x` — столбцы, ось `y` — батч-головы.
            CubeCount::new_2d(c_a.div_ceil(TILE), bh as u32),
            CubeDim::new_2d(TILE, 1),
            self.arg(h_a, bh * c * c),
            self.arg(h_t.clone(), bh * c * c),
            c_a,
        );

        self.download(h_t, bh * c * c)
    }

    /// `chunk_state_step`: `S' = e^{σ_last}(S + K̃ᵀ(U − W S))`.
    #[allow(clippy::too_many_arguments)]
    pub fn chunk_state_step(
        &self,
        bh: usize,
        c: usize,
        dk: usize,
        dv: usize,
        kt: &[f32],
        w: &[f32],
        u: &[f32],
        decay_last: &[f32],
        state: &[f32],
    ) -> Result<Vec<f32>> {
        let h_kt = self.upload(kt);
        let h_w = self.upload(w);
        let h_u = self.upload(u);
        let h_decay = self.upload(decay_last);
        let h_state = self.upload(state);
        let h_next = self.alloc(bh * dk * dv);

        let (c_a, dk_a, dv_a) = (c as u32, dk as u32, dv as u32);
        cuda::chunk_state_step::launch::<f32>(
            &self.client,
            CubeCount::new_3d(dk_a.div_ceil(TILE), dv_a.div_ceil(TILE), bh as u32),
            CubeDim::new_2d(TILE, TILE),
            self.arg(h_kt, bh * c * dk),
            self.arg(h_w, bh * c * dk),
            self.arg(h_u, bh * c * dv),
            self.arg(h_state, bh * dk * dv),
            self.arg(h_decay, bh),
            self.arg(h_next.clone(), bh * dk * dv),
            c_a,
            dk_a,
            dv_a,
        );

        self.download(h_next, bh * dk * dv)
    }
}

/// `f32` → байты (little-endian: и x86-64, и CUDA-хосты, где считается эталон).
fn to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Байты → `f32` (`n` элементов; хвост отбрасывается, но его и не ждём).
fn from_bytes(bytes: &[u8], n: usize) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_roundtrip() {
        let data = [0.0f32, 1.5, -2.25, 1e-8];
        let bytes = to_bytes(&data);
        assert_eq!(bytes.len(), data.len() * 4);
        assert_eq!(from_bytes(&bytes, data.len()), data);
    }
}
