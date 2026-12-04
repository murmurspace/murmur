//! Реестр ядер, их контракты и план запуска.
//!
//! Здесь нет GPU-кода: только описание того, **что** ядро должно считать,
//! сколько это стоит и с какой точностью сверяется. Такой реестр — часть
//! инженерной дисциплины проекта: любое ядро, добавленное без записи в
//! [`KERNELS`], не проходит `si-cli verify-math`.

/// Точность состояния (THEORY §2: state GDN-2 всегда в f32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// 32-битная плавающая точка — единственный допустимый вариант для state.
    F32,
}

/// Геометрия запуска (все размеры — рантайм, не const generics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Батч.
    pub batch: usize,
    /// Число голов.
    pub heads: usize,
    /// Размерность ключа/erase.
    pub dk: usize,
    /// Размерность значения.
    pub dv: usize,
    /// Длина последовательности.
    pub seq: usize,
    /// Размер чанка (для chunked-ядра).
    pub chunk: usize,
}

impl Shape {
    /// Полный размер state одного батча-головы.
    pub fn state_elems(&self) -> usize {
        self.dk * self.dv
    }

    /// Число батч-голов.
    pub fn bh(&self) -> usize {
        self.batch * self.heads
    }
}

/// Контракт ядра.
#[derive(Debug, Clone, Copy)]
pub struct KernelSpec {
    /// Имя (совпадает с именем функции-ядра и с именем функции в `simt`).
    pub name: &'static str,
    /// Уравнение словами (что именно считается).
    pub equation: &'static str,
    /// Ссылка на формальное определение: `файл::имя` в `lean/spatial_intel`.
    pub lean_ref: &'static str,
    /// Требуемая точность state.
    pub precision: Precision,
    /// Абсолютный допуск сверки с эталоном `si_core` (f64 → f32).
    pub tolerance: f64,
}

/// Все ядра, которые обязаны быть сверены.
pub const KERNELS: &[KernelSpec] = &[
    KernelSpec {
        name: "recurrent_step",
        equation: "S' = (I − k uᵀ)(e^g • S) + k wvᵀ;  o = S'ᵀ q",
        lean_ref: "DeltaRule::gdn2Step, readOut",
        precision: Precision::F32,
        tolerance: 2e-3,
    },
    KernelSpec {
        name: "chunk_kkt",
        equation: "A_ij = (u_i·k_j)·e^{σ_i−σ_j}, j < i",
        lean_ref: "Chunk::chunkA",
        precision: Precision::F32,
        tolerance: 2e-3,
    },
    KernelSpec {
        name: "solve_tril",
        equation: "T = (I + tril(A,−1))^{-1} (блочный обратный ход ≡ Σ (−N)^l)",
        lean_ref: "Warmup::nil_geom_inv, Chunk::chunkT",
        precision: Precision::F32,
        tolerance: 5e-3,
    },
    KernelSpec {
        name: "chunk_wu",
        equation: "W = T Ũ, U = T V",
        lean_ref: "Chunk::chunkWU",
        precision: Precision::F32,
        tolerance: 5e-3,
    },
    KernelSpec {
        name: "chunk_state_scan",
        equation: "S' = e^{σ_last} • (S + K̃ᵀ (U − W S))",
        lean_ref: "Chunk::chunkTransition, ChunkEquiv::chunked_eq_recurrent",
        precision: Precision::F32,
        tolerance: 5e-3,
    },
    KernelSpec {
        name: "chunk_out",
        equation: "o_j = e^{σ_j} • (Sᵀ q + Σ_{i≤j}(k̃_i·q)(U_i − W_i S))",
        lean_ref: "Chunk::chunkOut (C=1,2 доказано; общий C — численно)",
        precision: Precision::F32,
        tolerance: 5e-3,
    },
];

/// План запуска (для отладки и для отчёта о ресурсах).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchPlan {
    /// Сетка блоков.
    pub grid: [u32; 3],
    /// Потоки в блоке.
    pub block: [u32; 3],
    /// Разделяемая память, байт.
    pub shared_bytes: u32,
}

/// План для рекуррентного шага: один поток на элемент `(i, j)` матрицы state.
///
/// Раскладка: блок `(i-block × j-block)`, каждый поток обновляет один элемент
/// `S[i][j]`; `k`, `u`, `wv`, `g` лежат в разделяемой памяти.
pub fn plan_recurrent_step(shape: Shape) -> LaunchPlan {
    let bx = 16u32;
    let by = 16u32;
    let gx = shape.dk.div_ceil(bx as usize) as u32;
    let gy = shape.dv.div_ceil(by as usize) as u32;
    let shared = 4
        * (
            shape.dk * 4        // k (f32)
        + shape.dk * 4      // u
        + shape.dv * 4      // wv
        + 4
            // g
        ) as u32;
    LaunchPlan {
        grid: [gx.max(1), gy.max(1), shape.bh() as u32],
        block: [bx, by, 1],
        shared_bytes: shared,
    }
}

/// План для chunked-ядра: один блок на чанк, под-чанки 16×16 внутри.
pub fn plan_chunked(shape: Shape) -> LaunchPlan {
    let sub = 16u32;
    let n_chunks = shape.seq.div_ceil(shape.chunk.max(1)) as u32;
    let shared = 4
        * (
            shape.chunk * shape.dk * 4   // K̃
        + shape.chunk * shape.dk * 4 // Ũ
        + shape.chunk * shape.dv * 4 // V
        + shape.chunk * shape.chunk * 4
            // A/T в под-чанке (тайлится)
        ) as u32;
    LaunchPlan {
        grid: [n_chunks.max(1), shape.bh() as u32, 1],
        block: [sub, sub, 1],
        shared_bytes: shared,
    }
}

/// Оценка FLOPs chunked-пути на одну батч-голову (порядок величины).
///
/// Считаем доминирующие члены:
/// * KKT: `S·C·dK`;
/// * solve: `S/C · C³/3 ≈ S·C²/3`;
/// * `W`, `U`: `2·S·C·max(dK,dV)`;
/// * scan: `S/C · C·dK·dV`;
/// * выход: `S·C·dV` (intra) + `S·dK·dV` (inter).
pub fn flops_chunked(shape: Shape) -> u64 {
    let s = shape.seq as u64;
    let c = shape.chunk.max(1) as u64;
    let dk = shape.dk as u64;
    let dv = shape.dv as u64;

    let kkt = s * c * dk;
    let solve = s * c * c / 3;
    let wu = 2 * s * c * dk.max(dv);
    let scan = (s / c) * c * dk * dv;
    let out = s * c * dv + s * dk * dv;

    2 * (kkt + solve + wu + scan + out) * shape.bh() as u64
}

/// Оценка FLOPs рекуррентного пути (он же инференс).
pub fn flops_recurrent(shape: Shape) -> u64 {
    let s = shape.seq as u64;
    let dk = shape.dk as u64;
    let dv = shape.dv as u64;
    // decay + erase (dk·dv) + write (dk·dv) + read (dk·dv)
    2 * 3 * s * dk * dv * shape.bh() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_more_parallel_but_comparable_total() {
        let shape = Shape {
            batch: 1,
            heads: 8,
            dk: 64,
            dv: 64,
            seq: 512,
            chunk: 64,
        };
        let plan = plan_chunked(shape);
        assert_eq!(plan.grid[1], 8);
        assert!(plan.shared_bytes > 0);
        // при большом чанке chunked дороже по FLOPs, но распараллеливается
        assert!(flops_chunked(shape) > flops_recurrent(shape));
    }

    #[test]
    fn kernel_registry_is_unique() {
        let mut names: Vec<&str> = KERNELS.iter().map(|k| k.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "kernel names must be unique");
    }
}
