//! Печать конфигурации ночного текстового прогона (`RunConfig` в JSON).
//!
//! Ночь #1 — текстовая: языковое ядро + математика (mathgen) + веб-математика
//! и образовательный текст. Vision выключен осознанно:
//! * картинки в data-path тренера ещё не подключены (`si train` читает только
//!   `tokens.bin`), а сцены Blender пока не годятся для обучения (QA не
//!   согласован с видимостью — отдельная задача);
//! * замороженный SigLIP-2 иначе занимал бы ~350 MiB VRAM и время инициализации
//!   без всякой пользы для текстового градиента.
//!
//! ```text
//! cargo run -p si-cli --example night_config > runs/night1/config.json
//! ```

use si_core::config::{LrSchedule, ModelConfig, Recompute, RunConfig, TrainConfig};

/// Токенов в секунду, измеренных `si bench` на research с рекомпьютом (mb4).
const MEASURED_TOKENS_PER_SEC: f64 = 2382.0;
/// Длительность прогона, часов (просили 7–9).
const HOURS: f64 = 8.5;

fn main() {
    let mut model = ModelConfig::research();
    // Текстовый прогон: без визуального энкодера (см. doc-комментарий модуля).
    model.vision = None;

    let tokens_per_step = 512 * 4; // seq_len × micro_batch
    let budget = (MEASURED_TOKENS_PER_SEC * HOURS * 3600.0) as u64;
    let steps = (budget / tokens_per_step) as usize;

    let train = TrainConfig {
        seq_len: 512,
        micro_batch: 4,
        // Накопление не нужно: батч набирается микро-батчем (память позволяет),
        // а `grad_accum` держал бы несколько графов.
        grad_accum: 1,
        lr: 3e-4,
        min_lr_ratio: 0.1,
        // 1000 шагов обязательны для loop-модели (THEORY §2).
        warmup_steps: 1_000,
        schedule: LrSchedule::Cosine,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        max_steps: steps,
        tokens_budget: budget,
        log_every: 10,
        // Валидация раз в ~7 минут: чаще — трата, реже — не увидим деградацию.
        eval_every: 500,
        // Чекпоинт раз в ~14 минут: при падении теряем максимум четверть часа.
        ckpt_every: 1_000,
        seed: 2026,
        bf16: false,
        recompute: Recompute::EveryIteration,
        // Retention чекпоинтов (`None` — прежнее поведение, ничего не
        // удаляется). Ночному прогону стоит задать число: каждый чекпоинт —
        // ~550 МБ (model + opt), при `ckpt_every = 1000` и бюджете 39 332 шага
        // без чистки выходит ~22 ГБ. Ключ намеренно оставлен выключенным:
        // включение меняет `cfg_hash` и запрещает resume на прежних чекпоинтах.
        ckpt_keep: None,
    };

    let cfg = RunConfig {
        name: "night1-text".into(),
        model,
        train,
        rl: None,
        out_dir: "runs/night1".into(),
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&cfg).expect("RunConfig сериализуется")
    );
    eprintln!(
        "бюджет: {:.1}M токенов за {} шагов ({} ток/шаг, ≈{:.1} ч при {:.0} ток/с)",
        budget as f64 / 1e6,
        steps,
        tokens_per_step,
        budget as f64 / MEASURED_TOKENS_PER_SEC / 3600.0,
        MEASURED_TOKENS_PER_SEC
    );
}
