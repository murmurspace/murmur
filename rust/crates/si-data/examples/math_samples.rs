//! Печать примеров задач `mathgen` — по две на каждую категорию.
//!
//! Нужен, чтобы глазами проверить, что синтетика осмысленна: формулировка,
//! пошаговое решение, ответ с единицами и формулы согласованы между собой.
//!
//! ```text
//! cargo run -p si-data --example math_samples
//! ```

use si_data::mathgen::{MathCategory, MathGenConfig, MathGenerator};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let categories = [
        (MathCategory::Vectors, "ВЕКТОРЫ"),
        (MathCategory::Trigonometry, "ТРИГОНОМЕТРИЯ"),
        (MathCategory::LinearAlgebra, "ЛИНЕЙНАЯ АЛГЕБРА"),
        (MathCategory::Planimetry, "ПЛАНИМЕТРИЯ"),
        (MathCategory::Stereometry, "СТЕРЕОМЕТРИЯ"),
        (MathCategory::Graphics3D, "3D-ГРАФИКА"),
    ];

    for (idx, (category, title)) in categories.iter().enumerate() {
        let cfg = MathGenConfig {
            seed: 2026 + idx as u64,
            total: 2,
            weights: vec![(*category, 1.0)],
            allow_out_of_spec: true,
        };
        let mut generator = MathGenerator::new(cfg)?;
        let tasks = generator.generate(2)?;

        println!("\n{}\n{}", title, "=".repeat(title.len()));
        for t in &tasks {
            println!(
                "\n[{} | {} | сложность {}]",
                t.id,
                category_str(t.category),
                t.difficulty
            );
            println!("Условие: {}", t.prompt);
            if !t.solution_steps.is_empty() {
                print!("Решение:");
                for step in &t.solution_steps {
                    print!("\n  - {step}");
                }
                println!();
            }
            println!("Ответ: {}", t.answer);
            if let Some(units) = &t.units {
                println!("Единицы: {units}");
            }
            if !t.formulas.is_empty() {
                println!("Формулы: {}", t.formulas.join(", "));
            }
            println!("given (JSON): {}", t.given);
        }
    }
    Ok(())
}

fn category_str(c: MathCategory) -> String {
    format!("{c:?}")
}
