//! Адаптер `tokenizers::Tokenizer` → `si_eval::harness::Tokenizer`.
//!
//! Токенизатор живёт в CLI, а не в библиотеке обучения/оценки: это
//! единственное место, где допустима зависимость от конкретного формата
//! `tokenizer.json`, и она не проникает в `si-core`/`si-train`/`si-eval`.
//!
//! Специальные токены: EOS ищется по именам, которые используют
//! GPT-2/Llama-подобные токенизаторы (`<|endoftext|>`, `</s>`, `<eos>`).
//! Если ни один не найден, генерация просто не останавливается по EOS и
//! упирается в `max_new_tokens` — это фиксируется в логе.

use std::path::Path;

use anyhow::{anyhow, Result};
use si_eval::harness::Tokenizer as EvalTokenizer;
use tokenizers::Tokenizer as HfTokenizer;

/// Имена, по которым ищется EOS-токен.
///
/// `pub(crate)`: этот же список использует `si prepare-data` — обучаемый там
/// `<|endoftext|>` ищется теми же правилами, что и в готовых токенизаторах.
pub(crate) const EOS_CANDIDATES: [&str; 4] =
    ["<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>"];

/// Обёртка над HF-токенизатором.
pub struct HfTokenizerAdapter {
    inner: HfTokenizer,
    eos: Option<u32>,
}

impl std::fmt::Debug for HfTokenizerAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfTokenizerAdapter")
            .field("vocab_size", &self.inner.get_vocab_size(false))
            .field("eos", &self.eos)
            .finish()
    }
}

impl HfTokenizerAdapter {
    /// Загрузить `tokenizer.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = HfTokenizer::from_file(path).map_err(|e| {
            anyhow!(
                "не читается токенизатор {}: {e} (нужен файл tokenizer.json из HF)",
                path.display()
            )
        })?;
        let eos = EOS_CANDIDATES
            .iter()
            .find_map(|name| inner.token_to_id(name));
        if eos.is_none() {
            tracing::warn!(
                path = %path.display(),
                "EOS-токен не найден: генерация остановится только по max_new_tokens"
            );
        }
        Ok(Self { inner, eos })
    }

    /// Размер словаря (для сверки с `ModelConfig::vocab_size`).
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(false)
    }

    /// Проверить, что словарь токенизатора не выходит за словарь модели.
    ///
    /// Рассинхронизация даёт либо панику в embedding, либо тихий мусор в лоссе;
    /// лучше — явная ошибка до прогона.
    pub fn ensure_fits(&self, model_vocab: usize) -> Result<()> {
        let vocab = self.vocab_size();
        if vocab > model_vocab {
            return Err(anyhow!(
                "словарь токенизатора ({vocab}) больше словаря модели ({model_vocab})"
            ));
        }
        Ok(())
    }
}

impl EvalTokenizer for HfTokenizerAdapter {
    fn encode(&self, text: &str) -> Vec<u32> {
        match self.inner.encode(text, true) {
            Ok(encoding) => encoding.get_ids().to_vec(),
            Err(e) => {
                tracing::warn!(error = %e, "ошибка токенизации: элемент будет пустым");
                Vec::new()
            }
        }
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.inner
            .decode(tokens, true)
            .map_err(|e| anyhow!("ошибка декодирования {} токенов: {e}", tokens.len()))
            .unwrap_or_default()
    }

    fn eos_token(&self) -> Option<u32> {
        self.eos
    }
}
