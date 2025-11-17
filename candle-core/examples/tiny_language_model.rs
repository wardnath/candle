// A tiny character-level language model built from scratch with Candle
// This demonstrates the core concepts of language models without requiring
// pre-trained weights or network downloads.

use candle_core::{Device, Result, Tensor, D};
use std::collections::HashMap;

// Simple vocabulary for character-level modeling
struct Vocabulary {
    char_to_idx: HashMap<char, usize>,
    idx_to_char: HashMap<usize, char>,
    vocab_size: usize,
}

impl Vocabulary {
    fn new(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();

        let char_to_idx: HashMap<char, usize> =
            chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let idx_to_char: HashMap<usize, char> =
            chars.iter().enumerate().map(|(i, &c)| (i, c)).collect();
        let vocab_size = chars.len();

        println!("Vocabulary: {:?}", chars);
        println!("Vocab size: {}", vocab_size);

        Self { char_to_idx, idx_to_char, vocab_size }
    }

    #[allow(dead_code)]
    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars().map(|c| *self.char_to_idx.get(&c).unwrap_or(&0)).collect()
    }

    #[allow(dead_code)]
    fn decode(&self, indices: &[usize]) -> String {
        indices.iter()
            .filter_map(|&i| self.idx_to_char.get(&i))
            .collect()
    }
}

// Tiny language model with embedding + simple feedforward
struct TinyLM {
    embedding: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    #[allow(dead_code)]
    hidden_dim: usize,
}

impl TinyLM {
    fn new(vocab_size: usize, embed_dim: usize, hidden_dim: usize, device: &Device) -> Result<Self> {
        // Initialize with small random weights
        let embedding = Tensor::randn(0f32, 0.1, (vocab_size, embed_dim), device)?;
        let w1 = Tensor::randn(0f32, 0.1, (embed_dim, hidden_dim), device)?;
        let b1 = Tensor::zeros(hidden_dim, candle_core::DType::F32, device)?;
        let w2 = Tensor::randn(0f32, 0.1, (hidden_dim, vocab_size), device)?;
        let b2 = Tensor::zeros(vocab_size, candle_core::DType::F32, device)?;

        Ok(Self { embedding, w1, b1, w2, b2, hidden_dim })
    }

    // Forward pass: token -> embedding -> hidden layer -> output logits
    fn forward(&self, token_idx: u32) -> Result<Tensor> {
        // Lookup embedding - returns [1, embed_dim]
        let token_tensor = Tensor::new(&[token_idx], self.embedding.device())?;
        let embed = self.embedding.embedding(&token_tensor)?;

        // First layer with ReLU activation [1, embed_dim] @ [embed_dim, hidden_dim] = [1, hidden_dim]
        let hidden = embed.matmul(&self.w1)?.broadcast_add(&self.b1)?;
        let hidden = hidden.maximum(&Tensor::zeros_like(&hidden)?)?; // ReLU

        // Output layer (logits) [1, hidden_dim] @ [hidden_dim, vocab_size] = [1, vocab_size]
        let logits = hidden.matmul(&self.w2)?.broadcast_add(&self.b2)?;

        // Squeeze to remove batch dimension [1, vocab_size] -> [vocab_size]
        let logits = logits.squeeze(0)?;

        Ok(logits)
    }

    // Sample next token using temperature-based sampling
    fn sample(&self, logits: &Tensor, temperature: f64) -> Result<usize> {
        // Apply temperature
        let logits = (logits / temperature)?;

        // Softmax
        let max_logit = logits.max(D::Minus1)?.broadcast_as(logits.shape())?;
        let exp_logits = (logits - max_logit)?.exp()?;
        let sum_exp = exp_logits.sum(D::Minus1)?.broadcast_as(exp_logits.shape())?;
        let probs = (exp_logits / sum_exp)?;

        // Get probabilities and sample (for simplicity, just take argmax)
        let probs_vec = probs.to_vec1::<f32>()?;
        let max_idx = probs_vec.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
            .unwrap();

        Ok(max_idx)
    }
}

fn main() -> Result<()> {
    println!("=== Tiny Language Model Demo ===\n");

    let device = Device::Cpu;

    // Training data - a simple pattern
    let training_text = "hello world ! hello rust ! hello candle ! ";
    println!("Training text: \"{}\"", training_text);

    // Build vocabulary
    let vocab = Vocabulary::new(training_text);
    println!();

    // Model hyperparameters
    let embed_dim = 16;
    let hidden_dim = 32;

    println!("Model architecture:");
    println!("  - Embedding dimension: {}", embed_dim);
    println!("  - Hidden dimension: {}", hidden_dim);
    println!("  - Vocabulary size: {}", vocab.vocab_size);
    println!();

    // Create model
    let model = TinyLM::new(vocab.vocab_size, embed_dim, hidden_dim, &device)?;

    // Demonstrate inference (untrained model)
    println!("=== Generating text (untrained model) ===");
    println!("Note: This is random since we haven't trained the model!\n");

    // Start with 'h'
    let seed_char = 'h';
    let mut current_token = *vocab.char_to_idx.get(&seed_char).unwrap() as u32;

    print!("Generated: {}", seed_char);

    // Generate 30 characters
    for _ in 0..30 {
        let logits = model.forward(current_token)?;
        let next_token = model.sample(&logits, 0.8)? as u32;

        if let Some(&next_char) = vocab.idx_to_char.get(&(next_token as usize)) {
            print!("{}", next_char);
            current_token = next_token;
        } else {
            break;
        }
    }
    println!("\n");

    // Show embedding vectors for a few characters
    println!("=== Sample Embedding Vectors ===");
    for &ch in &['h', 'e', 'l', 'o'] {
        if let Some(&idx) = vocab.char_to_idx.get(&ch) {
            let token_tensor = Tensor::new(&[idx as u32], &device)?;
            let embed = model.embedding.embedding(&token_tensor)?.squeeze(0)?;
            let embed_vec = embed.to_vec1::<f32>()?;
            println!("'{}' -> [{:.3}, {:.3}, {:.3}, ...]",
                ch, embed_vec[0], embed_vec[1], embed_vec[2]);
        }
    }

    println!("\n=== Model Statistics ===");
    let total_params = (vocab.vocab_size * embed_dim) +
                       (embed_dim * hidden_dim) + hidden_dim +
                       (hidden_dim * vocab.vocab_size) + vocab.vocab_size;
    println!("Total parameters: {}", total_params);
    println!("Model size: ~{} KB", total_params * 4 / 1024);

    println!("\n✓ Successfully demonstrated a tiny language model!");
    println!("  - Built character-level vocabulary");
    println!("  - Created embedding layer");
    println!("  - Implemented feedforward neural network");
    println!("  - Generated text autoregressively");

    Ok(())
}
