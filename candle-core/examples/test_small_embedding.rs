// Test a very small embedding model using Candle
use candle_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    println!("Testing a tiny embedding model with Candle!\n");

    let device = Device::Cpu;

    // Create a tiny vocabulary (10 words) with embedding dimension 8
    let vocab_size = 10;
    let embed_dim = 8;

    // Create an embedding matrix manually
    println!("Creating embedding matrix: {} words x {} dimensions", vocab_size, embed_dim);
    let embedding_weights = Tensor::randn(0f32, 1.0, (vocab_size, embed_dim), &device)?;

    // Simulate looking up embeddings for a sentence: [2, 5, 7, 1]
    let token_ids = Tensor::new(&[2u32, 5u32, 7u32, 1u32], &device)?;

    println!("Looking up embeddings for tokens: [2, 5, 7, 1]\n");

    // Perform embedding lookup
    let embeddings = embedding_weights.embedding(&token_ids)?;

    println!("Embedding shape: {:?}", embeddings.shape());
    println!("Embeddings:\n{:?}", embeddings.to_vec2::<f32>()?);

    // Compute mean pooling (simple sentence embedding)
    let sentence_embedding = embeddings.mean(0)?;
    println!("\nSentence embedding (mean pooling):");
    println!("{:?}", sentence_embedding.to_vec1::<f32>()?);

    // Compute cosine similarity between first and last token embeddings
    println!("\n--- Computing cosine similarity ---");
    let token1_emb = embeddings.get(0)?;
    let token2_emb = embeddings.get(3)?;

    let dot_product = (&token1_emb * &token2_emb)?.sum_all()?;
    let norm1 = token1_emb.sqr()?.sum_all()?.sqrt()?;
    let norm2 = token2_emb.sqr()?.sum_all()?.sqrt()?;
    let cosine_sim = (dot_product / (norm1 * norm2)?)?;

    println!("Cosine similarity between token 2 and token 1: {:.4}", cosine_sim.to_scalar::<f32>()?);

    println!("\n✓ Successfully ran tiny embedding model test!");
    println!("   - Created embeddings for {} vocabulary words", vocab_size);
    println!("   - Looked up embeddings for 4 tokens");
    println!("   - Computed mean pooling for sentence embedding");
    println!("   - Calculated cosine similarity between tokens");

    Ok(())
}
