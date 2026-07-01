use capsa::{config::EMBEDDING_CONTEXT, embedder::EmbeddingSplitter};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Tokenization Benchmark ===\n");

    let splitter = EmbeddingSplitter::new("nomic-ai/nomic-embed-text-v1.5", EMBEDDING_CONTEXT)?;
    let documents = vec![
        (
            "Small",
            "Capsa chunks documents for semantic search. ".repeat(20),
        ),
        (
            "Medium",
            "Rust services can index transcripts, code, and notes for retrieval. ".repeat(500),
        ),
        (
            "Large",
            "Embedding pipelines split text into overlapping windows before vector search. "
                .repeat(5_000),
        ),
    ];

    for (name, text) in documents {
        let start = Instant::now();
        let chunks: Vec<_> = splitter.document_chunks_with_offsets(&text).collect();
        let elapsed = start.elapsed();

        println!("{} document:", name);
        println!("  Input bytes:       {:>10}", text.len());
        println!("  Chunks:            {:>10}", chunks.len());
        println!(
            "  Tokenize time:     {:>10.3} ms",
            elapsed.as_secs_f64() * 1000.0
        );
        println!(
            "  Throughput:        {:>10.1} MB/s\n",
            (text.len() as f64 / 1_000_000.0) / elapsed.as_secs_f64()
        );
    }

    Ok(())
}
