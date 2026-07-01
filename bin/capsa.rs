use anyhow::{Context, Result};
use axum::Router;
use capsa::config::Config;
use capsa::documentdb::DocumentDatabase;
use capsa::executor::Executor;
use capsa::queue::{Queue, queue_db_path};
use capsa::vectordb::{VectorDatabase, VectorDatabaseConnection};
use clap::{Parser, Subcommand};
use futures::StreamExt;
use lru::LruCache;
use rmcp::{
    ErrorData as McpError, ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::*,
    schemars, tool, tool_handler, tool_router,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    },
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use yt_transcript_rs::YouTubeTranscriptApi;

static CONFIG: OnceLock<Config> = OnceLock::new();
static MCP_POLICY: OnceLock<McpPolicy> = OnceLock::new();
const MAX_INGEST_FILE_SIZE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_URL_INGEST_BYTES: usize = MAX_INGEST_FILE_SIZE_BYTES as usize;
const DEFAULT_MCP_EMAIL_DOMAIN: &str = "nekko.ai";

#[derive(Debug, Clone)]
struct McpPolicy {
    allowed_email_domain: Option<String>,
    write_token: Option<String>,
    expose_content: bool,
    trusted_auth_header: Option<String>,
    trust_tool_actor_email: bool,
}

impl Default for McpPolicy {
    fn default() -> Self {
        Self {
            allowed_email_domain: None,
            write_token: None,
            expose_content: true,
            trusted_auth_header: None,
            trust_tool_actor_email: false,
        }
    }
}

#[derive(Debug, Clone)]
struct TrustedAuthHeaderConfig {
    header_name: axum::http::HeaderName,
    allowed_email_domain: Option<String>,
}

tokio::task_local! {
    static MCP_AUTH_EMAIL: Option<String>;
}

fn normalize_email(raw: &str) -> Option<String> {
    let email = raw.trim();
    if email.is_empty() || !email.contains('@') {
        return None;
    }
    Some(email.to_ascii_lowercase())
}

fn normalize_acl_email(raw: &str) -> Option<String> {
    let value = raw.trim();
    if value.is_empty() {
        return None;
    }
    if value.contains('@') {
        return normalize_email(value);
    }
    Some(format!(
        "{}@{}",
        value.to_ascii_lowercase(),
        DEFAULT_MCP_EMAIL_DOMAIN
    ))
}

fn email_matches_domain(email: &str, domain: &str) -> bool {
    email
        .rsplit_once('@')
        .map(|(_, actual)| actual.eq_ignore_ascii_case(domain.trim_start_matches('@')))
        .unwrap_or(false)
}

fn metadata_allowed_people(metadata: &serde_json::Value) -> BTreeSet<String> {
    let mut allowed = BTreeSet::new();
    for key in ["allowed_people", "allowed_users", "owners"] {
        if let Some(values) = metadata.get(key).and_then(serde_json::Value::as_array) {
            for email in values
                .iter()
                .filter_map(serde_json::Value::as_str)
                .filter_map(normalize_acl_email)
            {
                allowed.insert(email);
            }
        }
    }
    allowed
}

impl McpPolicy {
    fn normalized_allowed_email_domain(&self) -> Option<&str> {
        self.allowed_email_domain.as_deref()
    }

    fn identity_required(&self) -> bool {
        self.trusted_auth_header.is_some() || self.allowed_email_domain.is_some()
    }

    fn request_actor_email(&self, tool_actor_email: Option<&str>) -> Option<String> {
        if self.trusted_auth_header.is_some() {
            return MCP_AUTH_EMAIL
                .try_with(|email| email.clone())
                .ok()
                .flatten();
        }
        if self.trust_tool_actor_email {
            return tool_actor_email.and_then(normalize_email);
        }
        None
    }

    fn actor_allowed(&self, actor_email: Option<&str>) -> bool {
        let Some(email) = actor_email.and_then(normalize_email) else {
            return !self.identity_required();
        };
        let Some(domain) = self.normalized_allowed_email_domain() else {
            return true;
        };
        email_matches_domain(&email, domain)
    }

    fn read_allowed(&self, metadata: &serde_json::Value, actor_email: Option<&str>) -> bool {
        if !self.actor_allowed(actor_email) {
            return false;
        }

        let allowed_people = metadata_allowed_people(metadata);
        if !allowed_people.is_empty() {
            let Some(actor_email) = actor_email.and_then(normalize_email) else {
                return false;
            };
            return allowed_people.contains(&actor_email);
        }

        let access = metadata
            .get("access")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("public");
        match access {
            "public" => true,
            "company" => true,
            "private" => false,
            _ => false,
        }
    }

    fn write_allowed(&self, actor_email: Option<&str>, write_token: Option<&str>) -> bool {
        if !self.actor_allowed(actor_email) {
            return false;
        }
        match self.write_token.as_deref() {
            Some(expected) => write_token == Some(expected),
            None => true,
        }
    }
}

#[derive(Parser)]
#[command(name = "capsa")]
#[command(about = "Document management with embeddings", long_about = None)]
struct Cli {
    #[arg(
        long,
        default_value = "http://localhost:9000/v1",
        help = "Base URL for the embedding API"
    )]
    base_url: String,

    #[arg(
        long,
        default_value = "nomic-ai/nomic-embed-text-v1.5",
        help = "Embedding model to use"
    )]
    model: String,

    #[arg(
        long,
        default_value = "./documents.db",
        help = "Path to the vector database"
    )]
    db_path: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Pdf {
        #[arg(help = "Path to the PDF file")]
        path: PathBuf,

        #[arg(
            long,
            help = "Path to a JSON object merged into extracted PDF metadata"
        )]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Pptx {
        #[arg(help = "Path to the PPTX file")]
        path: PathBuf,

        #[arg(
            long,
            help = "Path to a JSON object merged into extracted PPTX metadata"
        )]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Txt {
        #[arg(help = "Path to the plain text file")]
        path: PathBuf,

        #[arg(long, help = "Path to a JSON object merged into the document metadata")]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Xls {
        #[arg(help = "Path to the spreadsheet file (.xls, .xlsx, .ods)")]
        path: PathBuf,

        #[arg(long, help = "Path to a JSON object merged into the document metadata")]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Code {
        #[arg(help = "Path to a code file or directory of code files")]
        path: PathBuf,

        #[arg(
            long,
            help = "Path to a JSON object merged into each document metadata"
        )]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Url {
        #[arg(help = "HTTP or HTTPS URL to fetch and index")]
        url: String,

        #[arg(long, help = "Path to a JSON object merged into the document metadata")]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Meeting {
        #[arg(help = "Path to a meeting transcript text file")]
        path: PathBuf,

        #[arg(long, help = "Meeting title to store in metadata")]
        title: Option<String>,

        #[arg(
            long,
            help = "Meeting date to store in metadata, preferably YYYY-MM-DD"
        )]
        date: Option<String>,

        #[arg(long = "participant", help = "Participant to add; can be repeated")]
        participants: Vec<String>,

        #[arg(long, help = "Path to a JSON object merged into the document metadata")]
        metadata_json: Option<PathBuf>,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Yt {
        #[arg(help = "YouTube video ID or URL")]
        id_or_url: String,

        #[arg(long = "lang", default_value = "en", help = "Transcript language code")]
        lang: String,

        #[arg(long = "tag", help = "Tag to add to metadata; can be repeated")]
        tags: Vec<String>,

        #[arg(long, help = "Category to add to metadata")]
        category: Option<String>,

        #[arg(long, help = "Access label, for example public, company, or private")]
        access: Option<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    Ask {
        #[arg(help = "Query string")]
        query: String,

        #[arg(short = 'd', help = "Show distance in results")]
        distance: bool,

        #[arg(
            short = 'k',
            default_value = "5",
            help = "Number of top results to return"
        )]
        top_k: usize,
    },
    Serve {
        #[arg(
            long,
            default_value = "127.0.0.1:10080",
            help = "Address to bind the MCP server"
        )]
        bind: String,

        #[arg(long, help = "Enable write access (exposes the ingest MCP tool)")]
        rw: bool,

        #[arg(
            long,
            default_value = "nekko.ai",
            help = "Require authenticated MCP users to be in this email domain"
        )]
        allowed_email_domain: String,

        #[arg(
            long,
            help = "Trusted HTTP header containing a verified user email from an auth proxy"
        )]
        trusted_auth_header: Option<String>,

        #[arg(
            long,
            help = "Trust actor_email fields in MCP tool payloads; unsafe outside local/dev use"
        )]
        trust_tool_actor_email: bool,

        #[arg(
            long,
            help = "Environment variable containing the write token required for MCP write tools"
        )]
        write_token_env: Option<String>,

        #[arg(
            long,
            help = "Hide raw chunks and full document content from MCP responses"
        )]
        metadata_only: bool,
    },
    /// List indexed documents without decompressing their content.
    List {
        #[arg(
            short = 'n',
            long,
            default_value = "50",
            help = "Maximum records to list"
        )]
        limit: usize,

        #[arg(long, default_value = "0", help = "Offset into the document list")]
        offset: usize,
    },
    /// List tags and categories found in document metadata.
    Tags,
    /// Replace a document's metadata JSON. Content and embeddings are unchanged.
    UpdateMetadata {
        #[arg(help = "Document ID to update")]
        doc_id: i64,

        #[arg(help = "Path to a JSON object that replaces the document metadata")]
        metadata_json: PathBuf,
    },
    /// Set a document category and/or add tags without replacing other metadata.
    Categorize {
        #[arg(help = "Document ID to update")]
        doc_id: i64,

        #[arg(long, help = "Category to set")]
        category: Option<String>,

        #[arg(long = "tag", help = "Tag to add; can be repeated")]
        tags: Vec<String>,

        #[arg(long = "allow", help = "Nekko email allowed to read; can be repeated")]
        allowed_people: Vec<String>,
    },
    /// Delete an indexed document and its embedding rows.
    Delete {
        #[arg(help = "Document ID to delete")]
        doc_id: i64,
    },
    /// Show the current state of the ingestion pipeline queue.
    Status {
        #[arg(
            long,
            help = "List individual files in each active stage with their sizes"
        )]
        verbose: bool,
    },
    /// Re-queue all failed ingestion jobs so they are retried.
    Retry,
}

async fn extract_pdf_metadata_and_text(
    path: &std::path::Path,
) -> Result<(serde_json::Value, String)> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || extract_pdf_metadata_and_text_sync(&path))
        .await
        .context("PDF extraction task panicked")?
}

fn extract_pdf_metadata_and_text_sync(
    path: &std::path::Path,
) -> Result<(serde_json::Value, String)> {
    use lopdf::{Document, Object};
    use rayon::prelude::*;

    let doc = Document::load(path)
        .with_context(|| format!("Failed to read PDF file: {}", path.display()))?;

    // Extract metadata from Info dictionary
    let get_info_string = |dict: &lopdf::Dictionary, key: &[u8]| -> Option<String> {
        dict.get(key).ok().and_then(|obj| {
            if let Object::String(bytes, _) = obj {
                String::from_utf8(bytes.clone()).ok()
            } else {
                None
            }
        })
    };

    let (title, author, subject, keywords, creator, producer) = if let Ok(info_ref) =
        doc.trailer.get(b"Info")
    {
        if let Ok(info_obj_id) = info_ref.as_reference() {
            if let Ok(Object::Dictionary(info_dict)) = doc.get_object(info_obj_id) {
                (
                    get_info_string(info_dict, b"Title").unwrap_or_else(|| "Unknown".to_string()),
                    get_info_string(info_dict, b"Author").unwrap_or_else(|| "Unknown".to_string()),
                    get_info_string(info_dict, b"Subject"),
                    get_info_string(info_dict, b"Keywords"),
                    get_info_string(info_dict, b"Creator"),
                    get_info_string(info_dict, b"Producer"),
                )
            } else {
                (
                    "Unknown".to_string(),
                    "Unknown".to_string(),
                    None,
                    None,
                    None,
                    None,
                )
            }
        } else {
            (
                "Unknown".to_string(),
                "Unknown".to_string(),
                None,
                None,
                None,
                None,
            )
        }
    } else {
        (
            "Unknown".to_string(),
            "Unknown".to_string(),
            None,
            None,
            None,
            None,
        )
    };

    let metadata = json!({
        "title": title,
        "author": author,
        "subject": subject,
        "keywords": keywords,
        "creator": creator,
        "producer": producer,
        "path": path.display().to_string(),
    });

    // Extract text from all pages in parallel, then reassemble in page order
    let pages = doc.get_pages();
    let mut page_texts: Vec<(u32, String)> = pages
        .par_iter()
        .filter_map(|(page_num, _)| {
            doc.extract_text(&[*page_num])
                .ok()
                .map(|text| (*page_num, text))
        })
        .collect();
    page_texts.sort_unstable_by_key(|(n, _)| *n);

    let text_accumulated: String = page_texts
        .into_iter()
        .flat_map(|(_, text)| [text, "\n".to_string()])
        .collect();

    if text_accumulated.trim().is_empty() {
        anyhow::bail!("No text could be extracted from the PDF");
    }

    Ok((metadata, text_accumulated))
}

async fn extract_pptx_metadata_and_text(
    path: &std::path::Path,
) -> Result<(serde_json::Value, String)> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || extract_pptx_metadata_and_text_sync(&path))
        .await
        .context("PPTX extraction task panicked")?
}

fn extract_pptx_metadata_and_text_sync(
    path: &std::path::Path,
) -> Result<(serde_json::Value, String)> {
    use rayon::prelude::*;
    use std::io::Read;
    use zip::ZipArchive;

    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open PPTX file: {}", path.display()))?;
    let mut archive =
        ZipArchive::new(file).context("Failed to read archive — is this a valid PPTX file?")?;

    // Extract core properties from docProps/core.xml
    let (title, creator) = {
        let mut title = "Unknown".to_string();
        let mut creator = "Unknown".to_string();
        if let Ok(mut entry) = archive.by_name("docProps/core.xml") {
            let mut xml = String::new();
            let _ = entry.read_to_string(&mut xml);
            if let Some(t) = pptx_core_prop(&xml, "title") {
                title = t;
            }
            if let Some(c) = pptx_core_prop(&xml, "creator") {
                creator = c;
            }
        }
        (title, creator)
    };

    // Collect slide entry names, sorted by slide number
    let mut slide_names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.by_index(i).ok()?.name().to_string();
            if pptx_is_slide(&name) {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    slide_names.sort_by_key(|n| pptx_slide_number(n));

    let slide_count = slide_names.len();

    // Read all slide XMLs sequentially (ZipArchive is not Sync)
    let slide_xmls: Vec<String> = slide_names
        .iter()
        .map(|name| {
            let mut entry = archive
                .by_name(name)
                .with_context(|| format!("Cannot read {}", name))?;
            let mut xml = String::new();
            entry.read_to_string(&mut xml)?;
            Ok(xml)
        })
        .collect::<Result<Vec<_>>>()?;

    // Parse DrawingML text in parallel
    let slide_texts: Vec<String> = slide_xmls
        .par_iter()
        .map(|xml| pptx_extract_drawingml_text(xml))
        .collect();

    let text: String = slide_texts
        .into_iter()
        .filter(|t| !t.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    if text.trim().is_empty() {
        anyhow::bail!("No text could be extracted from the PPTX");
    }

    let metadata = json!({
        "title": title,
        "creator": creator,
        "slide_count": slide_count,
        "path": path.display().to_string(),
    });

    Ok((metadata, text))
}

/// Returns true for slide XML entries, excluding relationship sidecars.
fn pptx_is_slide(name: &str) -> bool {
    name.starts_with("ppt/slides/slide") && name.ends_with(".xml") && !name.contains("/_rels/")
}

/// Extracts the numeric suffix from a slide entry name for sorting.
fn pptx_slide_number(name: &str) -> usize {
    name.trim_start_matches("ppt/slides/slide")
        .trim_end_matches(".xml")
        .parse()
        .unwrap_or(0)
}

/// Extracts a Dublin-Core property value from docProps/core.xml by local tag name.
///
/// Matches any namespace-prefixed element (`<dc:title>`, `<cp:creator>`, etc.).
/// Content ends at the first `<` after the opening tag, which is always the
/// corresponding close tag in well-formed XML.
fn pptx_core_prop(xml: &str, tag: &str) -> Option<String> {
    let open = format!(":{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find('<')?;
    let value = xml[start..start + end].trim().to_string();
    if value.is_empty() { None } else { Some(value) }
}

/// Extracts all human-readable text from a DrawingML slide XML.
///
/// Iterates over `<a:t>` text runs and flushes accumulated text on each
/// `</a:p>` paragraph boundary.
fn pptx_extract_drawingml_text(xml: &str) -> String {
    use quick_xml::Reader;
    use quick_xml::events::Event;

    let mut reader = Reader::from_str(xml);
    let mut result = String::new();
    let mut current_para = String::new();
    let mut in_t = false;

    loop {
        match reader.read_event() {
            Ok(Event::Start(ref e)) => {
                if e.local_name().as_ref() == b"t" {
                    in_t = true;
                }
            }
            Ok(Event::Text(ref e)) if in_t => {
                if let Ok(text) = e.unescape() {
                    current_para.push_str(&text);
                }
            }
            Ok(Event::End(ref e)) => match e.local_name().as_ref() {
                b"t" => in_t = false,
                b"p" => {
                    let trimmed = current_para.trim();
                    if !trimmed.is_empty() {
                        result.push_str(trimmed);
                        result.push('\n');
                    }
                    current_para.clear();
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }

    result
}

async fn add_pptx_document(
    path: PathBuf,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("PPTX DOCUMENT INGESTION SYSTEM");
    println!("================================================================================");
    println!("FILE......: {}", path.display());
    println!();

    if skip_oversized_ingest_file(&path)? {
        return Ok(());
    }

    println!("EXTRACTING TEXT...");
    let (mut metadata, text) = extract_pptx_metadata_and_text(&path).await?;
    metadata["source"] = "pptx".into();
    metadata["source_type"] = "pptx".into();

    apply_metadata_options(&mut metadata, metadata_json, &options)?;

    println!("EXTRACTION COMPLETE");
    println!("TEXT SIZE.: {} CHARACTERS", text.len());
    println!(
        "TITLE.....: {}",
        metadata
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("N/A")
    );
    println!(
        "CREATOR...: {}",
        metadata
            .get("creator")
            .and_then(|v| v.as_str())
            .unwrap_or("N/A")
    );
    println!(
        "SLIDES....: {}",
        metadata
            .get("slide_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    );
    println!();

    print!("OPENING QUEUE...");
    enqueue_document(&format!("pptx:{}", path.display()), &metadata, &text).await?;
    println!(" DONE");
    println!();

    println!();
    println!("================================================================================");
    println!("QUEUED FOR INGESTION");
    println!("================================================================================");

    Ok(())
}

fn format_size_u64(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn format_size(bytes: usize) -> String {
    format_size_u64(bytes as u64)
}

fn oversized_ingest_file_error(path: &Path) -> Result<Option<String>> {
    let size = std::fs::metadata(path)
        .with_context(|| format!("Failed to read file metadata: {}", path.display()))?
        .len();

    if size > MAX_INGEST_FILE_SIZE_BYTES {
        return Ok(Some(format!(
            "ERROR: file is too big to ingest: {} ({}) exceeds the {} limit",
            path.display(),
            format_size_u64(size),
            format_size_u64(MAX_INGEST_FILE_SIZE_BYTES),
        )));
    }

    Ok(None)
}

fn skip_oversized_ingest_file(path: &Path) -> Result<bool> {
    if let Some(message) = oversized_ingest_file_error(path)? {
        eprintln!("{message}");
        return Ok(true);
    }
    Ok(false)
}

#[derive(Debug, Clone, Default)]
struct MetadataOptions {
    tags: Vec<String>,
    category: Option<String>,
    access: Option<String>,
    allowed_people: Vec<String>,
}

fn metadata_options(
    tags: Vec<String>,
    category: Option<String>,
    access: Option<String>,
    allowed_people: Vec<String>,
) -> MetadataOptions {
    MetadataOptions {
        tags,
        category,
        access,
        allowed_people,
    }
}

fn read_metadata_json(path: &Path) -> Result<serde_json::Value> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read metadata JSON: {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse metadata JSON: {}", path.display()))
}

fn merge_metadata(base: &mut serde_json::Value, overlay: serde_json::Value) -> Result<()> {
    let base_obj = base
        .as_object_mut()
        .context("Base metadata must be a JSON object")?;
    let overlay_obj = overlay
        .as_object()
        .context("Overlay metadata must be a JSON object")?;

    for (k, v) in overlay_obj {
        base_obj.insert(k.clone(), v.clone());
    }
    Ok(())
}

fn apply_metadata_options(
    base: &mut serde_json::Value,
    metadata_json: Option<PathBuf>,
    options: &MetadataOptions,
) -> Result<()> {
    if let Some(metadata_path) = metadata_json {
        merge_metadata(base, read_metadata_json(&metadata_path)?)?;
    }

    let base_obj = base
        .as_object_mut()
        .context("Document metadata must be a JSON object")?;

    if !options.tags.is_empty() {
        let mut tags = BTreeSet::new();
        if let Some(existing) = base_obj.get("tags").and_then(serde_json::Value::as_array) {
            for tag in existing.iter().filter_map(serde_json::Value::as_str) {
                let tag = tag.trim();
                if !tag.is_empty() {
                    tags.insert(tag.to_string());
                }
            }
        }
        for tag in &options.tags {
            let tag = tag.trim();
            if !tag.is_empty() {
                tags.insert(tag.to_string());
            }
        }
        base_obj.insert(
            "tags".to_string(),
            serde_json::Value::Array(tags.into_iter().map(serde_json::Value::String).collect()),
        );
    }

    if let Some(category) = options
        .category
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        base_obj.insert("category".to_string(), category.into());
    }

    if let Some(access) = options
        .access
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        base_obj.insert("access".to_string(), access.into());
    }

    if !options.allowed_people.is_empty() {
        let mut allowed_people = BTreeSet::new();
        if let Some(existing) = base_obj
            .get("allowed_people")
            .and_then(serde_json::Value::as_array)
        {
            for email in existing
                .iter()
                .filter_map(serde_json::Value::as_str)
                .filter_map(normalize_acl_email)
            {
                allowed_people.insert(email);
            }
        }
        for email in &options.allowed_people {
            if let Some(email) = normalize_acl_email(email) {
                allowed_people.insert(email);
            }
        }
        base_obj.insert(
            "allowed_people".to_string(),
            serde_json::Value::Array(
                allowed_people
                    .into_iter()
                    .map(serde_json::Value::String)
                    .collect(),
            ),
        );
    }

    Ok(())
}

async fn enqueue_document(source: &str, metadata: &serde_json::Value, text: &str) -> Result<i64> {
    let config = CONFIG.get().expect("Config not initialized");
    let queue = Queue::new(&queue_db_path(&config.db_path)).await?;
    let conn = queue.connect().await?;
    Ok(conn.enqueue(source, metadata, text).await?)
}

fn extract_video_id(id_or_url: &str) -> Result<String> {
    if id_or_url.len() == 11 && !id_or_url.contains('/') && !id_or_url.contains('&') {
        return Ok(id_or_url.to_string());
    }

    if let Some(v_pos) = id_or_url.find("v=") {
        let start = v_pos + 2;
        let end = id_or_url[start..]
            .find('&')
            .map(|pos| start + pos)
            .unwrap_or(id_or_url.len());
        return Ok(id_or_url[start..end].to_string());
    }

    if id_or_url.contains("youtu.be/")
        && let Some(slash_pos) = id_or_url.rfind('/')
    {
        let start = slash_pos + 1;
        let end = id_or_url[start..]
            .find('?')
            .map(|pos| start + pos)
            .unwrap_or(id_or_url.len());
        return Ok(id_or_url[start..end].to_string());
    }

    anyhow::bail!("Could not extract video ID from: {}", id_or_url);
}

async fn add_yt_document(id_or_url: String, lang: String, options: MetadataOptions) -> Result<()> {
    println!("================================================================================");
    println!("YOUTUBE TRANSCRIPT INGESTION SYSTEM");
    println!("================================================================================");
    println!("INPUT.....: {}", id_or_url);
    println!("LANGUAGE..: {}", lang);
    println!();

    println!("EXTRACTING VIDEO ID...");
    let video_id = extract_video_id(&id_or_url)?;
    println!("VIDEO ID..: {}", video_id);
    println!();

    println!("FETCHING VIDEO DETAILS...");
    let api = YouTubeTranscriptApi::new(None, None, None)?;

    let details = api
        .fetch_video_details(&video_id)
        .await
        .with_context(|| format!("Failed to fetch video details for: {}", video_id))?;

    let title = details.title;
    let author = details.author;
    let video_url = format!("https://www.youtube.com/watch?v={}", video_id);

    println!("TITLE.....: {}", title);
    println!("AUTHOR....: {}", author);
    println!();

    println!("FETCHING TRANSCRIPT...");
    let languages = &[lang.as_str()];
    let preserve_formatting = false;

    let transcript = api
        .fetch_transcript(&video_id, languages, preserve_formatting)
        .await
        .with_context(|| format!("Failed to fetch transcript for: {}", video_id))?;

    let text: String = transcript
        .snippets
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    println!("TRANSCRIPT FETCHED");
    println!("TEXT SIZE.: {} CHARACTERS", text.len());
    println!("LANGUAGE..: {}", transcript.language);
    println!();

    let mut metadata = json!({
        "title": title,
        "author": author,
        "video_url": video_url,
        "video_id": video_id,
        "language": transcript.language,
        "source": "youtube",
        "source_type": "youtube",
    });
    apply_metadata_options(&mut metadata, None, &options)?;

    print!("OPENING QUEUE...");
    enqueue_document(&format!("yt:{}", video_id), &metadata, &text).await?;
    println!(" DONE");
    println!();

    println!();
    println!("================================================================================");
    println!("QUEUED FOR INGESTION");
    println!("================================================================================");

    Ok(())
}

async fn add_pdf_document(
    path: PathBuf,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("PDF DOCUMENT INGESTION SYSTEM");
    println!("================================================================================");
    println!("FILE......: {}", path.display());
    println!();

    if skip_oversized_ingest_file(&path)? {
        return Ok(());
    }

    println!("EXTRACTING TEXT...");
    let (mut metadata, text) = extract_pdf_metadata_and_text(&path).await?;
    metadata["source"] = "pdf".into();
    metadata["source_type"] = "pdf".into();

    apply_metadata_options(&mut metadata, metadata_json, &options)?;

    println!("EXTRACTION COMPLETE");
    println!("TEXT SIZE.: {} CHARACTERS", text.len());
    println!(
        "TITLE.....: {}",
        metadata
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("N/A")
    );
    println!(
        "AUTHOR....: {}",
        metadata
            .get("author")
            .and_then(|v| v.as_str())
            .unwrap_or("N/A")
    );
    println!();

    print!("OPENING QUEUE...");
    enqueue_document(&format!("pdf:{}", path.display()), &metadata, &text).await?;
    println!(" DONE");
    println!();

    println!();
    println!("================================================================================");
    println!("QUEUED FOR INGESTION");
    println!("================================================================================");

    Ok(())
}

async fn add_txt_document(
    path: PathBuf,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("TEXT DOCUMENT INGESTION SYSTEM");
    println!("================================================================================");
    println!("FILE......: {}", path.display());
    println!();

    if skip_oversized_ingest_file(&path)? {
        return Ok(());
    }

    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read text file: {}", path.display()))?;

    let title = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut metadata = serde_json::json!({
        "title": title,
        "path": path.display().to_string(),
        "source": "text",
        "source_type": "text",
    });
    apply_metadata_options(&mut metadata, metadata_json, &options)?;

    println!("TEXT SIZE.: {} CHARACTERS", text.len());
    println!(
        "TITLE.....: {}",
        metadata
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("N/A")
    );
    println!();

    print!("OPENING QUEUE...");
    let queue_id = enqueue_document(&format!("txt:{}", path.display()), &metadata, &text).await?;
    println!(" DONE");
    println!();

    println!();
    println!("================================================================================");
    println!("QUEUED FOR INGESTION  DOCID={}", queue_id);
    println!("================================================================================");

    Ok(())
}

fn code_language(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
    {
        "rs" => "rust",
        "py" => "python",
        "js" | "mjs" | "cjs" => "javascript",
        "ts" | "tsx" => "typescript",
        "jsx" => "javascript-react",
        "go" => "go",
        "java" => "java",
        "c" | "h" => "c",
        "cc" | "cpp" | "cxx" | "hpp" | "hh" => "cpp",
        "cs" => "csharp",
        "rb" => "ruby",
        "php" => "php",
        "swift" => "swift",
        "kt" | "kts" => "kotlin",
        "scala" => "scala",
        "sh" | "bash" | "zsh" => "shell",
        "sql" => "sql",
        "md" | "mdx" => "markdown",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "toml" => "toml",
        "html" | "htm" => "html",
        "css" | "scss" | "sass" => "css",
        "xml" => "xml",
        "proto" => "protobuf",
        "dockerfile" => "dockerfile",
        _ => "text",
    }
}

fn is_code_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if matches!(
        name,
        "Dockerfile" | "Makefile" | "Justfile" | "Rakefile" | "Gemfile" | "go.mod" | "Cargo.toml"
    ) {
        return true;
    }

    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default(),
        "rs" | "py"
            | "js"
            | "mjs"
            | "cjs"
            | "jsx"
            | "ts"
            | "tsx"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "cxx"
            | "hpp"
            | "hh"
            | "cs"
            | "rb"
            | "php"
            | "swift"
            | "kt"
            | "kts"
            | "scala"
            | "sh"
            | "bash"
            | "zsh"
            | "sql"
            | "md"
            | "mdx"
            | "json"
            | "yaml"
            | "yml"
            | "toml"
            | "html"
            | "htm"
            | "css"
            | "scss"
            | "sass"
            | "xml"
            | "proto"
    )
}

fn is_skipped_code_dir(path: &Path) -> bool {
    matches!(
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default(),
        ".git"
            | ".hg"
            | ".svn"
            | "node_modules"
            | "target"
            | "dist"
            | "build"
            | ".next"
            | ".cache"
            | "vendor"
    )
}

fn collect_code_files(path: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        if is_code_file(path) {
            files.push(path.to_path_buf());
        }
        return Ok(());
    }

    if is_skipped_code_dir(path) {
        return Ok(());
    }

    let mut entries = std::fs::read_dir(path)
        .with_context(|| format!("Failed to read directory: {}", path.display()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("Failed to read directory entry: {}", path.display()))?;
    entries.sort_by_key(|entry| entry.path());

    for entry in entries {
        let child = entry.path();
        if child.is_dir() {
            collect_code_files(&child, files)?;
        } else if child.is_file() && is_code_file(&child) {
            files.push(child);
        }
    }

    Ok(())
}

async fn add_code_documents(
    path: PathBuf,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("CODE INGESTION SYSTEM");
    println!("================================================================================");
    println!("PATH......: {}", path.display());
    println!();

    let overlay = match metadata_json {
        Some(path) => Some(read_metadata_json(&path)?),
        None => None,
    };

    let mut files = Vec::new();
    collect_code_files(&path, &mut files)?;
    if files.is_empty() {
        println!("*** NO CODE FILES FOUND ***");
        return Ok(());
    }
    let root = if path.is_dir() {
        path.clone()
    } else {
        path.parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };

    println!("FILES.....: {}", files.len());
    println!();

    let mut queued = 0usize;
    for file in files {
        if skip_oversized_ingest_file(&file)? {
            continue;
        }

        let raw = match std::fs::read_to_string(&file) {
            Ok(text) => text,
            Err(e) => {
                eprintln!("SKIP......: {} ({})", file.display(), e);
                continue;
            }
        };
        if raw.trim().is_empty() {
            continue;
        }

        let language = code_language(&file);
        let file_meta = std::fs::metadata(&file)
            .with_context(|| format!("Failed to read file metadata: {}", file.display()))?;
        let modified_unix = file_meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_secs());
        let relative_path = file
            .strip_prefix(&root)
            .unwrap_or(&file)
            .display()
            .to_string();
        let title = file
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| file.display().to_string());
        let mut metadata = json!({
            "title": title,
            "path": file.display().to_string(),
            "relative_path": relative_path,
            "extension": file.extension().and_then(|e| e.to_str()).unwrap_or_default(),
            "language": language,
            "size_bytes": file_meta.len(),
            "modified_unix": modified_unix,
            "source": "code",
            "source_type": "code",
        });
        if let Some(overlay) = overlay.clone() {
            merge_metadata(&mut metadata, overlay)?;
        }
        apply_metadata_options(&mut metadata, None, &options)?;

        let text = format!(
            "File: {}\nLanguage: {}\n\n```{}\n{}\n```",
            file.display(),
            language,
            language,
            raw
        );
        enqueue_document(&format!("code:{}", file.display()), &metadata, &text).await?;
        queued += 1;
    }

    println!("================================================================================");
    println!("QUEUED CODE FILES: {}", queued);
    println!("================================================================================");

    Ok(())
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn html_entity_decode(text: &str) -> String {
    text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

fn html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let title_start = lower.find("<title")?;
    let after_open = lower[title_start..].find('>')? + title_start + 1;
    let title_end = lower[after_open..].find("</title>")? + after_open;
    let title = html_entity_decode(&html[after_open..title_end]);
    let title = collapse_whitespace(&title);
    if title.is_empty() { None } else { Some(title) }
}

fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;

    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }

    collapse_whitespace(&html_entity_decode(&out))
}

async fn add_url_document(
    url: String,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("URL INGESTION SYSTEM");
    println!("================================================================================");
    println!("URL.......: {}", url);
    println!();

    if !(url.starts_with("https://") || url.starts_with("http://")) {
        anyhow::bail!("URL must start with http:// or https://");
    }

    let client = reqwest::Client::builder()
        .user_agent("capsa/0.1")
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()?;
    let response = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("Failed to fetch URL: {url}"))?
        .error_for_status()
        .with_context(|| format!("URL returned an error status: {url}"))?;
    let final_url = response.url().to_string();
    let domain = response.url().host_str().map(str::to_string);
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown")
        .to_string();
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if bytes.len() + chunk.len() > MAX_URL_INGEST_BYTES {
            anyhow::bail!(
                "URL response is too big to ingest: exceeds the {} limit",
                format_size_u64(MAX_URL_INGEST_BYTES as u64)
            );
        }
        bytes.extend_from_slice(&chunk);
    }

    let body = String::from_utf8_lossy(&bytes).into_owned();
    let is_html = content_type.contains("text/html") || body.to_lowercase().contains("<html");
    let title = if is_html {
        html_title(&body).unwrap_or_else(|| url.clone())
    } else {
        url.clone()
    };
    let extracted = if is_html { html_to_text(&body) } else { body };
    if extracted.trim().is_empty() {
        anyhow::bail!("URL did not contain embeddable text");
    }

    let fetched_at_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    let mut metadata = json!({
        "title": title,
        "url": url,
        "final_url": final_url,
        "domain": domain,
        "source": "url",
        "source_type": "url",
        "content_type": content_type,
        "fetched_at_unix": fetched_at_unix,
    });
    apply_metadata_options(&mut metadata, metadata_json, &options)?;

    let text = format!(
        "URL: {}\nTitle: {}\nContent-Type: {}\n\n{}",
        metadata
            .get("url")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
        metadata
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
        metadata
            .get("content_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
        extracted
    );

    print!("OPENING QUEUE...");
    let queue_id = enqueue_document(
        &format!(
            "url:{}",
            metadata
                .get("url")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
        ),
        &metadata,
        &text,
    )
    .await?;
    println!(" DONE");
    println!();

    println!("================================================================================");
    println!("QUEUED FOR INGESTION  DOCID={}", queue_id);
    println!("================================================================================");

    Ok(())
}

fn clean_meeting_transcript(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|line| {
            let line = *line;
            !line.is_empty()
                && line != "WEBVTT"
                && !line.chars().all(|ch| ch.is_ascii_digit())
                && !line.contains("-->")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

async fn add_meeting_document(
    path: PathBuf,
    title: Option<String>,
    date: Option<String>,
    participants: Vec<String>,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("MEETING TRANSCRIPT INGESTION SYSTEM");
    println!("================================================================================");
    println!("FILE......: {}", path.display());
    println!();

    if skip_oversized_ingest_file(&path)? {
        return Ok(());
    }

    let raw_transcript = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read meeting transcript: {}", path.display()))?;
    let transcript = clean_meeting_transcript(&raw_transcript);
    if transcript.trim().is_empty() {
        anyhow::bail!("Meeting transcript is empty");
    }

    let title = title.unwrap_or_else(|| {
        path.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Meeting transcript".to_string())
    });
    let participants: Vec<String> = participants
        .into_iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();

    let mut metadata = json!({
        "title": title,
        "path": path.display().to_string(),
        "source": "meeting",
        "source_type": "meeting_transcript",
        "participants": participants,
    });
    if let Some(date) = date.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        metadata["date"] = date.into();
    }
    apply_metadata_options(&mut metadata, metadata_json, &options)?;

    let text = format!(
        "Meeting: {}\nDate: {}\nParticipants: {}\n\n{}",
        metadata
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
        metadata
            .get("date")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
        metadata
            .get("participants")
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default(),
        transcript
    );

    print!("OPENING QUEUE...");
    let queue_id =
        enqueue_document(&format!("meeting:{}", path.display()), &metadata, &text).await?;
    println!(" DONE");
    println!();

    println!("================================================================================");
    println!("QUEUED FOR INGESTION  DOCID={}", queue_id);
    println!("================================================================================");

    Ok(())
}

fn col_letter(i: usize) -> String {
    let mut s = String::new();
    let mut n = i;
    loop {
        s.insert(0, (b'A' + (n % 26) as u8) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    s
}

fn xls_cell_to_string(cell: &calamine::Data) -> String {
    use calamine::Data;
    match cell {
        Data::String(s) => s.trim().to_string(),
        Data::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format!("{}", f)
            }
        }
        Data::Int(i) => i.to_string(),
        Data::Bool(b) => b.to_string(),
        Data::DateTimeIso(s) => s.clone(),
        Data::DurationIso(s) => s.clone(),
        Data::DateTime(_) | Data::Error(_) | Data::Empty => String::new(),
    }
}

fn extract_xls_text_sync(path: &std::path::Path) -> Result<(serde_json::Value, String)> {
    use calamine::{Reader, open_workbook_auto};

    let mut workbook = open_workbook_auto(path)
        .with_context(|| format!("Failed to open spreadsheet: {}", path.display()))?;

    let sheet_names = workbook.sheet_names().to_vec();
    let title = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut text = String::new();
    let mut total_sheets = 0usize;
    let mut total_rows = 0usize;

    for sheet_name in &sheet_names {
        let range = match workbook.worksheet_range(sheet_name) {
            Ok(r) => r,
            Err(_) => continue,
        };

        if range.is_empty() {
            continue;
        }

        let rows: Vec<&[calamine::Data]> = range.rows().collect();
        if rows.is_empty() {
            continue;
        }

        total_sheets += 1;
        text.push_str(&format!("=== Sheet: {} ===\n", sheet_name));

        // First row is treated as column headers.
        let headers: Vec<String> = rows[0]
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let s = xls_cell_to_string(cell);
                if s.is_empty() { col_letter(i) } else { s }
            })
            .collect();

        // Format each subsequent row as "Header: Value | Header: Value".
        for row in rows.iter().skip(1) {
            let parts: Vec<String> = headers
                .iter()
                .zip(row.iter())
                .filter_map(|(header, cell)| {
                    let val = xls_cell_to_string(cell);
                    if val.is_empty() {
                        None
                    } else {
                        Some(format!("{}: {}", header, val))
                    }
                })
                .collect();

            if !parts.is_empty() {
                text.push_str(&parts.join(" | "));
                text.push('\n');
                total_rows += 1;
            }
        }

        text.push('\n');
    }

    let metadata = serde_json::json!({
        "title": title,
        "sheet_count": total_sheets,
        "row_count": total_rows,
    });

    Ok((metadata, text))
}

async fn extract_xls_text(path: &std::path::Path) -> Result<(serde_json::Value, String)> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || extract_xls_text_sync(&path))
        .await
        .context("Spreadsheet extraction task panicked")?
}

async fn add_xls_document(
    path: PathBuf,
    metadata_json: Option<PathBuf>,
    options: MetadataOptions,
) -> Result<()> {
    println!("================================================================================");
    println!("SPREADSHEET INGESTION SYSTEM");
    println!("================================================================================");
    println!("FILE......: {}", path.display());
    println!();

    if skip_oversized_ingest_file(&path)? {
        return Ok(());
    }

    println!("EXTRACTING TEXT...");
    let (mut metadata, text) = extract_xls_text(&path).await?;
    metadata["path"] = path.display().to_string().into();
    metadata["source"] = "spreadsheet".into();
    metadata["source_type"] = "spreadsheet".into();

    apply_metadata_options(&mut metadata, metadata_json, &options)?;

    println!("EXTRACTION COMPLETE");
    println!("TEXT SIZE.: {} CHARACTERS", text.len());
    println!(
        "TITLE.....: {}",
        metadata
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("N/A")
    );
    println!(
        "SHEETS....: {}",
        metadata
            .get("sheet_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    );
    println!(
        "ROWS......: {}",
        metadata
            .get("row_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    );
    println!();

    print!("OPENING QUEUE...");
    let queue_id = enqueue_document(&format!("xls:{}", path.display()), &metadata, &text).await?;
    println!(" DONE");
    println!();

    println!();
    println!("================================================================================");
    println!("QUEUED FOR INGESTION  DOCID={}", queue_id);
    println!("================================================================================");

    Ok(())
}

async fn ask_query(query: String, show_distance: bool, top_k: usize) -> Result<()> {
    println!("================================================================================");
    println!("DOCUMENT RETRIEVAL SYSTEM");
    println!("================================================================================");
    println!("QUERY.....: {}", query);
    println!("TOP-K.....: {}", top_k);
    println!();

    print!("INITIALIZING DATABASE CONNECTION...");
    use std::io::Write;
    std::io::stdout().flush()?;

    let db = DocumentDatabase::new_reader(CONFIG.get().expect("Config not initialized")).await?;

    let conn = db.connect().await?;
    println!(" DONE");
    println!();

    if show_distance {
        let results = conn.search_topk_with_distance(&query, top_k).await?;

        if results.is_empty() {
            println!("*** NO RECORDS FOUND ***");
        } else {
            let mut doc_cache: LruCache<i64, String> =
                LruCache::new(NonZeroUsize::new(64).unwrap());
            for (idx, (doc_id, metadata, distance, chunk_start, chunk_end)) in
                results.iter().enumerate()
            {
                let similarity_pct = (1.0 - distance) * 100.0;

                println!(
                    "================================================================================"
                );
                println!(
                    "RECORD {:03}  DOCID={:06}  SIMILARITY={:6.2}%",
                    idx + 1,
                    doc_id,
                    similarity_pct
                );
                println!(
                    "================================================================================"
                );
                print_metadata(metadata);
                println!(
                    "OFFSET.: {}-{} ({} BYTES)",
                    chunk_start,
                    chunk_end,
                    chunk_end - chunk_start
                );

                if !doc_cache.contains(doc_id)
                    && let Ok(Some((content, _))) = conn.fetch_document(*doc_id).await
                {
                    doc_cache.put(*doc_id, content);
                }
                if let Some(content) = doc_cache.get(doc_id) {
                    let start = *chunk_start as usize;
                    let end = *chunk_end as usize;
                    if end <= content.len() {
                        let chunk_text = &content[start..end];
                        println!(
                            "--------------------------------------------------------------------------------"
                        );
                        println!("CONTENT:");
                        println!(
                            "--------------------------------------------------------------------------------"
                        );
                        println!("{}", chunk_text);
                        println!(
                            "--------------------------------------------------------------------------------"
                        );
                    }
                }

                println!();
            }
        }
    } else {
        let results = conn.search_topk(&query, top_k).await?;

        if results.is_empty() {
            println!("*** NO RECORDS FOUND ***");
        } else {
            let mut doc_cache: LruCache<i64, String> =
                LruCache::new(NonZeroUsize::new(64).unwrap());
            for (idx, (doc_id, metadata, chunk_start, chunk_end)) in results.iter().enumerate() {
                println!(
                    "================================================================================"
                );
                println!("RECORD {:03}  DOCID={:06}", idx + 1, doc_id);
                println!(
                    "================================================================================"
                );
                print_metadata(metadata);
                println!(
                    "OFFSET.: {}-{} ({} BYTES)",
                    chunk_start,
                    chunk_end,
                    chunk_end - chunk_start
                );

                if !doc_cache.contains(doc_id)
                    && let Ok(Some((content, _))) = conn.fetch_document(*doc_id).await
                {
                    doc_cache.put(*doc_id, content);
                }
                if let Some(content) = doc_cache.get(doc_id) {
                    let start = *chunk_start as usize;
                    let end = *chunk_end as usize;
                    if end <= content.len() {
                        let chunk_text = &content[start..end];
                        println!(
                            "--------------------------------------------------------------------------------"
                        );
                        println!("CONTENT:");
                        println!(
                            "--------------------------------------------------------------------------------"
                        );
                        println!("{}", chunk_text);
                        println!(
                            "--------------------------------------------------------------------------------"
                        );
                    }
                }

                println!();
            }
        }
    }

    Ok(())
}

fn print_metadata(metadata: &serde_json::Value) {
    if let Some(obj) = metadata.as_object() {
        let mut keys: Vec<&String> = obj.keys().collect();
        keys.sort();
        for key in keys {
            let value = &obj[key];
            let display = match value {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null => continue,
                other => other.to_string(),
            };
            if !display.is_empty() {
                println!("{}: {}", key.to_uppercase(), display);
            }
        }
    }
}

// --- MCP Server ---

type CapsaConn = Arc<tokio::sync::Mutex<capsa::documentdb::DocumentDatabaseConnection>>;

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct SearchRequest {
    /// Natural language query to search for
    query: String,
    /// Number of results to return (default: 5)
    top_k: Option<usize>,
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct FetchDocumentRequest {
    /// Document ID as returned by the search tool
    doc_id: i64,
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct IngestRequest {
    /// Full text content to index
    text: String,
    /// Document metadata as a JSON object. All fields are optional and free-form.
    /// Common fields: "title", "author", "source", "url", "date", "language".
    metadata: serde_json::Value,
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
    /// Optional token required when the server is started with --write-token-env
    write_token: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct ListDocumentsRequest {
    /// Maximum number of documents to list (default: 50, max: 500)
    limit: Option<usize>,
    /// Offset into the document list
    offset: Option<usize>,
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct UpdateMetadataRequest {
    /// Document ID to update
    doc_id: i64,
    /// Replacement metadata object
    metadata: serde_json::Value,
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
    /// Optional token required when the server is started with --write-token-env
    write_token: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct DeleteDocumentRequest {
    /// Document ID to delete
    doc_id: i64,
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
    /// Optional token required when the server is started with --write-token-env
    write_token: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct ListTagsRequest {
    /// Deprecated: ignored unless the server is started with --trust-tool-actor-email
    actor_email: Option<String>,
}

// ── Shared tool logic ────────────────────────────────────────────────────────

fn mcp_policy() -> &'static McpPolicy {
    MCP_POLICY.get_or_init(McpPolicy::default)
}

fn mcp_permission_error(message: &str) -> McpError {
    McpError::internal_error(message.to_string(), None)
}

async fn require_trusted_auth_header(
    axum::extract::State(auth): axum::extract::State<TrustedAuthHeaderConfig>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<axum::response::Response, (axum::http::StatusCode, String)> {
    let Some(value) = request.headers().get(&auth.header_name) else {
        return Err((
            axum::http::StatusCode::UNAUTHORIZED,
            format!("missing trusted auth header: {}", auth.header_name),
        ));
    };
    let raw_email = value.to_str().map_err(|_| {
        (
            axum::http::StatusCode::UNAUTHORIZED,
            format!(
                "trusted auth header is not valid UTF-8: {}",
                auth.header_name
            ),
        )
    })?;
    let Some(email) = normalize_email(raw_email) else {
        return Err((
            axum::http::StatusCode::UNAUTHORIZED,
            format!(
                "trusted auth header is not a valid email: {}",
                auth.header_name
            ),
        ));
    };

    if let Some(domain) = auth.allowed_email_domain.as_deref()
        && !email_matches_domain(&email, domain)
    {
        return Err((
            axum::http::StatusCode::FORBIDDEN,
            "email domain is not allowed".to_string(),
        ));
    }

    MCP_AUTH_EMAIL
        .scope(Some(email), async move { Ok(next.run(request).await) })
        .await
}

fn add_trusted_auth_layer(router: Router, auth: Option<TrustedAuthHeaderConfig>) -> Router {
    match auth {
        Some(auth) => router.layer(axum::middleware::from_fn_with_state(
            auth,
            require_trusted_auth_header,
        )),
        None => router,
    }
}

async fn mcp_search(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: SearchRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    let results = conn
        .search_topk_with_distance(&req.query, req.top_k.unwrap_or(5))
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;

    let mut doc_cache: HashMap<i64, String> = HashMap::new();
    let mut formatted = Vec::new();

    for (doc_id, metadata, distance, chunk_start, chunk_end) in &results {
        if !policy.read_allowed(metadata, actor_email.as_deref()) {
            continue;
        }
        if policy.expose_content
            && !doc_cache.contains_key(doc_id)
            && let Ok(Some((content, _))) = conn.fetch_document(*doc_id).await
        {
            doc_cache.insert(*doc_id, content);
        }
        let chunk = if policy.expose_content {
            doc_cache.get(doc_id).map(|content| {
                let start = *chunk_start as usize;
                let end = (*chunk_end as usize).min(content.len());
                content[start..end].to_string()
            })
        } else {
            None
        };
        formatted.push(json!({
            "doc_id": doc_id,
            "similarity_pct": ((1.0 - distance) * 10000.0).round() / 100.0,
            "metadata": metadata,
            "chunk": chunk,
            "chunk_start": chunk_start,
            "chunk_end": chunk_end,
        }));
    }

    Ok(CallToolResult::success(vec![Content::text(
        json!({ "results": formatted }).to_string(),
    )]))
}

async fn mcp_fetch_document(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: FetchDocumentRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    match conn
        .fetch_document(req.doc_id)
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?
    {
        Some((content, metadata)) => {
            if !policy.read_allowed(&metadata, actor_email.as_deref()) {
                return Err(mcp_permission_error("document access denied"));
            }
            if !policy.expose_content {
                return Ok(CallToolResult::success(vec![Content::text(
                    json!({
                        "doc_id": req.doc_id,
                        "metadata": metadata,
                        "content_disabled": true,
                    })
                    .to_string(),
                )]));
            }
            Ok(CallToolResult::success(vec![Content::text(
                json!({
                    "doc_id": req.doc_id,
                    "metadata": metadata,
                    "content": content,
                })
                .to_string(),
            )]))
        }
        None => Ok(CallToolResult::success(vec![Content::text(
            json!({ "error": format!("document {} not found", req.doc_id) }).to_string(),
        )])),
    }
}

async fn mcp_ingest(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: IngestRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    if !policy.write_allowed(actor_email.as_deref(), req.write_token.as_deref()) {
        return Err(mcp_permission_error("write access denied"));
    }
    conn.insert(req.metadata, &req.text)
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![Content::text(
        "queued for ingestion",
    )]))
}

async fn mcp_list_documents(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: ListDocumentsRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    let limit = req.limit.unwrap_or(50).min(500);
    let offset = req.offset.unwrap_or(0);
    let docs = conn
        .list_documents(limit, offset)
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
    let docs: Vec<_> = docs
        .into_iter()
        .filter(|doc| policy.read_allowed(&doc.metadata, actor_email.as_deref()))
        .map(|doc| json!({ "doc_id": doc.doc_id, "metadata": doc.metadata }))
        .collect();
    Ok(CallToolResult::success(vec![Content::text(
        json!({ "documents": docs }).to_string(),
    )]))
}

async fn mcp_list_tags(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: ListTagsRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    let docs = conn
        .list_documents(10_000, 0)
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for doc in docs {
        if !policy.read_allowed(&doc.metadata, actor_email.as_deref()) {
            continue;
        }
        if let Some(tags) = doc
            .metadata
            .get("tags")
            .and_then(serde_json::Value::as_array)
        {
            for tag in tags.iter().filter_map(serde_json::Value::as_str) {
                let tag = tag.trim();
                if !tag.is_empty() {
                    *counts.entry(tag.to_string()).or_default() += 1;
                }
            }
        }
        if let Some(category) = doc
            .metadata
            .get("category")
            .and_then(serde_json::Value::as_str)
        {
            let category = category.trim();
            if !category.is_empty() {
                *counts.entry(format!("category:{category}")).or_default() += 1;
            }
        }
    }
    let tags: Vec<_> = counts
        .into_iter()
        .map(|(tag, count)| json!({ "tag": tag, "count": count }))
        .collect();
    Ok(CallToolResult::success(vec![Content::text(
        json!({ "tags": tags }).to_string(),
    )]))
}

async fn mcp_update_metadata(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: UpdateMetadataRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    if !policy.write_allowed(actor_email.as_deref(), req.write_token.as_deref()) {
        return Err(mcp_permission_error("write access denied"));
    }
    let updated = conn
        .update_metadata(req.doc_id, req.metadata)
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![Content::text(
        json!({ "updated": updated }).to_string(),
    )]))
}

async fn mcp_delete_document(
    conn: &capsa::documentdb::DocumentDatabaseConnection,
    req: DeleteDocumentRequest,
) -> Result<CallToolResult, McpError> {
    let policy = mcp_policy();
    let actor_email = policy.request_actor_email(req.actor_email.as_deref());
    if !policy.write_allowed(actor_email.as_deref(), req.write_token.as_deref()) {
        return Err(mcp_permission_error("write access denied"));
    }
    let deleted = conn
        .delete_document(req.doc_id)
        .await
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![Content::text(
        json!({ "deleted": deleted }).to_string(),
    )]))
}

// ── Read-only server (default) ───────────────────────────────────────────────

#[derive(Clone)]
struct CapsaServerRO {
    conn: CapsaConn,
    tool_router: ToolRouter<CapsaServerRO>,
}

#[tool_router]
impl CapsaServerRO {
    fn new(conn: CapsaConn) -> Self {
        Self {
            conn,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(description = "Search semantically and return ranked chunks with metadata.")]
    async fn search(
        &self,
        Parameters(req): Parameters<SearchRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_search(&conn, req).await
    }

    #[tool(description = "Fetch the full text content and metadata of a document by its ID.")]
    async fn fetch_document(
        &self,
        Parameters(req): Parameters<FetchDocumentRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_fetch_document(&conn, req).await
    }

    #[tool(description = "List document IDs and metadata visible to the caller.")]
    async fn list_documents(
        &self,
        Parameters(req): Parameters<ListDocumentsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_list_documents(&conn, req).await
    }

    #[tool(description = "List tag and category counts visible to the caller.")]
    async fn list_tags(
        &self,
        Parameters(req): Parameters<ListTagsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_list_tags(&conn, req).await
    }
}

#[tool_handler]
impl ServerHandler for CapsaServerRO {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::from_build_env())
    }
}

// ── Read-write server (--rw) ─────────────────────────────────────────────────

#[derive(Clone)]
struct CapsaServer {
    conn: CapsaConn,
    tool_router: ToolRouter<CapsaServer>,
}

#[tool_router]
impl CapsaServer {
    fn new(conn: CapsaConn) -> Self {
        Self {
            conn,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(description = "Search semantically and return ranked chunks with metadata.")]
    async fn search(
        &self,
        Parameters(req): Parameters<SearchRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_search(&conn, req).await
    }

    #[tool(description = "Fetch the full text content and metadata of a document by its ID.")]
    async fn fetch_document(
        &self,
        Parameters(req): Parameters<FetchDocumentRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_fetch_document(&conn, req).await
    }

    #[tool(description = "List document IDs and metadata visible to the caller.")]
    async fn list_documents(
        &self,
        Parameters(req): Parameters<ListDocumentsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_list_documents(&conn, req).await
    }

    #[tool(description = "List tag and category counts visible to the caller.")]
    async fn list_tags(
        &self,
        Parameters(req): Parameters<ListTagsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_list_tags(&conn, req).await
    }

    #[tool(description = "Add raw text and metadata to the ingestion queue.")]
    async fn ingest(
        &self,
        Parameters(req): Parameters<IngestRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_ingest(&conn, req).await
    }

    #[tool(description = "Replace metadata without changing content or embeddings.")]
    async fn update_metadata(
        &self,
        Parameters(req): Parameters<UpdateMetadataRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_update_metadata(&conn, req).await
    }

    #[tool(description = "Delete a document and its embedding rows.")]
    async fn delete_document(
        &self,
        Parameters(req): Parameters<DeleteDocumentRequest>,
    ) -> Result<CallToolResult, McpError> {
        let conn = self.conn.lock().await;
        mcp_delete_document(&conn, req).await
    }
}

#[tool_handler]
impl ServerHandler for CapsaServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::from_build_env())
    }
}

async fn show_status(verbose: bool) -> Result<()> {
    let config = CONFIG.get().expect("Config not initialized");
    let queue = Queue::new(&queue_db_path(&config.db_path)).await?;
    let conn = queue.connect().await?;

    let status = conn.status_counts().await?;
    println!("================================================================================");
    println!("PIPELINE STATUS");
    println!("================================================================================");
    println!("  PENDING.....: {}", status.pending);
    println!("  CHUNKED.....: {}", status.chunked);
    println!("  EMBEDDED....: {}", status.embedded);
    println!("  DONE........: {}", status.done);
    println!("  FAILED......: {}", status.failed);

    if verbose {
        let chunked = conn.chunked_items().await?;
        if !chunked.is_empty() {
            println!();
            println!("CHUNKED ITEMS (awaiting embedding)");
            println!(
                "--------------------------------------------------------------------------------"
            );
            for item in &chunked {
                println!(
                    "  {:>10} text  {:>8} chunks  {}",
                    format_size(item.size),
                    item.chunk_count.unwrap_or(0),
                    item.display_name
                );
            }
        }

        let embedded = conn.embedded_items().await?;
        if !embedded.is_empty() {
            println!();
            println!("EMBEDDED ITEMS (awaiting write)");
            println!(
                "--------------------------------------------------------------------------------"
            );
            for item in &embedded {
                println!(
                    "  {:>10} embeddings  {:>10} text  {}",
                    format_size(item.size),
                    format_size(item.aux_size.unwrap_or(0)),
                    item.display_name
                );
            }
        }
    }

    let failed = conn.failed_items().await?;
    if !failed.is_empty() {
        println!();
        println!("FAILED ITEMS");
        println!(
            "--------------------------------------------------------------------------------"
        );
        for item in failed {
            println!("  job_id={} name={}", item.job_id, item.display_name);
            println!("  error: {}", item.error);
            println!();
        }
    }

    Ok(())
}

async fn retry_failed() -> Result<()> {
    let config = CONFIG.get().expect("Config not initialized");
    let queue = Queue::new(&queue_db_path(&config.db_path)).await?;
    let conn = queue.connect().await?;
    let count = conn.retry_failed().await?;
    if count == 0 {
        println!("No failed jobs to retry.");
    } else {
        println!("Re-queued {} failed job(s).", count);
    }
    Ok(())
}

async fn open_vector_admin() -> Result<Option<VectorDatabaseConnection>> {
    let config = CONFIG.get().expect("Config not initialized");
    if config.db_path != ":memory:" && !Path::new(&config.db_path).exists() {
        return Ok(None);
    }
    let Some(dim) = VectorDatabase::read_stored_embedding_dim(&config.db_path).await? else {
        return Ok(None);
    };
    let db = VectorDatabase::new(&config.db_path, dim, Executor::parallel()).await?;
    Ok(Some(db.connect().await?))
}

async fn list_documents(limit: usize, offset: usize) -> Result<()> {
    let Some(conn) = open_vector_admin().await? else {
        println!("No vector database metadata found.");
        return Ok(());
    };
    let docs = conn.list_documents(limit, offset).await?;

    if docs.is_empty() {
        println!("*** NO DOCUMENTS FOUND ***");
        return Ok(());
    }

    for doc in docs {
        println!(
            "================================================================================"
        );
        println!("DOCID={:06}", doc.doc_id);
        println!(
            "================================================================================"
        );
        print_metadata(&doc.metadata);
        println!();
    }

    Ok(())
}

async fn list_tags() -> Result<()> {
    let Some(conn) = open_vector_admin().await? else {
        println!("No vector database metadata found.");
        return Ok(());
    };
    let tags = conn.list_tags().await?;

    if tags.is_empty() {
        println!("*** NO TAGS FOUND ***");
        return Ok(());
    }

    for item in tags {
        println!("{:>6}  {}", item.count, item.tag);
    }

    Ok(())
}

async fn update_document_metadata(doc_id: i64, metadata_json: PathBuf) -> Result<()> {
    let Some(conn) = open_vector_admin().await? else {
        anyhow::bail!("No vector database metadata found");
    };
    let metadata = read_metadata_json(&metadata_json)?;
    let updated = conn.update_metadata(doc_id, metadata).await?;
    if updated {
        println!("Updated metadata for document {}.", doc_id);
    } else {
        println!("Document {} not found.", doc_id);
    }
    Ok(())
}

async fn categorize_document(
    doc_id: i64,
    category: Option<String>,
    tags: Vec<String>,
    allowed_people: Vec<String>,
) -> Result<()> {
    let Some(conn) = open_vector_admin().await? else {
        anyhow::bail!("No vector database metadata found");
    };
    let Some(mut metadata) = conn.fetch_metadata(doc_id).await? else {
        println!("Document {} not found.", doc_id);
        return Ok(());
    };

    apply_metadata_options(
        &mut metadata,
        None,
        &MetadataOptions {
            tags,
            category,
            access: None,
            allowed_people,
        },
    )?;
    let updated = conn.update_metadata(doc_id, metadata).await?;
    if updated {
        println!("Categorized document {}.", doc_id);
    } else {
        println!("Document {} not found.", doc_id);
    }
    Ok(())
}

async fn delete_document(doc_id: i64) -> Result<()> {
    let Some(conn) = open_vector_admin().await? else {
        anyhow::bail!("No vector database metadata found");
    };
    let deleted = conn.delete_document(doc_id).await?;
    if deleted {
        println!("Deleted document {}.", doc_id);
    } else {
        println!("Document {} not found.", doc_id);
    }
    Ok(())
}

async fn run_serve(
    bind: String,
    rw: bool,
    allowed_email_domain: String,
    trusted_auth_header: Option<String>,
    trust_tool_actor_email: bool,
    write_token_env: Option<String>,
    metadata_only: bool,
) -> Result<()> {
    let allowed_email_domain = allowed_email_domain
        .trim()
        .trim_start_matches('@')
        .to_string();
    let allowed_email_domain = Some(allowed_email_domain).filter(|domain| !domain.is_empty());
    let trusted_auth_header = trusted_auth_header
        .map(|header| header.trim().to_string())
        .filter(|header| !header.is_empty());
    let trusted_auth = trusted_auth_header
        .as_deref()
        .map(|header| {
            let header_name = axum::http::HeaderName::from_bytes(header.as_bytes())
                .with_context(|| format!("Invalid --trusted-auth-header value: {header}"))?;
            Ok::<_, anyhow::Error>(TrustedAuthHeaderConfig {
                header_name,
                allowed_email_domain: allowed_email_domain.clone(),
            })
        })
        .transpose()?;
    let write_token =
        match write_token_env {
            Some(name) => Some(std::env::var(&name).with_context(|| {
                format!("--write-token-env was set to {name}, but it is not set")
            })?),
            None => None,
        };
    let _ = MCP_POLICY.set(McpPolicy {
        allowed_email_domain,
        write_token,
        expose_content: !metadata_only,
        trusted_auth_header,
        trust_tool_actor_email,
    });

    println!("================================================================================");
    println!("CAPSA MCP SERVER");
    println!("================================================================================");
    println!("BIND......: {}", bind);
    println!(
        "MODE......: {}",
        if rw { "READ-WRITE" } else { "READ-ONLY" }
    );
    if let Some(domain) = mcp_policy().allowed_email_domain.as_deref() {
        println!("DOMAIN....: {}", domain);
    }
    println!(
        "AUTH......: {}",
        match mcp_policy().trusted_auth_header.as_deref() {
            Some(header) => format!("TRUSTED HEADER {}", header),
            None if mcp_policy().trust_tool_actor_email => {
                "TOOL actor_email (UNSAFE DEV MODE)".to_string()
            }
            None => "OPEN/LOCAL".to_string(),
        }
    );
    println!(
        "CONTENT...: {}",
        if mcp_policy().expose_content {
            "ENABLED"
        } else {
            "METADATA-ONLY"
        }
    );
    println!(
        "WRITE AUTH: {}",
        if mcp_policy().write_token.is_some() {
            "TOKEN"
        } else {
            "OFF"
        }
    );
    println!();

    print!("INITIALIZING DATABASE CONNECTION...");
    let config = CONFIG.get().expect("Config not initialized");
    let db = if rw {
        DocumentDatabase::new(config).await?
    } else {
        DocumentDatabase::new_reader(config).await?
    };
    let conn: CapsaConn = Arc::new(tokio::sync::Mutex::new(db.connect().await?));
    println!(" DONE");
    println!();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::DEBUG.into()),
        )
        .init();

    println!("LISTENING ON http://{}/", bind);
    println!("================================================================================");

    let ct = tokio_util::sync::CancellationToken::new();
    let server_config = StreamableHttpServerConfig {
        cancellation_token: ct.child_token(),
        ..Default::default()
    };
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    let shutdown = async move {
        tokio::signal::ctrl_c().await.unwrap();
        ct.cancel();
    };

    if rw {
        let service = StreamableHttpService::new(
            {
                let conn = conn.clone();
                move || Ok(CapsaServer::new(conn.clone()))
            },
            LocalSessionManager::default().into(),
            server_config,
        );
        let router = add_trusted_auth_layer(
            Router::new()
                .fallback_service(service)
                .layer(tower_http::trace::TraceLayer::new_for_http()),
            trusted_auth.clone(),
        );
        axum::serve(listener, router)
            .with_graceful_shutdown(shutdown)
            .await?;
    } else {
        let service = StreamableHttpService::new(
            {
                let conn = conn.clone();
                move || Ok(CapsaServerRO::new(conn.clone()))
            },
            LocalSessionManager::default().into(),
            server_config,
        );
        let router = add_trusted_auth_layer(
            Router::new()
                .fallback_service(service)
                .layer(tower_http::trace::TraceLayer::new_for_http()),
            trusted_auth,
        );
        axum::serve(listener, router)
            .with_graceful_shutdown(shutdown)
            .await?;
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use lopdf::{Dictionary, Document, Object, Stream};
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// Build a synthetic multi-page PDF entirely in memory.
    ///
    /// Each page contains a unique marker of the form "MARKER_PAGE_N" so tests
    /// can verify both content and page ordering.
    fn make_synthetic_pdf(page_count: usize) -> NamedTempFile {
        let mut doc = Document::with_version("1.5");

        // Pre-allocate the pages-tree object ID so pages can reference it as parent
        let pages_id = doc.new_object_id();

        // Helvetica is a standard Type1 font — no embedding required
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(Object::Dictionary(font));

        let mut fonts_dict = Dictionary::new();
        fonts_dict.set("F1", Object::Reference(font_id));
        let mut resources = Dictionary::new();
        resources.set("Font", Object::Dictionary(fonts_dict));

        let mut page_ids = vec![];
        for i in 0..page_count {
            let marker = format!("MARKER_PAGE_{}", i + 1);
            let content_bytes = format!("BT /F1 12 Tf 72 720 Td ({}) Tj ET", marker).into_bytes();
            let content_id = doc.add_object(Object::Stream(Stream::new(
                Dictionary::new(),
                content_bytes,
            )));

            let mut page = Dictionary::new();
            page.set("Type", Object::Name(b"Page".to_vec()));
            page.set("Parent", Object::Reference(pages_id));
            page.set(
                "MediaBox",
                Object::Array(vec![
                    Object::Integer(0),
                    Object::Integer(0),
                    Object::Integer(612),
                    Object::Integer(792),
                ]),
            );
            page.set("Contents", Object::Reference(content_id));
            page.set("Resources", Object::Dictionary(resources.clone()));
            page_ids.push(doc.add_object(Object::Dictionary(page)));
        }

        let kids: Vec<Object> = page_ids.iter().map(|id| Object::Reference(*id)).collect();
        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(kids));
        pages.set("Count", Object::Integer(page_count as i64));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut catalog = Dictionary::new();
        catalog.set("Type", Object::Name(b"Catalog".to_vec()));
        catalog.set("Pages", Object::Reference(pages_id));
        let catalog_id = doc.add_object(Object::Dictionary(catalog));
        doc.trailer.set("Root", Object::Reference(catalog_id));

        let mut tmp = NamedTempFile::new().expect("tempfile");
        let mut buf = Vec::new();
        doc.save_to(&mut buf).expect("save pdf");
        tmp.write_all(&buf).expect("write pdf");
        tmp
    }

    #[test]
    fn test_pdf_extraction_returns_text() {
        let tmp = make_synthetic_pdf(20);
        let (metadata, text) =
            extract_pdf_metadata_and_text_sync(tmp.path()).expect("extraction should succeed");

        assert!(!text.trim().is_empty(), "extracted text must not be empty");
        assert!(
            metadata.get("title").is_some(),
            "metadata must contain a title field"
        );
        // All 20 pages should contribute text
        for i in 1..=20 {
            assert!(
                text.contains(&format!("MARKER_PAGE_{}", i)),
                "missing marker for page {}",
                i
            );
        }
    }

    #[test]
    fn test_pdf_extraction_page_order() {
        let tmp = make_synthetic_pdf(30);
        let (_, text) = extract_pdf_metadata_and_text_sync(tmp.path()).unwrap();

        // Verify pages appear in ascending order by finding each marker's position
        let positions: Vec<usize> = (1..=30)
            .map(|i| {
                text.find(&format!("MARKER_PAGE_{}", i))
                    .unwrap_or_else(|| panic!("missing marker for page {}", i))
            })
            .collect();

        for w in positions.windows(2) {
            assert!(
                w[0] < w[1],
                "page order not preserved: pos {} >= {}",
                w[0],
                w[1]
            );
        }
    }

    #[tokio::test]
    async fn test_pdf_extraction_async() {
        // Exercises the spawn_blocking wrapper end-to-end
        let tmp = make_synthetic_pdf(5);
        let path = tmp.path().to_path_buf();
        let (_, text) = extract_pdf_metadata_and_text(&path)
            .await
            .expect("async extraction should succeed");
        assert!(text.contains("MARKER_PAGE_1"));
        assert!(text.contains("MARKER_PAGE_5"));
    }

    /// Build a synthetic PPTX (ZIP) in memory with `slide_count` slides.
    ///
    /// Each slide XML contains a single paragraph with "SLIDE_N_TEXT".
    fn make_synthetic_pptx(slide_count: usize) -> NamedTempFile {
        use std::io::Write as _;

        let tmp = NamedTempFile::new().expect("tempfile");
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(tmp.path())
            .expect("open tempfile");
        let mut zip = zip::ZipWriter::new(file);
        let options = zip::write::FileOptions::<()>::default()
            .compression_method(zip::CompressionMethod::Stored);

        // docProps/core.xml — minimal Dublin Core metadata
        zip.start_file("docProps/core.xml", options).unwrap();
        zip.write_all(
            br#"<?xml version="1.0"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title>Synthetic Presentation</dc:title>
  <dc:creator>Test Author</dc:creator>
</cp:coreProperties>"#,
        )
        .unwrap();

        // One slide XML per slide
        for i in 1..=slide_count {
            let name = format!("ppt/slides/slide{}.xml", i);
            zip.start_file(name, options).unwrap();
            let xml = format!(
                r#"<?xml version="1.0"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:txBody>
      <a:p><a:r><a:t>SLIDE_{}_TEXT</a:t></a:r></a:p>
    </p:txBody></p:sp>
  </p:spTree></p:cSld>
</p:sld>"#,
                i
            );
            zip.write_all(xml.as_bytes()).unwrap();
        }

        zip.finish().unwrap();
        tmp
    }

    #[test]
    fn test_pptx_extraction_returns_text() {
        let tmp = make_synthetic_pptx(10);
        let (metadata, text) =
            extract_pptx_metadata_and_text_sync(tmp.path()).expect("extraction should succeed");

        assert!(!text.trim().is_empty(), "extracted text must not be empty");
        assert_eq!(
            metadata.get("title").and_then(|v| v.as_str()),
            Some("Synthetic Presentation")
        );
        assert_eq!(
            metadata.get("creator").and_then(|v| v.as_str()),
            Some("Test Author")
        );
        assert_eq!(
            metadata.get("slide_count").and_then(|v| v.as_u64()),
            Some(10)
        );
        for i in 1..=10 {
            assert!(
                text.contains(&format!("SLIDE_{}_TEXT", i)),
                "missing text for slide {}",
                i
            );
        }
    }

    #[test]
    fn test_pptx_extraction_slide_order() {
        let tmp = make_synthetic_pptx(20);
        let (_, text) = extract_pptx_metadata_and_text_sync(tmp.path()).unwrap();

        let positions: Vec<usize> = (1..=20)
            .map(|i| {
                text.find(&format!("SLIDE_{}_TEXT", i))
                    .unwrap_or_else(|| panic!("missing text for slide {}", i))
            })
            .collect();

        for w in positions.windows(2) {
            assert!(
                w[0] < w[1],
                "slide order not preserved: pos {} >= {}",
                w[0],
                w[1]
            );
        }
    }

    #[tokio::test]
    async fn test_pptx_extraction_async() {
        let tmp = make_synthetic_pptx(5);
        let path = tmp.path().to_path_buf();
        let (metadata, text) = extract_pptx_metadata_and_text(&path)
            .await
            .expect("async extraction should succeed");
        assert!(text.contains("SLIDE_1_TEXT"));
        assert!(text.contains("SLIDE_5_TEXT"));
        assert_eq!(
            metadata.get("slide_count").and_then(|v| v.as_u64()),
            Some(5)
        );
    }

    fn make_temp_file_with_size(size: u64) -> NamedTempFile {
        let tmp = NamedTempFile::new().expect("tempfile");
        tmp.as_file().set_len(size).expect("set file size");
        tmp
    }

    #[test]
    fn test_ingest_size_limit_allows_files_up_to_limit() {
        let tmp = make_temp_file_with_size(MAX_INGEST_FILE_SIZE_BYTES);

        assert_eq!(oversized_ingest_file_error(tmp.path()).unwrap(), None);
    }

    #[test]
    fn test_ingest_size_limit_rejects_files_over_limit() {
        let tmp = make_temp_file_with_size(MAX_INGEST_FILE_SIZE_BYTES + 1);

        let message = oversized_ingest_file_error(tmp.path())
            .unwrap()
            .expect("oversized file should be rejected");
        assert!(message.contains("too big to ingest"));
        assert!(message.contains("4.0 MB limit"));
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize global configuration
    let api_key = std::env::var("CAPSA_API_KEY")
        .ok()
        .map(secrecy::SecretString::from);
    CONFIG.get_or_init(|| {
        Config::new(cli.base_url, cli.model, cli.db_path, api_key)
            .with_executor(Executor::parallel())
    });

    match cli.command {
        Commands::Pdf {
            path,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_pdf_document(
                path,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Pptx {
            path,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_pptx_document(
                path,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Txt {
            path,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_txt_document(
                path,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Xls {
            path,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_xls_document(
                path,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Code {
            path,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_code_documents(
                path,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Url {
            url,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_url_document(
                url,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Meeting {
            path,
            title,
            date,
            participants,
            metadata_json,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_meeting_document(
                path,
                title,
                date,
                participants,
                metadata_json,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Yt {
            id_or_url,
            lang,
            tags,
            category,
            access,
            allowed_people,
        } => {
            add_yt_document(
                id_or_url,
                lang,
                metadata_options(tags, category, access, allowed_people),
            )
            .await?;
        }
        Commands::Ask {
            query,
            distance,
            top_k,
        } => {
            ask_query(query, distance, top_k).await?;
        }
        Commands::Serve {
            bind,
            rw,
            allowed_email_domain,
            trusted_auth_header,
            trust_tool_actor_email,
            write_token_env,
            metadata_only,
        } => {
            run_serve(
                bind,
                rw,
                allowed_email_domain,
                trusted_auth_header,
                trust_tool_actor_email,
                write_token_env,
                metadata_only,
            )
            .await?;
        }
        Commands::List { limit, offset } => {
            list_documents(limit, offset).await?;
        }
        Commands::Tags => {
            list_tags().await?;
        }
        Commands::UpdateMetadata {
            doc_id,
            metadata_json,
        } => {
            update_document_metadata(doc_id, metadata_json).await?;
        }
        Commands::Categorize {
            doc_id,
            category,
            tags,
            allowed_people,
        } => {
            categorize_document(doc_id, category, tags, allowed_people).await?;
        }
        Commands::Delete { doc_id } => {
            delete_document(doc_id).await?;
        }
        Commands::Status { verbose } => {
            show_status(verbose).await?;
        }
        Commands::Retry => {
            retry_failed().await?;
        }
    }

    Ok(())
}
