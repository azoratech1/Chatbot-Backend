/**
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║         PostgreSQL + pgvector RAG Server                        ║
 * ║                                                                  ║
 * ║  Drop-in replacement for server.js — same chat API,             ║
 * ║  same ChatWidget.jsx — only the data source changes.            ║
 * ║                                                                  ║
 * ║  SETUP:                                                          ║
 * ║    1. npm install pg @google/generative-ai @xenova/transformers  ║
 * ║                      dotenv express cors                         ║
 * ║    2. In your Postgres DB run:                                   ║
 * ║         CREATE EXTENSION IF NOT EXISTS vector;                   ║
 * ║    3. Add to .env:                                               ║
 * ║         DATABASE_URL=postgres://user:pass@host:5432/dbname       ║
 * ║         GEMINI_API_KEY=your_key_here                             ║
 * ║    4. node server-postgres.js                                    ║
 * ║    5. Hit POST /setup  once  to create tables                    ║
 * ║    6. Hit POST /ingest to pull your DB data and embed it         ║
 * ╚══════════════════════════════════════════════════════════════════╝
 */

import express    from "express";
import cors       from "cors";
import dotenv     from "dotenv";
import pg         from "pg";
import { pipeline } from "@xenova/transformers";
import { GoogleGenerativeAI } from "@google/generative-ai";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

/* ================================================================
   DATABASE CONNECTION
   ================================================================ */
const pool = new pg.Pool({
  connectionString: process.env.DATABASE_URL,
  ssl: process.env.DATABASE_SSL === "true" ? { rejectUnauthorized: false } : false,
});

// Test connection on startup
pool.connect((err, client, release) => {
  if (err) {
    console.error("❌ Database connection failed:", err.message);
  } else {
    release();
    console.log("✅ Database connected");
  }
});

/* ================================================================
   GEMINI SETUP
   ================================================================ */
const genAI     = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const chatModel = genAI.getGenerativeModel({ model: "models/gemini-2.5-flash" });

/* ================================================================
   EMBEDDING MODEL
   ================================================================ */
let embedder;

async function initEmbedder() {
  console.log("Loading embedding model...");
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  console.log("Embedding model ready.");
}

async function getEmbedding(text) {
  const out = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}

/* ================================================================
   METADATA (in-memory, mirrors what the PDF version stored)
   ================================================================ */
let sourceMeta = {
  sourceName:        null,   // e.g. "products table"
  ingestedAt:        null,
  totalChunks:       0,
  welcomeMessage:    null,
  suggestedQuestions: [],
  contactInfo:       { emails: [], phones: [] },
  previewText:       "",
};

/* ================================================================
   SETUP ENDPOINT
   Creates the pgvector extension + embeddings table.
   Run once. Safe to re-run (uses IF NOT EXISTS).

   POST /setup
   ================================================================ */
app.post("/setup", async (req, res) => {
  try {
    // 1. Enable pgvector extension
    await pool.query(`CREATE EXTENSION IF NOT EXISTS vector`);

    // 2. Embeddings table
    //    - content      : the raw text chunk
    //    - embedding    : 384-dim vector (all-MiniLM-L6-v2 output size)
    //    - source_table : which DB table this came from
    //    - source_id    : the PK of the original row (for reference)
    //    - meta         : any extra fields you want to store as JSON
    await pool.query(`
      CREATE TABLE IF NOT EXISTS rag_embeddings (
        id           SERIAL PRIMARY KEY,
        content      TEXT        NOT NULL,
        embedding    vector(384) NOT NULL,
        source_table TEXT,
        source_id    TEXT,
        meta         JSONB       DEFAULT '{}'
      )
    `);

    // 3. HNSW index for fast approximate nearest-neighbour search
    //    cosine distance = best for normalised embeddings
    await pool.query(`
      CREATE INDEX IF NOT EXISTS rag_embeddings_hnsw
      ON rag_embeddings
      USING hnsw (embedding vector_cosine_ops)
      WITH (m = 16, ef_construction = 64)
    `);

    // 4. Source metadata table — stores welcome message, suggested Qs, etc.
    await pool.query(`
      CREATE TABLE IF NOT EXISTS rag_metadata (
        key   TEXT PRIMARY KEY,
        value JSONB
      )
    `);

    res.json({ ok: true, message: "Tables and index created successfully." });
  } catch (err) {
    console.error("Setup error:", err);
    res.status(500).json({ error: err.message });
  }
});

/* ================================================================
   HELPER — save / load metadata to Postgres
   ================================================================ */
async function saveMetaToDB(meta) {
  await pool.query(`
    INSERT INTO rag_metadata (key, value)
    VALUES ('source_meta', $1)
    ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
  `, [JSON.stringify(meta)]);
}

async function loadMetaFromDB() {
  const result = await pool.query(
    `SELECT value FROM rag_metadata WHERE key = 'source_meta'`
  );
  if (result.rows.length > 0) {
    sourceMeta = result.rows[0].value;
    console.log("Loaded source metadata from DB.");
  }
}

/* ================================================================
   HELPER — insert one chunk + embedding
   ================================================================ */
async function insertChunk(content, embedding, sourceTable, sourceId, meta = {}) {
  await pool.query(`
    INSERT INTO rag_embeddings (content, embedding, source_table, source_id, meta)
    VALUES ($1, $2::vector, $3, $4, $5)
  `, [content, JSON.stringify(embedding), sourceTable, String(sourceId), JSON.stringify(meta)]);
}

/* ================================================================
   HELPER — retrieve top-K similar chunks via cosine similarity
   ================================================================ */
async function retrieveChunks(question, topK = 8) {
  const qVec = await getEmbedding(question);

  const result = await pool.query(`
    SELECT
      content,
      source_table,
      source_id,
      meta,
      1 - (embedding <=> $1::vector) AS score
    FROM rag_embeddings
    ORDER BY embedding <=> $1::vector
    LIMIT $2
  `, [JSON.stringify(qVec), topK]);

  console.log("Top 3 retrieved chunks:");
  result.rows.slice(0, 3).forEach((r, i) => {
    console.log(`  [${i+1}] score=${parseFloat(r.score).toFixed(3)} source=${r.source_table} preview="${r.content.slice(0,80)}..."`);
  });

  return result.rows;
}

/* ================================================================
   AI HELPERS — welcome message, suggested Qs, follow-up Qs
   ================================================================ */
async function generateWelcomeMessage(previewText) {
  const prompt =
    "A database has been connected as a knowledge source. Write a SHORT warm welcome message.\n\n" +
    "RULES: Max 2 sentences. First: greet and say what this data is about. " +
    "Second: invite them to ask. No bullets, *, -, #. Under 30 words. Natural and warm.\n\n" +
    "Data preview:\n" + previewText + "\n\nWelcome message:";

  const result = await chatModel.generateContent(prompt);
  let msg = result.response.text().trim();
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  msg = sentences.slice(0, 2).join(" ").trim();
  const words = msg.split(/\s+/);
  if (words.length > 35) msg = words.slice(0, 35).join(" ").trimEnd().replace(/[,;]$/, "") + ".";
  return msg;
}

async function generateSuggestedQuestions(previewText) {
  const prompt =
    "Based on the data below, generate exactly 4 short questions a user might ask.\n\n" +
    "Return ONLY a JSON array of 4 strings. No markdown. Each max 8 words.\n" +
    "Example: [\"What products do you have?\", \"What are the prices?\", \"Any discounts available?\", \"How do I order?\"]\n\n" +
    "Data preview:\n" + previewText + "\n\nJSON array:";

  const result = await chatModel.generateContent(prompt);
  let raw = result.response.text().trim().replace(/```json|```/gi, "").trim();
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed))
      return parsed.slice(0, 4).map(q => String(q).trim().split(/\s+/).slice(0, 10).join(" "));
  } catch (e) { console.error("Suggested Q error:", e.message); }
  return ["What data is available?", "Can you summarize this?", "What are the key details?", "Tell me more."];
}

async function generateFollowUpQuestions(question, answer, previewText) {
  const prompt =
    "A user asked a question and got an answer from a database knowledge base. " +
    "Generate exactly 3 short follow-up questions.\n\n" +
    "Return ONLY a JSON array of 3 strings. No markdown. Each max 8 words.\n\n" +
    "Question: " + question + "\nAnswer: " + answer.slice(0, 500) + "\nContext: " + previewText.slice(0, 400) +
    "\n\nJSON array:";

  const result = await chatModel.generateContent(prompt);
  let raw = result.response.text().trim().replace(/```json|```/gi, "").trim();
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed))
      return parsed.slice(0, 3).map(q => String(q).trim().split(/\s+/).slice(0, 10).join(" "));
  } catch (e) { console.error("Follow-up Q error:", e.message); }
  return ["Tell me more.", "What else should I know?", "Any other details?"];
}

/* ================================================================
   CONTACT INFO EXTRACTOR
   ================================================================ */
function extractContactInfo(text) {
  const emailRegex = /[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g;
  const phoneRegex = /(\+?\d{1,3}[\s\-.]?)?(\(?\d{2,4}\)?[\s\-.]?)(\d{3,4}[\s\-.]?\d{3,4}[\s\-.]?\d{0,4})/g;
  const emails = [...new Set(text.match(emailRegex) || [])].slice(0, 3);
  const rawPhones = text.match(phoneRegex) || [];
  const phones = [...new Set(rawPhones.map(p => p.trim()).filter(p => p.replace(/\D/g, "").length >= 7))].slice(0, 3);
  return { emails, phones };
}

function buildContactString(contactInfo) {
  if (!contactInfo) return "";
  const lines = [];
  if (contactInfo.emails?.length) lines.push("Email: " + contactInfo.emails.join(", "));
  if (contactInfo.phones?.length) lines.push("Phone: " + contactInfo.phones.join(", "));
  if (!lines.length) return "";
  return "\n\nFor further queries, feel free to reach out:\n" + lines.join("\n");
}

/* ================================================================
   SMALL TALK
   ================================================================ */
const SMALL_TALK = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i, /^what('s| is) up[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i, /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^(ok|okay|sure|got it|cool|great|nice)[!.,?]*$/i,
  /^who are you[?!.]*$/i, /^what (can|do) you do[?!.]*$/i, /^help[?!.]*$/i,
];
function isSmallTalk(q) { return SMALL_TALK.some(p => p.test(q.trim())); }
function smallTalkReply(question) {
  const q = question.trim().toLowerCase();
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q))
    return sourceMeta.welcomeMessage || "Hello! I am your AI assistant. How can I help you today?";
  if (/how are you/.test(q)) return "Doing great, thanks! How can I help you today?";
  if (/thanks|thank you|thx|ty/.test(q)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye|see you|cya/.test(q)) return "Goodbye! Come back anytime.";
  if (/who are you|what.*you do|what can you do/.test(q) || /^help/.test(q))
    return sourceMeta.welcomeMessage || "I am an AI assistant. Ask me anything about the available data.";
  return "Got it! Feel free to ask me anything.";
}

/* ================================================================
   ╔══════════════════════════════════╗
   ║   INGEST ENDPOINT                ║
   ║   POST /ingest                   ║
   ║                                  ║
   ║   Body (optional):               ║
   ║   {                              ║
   ║     "clearExisting": true,       ║
   ║     "tables": ["products"]       ║
   ║   }                              ║
   ╚══════════════════════════════════╝

   This is the section you customise for your own DB schema.
   Each block below ingests one table. Add/remove/modify blocks
   to match your actual tables and columns.
   ================================================================ */
app.post("/ingest", async (req, res) => {
  const { clearExisting = true, tables } = req.body;

  try {
    // Optionally wipe existing embeddings before re-ingesting
    if (clearExisting) {
      await pool.query("DELETE FROM rag_embeddings");
      console.log("Cleared existing embeddings.");
    }

    let totalChunks = 0;
    let allPreviewText = "";

    /* ────────────────────────────────────────────────────────────
       BLOCK 1: PRODUCTS TABLE
       Reads: id, name, description, price, category, stock_qty
       ──────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("products")) {
      const rows = await pool.query(`
        SELECT id, name, description, price, category, stock_qty
        FROM products
        WHERE active = true
        ORDER BY id
      `);

      console.log(`Ingesting ${rows.rows.length} products...`);

      for (const row of rows.rows) {
        // Build a natural-language sentence from the row
        const text =
          `Product: ${row.name}. ` +
          `Category: ${row.category}. ` +
          `Price: $${row.price}. ` +
          `Stock: ${row.stock_qty} units available. ` +
          `Description: ${row.description}`;

        const embedding = await getEmbedding(text);

        await insertChunk(text, embedding, "products", row.id, {
          name:     row.name,
          price:    row.price,
          category: row.category,
        });

        totalChunks++;
        if (totalChunks <= 3) allPreviewText += text + " ";
      }
    }

    /* ────────────────────────────────────────────────────────────
       BLOCK 2: COURSES TABLE
       Reads: id, title, description, duration, price, instructor
       ──────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("courses")) {
      const rows = await pool.query(`
        SELECT id, title, description, duration, price, instructor
        FROM courses
        ORDER BY id
      `);

      console.log(`Ingesting ${rows.rows.length} courses...`);

      for (const row of rows.rows) {
        const text =
          `Course: ${row.title}. ` +
          `Instructor: ${row.instructor}. ` +
          `Duration: ${row.duration}. ` +
          `Price: $${row.price}. ` +
          `About: ${row.description}`;

        const embedding = await getEmbedding(text);

        await insertChunk(text, embedding, "courses", row.id, {
          title:      row.title,
          instructor: row.instructor,
          price:      row.price,
        });

        totalChunks++;
        if (totalChunks <= 3) allPreviewText += text + " ";
      }
    }

    /* ────────────────────────────────────────────────────────────
       BLOCK 3: FAQS TABLE
       Reads: id, question, answer, category
       ──────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("faqs")) {
      const rows = await pool.query(`
        SELECT id, question, answer, category
        FROM faqs
        ORDER BY id
      `);

      console.log(`Ingesting ${rows.rows.length} FAQs...`);

      for (const row of rows.rows) {
        // For FAQs embed Q+A together so both are searchable
        const text =
          `Question: ${row.question} ` +
          `Answer: ${row.answer} ` +
          `Category: ${row.category}`;

        const embedding = await getEmbedding(text);

        await insertChunk(text, embedding, "faqs", row.id, {
          question: row.question,
          category: row.category,
        });

        totalChunks++;
        if (totalChunks <= 3) allPreviewText += text + " ";
      }
    }

    /* ────────────────────────────────────────────────────────────
       BLOCK 4: STAFF / CONTACT TABLE
       Reads: id, name, role, email, phone, department
       ──────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("staff")) {
      const rows = await pool.query(`
        SELECT id, name, role, email, phone, department
        FROM staff
        WHERE active = true
        ORDER BY department, name
      `);

      console.log(`Ingesting ${rows.rows.length} staff records...`);

      for (const row of rows.rows) {
        const text =
          `Staff: ${row.name}. ` +
          `Role: ${row.role}. ` +
          `Department: ${row.department}. ` +
          `Email: ${row.email}. ` +
          `Phone: ${row.phone}`;

        const embedding = await getEmbedding(text);

        await insertChunk(text, embedding, "staff", row.id, {
          name:       row.name,
          role:       row.role,
          email:      row.email,
          phone:      row.phone,
          department: row.department,
        });

        totalChunks++;
        if (totalChunks <= 3) allPreviewText += text + " ";
      }
    }

    /* ────────────────────────────────────────────────────────────
       BLOCK 5: GENERIC / CUSTOM TABLE
       ▶ COPY THIS BLOCK FOR ANY NEW TABLE YOU WANT TO ADD

       if (!tables || tables.includes("YOUR_TABLE_NAME")) {
         const rows = await pool.query(`
           SELECT id, col1, col2, col3 FROM YOUR_TABLE_NAME
         `);
         for (const row of rows.rows) {
           const text = `col1: ${row.col1}. col2: ${row.col2}. col3: ${row.col3}`;
           const embedding = await getEmbedding(text);
           await insertChunk(text, embedding, "YOUR_TABLE_NAME", row.id, { ...row });
           totalChunks++;
         }
       }
       ──────────────────────────────────────────────────────────── */

    /* ── Generate AI welcome + suggested questions ── */
    const previewText = allPreviewText.slice(0, 1500);

    console.log("Generating welcome message...");
    const welcomeMessage = await generateWelcomeMessage(previewText);

    console.log("Generating suggested questions...");
    const suggestedQuestions = await generateSuggestedQuestions(previewText);

    // Extract any contact info found in the data
    const contactInfo = extractContactInfo(allPreviewText);

    sourceMeta = {
      sourceName:        tables ? tables.join(", ") : "all tables",
      ingestedAt:        new Date().toISOString(),
      totalChunks,
      welcomeMessage,
      suggestedQuestions,
      contactInfo,
      previewText,
    };

    await saveMetaToDB(sourceMeta);

    res.json({
      ok: true,
      message:           `Ingested ${totalChunks} chunks successfully.`,
      totalChunks,
      sourceName:        sourceMeta.sourceName,
      welcomeMessage,
      suggestedQuestions,
    });
  } catch (err) {
    console.error("Ingest error:", err);
    res.status(500).json({ error: "Ingest failed: " + err.message });
  }
});

/* ================================================================
   INSERT SINGLE ROW ENDPOINT
   Use this to add/update one record without re-ingesting everything.

   POST /insert
   Body: { "table": "products", "id": 42 }
   ================================================================ */
app.post("/insert", async (req, res) => {
  const { table, id } = req.body;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });

  try {
    // Delete any existing embedding for this row
    await pool.query(
      "DELETE FROM rag_embeddings WHERE source_table = $1 AND source_id = $2",
      [table, String(id)]
    );

    let text = "";
    let meta = {};

    // Fetch the row and build text — add cases for your tables
    if (table === "products") {
      const r = await pool.query("SELECT * FROM products WHERE id = $1", [id]);
      if (!r.rows.length) return res.status(404).json({ error: "Row not found" });
      const row = r.rows[0];
      text = `Product: ${row.name}. Category: ${row.category}. Price: $${row.price}. Description: ${row.description}`;
      meta = { name: row.name, price: row.price, category: row.category };

    } else if (table === "courses") {
      const r = await pool.query("SELECT * FROM courses WHERE id = $1", [id]);
      if (!r.rows.length) return res.status(404).json({ error: "Row not found" });
      const row = r.rows[0];
      text = `Course: ${row.title}. Instructor: ${row.instructor}. Duration: ${row.duration}. Price: $${row.price}. About: ${row.description}`;
      meta = { title: row.title, instructor: row.instructor };

    } else if (table === "faqs") {
      const r = await pool.query("SELECT * FROM faqs WHERE id = $1", [id]);
      if (!r.rows.length) return res.status(404).json({ error: "Row not found" });
      const row = r.rows[0];
      text = `Question: ${row.question} Answer: ${row.answer} Category: ${row.category}`;
      meta = { question: row.question };

    } else if (table === "staff") {
      const r = await pool.query("SELECT * FROM staff WHERE id = $1", [id]);
      if (!r.rows.length) return res.status(404).json({ error: "Row not found" });
      const row = r.rows[0];
      text = `Staff: ${row.name}. Role: ${row.role}. Department: ${row.department}. Email: ${row.email}. Phone: ${row.phone}`;
      meta = { name: row.name, role: row.role, email: row.email };

    } else {
      return res.status(400).json({ error: `Unknown table: ${table}` });
    }

    const embedding = await getEmbedding(text);
    await insertChunk(text, embedding, table, id, meta);

    res.json({ ok: true, message: `Inserted embedding for ${table} id=${id}` });
  } catch (err) {
    console.error("Insert error:", err);
    res.status(500).json({ error: "Insert failed: " + err.message });
  }
});

/* ================================================================
   DELETE SINGLE ROW ENDPOINT
   Remove embedding when a record is deleted from your DB.

   DELETE /embedding?table=products&id=42
   ================================================================ */
app.delete("/embedding", async (req, res) => {
  const { table, id } = req.query;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });

  try {
    await pool.query(
      "DELETE FROM rag_embeddings WHERE source_table = $1 AND source_id = $2",
      [table, String(id)]
    );
    res.json({ ok: true, message: `Deleted embedding for ${table} id=${id}` });
  } catch (err) {
    console.error("Delete error:", err);
    res.status(500).json({ error: "Delete failed: " + err.message });
  }
});

/* ================================================================
   CLEAR ALL EMBEDDINGS ENDPOINT
   Wipe everything — useful before a full re-ingest.

   DELETE /embeddings/all
   ================================================================ */
app.delete("/embeddings/all", async (req, res) => {
  try {
    const result = await pool.query("DELETE FROM rag_embeddings");
    res.json({ ok: true, deleted: result.rowCount });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ================================================================
   SEARCH ENDPOINT (utility / debug)
   Test what chunks come back for a query without going through Gemini.

   GET /search?q=what+are+the+prices&k=5
   ================================================================ */
app.get("/search", async (req, res) => {
  const { q, k = 5 } = req.query;
  if (!q) return res.status(400).json({ error: "q param required" });

  try {
    const chunks = await retrieveChunks(q, parseInt(k));
    res.json({ query: q, results: chunks });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ================================================================
   CHAT ENDPOINT  (identical API to PDF server.js)
   Compatible with ChatWidget.jsx — no frontend changes needed.

   POST /chat
   Body: { "question": "...", "history": [...] }
   ================================================================ */
app.post("/chat", async (req, res) => {
  try {
    const { question, history = [] } = req.body;
    if (!question?.trim()) return res.status(400).json({ error: "question is required" });

    const trimmed = question.trim();

    // Small talk shortcuts
    if (isSmallTalk(trimmed)) {
      return res.json({
        answer: smallTalkReply(trimmed),
        followUpQuestions: sourceMeta.suggestedQuestions || [],
      });
    }

    // Check if anything has been ingested
    const countResult = await pool.query("SELECT COUNT(*) FROM rag_embeddings");
    if (parseInt(countResult.rows[0].count) === 0) {
      return res.json({
        answer: "No data has been ingested yet. Please run POST /ingest first.",
        followUpQuestions: [],
      });
    }

    // Retrieve relevant chunks
    const topChunks = await retrieveChunks(trimmed, 8);
    const bestScore = topChunks[0] ? parseFloat(topChunks[0].score) : 0;

    const context = topChunks
      .map((c, i) => `[Source: ${c.source_table} | Result ${i+1}]: ${c.content}`)
      .join("\n\n");

    const historyText = history
      .slice(-6)
      .map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const contactString = buildContactString(sourceMeta.contactInfo);
    const suggestedQsText = (sourceMeta.suggestedQuestions || []).join(", ");

    const prompt =
      "You are a helpful, friendly, and accurate AI assistant for a business. " +
      "You answer questions based on the data provided below.\n\n" +
      (sourceMeta.sourceName ? `Data source: "${sourceMeta.sourceName}"\n\n` : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the data context provided below.\n" +
      "2. Be conversational, warm, and helpful.\n" +
      "3. If the context has relevant info, answer fully and clearly.\n" +
      "4. IMPORTANT — If the exact info is not in the context:\n" +
      "   - Do NOT say 'not found' or 'I cannot find this'.\n" +
      "   - Share the closest related info you can find.\n" +
      "   - Suggest 1 or 2 related questions from: " + suggestedQsText + "\n" +
      (contactString ? "   - End with: " + contactString + "\n" : "") +
      "5. No markdown symbols (*, -, #). Plain prose or numbered lists only.\n" +
      "6. Be concise. Do not repeat the question.\n\n" +
      (historyText ? "Recent conversation:\n" + historyText + "\n\n" : "") +
      "Data Context:\n" + context +
      "\n\nQuestion: " + trimmed + "\n\nAnswer:";

    const result = await chatModel.generateContent(prompt);
    const answer = result.response.text().trim();

    const followUpQuestions = await generateFollowUpQuestions(
      trimmed, answer, sourceMeta.previewText || ""
    );

    res.json({
      answer,
      followUpQuestions,
      meta: {
        topScore:   bestScore.toFixed(3),
        chunksUsed: topChunks.length,
        source:     sourceMeta.sourceName || null,
      },
    });
  } catch (err) {
    console.error("Chat error:", err);
    res.status(500).json({ error: "Chat failed: " + err.message });
  }
});

/* ================================================================
   STATUS ENDPOINT  (identical to PDF server.js)
   ChatWidget.jsx calls this on mount.

   GET /status
   ================================================================ */
app.get("/status", async (req, res) => {
  try {
    const countResult = await pool.query("SELECT COUNT(*) FROM rag_embeddings");
    const totalChunks = parseInt(countResult.rows[0].count);

    res.json({
      ready:              totalChunks > 0,
      sourceName:         sourceMeta.sourceName || null,
      totalChunks,
      ingestedAt:         sourceMeta.ingestedAt || null,
      welcomeMessage:     sourceMeta.welcomeMessage || null,
      suggestedQuestions: sourceMeta.suggestedQuestions || [],
    });
  } catch (err) {
    // Table might not exist yet (before /setup is called)
    res.json({
      ready:              false,
      sourceName:         null,
      totalChunks:        0,
      ingestedAt:         null,
      welcomeMessage:     "Hello! I am your AI assistant. How can I help you today?",
      suggestedQuestions: [],
    });
  }
});

/* ================================================================
   STATS ENDPOINT  (bonus — shows per-table chunk counts)

   GET /stats
   ================================================================ */
app.get("/stats", async (req, res) => {
  try {
    const result = await pool.query(`
      SELECT source_table, COUNT(*) AS chunks
      FROM rag_embeddings
      GROUP BY source_table
      ORDER BY source_table
    `);
    res.json({ tables: result.rows, meta: sourceMeta });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ================================================================
   START SERVER
   ================================================================ */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await initEmbedder();

  // Try loading existing metadata from DB
  try {
    await loadMetaFromDB();
  } catch (err) {
    console.log("No metadata found yet (run /setup then /ingest).");
  }

  app.listen(PORT, () => {
    console.log(`\n🚀 Server running on http://localhost:${PORT}`);
    console.log(`\nEndpoints:`);
    console.log(`  POST   /setup           — create tables + index (run once)`);
    console.log(`  POST   /ingest          — pull from DB and embed everything`);
    console.log(`  POST   /insert          — add/update one row`);
    console.log(`  DELETE /embedding       — remove one row's embedding`);
    console.log(`  DELETE /embeddings/all  — wipe all embeddings`);
    console.log(`  GET    /search?q=...    — test retrieval`);
    console.log(`  POST   /chat            — chat (same API as PDF server)`);
    console.log(`  GET    /status          — status (same API as PDF server)`);
    console.log(`  GET    /stats           — per-table chunk counts\n`);
  });
}

startServer();