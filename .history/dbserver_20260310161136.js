/**
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║   MySQL RAG Server — Guided Menu Flow                           ║
 * ║   Works with MySQL Workbench databases                          ║
 * ║                                                                  ║
 * ║  Same guided question tree + session state as server.js         ║
 * ║  100% compatible with ChatWidget.jsx — no frontend changes.     ║
 * ║                                                                  ║
 * ║  SETUP:                                                          ║
 * ║    1. npm install mysql2 groq-sdk @xenova/transformers           ║
 * ║                   dotenv express cors                            ║
 * ║    2. .env:                                                      ║
 * ║         MYSQL_HOST=localhost                                     ║
 * ║         MYSQL_PORT=3306                                          ║
 * ║         MYSQL_USER=root                                          ║
 * ║         MYSQL_PASSWORD=your_password                             ║
 * ║         MYSQL_DATABASE=your_database_name                        ║
 * ║         GROQ_API_KEY=your_groq_key                               ║
 * ║    3. node server-mysql.js                                       ║
 * ║    4. POST /setup    — create RAG tables (run once)              ║
 * ║    5. POST /ingest   — embed your data + build menu tree         ║
 * ╚══════════════════════════════════════════════════════════════════╝
 */

import express from "express";
import cors    from "cors";
import dotenv  from "dotenv";
import mysql   from "mysql2/promise";
import { pipeline } from "@xenova/transformers";
import Groq    from "groq-sdk";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

/* ══════════════════════════════════════════════
   MYSQL CONNECTION POOL
   Reads credentials from .env
   Connects to your MySQL Workbench database
══════════════════════════════════════════════ */
const pool = mysql.createPool({
  host:     process.env.MYSQL_HOST     || "localhost",
  port:     parseInt(process.env.MYSQL_PORT || "3306"),
  user:     process.env.MYSQL_USER     || "root",
  password: process.env.MYSQL_PASSWORD || "94666simar",
  database: process.env.MYSQL_DATABASE || "sys",
  waitForConnections: true,
  connectionLimit:    10,
  queueLimit:         0,
});

// Test connection on startup
async function testConnection() {
  try {
    const conn = await pool.getConnection();
    conn.release();
    console.log(`✅ MySQL connected → ${process.env.MYSQL_DATABASE}`);
  } catch (err) {
    console.error("❌ MySQL connection failed:", err.message);
    console.error("   Check MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE in .env");
  }
}

/* ══════════════════════════════════════
   GROQ
══════════════════════════════════════ */
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

async function callGroq(prompt, maxTokens = 1000) {
  const result = await groq.chat.completions.create({
    model: "llama-3.3-70b-versatile",
    messages: [{ role: "user", content: prompt }],
    max_tokens: maxTokens,
  });
  return result.choices[0].message.content.trim();
}

/* ══════════════════════════════════════
   EMBEDDER (local, no API needed)
══════════════════════════════════════ */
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

/* ══════════════════════════════════════
   COSINE SIMILARITY
   Used to rank chunks since MySQL has no
   native vector search (pre v9)
══════════════════════════════════════ */
function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot   += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/* ══════════════════════════════════════
   IN-MEMORY SOURCE METADATA
══════════════════════════════════════ */
let sourceMeta = {
  sourceName:     null,
  ingestedAt:     null,
  totalChunks:    0,
  welcomeMessage: null,
  menuTree:       [],
  contactInfo:    { emails: [], phones: [] },
  previewText:    "",
};

/* ══════════════════════════════════════
   SESSION STATE
   Tracks where each user is in menu tree
══════════════════════════════════════ */
const sessionState = new Map();

function getSessionState(sessionId) {
  return sessionState.get(sessionId) || { depth: "root", topicIndex: null, childIndex: null };
}

/* ══════════════════════════════════════════════
   DB HELPERS — RAG tables
══════════════════════════════════════════════ */
async function saveMetaToDB(meta) {
  await pool.execute(
    `INSERT INTO rag_metadata (\`key\`, value)
     VALUES (?, ?)
     ON DUPLICATE KEY UPDATE value = VALUES(value)`,
    ["source_meta", JSON.stringify(meta)]
  );
}

async function loadMetaFromDB() {
  const [rows] = await pool.execute(
    `SELECT value FROM rag_metadata WHERE \`key\` = 'source_meta'`
  );
  if (rows.length > 0) {
    sourceMeta = JSON.parse(rows[0].value);
    console.log("Loaded source metadata from DB.");
  }
}

async function insertChunk(content, embedding, sourceTable, sourceId, meta = {}) {
  await pool.execute(
    `INSERT INTO rag_embeddings (content, embedding, source_table, source_id, meta)
     VALUES (?, ?, ?, ?, ?)`,
    [content, JSON.stringify(embedding), sourceTable, String(sourceId), JSON.stringify(meta)]
  );
}

// Retrieve all embeddings and rank in-memory
// For large datasets (10k+ rows) consider chunking or caching
async function retrieveChunks(question, topK = 8) {
  const qVec = await getEmbedding(question);
  const [rows] = await pool.execute(
    `SELECT content, source_table, source_id, meta, embedding FROM rag_embeddings`
  );
  const scored = rows.map(row => {
    const emb = JSON.parse(row.embedding);
    return {
      content:      row.content,
      source_table: row.source_table,
      source_id:    row.source_id,
      meta:         typeof row.meta === "string" ? JSON.parse(row.meta) : row.meta,
      score:        cosineSimilarity(qVec, emb),
    };
  });
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

/* ══════════════════════════════════════
   CONTACT HELPERS
══════════════════════════════════════ */
function extractContactInfo(text) {
  const emailRegex = /[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g;
  const phoneRegex = /(\+?\d{1,3}[\s\-.]?)?(\(?\d{2,4}\)?[\s\-.]?)(\d{3,4}[\s\-.]?\d{3,4}[\s\-.]?\d{0,4})/g;
  const emails = [...new Set(text.match(emailRegex) || [])].slice(0, 3);
  const rawPhones = text.match(phoneRegex) || [];
  const phones = [...new Set(
    rawPhones.map(p => p.trim()).filter(p => p.replace(/\D/g, "").length >= 7)
  )].slice(0, 3);
  return { emails, phones };
}

function buildContactString(contactInfo) {
  if (!contactInfo) return "";
  const lines = [];
  if (contactInfo.emails?.length) lines.push("Email: " + contactInfo.emails.join(", "));
  if (contactInfo.phones?.length) lines.push("Phone: " + contactInfo.phones.join(", "));
  if (!lines.length) return "";
  return "\n\nFor further queries, feel free to reach out directly:\n" + lines.join("\n");
}

/* ══════════════════════════════════════
   SMALL TALK
══════════════════════════════════════ */
const SMALL_TALK_PATTERNS = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i, /^what('s| is) up[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i, /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^(ok|okay|sure|got it|cool|great|nice)[!.,?]*$/i,
  /^who are you[?!.]*$/i, /^what (can|do) you do[?!.]*$/i, /^help[?!.]*$/i,
];
function isSmallTalk(q) { return SMALL_TALK_PATTERNS.some(p => p.test(q.trim())); }
function smallTalkReply(question) {
  const q = question.trim().toLowerCase();
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q)) return sourceMeta.welcomeMessage || "Hello! How can I help you today?";
  if (/how are you/.test(q)) return "Doing great, thanks! How can I help you today?";
  if (/thanks|thank you|thx|ty/.test(q)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye|see you|cya/.test(q)) return "Goodbye! Come back anytime.";
  return "Got it! Choose a topic from the menu or ask me anything.";
}

/* ══════════════════════════════════════════════════════
   MENU TREE BUILDER
   Reads data preview → asks Groq to identify topics
   and sub-items → builds 2-level guided menu
══════════════════════════════════════════════════════ */
async function buildMenuTree(previewText, fullText) {
  const topicsPrompt =
    "You are analyzing business data. Identify the 4-6 most important MAIN TOPICS a user would want to ask about.\n\n" +
    "Return ONLY a JSON array of objects. Each object must have:\n" +
    "  - label: short display name (2-4 words, e.g. 'Courses', 'Pricing', 'Team', 'FAQs')\n" +
    "  - query: the full question to ask the AI about this topic\n\n" +
    "No markdown, no explanation, just the raw JSON array.\n" +
    "Example: [{\"label\":\"Products\",\"query\":\"What products are available?\"},{\"label\":\"Pricing\",\"query\":\"What are the prices?\"}]\n\n" +
    "Data preview:\n" + previewText.slice(0, 2000) + "\n\nJSON array:";

  let topicsRaw = await callGroq(topicsPrompt, 600);
  topicsRaw = topicsRaw.replace(/```json|```/gi, "").trim();

  let topics = [];
  try {
    topics = JSON.parse(topicsRaw);
    if (!Array.isArray(topics)) topics = [];
  } catch (e) {
    console.error("Topics parse error:", e.message);
    topics = [
      { label: "Products",  query: "What products are available?" },
      { label: "Pricing",   query: "What are the prices?" },
      { label: "Team",      query: "Who is on the team?" },
      { label: "Contact",   query: "What are the contact details?" },
    ];
  }

  const menuTree = [];
  for (const topic of topics.slice(0, 6)) {
    const childPrompt =
      "For the topic '" + topic.label + "' in this data, identify 2-5 specific sub-items the user might ask about.\n\n" +
      "Return ONLY a JSON array of objects with:\n" +
      "  - label: short name of the item (e.g. 'PTE Academic', 'iPhone 15', 'John Smith')\n" +
      "  - query: full question about this specific item\n\n" +
      "If no clear sub-items exist, return []. No markdown, just JSON.\n\n" +
      "Data:\n" + fullText.slice(0, 3000) +
      "\n\nTopic: " + topic.label + "\nJSON array:";

    let childRaw = await callGroq(childPrompt, 400);
    childRaw = childRaw.replace(/```json|```/gi, "").trim();
    let children = [];
    try {
      children = JSON.parse(childRaw);
      if (!Array.isArray(children)) children = [];
    } catch (e) { children = []; }

    menuTree.push({ label: topic.label, query: topic.query, children: children.slice(0, 5) });
  }

  console.log("Menu tree built:", JSON.stringify(menuTree, null, 2));
  return menuTree;
}

async function generateWelcomeMessage(previewText) {
  const prompt =
    "Write a SHORT warm welcome for a chat assistant. Max 2 sentences. " +
    "First: greet and say what it can help with. Second: invite them to choose a topic. " +
    "No bullets or symbols. Under 30 words.\n\nData preview:\n" + previewText + "\n\nWelcome:";
  let msg = await callGroq(prompt, 200);
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  msg = sentences.slice(0, 2).join(" ").trim();
  const words = msg.split(/\s+/);
  if (words.length > 35) msg = words.slice(0, 35).join(" ").trimEnd().replace(/[,;]$/, "") + ".";
  return msg;
}

/* ══════════════════════════════════════════════════════
   MENU NAVIGATION — exact match + session state
══════════════════════════════════════════════════════ */
function findMatchInTree(question) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return { level: null };
  const q = question.toLowerCase();

  for (let ti = 0; ti < tree.length; ti++) {
    for (let ci = 0; ci < (tree[ti].children || []).length; ci++) {
      const child = tree[ti].children[ci];
      if (child.query.toLowerCase() === q || child.label.toLowerCase() === q) {
        return { level: "child", topicIndex: ti, childIndex: ci };
      }
    }
  }
  for (let ti = 0; ti < tree.length; ti++) {
    const topic = tree[ti];
    if (topic.query.toLowerCase() === q || topic.label.toLowerCase() === q) {
      return { level: "topic", topicIndex: ti };
    }
  }
  return { level: null };
}

function getNextOptions(question, sessionId) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return null;

  const match = findMatchInTree(question);
  const state = getSessionState(sessionId);

  if (match.level === "child") {
    const topic = tree[match.topicIndex];
    sessionState.set(sessionId, { depth: "child", topicIndex: match.topicIndex, childIndex: match.childIndex });
    const others = topic.children.filter((_, i) => i !== match.childIndex);
    return {
      type: "child_detail",
      parentLabel: topic.label,
      currentItem: topic.children[match.childIndex].label,
      options: others.length
        ? others.map(c => ({ label: c.label, query: c.query }))
        : tree.map(t => ({ label: t.label, query: t.query })),
      showBackToMenu: true,
    };
  }

  if (match.level === "topic") {
    const topic = tree[match.topicIndex];
    sessionState.set(sessionId, { depth: "topic", topicIndex: match.topicIndex, childIndex: null });
    if (topic.children?.length) {
      return {
        type: "children",
        parentLabel: topic.label,
        options: topic.children.map(c => ({ label: c.label, query: c.query })),
        showBackToMenu: true,
      };
    }
  }

  if (state.depth === "child" && state.topicIndex !== null) {
    const topic = tree[state.topicIndex];
    const others = (topic.children || []).filter((_, i) => i !== state.childIndex);
    if (others.length) {
      return {
        type: "child_detail",
        parentLabel: topic.label,
        options: others.map(c => ({ label: c.label, query: c.query })),
        showBackToMenu: true,
      };
    }
  }

  if (state.depth === "topic" && state.topicIndex !== null) {
    const topic = tree[state.topicIndex];
    if (topic.children?.length) {
      return {
        type: "children",
        parentLabel: topic.label,
        options: topic.children.map(c => ({ label: c.label, query: c.query })),
        showBackToMenu: true,
      };
    }
  }

  sessionState.set(sessionId, { depth: "root", topicIndex: null, childIndex: null });
  return {
    type: "menu",
    options: tree.map(t => ({ label: t.label, query: t.query })),
    showBackToMenu: false,
  };
}

/* ══════════════════════════════════════════════════════════════
   POST /setup
   Creates the two RAG tables inside your MySQL database.
   Run once. Safe to re-run (IF NOT EXISTS).
══════════════════════════════════════════════════════════════ */
app.post("/setup", async (req, res) => {
  try {
    // Embeddings table — stores JSON embedding + source info
    await pool.execute(`
      CREATE TABLE IF NOT EXISTS rag_embeddings (
        id           INT AUTO_INCREMENT PRIMARY KEY,
        content      TEXT         NOT NULL,
        embedding    LONGTEXT     NOT NULL,
        source_table VARCHAR(100),
        source_id    VARCHAR(100),
        meta         JSON,
        created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    `);

    // Metadata table — stores welcome message, menu tree etc.
    await pool.execute(`
      CREATE TABLE IF NOT EXISTS rag_metadata (
        \`key\`     VARCHAR(100) PRIMARY KEY,
        value       LONGTEXT     NOT NULL,
        updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    `);

    res.json({ ok: true, message: "RAG tables created in your MySQL database." });
  } catch (err) {
    console.error("Setup error:", err);
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   POST /ingest
   AUTO-DISCOVERS all tables in your database, reads every column,
   and embeds each row automatically. No manual config needed.

   Body (optional):
   {
     "clearExisting": true,
     "tables": ["analysis", "customer"]   ← omit to ingest ALL tables
   }
══════════════════════════════════════════════════════════════ */

// System tables to always skip (MySQL internal tables)
const SKIP_TABLES = new Set([
  "rag_embeddings", "rag_metadata",
  "sys_config", "innodb_index_stats", "innodb_table_stats",
  "slave_master_info", "slave_relay_log_info", "slave_worker_info",
  "slow_log", "general_log", "help_category", "help_keyword",
  "help_relation", "help_topic", "time_zone", "time_zone_name",
  "time_zone_transition", "time_zone_transition_type", "user",
  "db", "tables_priv", "columns_priv", "procs_priv", "proxies_priv",
  "plugin", "servers", "func", "event", "proc",
]);

// Columns that are usually IDs/timestamps — skip from text
const SKIP_COLUMNS = new Set([
  "created_at", "updated_at", "deleted_at", "timestamp",
  "created_date", "updated_date", "modified_at", "modified_date",
]);

// Build a natural language sentence from a row automatically
function rowToText(tableName, row, columns) {
  const parts = [`[${tableName}]`];
  for (const col of columns) {
    if (SKIP_COLUMNS.has(col.toLowerCase())) continue;
    const val = row[col];
    if (val === null || val === undefined || val === "") continue;
    // Format column name nicely: snake_case → "Snake Case"
    const label = col.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    parts.push(`${label}: ${val}`);
  }
  return parts.join(". ");
}

app.post("/ingest", async (req, res) => {
  const { clearExisting = true, tables: requestedTables } = req.body || {};

  try {
    if (clearExisting) {
      await pool.execute("DELETE FROM rag_embeddings");
      console.log("Cleared existing embeddings.");
    }

    // Step 1: discover all tables in the database
    const [allTableRows] = await pool.execute(`
      SELECT TABLE_NAME
      FROM information_schema.TABLES
      WHERE TABLE_SCHEMA = DATABASE()
        AND TABLE_TYPE = 'BASE TABLE'
      ORDER BY TABLE_NAME
    `);

    let tablesToIngest = allTableRows
      .map(r => r.TABLE_NAME)
      .filter(t => !SKIP_TABLES.has(t));

    // If caller specified specific tables, filter to those
    if (requestedTables?.length) {
      tablesToIngest = tablesToIngest.filter(t => requestedTables.includes(t));
    }

    if (tablesToIngest.length === 0) {
      return res.status(400).json({ error: "No user tables found in database." });
    }

    console.log(`Found tables to ingest: ${tablesToIngest.join(", ")}`);

    let totalChunks    = 0;
    let allPreviewText = "";

    // Step 2: for each table, get columns then embed every row
    for (const tableName of tablesToIngest) {
      try {
        // Get column names for this table
        const [colRows] = await pool.execute(`
          SELECT COLUMN_NAME, DATA_TYPE
          FROM information_schema.COLUMNS
          WHERE TABLE_SCHEMA = DATABASE()
            AND TABLE_NAME = ?
          ORDER BY ORDINAL_POSITION
        `, [tableName]);

        const columns = colRows.map(c => c.COLUMN_NAME);

        // Try to find a primary key column (id, or first column)
        const pkCol = columns.find(c => c.toLowerCase() === "id") || columns[0];

        // Fetch all rows
        const [rows] = await pool.execute(
          `SELECT * FROM \`${tableName}\` LIMIT 5000`
        );

        console.log(`Ingesting ${rows.length} rows from [${tableName}]...`);

        for (const row of rows) {
          const text = rowToText(tableName, row, columns);
          if (text.length < 10) continue; // skip empty rows

          const embedding = await getEmbedding(text);

          // Store all non-skip columns as meta
          const meta = {};
          for (const col of columns) {
            if (!SKIP_COLUMNS.has(col.toLowerCase()) && row[col] !== null) {
              meta[col] = row[col];
            }
          }

          await insertChunk(text, embedding, tableName, row[pkCol] ?? totalChunks, meta);
          totalChunks++;
          if (allPreviewText.length < 1500) allPreviewText += text + " ";
        }
      } catch (tableErr) {
        console.warn(`Skipping table [${tableName}]: ${tableErr.message}`);
      }
    }

    if (totalChunks === 0) {
      return res.status(400).json({
        error: "No rows ingested. Your tables may be empty.",
      });
    }

    const previewText = allPreviewText.slice(0, 1500);
    const contactInfo = extractContactInfo(allPreviewText);

    console.log("Building menu tree...");
    const menuTree = await buildMenuTree(previewText, allPreviewText.slice(0, 5000));

    console.log("Generating welcome message...");
    const welcomeMessage = await generateWelcomeMessage(previewText);

    sourceMeta = {
      sourceName:     requestedTables?.length ? requestedTables.join(", ") : "all tables",
      ingestedAt:     new Date().toISOString(),
      totalChunks,
      welcomeMessage,
      menuTree,
      contactInfo,
      previewText,
    };

    await saveMetaToDB(sourceMeta);

    // Refresh schema cache so new tables are immediately queryable
    await loadTableSchemas();

    res.json({
      ok:             true,
      message:        `Ingested ${totalChunks} chunks successfully.`,
      totalChunks,
      sourceName:     sourceMeta.sourceName,
      welcomeMessage,
      menuTree,
    });
  } catch (err) {
    console.error("Ingest error:", err);
    res.status(500).json({ error: "Ingest failed: " + err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   POST /insert
   Add or update a single row without re-ingesting everything.
   Useful when one record changes in MySQL Workbench.

   Body: { "table": "products", "id": 42 }
══════════════════════════════════════════════════════════════ */
app.post("/insert", async (req, res) => {
  const { table, id } = req.body;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });

  try {
    // Delete old embedding for this row
    await pool.execute(
      "DELETE FROM rag_embeddings WHERE source_table = ? AND source_id = ?",
      [table, String(id)]
    );

    // Auto-discover columns for this table
    const [colRows] = await pool.execute(`
      SELECT COLUMN_NAME FROM information_schema.COLUMNS
      WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ?
      ORDER BY ORDINAL_POSITION
    `, [table]);

    if (!colRows.length) return res.status(404).json({ error: `Table '${table}' not found.` });

    const columns = colRows.map(c => c.COLUMN_NAME);
    const pkCol   = columns.find(c => c.toLowerCase() === "id") || columns[0];

    // Fetch the specific row
    const [rows] = await pool.execute(
      `SELECT * FROM \`${table}\` WHERE \`${pkCol}\` = ? LIMIT 1`, [id]
    );
    if (!rows.length) return res.status(404).json({ error: "Row not found" });

    const row  = rows[0];
    const text = rowToText(table, row, columns);
    const meta = {};
    for (const col of columns) {
      if (!SKIP_COLUMNS.has(col.toLowerCase()) && row[col] !== null) meta[col] = row[col];
    }

    const embedding = await getEmbedding(text);
    await insertChunk(text, embedding, table, id, meta);
    res.json({ ok: true, message: `Inserted embedding for ${table} id=${id}` });
  } catch (err) {
    console.error("Insert error:", err);
    res.status(500).json({ error: "Insert failed: " + err.message });
  }
});

/* DELETE /embedding?table=products&id=42 */
app.delete("/embedding", async (req, res) => {
  const { table, id } = req.query;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });
  try {
    await pool.execute(
      "DELETE FROM rag_embeddings WHERE source_table = ? AND source_id = ?",
      [table, String(id)]
    );
    res.json({ ok: true, message: `Deleted embedding for ${table} id=${id}` });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* DELETE /embeddings/all */
app.delete("/embeddings/all", async (req, res) => {
  try {
    const [result] = await pool.execute("DELETE FROM rag_embeddings");
    res.json({ ok: true, deleted: result.affectedRows });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* GET /search?q=...&k=5 — debug retrieval */
app.get("/search", async (req, res) => {
  const { q, k = 5 } = req.query;
  if (!q) return res.status(400).json({ error: "q param required" });
  try {
    const chunks = await retrieveChunks(q, parseInt(k));
    res.json({ query: q, results: chunks.map(c => ({ content: c.content, score: c.score, source: c.source_table })) });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   SMART QUERY DETECTOR
   Figures out if the user wants:
   - Full table data         → "show all customers" / "list analysis"
   - Specific columns        → "show customer name and email"
   - Filtered data           → "customers from Delhi"
   - Conversational answer   → everything else
══════════════════════════════════════════════════════════════ */

// Cache of table schemas: { tableName: [col1, col2, ...] }
let tableSchemaCache = {};

async function loadTableSchemas() {
  const [allTableRows] = await pool.execute(`
    SELECT TABLE_NAME FROM information_schema.TABLES
    WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'
  `);
  for (const { TABLE_NAME } of allTableRows) {
    if (SKIP_TABLES.has(TABLE_NAME)) continue;
    const [cols] = await pool.execute(`
      SELECT COLUMN_NAME FROM information_schema.COLUMNS
      WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ?
      ORDER BY ORDINAL_POSITION
    `, [TABLE_NAME]);
    tableSchemaCache[TABLE_NAME.toLowerCase()] = cols.map(c => c.COLUMN_NAME);
  }
  console.log("Table schemas cached:", Object.keys(tableSchemaCache).join(", "));
}

// Detect which table the user is asking about
function detectTable(question) {
  const q = question.toLowerCase();
  for (const tableName of Object.keys(tableSchemaCache)) {
    // Match table name or its singular form
    const singular = tableName.endsWith("s") ? tableName.slice(0, -1) : tableName;
    if (q.includes(tableName) || q.includes(singular)) {
      return tableName;
    }
  }
  return null;
}

// Detect which columns user wants (returns [] if all columns wanted)
function detectColumns(question, tableColumns) {
  const q = question.toLowerCase();
  const matched = [];
  for (const col of tableColumns) {
    const colLower = col.toLowerCase();
    const colReadable = colLower.replace(/_/g, " ");
    if (q.includes(colLower) || q.includes(colReadable)) {
      matched.push(col);
    }
  }
  return matched;
}

// Detect if user wants tabular data
function wantsTableData(question) {
  const q = question.toLowerCase();
  const tableKeywords = [
    "show", "list", "display", "give me", "get", "fetch",
    "all", "table", "data", "records", "rows", "entries",
    "show me", "see all", "view", "what are all",
  ];
  return tableKeywords.some(kw => q.includes(kw));
}

// Build a safe dynamic SELECT query
async function fetchTableData(tableName, columns = [], filterHint = "") {
  const actualCols = tableSchemaCache[tableName.toLowerCase()];
  if (!actualCols) return null;

  // Decide which columns to select
  const selectCols = columns.length > 0
    ? columns.filter(c => actualCols.includes(c))
    : actualCols.filter(c => !SKIP_COLUMNS.has(c.toLowerCase()));

  if (selectCols.length === 0) return null;

  const colList = selectCols.map(c => `\`${c}\``).join(", ");
  const realTable = Object.keys(tableSchemaCache).find(
    t => t.toLowerCase() === tableName.toLowerCase()
  ) || tableName;

  // Use backtick-quoted table name from original case
  const [allTables] = await pool.execute(`
    SELECT TABLE_NAME FROM information_schema.TABLES
    WHERE TABLE_SCHEMA = DATABASE() AND LOWER(TABLE_NAME) = ?
  `, [tableName.toLowerCase()]);

  const exactTableName = allTables[0]?.TABLE_NAME || tableName;

  const [rows] = await pool.execute(
    `SELECT ${colList} FROM \`${exactTableName}\` LIMIT 200`
  );

  return { columns: selectCols, rows };
}

/* ══════════════════════════════════════════════════════════════
   POST /chat — Smart data-aware chat endpoint
   Returns either:
   - tableData: { columns, rows }  → frontend renders as table
   - answer: string                → frontend renders as text

   Body: { "question": "...", "history": [...], "sessionId": "..." }
══════════════════════════════════════════════════════════════ */
app.post("/chat", async (req, res) => {
  try {
    const { question, history = [], sessionId = "default" } = req.body;
    if (!question?.trim()) return res.status(400).json({ error: "question is required" });
    const trimmed = question.trim();

    // Small talk
    if (isSmallTalk(trimmed)) {
      sessionState.set(sessionId, { depth: "root", topicIndex: null, childIndex: null });
      return res.json({
        answer: smallTalkReply(trimmed),
        nextOptions: {
          type: "menu",
          options: (sourceMeta.menuTree || []).map(t => ({ label: t.label, query: t.query })),
          showBackToMenu: false,
        },
      });
    }

    const [countRows] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    if (countRows[0].cnt === 0) {
      return res.json({ answer: "No data ingested yet. Please run POST /ingest first.", nextOptions: null });
    }

    // ── SMART QUERY DETECTION ──────────────────────────────
    const detectedTable = detectTable(trimmed);

    if (detectedTable && wantsTableData(trimmed)) {
      const tableColumns = tableSchemaCache[detectedTable] || [];
      const wantedCols   = detectColumns(trimmed, tableColumns);

      const tableData = await fetchTableData(detectedTable, wantedCols);

      if (tableData && tableData.rows.length > 0) {
        const colDesc = wantedCols.length > 0
          ? `Showing columns: ${wantedCols.join(", ")}`
          : `Showing all columns`;

        const nextOptions = getNextOptions(trimmed, sessionId);

        return res.json({
          answer: `Here is the data from the "${detectedTable}" table. ${colDesc}. ${tableData.rows.length} record(s) found.`,
          tableData,           // ← frontend uses this to render a table
          nextOptions,
          meta: { source: detectedTable, rows: tableData.rows.length },
        });
      }
    }

    // ── COLUMN-ONLY QUERY (no "show/list" but mentions columns) ──
    if (detectedTable) {
      const tableColumns = tableSchemaCache[detectedTable] || [];
      const wantedCols   = detectColumns(trimmed, tableColumns);

      if (wantedCols.length > 0) {
        const tableData = await fetchTableData(detectedTable, wantedCols);
        if (tableData && tableData.rows.length > 0) {
          const nextOptions = getNextOptions(trimmed, sessionId);
          return res.json({
            answer: `Here is the "${wantedCols.join(", ")}" data from the "${detectedTable}" table. ${tableData.rows.length} record(s) found.`,
            tableData,
            nextOptions,
            meta: { source: detectedTable, rows: tableData.rows.length },
          });
        }
      }
    }

    // ── CONVERSATIONAL RAG ANSWER ──────────────────────────
    const topChunks = await retrieveChunks(trimmed, 8);
    const bestScore = topChunks[0]?.score || 0;

    const context = topChunks
      .map((c, i) => `[Source: ${c.source_table} | #${i+1}]: ${c.content}`)
      .join("\n\n");

    const historyText = history
      .slice(-6)
      .map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const contactString = buildContactString(sourceMeta.contactInfo);

    // List available tables so AI knows what data exists
    const availableTables = Object.keys(tableSchemaCache).join(", ");

    const prompt =
      "You are a helpful, friendly, and accurate AI assistant for a business database.\n\n" +
      `Available tables: ${availableTables}\n\n` +
      (sourceMeta.sourceName ? `Data source: "${sourceMeta.sourceName}"\n\n` : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the data context provided below.\n" +
      "2. Be conversational, warm, and helpful.\n" +
      "3. If the context has relevant info, answer fully and clearly.\n" +
      "4. If exact info is missing, share the closest related info.\n" +
      "5. If the user asks to see a table or list data, tell them which table you found and what columns it has.\n" +
      (contactString ? "6. For contact queries, end with:" + contactString + "\n" : "") +
      "7. No markdown symbols (*, -, #). Plain prose or numbered lists only.\n" +
      "8. Be concise. Do not repeat the question.\n\n" +
      (historyText ? "Conversation:\n" + historyText + "\n\n" : "") +
      "Data Context:\n" + context +
      "\n\nQuestion: " + trimmed + "\n\nAnswer:";

    const answer = await callGroq(prompt);
    const nextOptions = getNextOptions(trimmed, sessionId);

    res.json({
      answer,
      nextOptions,
      meta: { topScore: parseFloat(bestScore.toFixed(3)), chunksUsed: topChunks.length, source: sourceMeta.sourceName || null },
    });
  } catch (err) {
    console.error("Chat error:", err);
    res.status(500).json({ error: "Chat failed: " + err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   GET /status — ChatWidget.jsx calls this on mount
══════════════════════════════════════════════════════════════ */
app.get("/status", async (req, res) => {
  try {
    const [countRows] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    res.json({
      ready:          countRows[0].cnt > 0,
      sourceName:     sourceMeta.sourceName || null,
      totalChunks:    countRows[0].cnt,
      ingestedAt:     sourceMeta.ingestedAt || null,
      welcomeMessage: sourceMeta.welcomeMessage || null,
      menuTree:       sourceMeta.menuTree || [],
    });
  } catch (err) {
    res.json({
      ready: false, sourceName: null, totalChunks: 0, ingestedAt: null,
      welcomeMessage: "Hello! I am your AI assistant. How can I help you today?",
      menuTree: [],
    });
  }
});

/* GET /stats — per-table chunk counts */
app.get("/stats", async (req, res) => {
  try {
    const [rows] = await pool.execute(`
      SELECT source_table, COUNT(*) AS chunks
      FROM rag_embeddings
      GROUP BY source_table
      ORDER BY source_table
    `);
    res.json({ tables: rows, meta: sourceMeta });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   START SERVER
══════════════════════════════════════════════════════════════ */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await testConnection();
  await initEmbedder();

  try { await loadMetaFromDB(); }
  catch (err) { console.log("No metadata yet — run /setup then /ingest."); }

  try { await loadTableSchemas(); }
  catch (err) { console.log("Schema cache skipped:", err.message); }

  app.listen(PORT, () => {
    console.log(`\nServer running on http://localhost:${PORT}\n`);
    console.log("Endpoints:");
    console.log("  POST   /setup           — create RAG tables in MySQL (run once)");
    console.log("  POST   /ingest          — embed your MySQL data + build guided menu");
    console.log("  POST   /insert          — add/update one row");
    console.log("  DELETE /embedding       — remove one row embedding");
    console.log("  DELETE /embeddings/all  — wipe all embeddings");
    console.log("  GET    /search?q=...    — test retrieval");
    console.log("  POST   /chat            — chat (same API as PDF server)");
    console.log("  GET    /status          — ChatWidget uses this on mount");
    console.log("  GET    /stats           — per-table chunk counts\n");
  });
}

startServer();