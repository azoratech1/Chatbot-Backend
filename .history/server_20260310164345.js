/**
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║   MySQL RAG Server v3 — Maximum Accuracy Edition                ║
 * ║                                                                  ║
 * ║  IMPROVEMENTS OVER v2:                                           ║
 * ║  • SQL Query Engine — AI writes real SQL for precise answers    ║
 * ║  • Schema-aware prompts — AI knows every table + column + type  ║
 * ║  • Aggregation queries — totals, counts, averages, max/min      ║
 * ║  • Smarter chunking — rows embedded with full column type ctx   ║
 * ║  • Better menu tree — built from ACTUAL column names + values   ║
 * ║  • Hybrid retrieval — SQL first, RAG fallback                   ║
 * ║  • Query intent classifier — routes to right engine             ║
 * ║  • Embedding cache — avoids re-parsing DB on every query        ║
 * ║  • Low-score chunk filtering — reduces hallucination noise      ║
 * ║  • Rate-limit safe — retry + model: llama-3.1-8b-instant       ║
 * ╚══════════════════════════════════════════════════════════════════╝
 *
 * SETUP:
 *   1. npm install mysql2 groq-sdk @xenova/transformers dotenv express cors
 *   2. .env: MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE, GROQ_API_KEY
 *   3. node server-mysql.js
 *   4. POST /setup   — create RAG tables (once)
 *   5. POST /ingest  — embed data + build menu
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
══════════════════════════════════════════════ */
const pool = mysql.createPool({
  host:               process.env.MYSQL_HOST     || "localhost",
  port:               parseInt(process.env.MYSQL_PORT || "3306"),
  user:               process.env.MYSQL_USER     || "root",
  password:           process.env.MYSQL_PASSWORD || "",
  database:           process.env.MYSQL_DATABASE || "sys",
  waitForConnections: true,
  connectionLimit:    10,
  queueLimit:         0,
  dateStrings:        true,
});

async function testConnection() {
  try {
    const conn = await pool.getConnection();
    conn.release();
    console.log(`✅ MySQL connected → ${process.env.MYSQL_DATABASE}`);
  } catch (err) {
    console.error("❌ MySQL connection failed:", err.message);
  }
}

/* ══════════════════════════════════════════════
   GROQ — with retry on rate limit
══════════════════════════════════════════════ */
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });
const GROQ_MODEL = process.env.GROQ_MODEL || "llama-3.1-8b-instant";

async function callGroq(systemPrompt, userPrompt, maxTokens = 1000, retries = 2) {
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const result = await groq.chat.completions.create({
        model:       GROQ_MODEL,
        messages:    [
          { role: "system", content: systemPrompt },
          { role: "user",   content: userPrompt },
        ],
        max_tokens:  maxTokens,
        temperature: 0.2,
      });
      return result.choices[0].message.content.trim();
    } catch (err) {
      if (err.status === 429 && attempt < retries) {
        const wait = (attempt + 1) * 3000;
        console.warn(`Rate limit hit, retrying in ${wait}ms...`);
        await new Promise(r => setTimeout(r, wait));
      } else throw err;
    }
  }
}

/* ══════════════════════════════════════════════
   EMBEDDER
══════════════════════════════════════════════ */
let embedder;
async function initEmbedder() {
  console.log("Loading embedding model...");
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  console.log("✅ Embedding model ready.");
}
async function getEmbedding(text) {
  const out = await embedder(text.slice(0, 512), { pooling: "mean", normalize: true });
  return Array.from(out.data);
}
function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot   += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return normA && normB ? dot / (Math.sqrt(normA) * Math.sqrt(normB)) : 0;
}

/* ══════════════════════════════════════════════
   SCHEMA CACHE
   Stores column names, types, row counts, samples
   for every user table — used to build AI prompts
══════════════════════════════════════════════ */
let tableSchemaCache = {};   // { tableName: string[] }  (column name list)
let tableDetailCache = {};   // { tableName: { columns, rowCount, sampleValues } }

const SKIP_TABLES = new Set([
  "rag_embeddings", "rag_metadata",
  "sys_config", "innodb_index_stats", "innodb_table_stats",
  "slave_master_info", "slave_relay_log_info", "slave_worker_info",
  "slow_log", "general_log", "help_category", "help_keyword",
  "help_relation", "help_topic", "time_zone", "time_zone_name",
  "time_zone_transition", "time_zone_transition_type",
  "user", "db", "tables_priv", "columns_priv", "procs_priv",
  "proxies_priv", "plugin", "servers", "func", "event", "proc",
]);

const SKIP_COLUMNS = new Set([
  "created_at", "updated_at", "deleted_at", "timestamp",
  "created_date", "updated_date", "modified_at", "modified_date",
  "password", "passwd", "pwd", "hash", "token", "secret",
]);

const NUMERIC_TYPES = new Set(["int","bigint","smallint","tinyint","mediumint","float","double","decimal","numeric","real"]);
const DATE_TYPES    = new Set(["date","datetime","timestamp","year","time"]);
const TEXT_TYPES    = new Set(["varchar","text","char","longtext","mediumtext","tinytext","enum","set"]);

function isNumericCol(col) { return col && NUMERIC_TYPES.has((col.type||"").toLowerCase().split("(")[0]); }
function isDateCol(col)    { return col && DATE_TYPES.has((col.type||"").toLowerCase().split("(")[0]); }
function isTextCol(col)    { return col && TEXT_TYPES.has((col.type||"").toLowerCase().split("(")[0]); }
function isCurrencyCol(col){ return /price|amount|cost|fee|salary|revenue|total|balance|payment|charge/i.test(col?.name||""); }

async function loadTableSchemas() {
  tableSchemaCache = {};
  tableDetailCache = {};

  const [allTableRows] = await pool.execute(`
    SELECT TABLE_NAME FROM information_schema.TABLES
    WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'
    ORDER BY TABLE_NAME
  `);

  for (const { TABLE_NAME } of allTableRows) {
    if (SKIP_TABLES.has(TABLE_NAME)) continue;

    const [cols] = await pool.execute(`
      SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY
      FROM information_schema.COLUMNS
      WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ?
      ORDER BY ORDINAL_POSITION
    `, [TABLE_NAME]);

    const columns = cols.map(c => ({
      name:     c.COLUMN_NAME,
      type:     c.DATA_TYPE,
      nullable: c.IS_NULLABLE === "YES",
      pk:       c.COLUMN_KEY === "PRI",
    }));

    tableSchemaCache[TABLE_NAME.toLowerCase()] = columns.map(c => c.name);
    tableDetailCache[TABLE_NAME.toLowerCase()] = { columns, rowCount: 0, sampleValues: {}, realName: TABLE_NAME };

    try {
      const [[{ cnt }]] = await pool.execute(`SELECT COUNT(*) AS cnt FROM \`${TABLE_NAME}\``);
      tableDetailCache[TABLE_NAME.toLowerCase()].rowCount = cnt;
    } catch {}

    // Sample distinct values per column for schema description
    for (const col of columns) {
      if (SKIP_COLUMNS.has(col.name.toLowerCase())) continue;
      if (!isTextCol(col) && !isNumericCol(col)) continue;
      try {
        const [samples] = await pool.execute(
          `SELECT DISTINCT \`${col.name}\` FROM \`${TABLE_NAME}\`
           WHERE \`${col.name}\` IS NOT NULL AND \`${col.name}\` != ''
           LIMIT 5`
        );
        tableDetailCache[TABLE_NAME.toLowerCase()].sampleValues[col.name] =
          samples.map(r => String(r[col.name]));
      } catch {}
    }
  }

  console.log(`✅ Schema cached: ${Object.keys(tableSchemaCache).join(", ")}`);
}

function buildSchemaDescription() {
  const lines = [];
  for (const [tbl, detail] of Object.entries(tableDetailCache)) {
    const colDescs = detail.columns
      .filter(c => !SKIP_COLUMNS.has(c.name.toLowerCase()))
      .map(c => {
        const samples = detail.sampleValues[c.name];
        const sample  = samples?.length ? ` (e.g. ${samples.slice(0,3).map(v=>`"${v}"`).join(", ")})` : "";
        const flags   = [c.pk ? "PK" : "", c.nullable ? "" : "NOT NULL"].filter(Boolean).join(", ");
        return `    ${c.name} [${c.type}${flags ? " | "+flags : ""}]${sample}`;
      });
    lines.push(`TABLE: ${tbl} (${detail.rowCount} rows)\n${colDescs.join("\n")}`);
  }
  return lines.join("\n\n");
}

/* ══════════════════════════════════════════════
   METADATA
══════════════════════════════════════════════ */
let sourceMeta = {
  sourceName: null, ingestedAt: null, totalChunks: 0,
  welcomeMessage: null, menuTree: [], contactInfo: { emails: [], phones: [] }, previewText: "",
};

async function saveMetaToDB(meta) {
  await pool.execute(
    `INSERT INTO rag_metadata (\`key\`, value) VALUES (?, ?)
     ON DUPLICATE KEY UPDATE value = VALUES(value)`,
    ["source_meta", JSON.stringify(meta)]
  );
}
async function loadMetaFromDB() {
  const [rows] = await pool.execute(`SELECT value FROM rag_metadata WHERE \`key\` = 'source_meta'`);
  if (rows.length > 0) { sourceMeta = JSON.parse(rows[0].value); console.log("✅ Loaded metadata."); }
}

/* ══════════════════════════════════════════════
   RAG CHUNK STORE + EMBEDDING CACHE
══════════════════════════════════════════════ */
async function insertChunk(content, embedding, sourceTable, sourceId, meta = {}) {
  await pool.execute(
    `INSERT INTO rag_embeddings (content, embedding, source_table, source_id, meta)
     VALUES (?, ?, ?, ?, ?)`,
    [content, JSON.stringify(embedding), sourceTable, String(sourceId), JSON.stringify(meta)]
  );
}

let _embeddingCache     = null;
let _embeddingCacheTime = 0;
const CACHE_TTL         = 5 * 60 * 1000;

async function retrieveChunks(question, topK = 10) {
  const qVec = await getEmbedding(question);
  const now  = Date.now();

  if (!_embeddingCache || now - _embeddingCacheTime > CACHE_TTL) {
    const [rows] = await pool.execute(
      `SELECT content, source_table, source_id, meta, embedding FROM rag_embeddings`
    );
    _embeddingCache = rows.map(r => ({
      content:      r.content,
      source_table: r.source_table,
      source_id:    r.source_id,
      meta:         typeof r.meta === "string" ? JSON.parse(r.meta) : r.meta,
      embedding:    JSON.parse(r.embedding),
    }));
    _embeddingCacheTime = now;
    console.log(`  Embedding cache refreshed (${_embeddingCache.length} chunks)`);
  }

  const scored = _embeddingCache.map(r => ({ ...r, score: cosineSimilarity(qVec, r.embedding) }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

function invalidateEmbeddingCache() { _embeddingCache = null; _embeddingCacheTime = 0; }

/* ══════════════════════════════════════════════
   CONTACT
══════════════════════════════════════════════ */
function extractContactInfo(text) {
  const emailRegex = /[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g;
  const phoneRegex = /(\+?\d{1,3}[\s\-.]?)?(\(?\d{2,4}\)?[\s\-.]?)(\d{3,4}[\s\-.]?\d{3,4}[\s\-.]?\d{0,4})/g;
  const emails    = [...new Set(text.match(emailRegex) || [])].slice(0, 3);
  const rawPhones = text.match(phoneRegex) || [];
  const phones    = [...new Set(rawPhones.map(p=>p.trim()).filter(p=>p.replace(/\D/g,"").length>=7))].slice(0,3);
  return { emails, phones };
}
function buildContactString(info) {
  if (!info) return "";
  const lines = [];
  if (info.emails?.length) lines.push("Email: " + info.emails.join(", "));
  if (info.phones?.length) lines.push("Phone: " + info.phones.join(", "));
  return lines.length ? "\n\nFor further queries:\n" + lines.join("\n") : "";
}

/* ══════════════════════════════════════════════
   SMALL TALK
══════════════════════════════════════════════ */
const SMALL_TALK_PATTERNS = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i, /^what('s| is) up[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i,
  /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^(ok|okay|sure|got it|cool|great|nice)[!.,?]*$/i,
  /^who are you[?!.]*$/i, /^what (can|do) you do[?!.]*$/i, /^help[?!.]*$/i,
];
function isSmallTalk(q) { return SMALL_TALK_PATTERNS.some(p => p.test(q.trim())); }
function smallTalkReply(q) {
  const lo = q.trim().toLowerCase();
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(lo)) return sourceMeta.welcomeMessage || "Hello! How can I help you today?";
  if (/how are you/.test(lo)) return "Doing great! How can I assist you today?";
  if (/thanks|thank you/.test(lo)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye/.test(lo)) return "Goodbye! Come back anytime.";
  return "Got it! Choose a topic from the menu or type your question.";
}

/* ══════════════════════════════════════════════════════════════
   SQL QUERY ENGINE
   Classifies intent, generates MySQL SELECT via AI, executes it.
   Falls back to RAG if SQL fails or returns empty.
══════════════════════════════════════════════════════════════ */
function classifyQueryIntent(question) {
  const q = question.toLowerCase();

  const sqlSignals = [
    // Aggregations
    "total", "sum", "count", "how many", "average", "avg",
    "maximum", "minimum", "max", "min", "highest", "lowest",
    "most", "least", "top", "bottom", "largest", "smallest",
    "biggest", "cheapest", "expensive", "percentage", "ratio",
    "breakdown", "distribution", "per ", "by month", "by year",
    "by date", "group by", "between", "greater than", "less than",
    "more than", "fewer than",
    // Filtering / listing
    "show all", "list all", "display all", "all records", "all rows",
    "show me all", "give me all", "fetch all", "get all",
    "filter", "where", "whose", "which ones", "find all", "search for",
    // Lookup
    "find the", "get the", "look up", "lookup",
  ];

  if (sqlSignals.some(kw => q.includes(kw))) return "sql";
  return "rag";
}

function buildSQLSystemPrompt() {
  return `You are an expert MySQL query writer. You have access to the following database schema:

${buildSchemaDescription()}

RULES:
1. Write ONLY a single valid MySQL SELECT query. No INSERT, UPDATE, DELETE, DROP, TRUNCATE.
2. Use backticks around ALL table and column names.
3. Always include LIMIT 200 unless the question asks for a specific count.
4. For text searches use LOWER(\`col\`) LIKE '%value%'.
5. For aggregations, always include GROUP BY where needed.
6. Return ONLY the raw SQL — no explanation, no markdown, no backticks around the SQL.
7. If the question CANNOT be answered from the available tables, return exactly: CANNOT_GENERATE_SQL`;
}

async function runAISQL(question, personCtx = null) {
  const personHint = personCtx
    ? `\nIMPORTANT: Filter all results to only include data related to "${personCtx.name}".`
    : "";

  let sql;
  try {
    sql = await callGroq(
      buildSQLSystemPrompt(),
      `Question: ${question}${personHint}\n\nSQL:`,
      400
    );
    sql = sql.replace(/```sql|```/gi, "").trim();
  } catch (err) {
    console.warn("SQL generation failed:", err.message);
    return null;
  }

  if (!sql || sql === "CANNOT_GENERATE_SQL" || !sql.trim()) return null;

  const firstWord = sql.trim().split(/\s+/)[0].toUpperCase();
  if (firstWord !== "SELECT") {
    console.warn("AI tried non-SELECT SQL — blocked:", sql.slice(0, 80));
    return null;
  }

  try {
    console.log("▶ SQL:", sql.slice(0, 150));
    const [rows] = await pool.execute(sql);
    if (!rows || rows.length === 0) return { sql, rows: [], columns: [] };
    const columns = Object.keys(rows[0]);
    return { sql, rows, columns };
  } catch (err) {
    console.warn("SQL exec error:", err.message);
    return null;
  }
}

/* ══════════════════════════════════════════════════════
   ROW → TEXT  (rich, type-aware)
══════════════════════════════════════════════════════ */
function rowToText(tableName, row, columnDefs) {
  const parts = [`[${tableName}]`];
  for (const col of columnDefs) {
    if (SKIP_COLUMNS.has(col.name.toLowerCase())) continue;
    const val = row[col.name];
    if (val === null || val === undefined || val === "") continue;
    const label = col.name.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    if (isNumericCol(col) && !isNaN(Number(val))) {
      const num = Number(val);
      if (isCurrencyCol(col)) {
        parts.push(`${label}: ${num.toLocaleString("en-IN", { style:"currency", currency:"INR", maximumFractionDigits:2 })}`);
      } else {
        parts.push(`${label}: ${num}`);
      }
    } else {
      parts.push(`${label}: ${val}`);
    }
  }
  return parts.join(". ");
}

/* ══════════════════════════════════════════════════════
   MENU TREE BUILDER v2 — schema-driven
══════════════════════════════════════════════════════ */
async function buildMenuTree(previewText) {
  const schemaDesc = buildSchemaDescription();

  const topicsPrompt =
    `You are analyzing a MySQL database. Based on the schema below, identify 4-6 useful topics a business user would ask about.

Return ONLY a JSON array. Each item: {"label":"Short Label (2-4 words)","query":"Full specific question using real table/column names"}
No markdown, no explanation — raw JSON array only.

SCHEMA:
${schemaDesc.slice(0, 2500)}

DATA PREVIEW:
${previewText.slice(0, 1000)}`;

  let topicsRaw = await callGroq(
    "You output only valid JSON arrays. No markdown. No explanation. No preamble.",
    topicsPrompt,
    700
  );
  topicsRaw = topicsRaw.replace(/```json|```/gi, "").trim();
  // Extract JSON array if wrapped in text
  const jsonMatch = topicsRaw.match(/\[[\s\S]*\]/);
  if (jsonMatch) topicsRaw = jsonMatch[0];

  let topics = [];
  try {
    topics = JSON.parse(topicsRaw);
    if (!Array.isArray(topics)) topics = [];
  } catch {
    topics = [
      { label: "Summary",      query: "Give me a summary of all the data." },
      { label: "All Records",  query: "Show me all records." },
      { label: "Search",       query: "Help me search for a specific record." },
      { label: "Contact Info", query: "What are the contact details?" },
    ];
  }

  const menuTree = [];
  for (const topic of topics.slice(0, 6)) {
    const childPrompt =
      `For the topic "${topic.label}" in this database, generate 2-4 specific sub-questions.
Use real column names and sample values from the schema. Each question should be answerable from the data.
Return ONLY a JSON array: [{"label":"Short Label","query":"Full specific question"}]
If no sub-items make sense, return [].

SCHEMA:
${schemaDesc.slice(0, 2000)}`;

    let childRaw = await callGroq(
      "You output only valid JSON arrays. No markdown.",
      childPrompt,
      400
    );
    childRaw = childRaw.replace(/```json|```/gi, "").trim();
    const cm = childRaw.match(/\[[\s\S]*\]/);
    if (cm) childRaw = cm[0];

    let children = [];
    try {
      children = JSON.parse(childRaw);
      if (!Array.isArray(children)) children = [];
    } catch { children = []; }

    menuTree.push({ label: topic.label, query: topic.query, children: children.slice(0, 4) });
  }

  return menuTree;
}

async function generateWelcomeMessage(previewText) {
  const msg = await callGroq(
    "You write short warm welcome messages for chat assistants. Max 2 sentences, under 30 words. No bullets or markdown.",
    `Write a welcome message for a database assistant. Data preview: ${previewText.slice(0, 400)}`,
    150
  );
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  let out = sentences.slice(0, 2).join(" ").trim();
  const words = out.split(/\s+/);
  if (words.length > 35) out = words.slice(0, 35).join(" ").trimEnd() + ".";
  return out;
}

/* ══════════════════════════════════════════════════════
   MENU NAVIGATION
══════════════════════════════════════════════════════ */
const sessionState = new Map();

function advanceSession(sessionId, match) {
  if (!sourceMeta.menuTree?.length) return;
  if (match.level === "child") {
    sessionState.set(sessionId, { depth:"child", topicIndex:match.topicIndex, childIndex:match.childIndex });
  } else if (match.level === "topic") {
    sessionState.set(sessionId, { depth:"topic", topicIndex:match.topicIndex, childIndex:null });
  } else {
    sessionState.set(sessionId, { depth:"root", topicIndex:null, childIndex:null });
  }
}

function findMatchInTree(question) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return { level: null };
  const q = question.toLowerCase().trim();
  for (let ti = 0; ti < tree.length; ti++) {
    for (let ci = 0; ci < (tree[ti].children||[]).length; ci++) {
      const c = tree[ti].children[ci];
      if (c.query.toLowerCase().trim()===q || c.label.toLowerCase().trim()===q)
        return { level:"child", topicIndex:ti, childIndex:ci };
    }
  }
  for (let ti = 0; ti < tree.length; ti++) {
    const t = tree[ti];
    if (t.query.toLowerCase().trim()===q || t.label.toLowerCase().trim()===q)
      return { level:"topic", topicIndex:ti };
  }
  return { level: null };
}

function getNextOptions(question, sessionId) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return null;
  const match = findMatchInTree(question);
  advanceSession(sessionId, match);

  if (match.level === "child") {
    const topic    = tree[match.topicIndex];
    const siblings = topic.children.filter((_,i) => i !== match.childIndex);
    return {
      type: "child_detail", parentLabel: topic.label,
      currentItem: topic.children[match.childIndex].label,
      options: siblings.length ? siblings.map(c=>({label:c.label,query:c.query})) : tree.map(t=>({label:t.label,query:t.query})),
      showBackToMenu: true,
    };
  }
  if (match.level === "topic") {
    const topic = tree[match.topicIndex];
    if (topic.children?.length) {
      return { type:"children", parentLabel:topic.label,
        options:topic.children.map(c=>({label:c.label,query:c.query})), showBackToMenu:true };
    }
  }
  return { type:"menu", options:tree.map(t=>({label:t.label,query:t.query})), showBackToMenu:false };
}

/* ══════════════════════════════════════════════════════════════
   POST /setup
══════════════════════════════════════════════════════════════ */
app.post("/setup", async (req, res) => {
  try {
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
    await pool.execute(`
      CREATE TABLE IF NOT EXISTS rag_metadata (
        \`key\`    VARCHAR(100) PRIMARY KEY,
        value      LONGTEXT     NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    `);
    res.json({ ok: true, message: "RAG tables created." });
  } catch (err) {
    console.error("Setup error:", err);
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   POST /ingest
══════════════════════════════════════════════════════════════ */
app.post("/ingest", async (req, res) => {
  const { clearExisting = true, tables: requestedTables } = req.body || {};
  try {
    if (clearExisting) {
      await pool.execute("DELETE FROM rag_embeddings");
      invalidateEmbeddingCache();
      console.log("Cleared existing embeddings.");
    }

    await loadTableSchemas();

    const [allTableRows] = await pool.execute(`
      SELECT TABLE_NAME FROM information_schema.TABLES
      WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'
      ORDER BY TABLE_NAME
    `);

    let tablesToIngest = allTableRows.map(r=>r.TABLE_NAME).filter(t=>!SKIP_TABLES.has(t));
    if (requestedTables?.length) tablesToIngest = tablesToIngest.filter(t=>requestedTables.includes(t));
    if (!tablesToIngest.length) return res.status(400).json({ error: "No user tables found." });

    let totalChunks = 0, allPreviewText = "";

    for (const tableName of tablesToIngest) {
      try {
        const detail  = tableDetailCache[tableName.toLowerCase()];
        const columns = detail?.columns || [];
        const pkCol   = columns.find(c=>c.pk)?.name || columns[0]?.name;

        const [rows] = await pool.execute(`SELECT * FROM \`${tableName}\` LIMIT 5000`);
        console.log(`  Ingesting ${rows.length} rows from [${tableName}]...`);

        for (const row of rows) {
          const text = rowToText(tableName, row, columns);
          if (text.length < 15) continue;

          const embedding = await getEmbedding(text);
          const meta = {};
          for (const col of columns) {
            if (!SKIP_COLUMNS.has(col.name.toLowerCase()) && row[col.name] !== null)
              meta[col.name] = row[col.name];
          }
          await insertChunk(text, embedding, tableName, row[pkCol] ?? totalChunks, meta);
          totalChunks++;
          if (allPreviewText.length < 2000) allPreviewText += text + " ";
        }
      } catch (tableErr) {
        console.warn(`  Skipping [${tableName}]: ${tableErr.message}`);
      }
    }

    if (!totalChunks) return res.status(400).json({ error: "No rows ingested — tables may be empty." });

    const previewText    = allPreviewText.slice(0, 2000);
    const contactInfo    = extractContactInfo(allPreviewText);

    console.log("Building schema-aware menu tree...");
    const menuTree = await buildMenuTree(previewText);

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
    invalidateEmbeddingCache();

    res.json({
      ok: true,
      message: `Ingested ${totalChunks} chunks from ${tablesToIngest.length} table(s).`,
      totalChunks,
      tables: tablesToIngest,
      welcomeMessage,
      menuTree,
    });
  } catch (err) {
    console.error("Ingest error:", err);
    res.status(500).json({ error: "Ingest failed: " + err.message });
  }
});

/* POST /insert — single row upsert */
app.post("/insert", async (req, res) => {
  const { table, id } = req.body;
  if (!table || !id) return res.status(400).json({ error: "table and id required" });
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table=? AND source_id=?", [table, String(id)]);
    const detail  = tableDetailCache[table.toLowerCase()];
    if (!detail) return res.status(404).json({ error: `Table '${table}' not found in schema.` });
    const columns = detail.columns;
    const pkCol   = columns.find(c=>c.pk)?.name || columns[0]?.name;
    const [rows]  = await pool.execute(`SELECT * FROM \`${table}\` WHERE \`${pkCol}\` = ? LIMIT 1`, [id]);
    if (!rows.length) return res.status(404).json({ error: "Row not found" });
    const row  = rows[0];
    const text = rowToText(table, row, columns);
    const meta = {};
    for (const col of columns) {
      if (!SKIP_COLUMNS.has(col.name.toLowerCase()) && row[col.name] !== null) meta[col.name] = row[col.name];
    }
    const embedding = await getEmbedding(text);
    await insertChunk(text, embedding, table, id, meta);
    invalidateEmbeddingCache();
    res.json({ ok: true, message: `Inserted embedding for ${table} id=${id}` });
  } catch (err) {
    res.status(500).json({ error: "Insert failed: " + err.message });
  }
});

app.delete("/embedding", async (req, res) => {
  const { table, id } = req.query;
  if (!table || !id) return res.status(400).json({ error: "table and id required" });
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table=? AND source_id=?", [table, String(id)]);
    invalidateEmbeddingCache();
    res.json({ ok: true });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.delete("/embeddings/all", async (req, res) => {
  try {
    const [result] = await pool.execute("DELETE FROM rag_embeddings");
    invalidateEmbeddingCache();
    res.json({ ok: true, deleted: result.affectedRows });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get("/search", async (req, res) => {
  const { q, k=5 } = req.query;
  if (!q) return res.status(400).json({ error: "q param required" });
  try {
    const chunks = await retrieveChunks(q, parseInt(k));
    res.json({ query:q, results:chunks.map(c=>({content:c.content,score:c.score,source:c.source_table})) });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

/* ══════════════════════════════════════════════════════════════
   PERSON CONTEXT
══════════════════════════════════════════════════════════════ */
const NAME_COLUMNS = [
  "name","customer_name","person_name","full_name","username",
  "client_name","party_name","party","person","client",
  "employee_name","member_name","vendor_name","supplier_name","contact_name",
];

function findNameColumn(tableName) {
  const cols = tableDetailCache[tableName?.toLowerCase()]?.columns || [];
  return cols.find(c => NAME_COLUMNS.includes(c.name.toLowerCase()))?.name || null;
}
function getPersonTables() { return Object.keys(tableDetailCache).filter(t => findNameColumn(t)); }

async function getDistinctNames(tableName, nameCol) {
  const [allTables] = await pool.execute(
    `SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() AND LOWER(TABLE_NAME)=?`,
    [tableName.toLowerCase()]
  );
  const realName = allTables[0]?.TABLE_NAME || tableName;
  const [rows] = await pool.execute(
    `SELECT DISTINCT \`${nameCol}\` FROM \`${realName}\`
     WHERE \`${nameCol}\` IS NOT NULL AND \`${nameCol}\` != ''
     ORDER BY \`${nameCol}\` LIMIT 50`
  );
  return rows.map(r => r[nameCol]).filter(Boolean);
}

async function matchPersonName(tableName, nameCol, input) {
  const names      = await getDistinctNames(tableName, nameCol);
  const inputLower = input.toLowerCase().trim();
  const exact      = names.find(n => n.toLowerCase() === inputLower);
  if (exact) return exact;
  const partial    = names.find(n =>
    n.toLowerCase().includes(inputLower) || inputLower.includes(n.toLowerCase())
  );
  return partial || null;
}

const personContext = new Map();
function getPersonContext(sid)      { return personContext.get(sid) || null; }
function setPersonContext(sid, ctx) { personContext.set(sid, ctx); }
function clearPersonContext(sid)    { personContext.delete(sid); }

function wantsNewPerson(q) {
  const lo = q.toLowerCase();
  return ["change person","change name","different person","another person",
    "switch to","change party","new person","reset","start over",
    "change customer","different customer","change client"].some(kw => lo.includes(kw));
}

/* ══════════════════════════════════════════════════════════════
   FETCH TABLE DATA (raw table display)
══════════════════════════════════════════════════════════════ */
function wantsTableData(question) {
  const q = question.toLowerCase();
  const dataKeywords = ["show all","list all","display all","get all","fetch all",
    "show me all","give me all","all records","all rows","all entries",
    "show table","view table","see all","show data"];
  const isConversational = /^(what|who|how|why|when|where|tell me|explain|describe|can you)/.test(q.trim());
  return dataKeywords.some(kw => q.includes(kw)) && !isConversational;
}

function detectTable(question) {
  const words = question.toLowerCase().split(/\s+/);
  for (const tbl of Object.keys(tableSchemaCache)) {
    const singular = tbl.endsWith("s") ? tbl.slice(0,-1) : tbl;
    if (words.includes(tbl) || words.includes(singular)) return tbl;
  }
  return null;
}

async function fetchTableData(tableName, filterCol=null, filterVal=null, wantedCols=[]) {
  const detail = tableDetailCache[tableName.toLowerCase()];
  if (!detail) return null;
  const allCols    = detail.columns.filter(c => !SKIP_COLUMNS.has(c.name.toLowerCase()));
  const selectCols = wantedCols.length
    ? wantedCols.filter(wc => allCols.find(c => c.name===wc))
    : allCols.map(c => c.name);
  if (!selectCols.length) return null;

  const realName = detail.realName || tableName;
  const colList  = selectCols.map(c=>`\`${c}\``).join(", ");
  let query      = `SELECT ${colList} FROM \`${realName}\``;
  const params   = [];
  if (filterCol && filterVal) {
    query += ` WHERE LOWER(\`${filterCol}\`) LIKE ?`;
    params.push(`%${filterVal.toLowerCase()}%`);
  }
  query += " LIMIT 200";
  const [rows] = await pool.execute(query, params);
  return { columns: selectCols, rows };
}

/* ══════════════════════════════════════════════════════════════
   POST /chat — v3 Hybrid SQL + RAG Engine
══════════════════════════════════════════════════════════════ */
app.post("/chat", async (req, res) => {
  try {
    const { question, history=[], sessionId="default" } = req.body;
    if (!question?.trim()) return res.status(400).json({ error: "question is required" });
    const trimmed = question.trim();

    // ── SMALL TALK ───────────────────────────────────────────
    if (isSmallTalk(trimmed)) {
      sessionState.set(sessionId, { depth:"root", topicIndex:null, childIndex:null });
      const ctx = getPersonContext(sessionId);
      return res.json({
        answer: smallTalkReply(trimmed),
        nextOptions: {
          type:"menu",
          options:(sourceMeta.menuTree||[]).map(t=>({label:t.label,query:t.query})),
          showBackToMenu:false,
        },
        personContext: ctx ? {name:ctx.name,table:ctx.table} : null,
      });
    }

    const [[{ cnt }]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    if (!cnt) return res.json({ answer:"No data ingested yet. Please run POST /ingest first.", nextOptions:null });

    // ── RESET PERSON ─────────────────────────────────────────
    if (wantsNewPerson(trimmed)) {
      clearPersonContext(sessionId);
      const personTables = getPersonTables();
      if (personTables.length > 0) {
        const pt=personTables[0], nc=findNameColumn(pt);
        const names = await getDistinctNames(pt, nc);
        return res.json({
          answer:"Sure! Who would you like to look up?",
          askForPerson:{table:pt,nameCol:nc,names:names.slice(0,20)},
          nextOptions:null, personContext:null,
        });
      }
    }

    // ── PERSON SELECTION ─────────────────────────────────────
    const existingCtx = getPersonContext(sessionId);
    if (!existingCtx) {
      const personTables = getPersonTables();
      if (personTables.length > 0) {
        const primaryTable = personTables[0];
        const nameCol      = findNameColumn(primaryTable);
        const matchedName  = await matchPersonName(primaryTable, nameCol, trimmed);

        if (matchedName) {
          setPersonContext(sessionId, { table:primaryTable, nameCol, name:matchedName });
          const tableData   = await fetchTableData(primaryTable, nameCol, matchedName);
          const nextOptions = getNextOptions(trimmed, sessionId) || {
            type:"menu",
            options:(sourceMeta.menuTree||[]).map(t=>({label:t.label,query:t.query})),
            showBackToMenu:false,
          };
          return res.json({
            answer:`Got it! Here are all records for "${matchedName}". Ask me anything about this person.`,
            tableData, nextOptions, personContext:{name:matchedName,table:primaryTable},
          });
        }

        const names = await getDistinctNames(primaryTable, nameCol);
        return res.json({
          answer:"To get started, whose records would you like to view?",
          askForPerson:{table:primaryTable,nameCol,names:names.slice(0,20)},
          nextOptions:null, personContext:null,
        });
      }
    }

    const ctx = existingCtx;

    // ── RAW TABLE DATA ───────────────────────────────────────
    const detectedTable = detectTable(trimmed);
    if (detectedTable && wantsTableData(trimmed)) {
      const detail     = tableDetailCache[detectedTable] || {};
      const wantedCols = (detail.columns||[])
        .filter(c => trimmed.toLowerCase().includes(c.name.toLowerCase().replace(/_/g," ")))
        .map(c => c.name);

      let filterCol=null, filterVal=null;
      if (ctx) {
        filterCol = (detail.columns||[]).find(c => NAME_COLUMNS.includes(c.name.toLowerCase()))?.name || null;
        filterVal = ctx.name;
      }

      const tableData = await fetchTableData(detectedTable, filterCol, filterVal, wantedCols);
      if (tableData?.rows?.length) {
        const filterNote  = filterCol ? ` for "${ctx?.name}"` : "";
        const nextOptions = getNextOptions(trimmed, sessionId);
        return res.json({
          answer:`Here is the "${detectedTable}" data${filterNote}. ${tableData.rows.length} record(s) found.`,
          tableData, nextOptions,
          personContext: ctx ? {name:ctx.name,table:ctx.table} : null,
        });
      }
    }

    // ── SQL ENGINE ───────────────────────────────────────────
    const intent = classifyQueryIntent(trimmed);

    if (intent === "sql") {
      const sqlResult = await runAISQL(trimmed, ctx);

      if (sqlResult && sqlResult.rows.length > 0) {
        const isSingleValue = sqlResult.rows.length===1 && sqlResult.columns.length===1;

        if (isSingleValue) {
          const val     = Object.values(sqlResult.rows[0])[0];
          const colName = sqlResult.columns[0].replace(/_/g," ");
          const answer  = await callGroq(
            "You are a concise database assistant. Answer in one clear sentence using the exact value provided. No markdown.",
            `User asked: "${trimmed}"\nDatabase result: ${colName} = ${val}\nAnswer in one sentence:`,
            150
          );
          return res.json({
            answer, nextOptions:getNextOptions(trimmed, sessionId),
            personContext: ctx ? {name:ctx.name,table:ctx.table} : null,
            meta: { engine:"sql", sql:sqlResult.sql, rows:1 },
          });
        }

        // Multi-row — show as table
        return res.json({
          answer:`Found ${sqlResult.rows.length} record(s) matching your query.`,
          tableData:{ columns:sqlResult.columns, rows:sqlResult.rows.slice(0,100) },
          nextOptions:getNextOptions(trimmed, sessionId),
          personContext: ctx ? {name:ctx.name,table:ctx.table} : null,
          meta:{ engine:"sql", sql:sqlResult.sql, rows:sqlResult.rows.length },
        });
      }
      // SQL returned nothing — fall through to RAG
    }

    // ── RAG ENGINE ───────────────────────────────────────────
    const searchQuery    = ctx ? `${ctx.name} ${trimmed}` : trimmed;
    const topChunks      = await retrieveChunks(searchQuery, 10);
    const bestScore      = topChunks[0]?.score || 0;

    // Boost person-relevant chunks, keep others as fallback
    const reranked = ctx
      ? [
          ...topChunks.filter(c => c.content.toLowerCase().includes(ctx.name.toLowerCase())),
          ...topChunks.filter(c => !c.content.toLowerCase().includes(ctx.name.toLowerCase())),
        ].slice(0, 8)
      : topChunks.slice(0, 8);

    // Filter very low-score noise (threshold 0.12)
    const usefulChunks = reranked.filter(c => c.score > 0.12);
    const chunksToUse  = usefulChunks.length >= 2 ? usefulChunks : reranked.slice(0, 5);

    const contextBlock = chunksToUse
      .map((c,i) => `[${c.source_table} | match ${(c.score*100).toFixed(0)}%]: ${c.content}`)
      .join("\n\n");

    const historyText = history.slice(-4)
      .map(m => (m.role==="user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const schemaHint = buildSchemaDescription();
    const personNote = ctx
      ? `\nCurrent user context: "${ctx.name}" from table "${ctx.table}". Focus answers on this person.\n`
      : "";

    const systemPrompt =
      `You are an accurate, helpful database assistant.

DATABASE SCHEMA (use this to understand what data is available):
${schemaHint}
${personNote}
ANSWER RULES:
1. Answer ONLY using the data context provided. Never invent or guess values.
2. Be specific — include actual values, numbers, names from the context.
3. If information is not in the context, say "I don't have that information in the current data."
4. No markdown (no *, -, #, **). Use plain sentences or numbered lists.
5. Be concise and direct. Do not repeat the question back.
6. For numbers, include units or currency when visible in the data.
${buildContactString(sourceMeta.contactInfo) ? `7. For contact queries, end with:${buildContactString(sourceMeta.contactInfo)}` : ""}`;

    const userPrompt =
      (historyText ? `Recent conversation:\n${historyText}\n\n` : "") +
      `Data Context:\n${contextBlock}\n\nQuestion: ${trimmed}\n\nAnswer:`;

    const answer      = await callGroq(systemPrompt, userPrompt, 600);
    const nextOptions = getNextOptions(trimmed, sessionId);

    res.json({
      answer, nextOptions,
      personContext: ctx ? {name:ctx.name,table:ctx.table} : null,
      meta: { engine:"rag", topScore:parseFloat(bestScore.toFixed(3)), chunksUsed:chunksToUse.length },
    });
  } catch (err) {
    console.error("Chat error:", err);
    res.status(500).json({ error: "Chat failed: " + err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   GET /status
══════════════════════════════════════════════════════════════ */
app.get("/status", async (req, res) => {
  try {
    const [[{ cnt }]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    res.json({
      ready:          cnt > 0,
      sourceName:     sourceMeta.sourceName     || null,
      totalChunks:    cnt,
      ingestedAt:     sourceMeta.ingestedAt     || null,
      welcomeMessage: sourceMeta.welcomeMessage || "Hello! How can I help you?",
      menuTree:       sourceMeta.menuTree       || [],
      tables: Object.keys(tableDetailCache).map(t => ({
        name:     t,
        rowCount: tableDetailCache[t].rowCount,
        columns:  tableDetailCache[t].columns.map(c => c.name),
      })),
    });
  } catch {
    res.json({ ready:false, sourceName:null, totalChunks:0,
      welcomeMessage:"Hello! I am your AI assistant.", menuTree:[] });
  }
});

app.get("/stats", async (req, res) => {
  try {
    const [rows] = await pool.execute(
      `SELECT source_table, COUNT(*) AS chunks FROM rag_embeddings GROUP BY source_table ORDER BY source_table`
    );
    res.json({ tables:rows, meta:sourceMeta });
  } catch (err) { res.status(500).json({ error:err.message }); }
});

// Debug: see exactly what schema the AI receives
app.get("/schema", (req, res) => {
  res.json({
    schemaDescription: buildSchemaDescription(),
    tables:            Object.keys(tableDetailCache),
  });
});

/* ══════════════════════════════════════════════════════════════
   START SERVER
══════════════════════════════════════════════════════════════ */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await testConnection();
  await initEmbedder();
  try { await loadMetaFromDB(); }  catch { console.log("No metadata yet — run /setup then /ingest."); }
  try { await loadTableSchemas(); } catch (err) { console.log("Schema cache skipped:", err.message); }

  app.listen(PORT, () => {
    console.log(`\n🚀 Server running → http://localhost:${PORT}`);
    console.log("─────────────────────────────────────────────────");
    console.log("  POST   /setup          — create RAG tables (once)");
    console.log("  POST   /ingest         — embed all tables + build menu");
    console.log("  POST   /insert         — upsert one row");
    console.log("  DELETE /embedding      — remove one embedding");
    console.log("  DELETE /embeddings/all — wipe all embeddings");
    console.log("  GET    /search?q=...   — test vector search");
    console.log("  GET    /schema         — view AI schema context");
    console.log("  POST   /chat           — main chat endpoint");
    console.log("  GET    /status         — widget status");
    console.log("  GET    /stats          — per-table chunk counts");
    console.log("─────────────────────────────────────────────────");
    console.log(`  Model: ${GROQ_MODEL}`);
    console.log(`  DB:    ${process.env.MYSQL_DATABASE}@${process.env.MYSQL_HOST || "localhost"}\n`);
  });
}

startServer();