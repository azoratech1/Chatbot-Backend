/**
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║   MySQL RAG Server — Guided Menu Flow  (FIXED)                  ║
 * ║   Works with MySQL Workbench databases                          ║
 * ║                                                                  ║
 * ║  FIXES:                                                          ║
 * ║  • Session state resets properly after each answer              ║
 * ║  • Table/column detection no longer overrides RAG on every msg  ║
 * ║  • Person context filter only applies when truly relevant       ║
 * ║  • nextOptions always advances — never replays same menu level  ║
 * ║  • Stale depth state cleared on new question                    ║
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
   GROQ
══════════════════════════════════════════════ */
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

async function callGroq(prompt, maxTokens = 1000) {
  const result = await groq.chat.completions.create({
    // model: "llama-3.3-70b-versatile",
    model:"gemma2-9b-it",
    messages: [{ role: "user", content: prompt }],
    max_tokens: maxTokens,
  });
  return result.choices[0].message.content.trim();
}

/* ══════════════════════════════════════════════
   EMBEDDER
══════════════════════════════════════════════ */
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

function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot   += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/* ══════════════════════════════════════════════
   IN-MEMORY SOURCE METADATA
══════════════════════════════════════════════ */
let sourceMeta = {
  sourceName:     null,
  ingestedAt:     null,
  totalChunks:    0,
  welcomeMessage: null,
  menuTree:       [],
  contactInfo:    { emails: [], phones: [] },
  previewText:    "",
};

/* ══════════════════════════════════════════════
   SESSION STATE
   FIX: We now store lastAnsweredQuery per session
   so we never re-serve the same menu level.
══════════════════════════════════════════════ */
const sessionState = new Map();

function getSessionState(sessionId) {
  return sessionState.get(sessionId) || {
    depth:            "root",
    topicIndex:       null,
    childIndex:       null,
    lastQuery:        null,   // NEW — tracks last question sent
  };
}

// FIX: Always reset depth to root after serving an answer,
// unless the new question is a direct chip/menu click.
function advanceSession(sessionId, match) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return;

  if (match.level === "child") {
    sessionState.set(sessionId, {
      depth: "child",
      topicIndex: match.topicIndex,
      childIndex: match.childIndex,
      lastQuery: null,
    });
  } else if (match.level === "topic") {
    sessionState.set(sessionId, {
      depth: "topic",
      topicIndex: match.topicIndex,
      childIndex: null,
      lastQuery: null,
    });
  } else {
    // Free-form question — reset to root so we don't replay old level
    sessionState.set(sessionId, {
      depth: "root",
      topicIndex: null,
      childIndex: null,
      lastQuery: null,
    });
  }
}

/* ══════════════════════════════════════════════════
   DB HELPERS
══════════════════════════════════════════════════ */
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

/* ══════════════════════════════════════════════
   CONTACT HELPERS
══════════════════════════════════════════════ */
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

/* ══════════════════════════════════════════════
   SMALL TALK
══════════════════════════════════════════════ */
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
══════════════════════════════════════════════════════ */
async function buildMenuTree(previewText, fullText) {
  const topicsPrompt =
    "You are analyzing business data. Identify the 4-6 most important MAIN TOPICS a user would want to ask about.\n\n" +
    "Return ONLY a JSON array of objects. Each object must have:\n" +
    "  - label: short display name (2-4 words)\n" +
    "  - query: the full question to ask the AI about this topic\n\n" +
    "No markdown, no explanation, just the raw JSON array.\n\n" +
    "Data preview:\n" + previewText.slice(0, 2000) + "\n\nJSON array:";

  let topicsRaw = await callGroq(topicsPrompt, 600);
  topicsRaw = topicsRaw.replace(/```json|```/gi, "").trim();

  let topics = [];
  try {
    topics = JSON.parse(topicsRaw);
    if (!Array.isArray(topics)) topics = [];
  } catch (e) {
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
      "For the topic '" + topic.label + "' in this data, identify 2-5 specific sub-items.\n\n" +
      "Return ONLY a JSON array of objects with:\n" +
      "  - label: short name\n" +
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
   MENU NAVIGATION — FIX: returns fresh options based
   on the CURRENT match, not stale session depth.
══════════════════════════════════════════════════════ */
function findMatchInTree(question) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return { level: null };
  const q = question.toLowerCase().trim();

  for (let ti = 0; ti < tree.length; ti++) {
    for (let ci = 0; ci < (tree[ti].children || []).length; ci++) {
      const child = tree[ti].children[ci];
      if (child.query.toLowerCase().trim() === q || child.label.toLowerCase().trim() === q) {
        return { level: "child", topicIndex: ti, childIndex: ci };
      }
    }
  }
  for (let ti = 0; ti < tree.length; ti++) {
    const topic = tree[ti];
    if (topic.query.toLowerCase().trim() === q || topic.label.toLowerCase().trim() === q) {
      return { level: "topic", topicIndex: ti };
    }
  }
  return { level: null };
}

// FIX: getNextOptions now purely computes next options from the match.
// It no longer falls through to stale session state for non-matched questions.
function getNextOptions(question, sessionId) {
  const tree = sourceMeta.menuTree;
  if (!tree?.length) return null;

  const match = findMatchInTree(question);

  // Advance session based on what was matched
  advanceSession(sessionId, match);

  if (match.level === "child") {
    const topic = tree[match.topicIndex];
    // Offer siblings, or if none, go back to root menu
    const siblings = topic.children.filter((_, i) => i !== match.childIndex);
    return {
      type:        "child_detail",
      parentLabel: topic.label,
      currentItem: topic.children[match.childIndex].label,
      options:     siblings.length
        ? siblings.map(c => ({ label: c.label, query: c.query }))
        : tree.map(t => ({ label: t.label, query: t.query })),
      showBackToMenu: true,
    };
  }

  if (match.level === "topic") {
    const topic = tree[match.topicIndex];
    if (topic.children?.length) {
      return {
        type:        "children",
        parentLabel: topic.label,
        options:     topic.children.map(c => ({ label: c.label, query: c.query })),
        showBackToMenu: true,
      };
    }
    // Topic has no children — go back to root
    return {
      type:          "menu",
      options:       tree.map(t => ({ label: t.label, query: t.query })),
      showBackToMenu: false,
    };
  }

  // FIX: Free-form question — always return root menu, not stale depth.
  return {
    type:          "menu",
    options:       tree.map(t => ({ label: t.label, query: t.query })),
    showBackToMenu: false,
  };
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
        \`key\`     VARCHAR(100) PRIMARY KEY,
        value       LONGTEXT     NOT NULL,
        updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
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

const SKIP_COLUMNS = new Set([
  "created_at", "updated_at", "deleted_at", "timestamp",
  "created_date", "updated_date", "modified_at", "modified_date",
]);

function rowToText(tableName, row, columns) {
  const parts = [`[${tableName}]`];
  for (const col of columns) {
    if (SKIP_COLUMNS.has(col.toLowerCase())) continue;
    const val = row[col];
    if (val === null || val === undefined || val === "") continue;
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

    const [allTableRows] = await pool.execute(`
      SELECT TABLE_NAME FROM information_schema.TABLES
      WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'
      ORDER BY TABLE_NAME
    `);

    let tablesToIngest = allTableRows
      .map(r => r.TABLE_NAME)
      .filter(t => !SKIP_TABLES.has(t));

    if (requestedTables?.length) {
      tablesToIngest = tablesToIngest.filter(t => requestedTables.includes(t));
    }

    if (tablesToIngest.length === 0) {
      return res.status(400).json({ error: "No user tables found." });
    }

    let totalChunks = 0;
    let allPreviewText = "";

    for (const tableName of tablesToIngest) {
      try {
        const [colRows] = await pool.execute(`
          SELECT COLUMN_NAME FROM information_schema.COLUMNS
          WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ?
          ORDER BY ORDINAL_POSITION
        `, [tableName]);
        const columns = colRows.map(c => c.COLUMN_NAME);
        const pkCol = columns.find(c => c.toLowerCase() === "id") || columns[0];

        const [rows] = await pool.execute(`SELECT * FROM \`${tableName}\` LIMIT 5000`);
        console.log(`Ingesting ${rows.length} rows from [${tableName}]...`);

        for (const row of rows) {
          const text = rowToText(tableName, row, columns);
          if (text.length < 10) continue;
          const embedding = await getEmbedding(text);
          const meta = {};
          for (const col of columns) {
            if (!SKIP_COLUMNS.has(col.toLowerCase()) && row[col] !== null) meta[col] = row[col];
          }
          await insertChunk(text, embedding, tableName, row[pkCol] ?? totalChunks, meta);
          totalChunks++;
          if (allPreviewText.length < 1500) allPreviewText += text + " ";
        }
      } catch (tableErr) {
        console.warn(`Skipping [${tableName}]: ${tableErr.message}`);
      }
    }

    if (totalChunks === 0) {
      return res.status(400).json({ error: "No rows ingested." });
    }

    const previewText  = allPreviewText.slice(0, 1500);
    const contactInfo  = extractContactInfo(allPreviewText);
    const menuTree     = await buildMenuTree(previewText, allPreviewText.slice(0, 5000));
    const welcomeMessage = await generateWelcomeMessage(previewText);

    sourceMeta = {
      sourceName: requestedTables?.length ? requestedTables.join(", ") : "all tables",
      ingestedAt: new Date().toISOString(),
      totalChunks,
      welcomeMessage,
      menuTree,
      contactInfo,
      previewText,
    };

    await saveMetaToDB(sourceMeta);
    await loadTableSchemas();

    res.json({ ok: true, message: `Ingested ${totalChunks} chunks.`, totalChunks, welcomeMessage, menuTree });
  } catch (err) {
    console.error("Ingest error:", err);
    res.status(500).json({ error: "Ingest failed: " + err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   POST /insert  (single row upsert)
══════════════════════════════════════════════════════════════ */
app.post("/insert", async (req, res) => {
  const { table, id } = req.body;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table = ? AND source_id = ?", [table, String(id)]);
    const [colRows] = await pool.execute(
      `SELECT COLUMN_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION`,
      [table]
    );
    if (!colRows.length) return res.status(404).json({ error: `Table '${table}' not found.` });
    const columns = colRows.map(c => c.COLUMN_NAME);
    const pkCol   = columns.find(c => c.toLowerCase() === "id") || columns[0];
    const [rows]  = await pool.execute(`SELECT * FROM \`${table}\` WHERE \`${pkCol}\` = ? LIMIT 1`, [id]);
    if (!rows.length) return res.status(404).json({ error: "Row not found" });
    const row = rows[0];
    const text = rowToText(table, row, columns);
    const meta = {};
    for (const col of columns) {
      if (!SKIP_COLUMNS.has(col.toLowerCase()) && row[col] !== null) meta[col] = row[col];
    }
    const embedding = await getEmbedding(text);
    await insertChunk(text, embedding, table, id, meta);
    res.json({ ok: true, message: `Inserted embedding for ${table} id=${id}` });
  } catch (err) {
    res.status(500).json({ error: "Insert failed: " + err.message });
  }
});

app.delete("/embedding", async (req, res) => {
  const { table, id } = req.query;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table = ? AND source_id = ?", [table, String(id)]);
    res.json({ ok: true });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.delete("/embeddings/all", async (req, res) => {
  try {
    const [result] = await pool.execute("DELETE FROM rag_embeddings");
    res.json({ ok: true, deleted: result.affectedRows });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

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
   SCHEMA + TABLE FETCH ENGINE
══════════════════════════════════════════════════════════════ */
let tableSchemaCache = {};

const NAME_COLUMNS = ["name", "customer_name", "person_name", "full_name",
  "username", "client_name", "party_name", "party", "person", "client"];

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

function findNameColumn(tableName) {
  const cols = tableSchemaCache[tableName?.toLowerCase()] || [];
  return cols.find(c => NAME_COLUMNS.includes(c.toLowerCase())) || null;
}

function getPersonTables() {
  return Object.keys(tableSchemaCache).filter(t => findNameColumn(t));
}

async function getDistinctNames(tableName, nameCol) {
  const [allTables] = await pool.execute(
    `SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() AND LOWER(TABLE_NAME) = ?`,
    [tableName.toLowerCase()]
  );
  const exactName = allTables[0]?.TABLE_NAME || tableName;
  const [rows] = await pool.execute(
    `SELECT DISTINCT \`${nameCol}\` FROM \`${exactName}\` WHERE \`${nameCol}\` IS NOT NULL AND \`${nameCol}\` != '' ORDER BY \`${nameCol}\` LIMIT 50`
  );
  return rows.map(r => r[nameCol]).filter(Boolean);
}

// FIX: detectTable now requires an EXPLICIT table mention, not just any word match.
// This prevents "show me pricing" from matching a table called "prices".
function detectTable(question) {
  const q = question.toLowerCase();
  const words = q.split(/\s+/);
  for (const tableName of Object.keys(tableSchemaCache)) {
    const singular = tableName.endsWith("s") ? tableName.slice(0, -1) : tableName;
    // Require the word to appear as a whole word
    if (words.includes(tableName) || words.includes(singular)) return tableName;
  }
  return null;
}

function detectColumns(question, tableColumns) {
  const q = question.toLowerCase();
  return tableColumns.filter(col => {
    const colLower = col.toLowerCase();
    return q.includes(colLower) || q.includes(colLower.replace(/_/g, " "));
  });
}

// FIX: wantsTableData is now stricter — requires BOTH a data-intent keyword
// AND the absence of a conversational question word.
function wantsTableData(question) {
  const q = question.toLowerCase();
  const dataKeywords = ["show all", "list all", "display all", "get all", "fetch all",
    "show me all", "give me all", "all records", "all rows", "all entries",
    "show table", "view table", "see all", "show data"];
  const isConversational = /^(what|who|how|why|when|where|tell me|explain|describe|can you)/.test(q.trim());
  return dataKeywords.some(kw => q.includes(kw)) && !isConversational;
}

async function getExactTableName(tableName) {
  const [rows] = await pool.execute(
    `SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() AND LOWER(TABLE_NAME) = ?`,
    [tableName.toLowerCase()]
  );
  return rows[0]?.TABLE_NAME || tableName;
}

async function fetchTableData(tableName, columns = [], filterCol = null, filterVal = null) {
  const actualCols = tableSchemaCache[tableName.toLowerCase()];
  if (!actualCols) return null;

  const selectCols = columns.length > 0
    ? columns.filter(c => actualCols.includes(c))
    : actualCols.filter(c => !SKIP_COLUMNS.has(c.toLowerCase()));

  if (selectCols.length === 0) return null;

  const colList = selectCols.map(c => `\`${c}\``).join(", ");
  const exactTableName = await getExactTableName(tableName);

  let query = `SELECT ${colList} FROM \`${exactTableName}\``;
  const params = [];

  if (filterCol && filterVal) {
    query += ` WHERE LOWER(\`${filterCol}\`) LIKE ?`;
    params.push(`%${filterVal.toLowerCase()}%`);
  }

  query += " LIMIT 200";
  const [rows] = await pool.execute(query, params);
  return { columns: selectCols, rows };
}

/* ══════════════════════════════════════════════════════════════
   PERSON SESSION STATE
══════════════════════════════════════════════════════════════ */
const personContext = new Map();
function getPersonContext(sessionId) { return personContext.get(sessionId) || null; }
function setPersonContext(sessionId, ctx) { personContext.set(sessionId, ctx); }
function clearPersonContext(sessionId) { personContext.delete(sessionId); }

function wantsNewPerson(question) {
  const q = question.toLowerCase();
  return ["change person", "change name", "different person", "another person",
    "switch to", "change party", "new person", "reset", "start over",
    "change customer", "different customer"].some(kw => q.includes(kw));
}

async function matchPersonName(tableName, nameCol, input) {
  const names = await getDistinctNames(tableName, nameCol);
  const inputLower = input.toLowerCase().trim();
  const exact   = names.find(n => n.toLowerCase() === inputLower);
  if (exact) return exact;
  const partial = names.find(n =>
    n.toLowerCase().includes(inputLower) || inputLower.includes(n.toLowerCase())
  );
  return partial || null;
}

/* ══════════════════════════════════════════════════════════════
   POST /chat  — FIXED
══════════════════════════════════════════════════════════════ */
app.post("/chat", async (req, res) => {
  try {
    const { question, history = [], sessionId = "default" } = req.body;
    if (!question?.trim()) return res.status(400).json({ error: "question is required" });
    const trimmed = question.trim();

    // ── SMALL TALK ──────────────────────────────────────────
    if (isSmallTalk(trimmed)) {
      // Reset session on small talk so menu starts fresh
      sessionState.set(sessionId, { depth: "root", topicIndex: null, childIndex: null, lastQuery: null });
      const ctx = getPersonContext(sessionId);
      return res.json({
        answer: smallTalkReply(trimmed),
        nextOptions: {
          type: "menu",
          options: (sourceMeta.menuTree || []).map(t => ({ label: t.label, query: t.query })),
          showBackToMenu: false,
        },
        personContext: ctx ? { name: ctx.name, table: ctx.table } : null,
      });
    }

    const [countRows] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    if (countRows[0].cnt === 0) {
      return res.json({ answer: "No data ingested yet. Please run POST /ingest first.", nextOptions: null });
    }

    // ── RESET PERSON ─────────────────────────────────────────
    if (wantsNewPerson(trimmed)) {
      clearPersonContext(sessionId);
      const personTables = getPersonTables();
      if (personTables.length > 0) {
        const pt = personTables[0];
        const nc = findNameColumn(pt);
        const names = await getDistinctNames(pt, nc);
        return res.json({
          answer: "Sure! Who would you like to look up? Please type or select a name below.",
          askForPerson: { table: pt, nameCol: nc, names: names.slice(0, 20) },
          nextOptions: null,
          personContext: null,
        });
      }
    }

    // ── PERSON SELECTION FLOW ─────────────────────────────────
    const existingCtx = getPersonContext(sessionId);

    if (!existingCtx) {
      const personTables = getPersonTables();
      if (personTables.length > 0) {
        const primaryTable = personTables[0];
        const nameCol      = findNameColumn(primaryTable);
        const matchedName  = await matchPersonName(primaryTable, nameCol, trimmed);

        if (matchedName) {
          setPersonContext(sessionId, { table: primaryTable, nameCol, name: matchedName });
          const tableData   = await fetchTableData(primaryTable, [], nameCol, matchedName);
          const nextOptions = getNextOptions(trimmed, sessionId) || {
            type: "menu",
            options: (sourceMeta.menuTree || []).map(t => ({ label: t.label, query: t.query })),
            showBackToMenu: false,
          };
          return res.json({
            answer: `Got it! Showing all records for "${matchedName}". Ask me anything about this person.`,
            tableData,
            nextOptions,
            personContext: { name: matchedName, table: primaryTable },
          });
        }

        const names = await getDistinctNames(primaryTable, nameCol);
        return res.json({
          answer: "To get started, please tell me whose records you'd like to view.",
          askForPerson: { table: primaryTable, nameCol, names: names.slice(0, 20) },
          nextOptions: null,
          personContext: null,
        });
      }
    }

    const ctx = existingCtx;

    // ── STRICT TABLE DATA REQUEST ─────────────────────────────
    // FIX: Only serve table data when user EXPLICITLY asks for it
    // and the question is not a conversational query.
    const detectedTable = detectTable(trimmed);

    if (detectedTable && wantsTableData(trimmed)) {
      const tableColumns = tableSchemaCache[detectedTable] || [];
      const wantedCols   = detectColumns(trimmed, tableColumns);

      let filterCol = null, filterVal = null;
      if (ctx) {
        const nameVariants = [ctx.nameCol, "name", "customer_name", "customer",
          "party_name", "party", "person_name", "person", "client"];
        filterCol = tableColumns.find(c => nameVariants.includes(c.toLowerCase())) || null;
        filterVal = ctx.name;
      }

      const tableData = await fetchTableData(detectedTable, wantedCols, filterCol, filterVal);
      if (tableData && tableData.rows.length > 0) {
        const filterNote  = filterCol ? ` filtered for "${ctx.name}"` : "";
        const nextOptions = getNextOptions(trimmed, sessionId);
        return res.json({
          answer: `Here is the "${detectedTable}" data${filterNote}. ${tableData.rows.length} record(s) found.`,
          tableData,
          nextOptions,
          personContext: ctx ? { name: ctx.name, table: ctx.table } : null,
        });
      }
    }

    // FIX: "show all" with person context — only if question is purely tabular.
    if (ctx && wantsTableData(trimmed) && !detectedTable) {
      const tableData = await fetchTableData(ctx.table, [], ctx.nameCol, ctx.name);
      if (tableData && tableData.rows.length > 0) {
        const nextOptions = getNextOptions(trimmed, sessionId);
        return res.json({
          answer: `Here are all records for "${ctx.name}" from "${ctx.table}". ${tableData.rows.length} record(s) found.`,
          tableData,
          nextOptions,
          personContext: { name: ctx.name, table: ctx.table },
        });
      }
    }

    // ── CONVERSATIONAL RAG ────────────────────────────────────
    // FIX: When person context exists, we search with their name prepended
    // BUT we don't exclusively filter chunks — we just boost relevance.
    const searchQuery = ctx ? `${ctx.name} ${trimmed}` : trimmed;
    const topChunks   = await retrieveChunks(searchQuery, 8);
    const bestScore   = topChunks[0]?.score || 0;

    // FIX: Soft boost — person chunks come first but we keep all chunks.
    // Previously the filter was dropping too many relevant chunks.
    const relevantChunks = ctx
      ? [
          ...topChunks.filter(c =>
            c.content.toLowerCase().includes(ctx.name.toLowerCase())
          ),
          ...topChunks.filter(c =>
            !c.content.toLowerCase().includes(ctx.name.toLowerCase())
          ),
        ].slice(0, 8)
      : topChunks;

    const context = relevantChunks
      .map((c, i) => `[Source: ${c.source_table} | #${i+1}]: ${c.content}`)
      .join("\n\n");

    // FIX: Only last 4 history turns (not 6) to avoid context bloat
    const historyText = history.slice(-4)
      .map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const contactString   = buildContactString(sourceMeta.contactInfo);
    const availableTables = Object.keys(tableSchemaCache).join(", ");
    const personNote      = ctx
      ? `\nCurrent context: Focus answers on "${ctx.name}" from the "${ctx.table}" table when relevant.\n`
      : "";

    const prompt =
      "You are a helpful, friendly, and accurate AI assistant for a business database.\n\n" +
      `Available tables: ${availableTables}\n` +
      personNote +
      (sourceMeta.sourceName ? `Data source: "${sourceMeta.sourceName}"\n\n` : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the data context below. Do NOT repeat the same answer as last turn.\n" +
      "2. Be conversational, warm, and concise.\n" +
      "3. If exact info is missing, say so clearly — do not guess.\n" +
      (contactString ? "4. For contact queries, end with:" + contactString + "\n" : "") +
      "5. No markdown symbols (*, -, #). Plain prose only.\n" +
      "6. Do not repeat the question back.\n\n" +
      (historyText ? "Recent conversation:\n" + historyText + "\n\n" : "") +
      "Data Context:\n" + context +
      "\n\nQuestion: " + trimmed + "\n\nAnswer:";

    const answer      = await callGroq(prompt);
    // FIX: Always compute fresh nextOptions from the current question.
    const nextOptions = getNextOptions(trimmed, sessionId);

    res.json({
      answer,
      nextOptions,
      personContext: ctx ? { name: ctx.name, table: ctx.table } : null,
      meta: { topScore: parseFloat(bestScore.toFixed(3)), chunksUsed: relevantChunks.length },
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
      ready: false, sourceName: null, totalChunks: 0,
      welcomeMessage: "Hello! I am your AI assistant.",
      menuTree: [],
    });
  }
});

app.get("/stats", async (req, res) => {
  try {
    const [rows] = await pool.execute(`
      SELECT source_table, COUNT(*) AS chunks FROM rag_embeddings
      GROUP BY source_table ORDER BY source_table
    `);
    res.json({ tables: rows, meta: sourceMeta });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════════
   START
══════════════════════════════════════════════════════════════ */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await testConnection();
  await initEmbedder();
  try { await loadMetaFromDB(); } catch { console.log("No metadata yet — run /setup then /ingest."); }
  try { await loadTableSchemas(); } catch (err) { console.log("Schema cache skipped:", err.message); }

  app.listen(PORT, () => {
    console.log(`\nServer running on http://localhost:${PORT}`);
    console.log("POST /setup | POST /ingest | POST /chat | GET /status | GET /stats");
  });
}

startServer();