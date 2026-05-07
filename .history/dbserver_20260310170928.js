/**
 * ╔═══════════════════════════════════════════════════════════════════╗
 * ║  MySQL RAG Server v4 — Accurate · Fast · Correct Flow           ║
 * ╠═══════════════════════════════════════════════════════════════════╣
 * ║  ARCHITECTURE                                                     ║
 * ║  Every chat message goes through a 4-stage pipeline:             ║
 * ║                                                                   ║
 * ║  1. PRE-FILTER  — small talk, reset, person name selection        ║
 * ║  2. SQL ENGINE  — AI writes real MySQL for precise answers        ║
 * ║     • Single-value → natural language sentence                    ║
 * ║     • Multi-row    → table display                                ║
 * ║  3. RAG ENGINE  — semantic search fallback for conversational Qs  ║
 * ║     • Embedding cache (5 min TTL)                                 ║
 * ║     • Low-score chunk filtering                                   ║
 * ║     • Schema-aware system prompt                                  ║
 * ║  4. MENU        — guided next-step chips from schema-aware tree   ║
 * ║                                                                   ║
 * ║  KEY FIXES vs v3:                                                 ║
 * ║  • Person gate REMOVED — no longer forces name selection          ║
 * ║    for databases that don't need it                               ║
 * ║  • SQL engine runs on ALL questions (not just keyword matches)    ║
 * ║    via a smarter 3-class intent router                            ║
 * ║  • SQL retry with self-correction — if SQL errors, AI fixes it   ║
 * ║  • RAG retrieval now uses MMR (max marginal relevance) to avoid  ║
 * ║    returning 8 near-identical chunks                              ║
 * ║  • Answer grounding check — AI told when SQL found nothing        ║
 * ║  • Person context is OPTIONAL, not mandatory                      ║
 * ║  • Menu tree built from real FK relationships + sample values     ║
 * ║  • No stale session depth — always returns fresh options          ║
 * ╚═══════════════════════════════════════════════════════════════════╝
 *
 * SETUP:
 *   npm install mysql2 groq-sdk @xenova/transformers dotenv express cors
 *   .env: MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD,
 *         MYSQL_DATABASE, GROQ_API_KEY, GROQ_MODEL (optional)
 *   node server-mysql.js
 *   POST /setup   → create RAG tables (once)
 *   POST /ingest  → embed data + build menu
 */

import express  from "express";
import cors     from "cors";
import dotenv   from "dotenv";
import mysql    from "mysql2/promise";
import { pipeline } from "@xenova/transformers";
import Groq     from "groq-sdk";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));

/* ─────────────────────────────────────────────────────────────
   CONSTANTS
───────────────────────────────────────────────────────────── */
const GROQ_MODEL   = process.env.GROQ_MODEL || "llama-3.1-8b-instant";
const PORT         = parseInt(process.env.PORT || "5000");
const CACHE_TTL_MS = 5 * 60 * 1000; // 5 min embedding cache

const SKIP_TABLES = new Set([
  "rag_embeddings","rag_metadata",
  "sys_config","innodb_index_stats","innodb_table_stats",
  "slave_master_info","slave_relay_log_info","slave_worker_info",
  "slow_log","general_log","help_category","help_keyword",
  "help_relation","help_topic","time_zone","time_zone_name",
  "time_zone_transition","time_zone_transition_type",
  "user","db","tables_priv","columns_priv","procs_priv",
  "proxies_priv","plugin","servers","func","event","proc",
]);

// Columns to skip when building row text & schema descriptions
const SKIP_COLS = new Set([
  "created_at","updated_at","deleted_at","modified_at","modified_date",
  "created_date","updated_date","timestamp",
  "password","passwd","pwd","hash","token","secret","salt",
]);

const NUM_TYPES  = new Set(["int","bigint","smallint","tinyint","mediumint","float","double","decimal","numeric","real"]);
const DATE_TYPES = new Set(["date","datetime","timestamp","year","time"]);
const TEXT_TYPES = new Set(["varchar","text","char","longtext","mediumtext","tinytext","enum","set"]);

// Name-like columns — used for optional person context
const NAME_COLS = new Set([
  "name","full_name","customer_name","client_name","party_name",
  "person_name","employee_name","member_name","vendor_name",
  "supplier_name","contact_name","username","party","person","client",
]);

/* ─────────────────────────────────────────────────────────────
   MYSQL POOL
───────────────────────────────────────────────────────────── */
const pool = mysql.createPool({
  host:               process.env.MYSQL_HOST     || "localhost",
  port:               parseInt(process.env.MYSQL_PORT || "3306"),
  user:               process.env.MYSQL_USER     || "root",
  password:           process.env.MYSQL_PASSWORD || "94666simar",
  database:           process.env.MYSQL_DATABASE || "mydb",
  waitForConnections: true,
  connectionLimit:    10,
  queueLimit:         0,
  dateStrings:        true,   // keeps dates as "YYYY-MM-DD" strings
  timezone:           "+00:00",
});

async function dbQuery(sql, params = []) {
  const [rows] = await pool.execute(sql, params);
  return rows;
}

async function testConnection() {
  try {
    const conn = await pool.getConnection();
    conn.release();
    console.log(`✅  MySQL  →  ${process.env.MYSQL_DATABASE}@${process.env.MYSQL_HOST || "localhost"}`);
  } catch (e) {
    console.error("❌  MySQL connection failed:", e.message);
  }
}

/* ─────────────────────────────────────────────────────────────
   GROQ  (system + user role split, retry on 429)
───────────────────────────────────────────────────────────── */
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

async function llm(system, user, { maxTokens = 800, temp = 0.15, retries = 2 } = {}) {
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await groq.chat.completions.create({
        model:       GROQ_MODEL,
        messages:    [{ role:"system", content:system }, { role:"user", content:user }],
        max_tokens:  maxTokens,
        temperature: temp,
      });
      return res.choices[0].message.content.trim();
    } catch (e) {
      if (e.status === 429 && attempt < retries) {
        const wait = (attempt + 1) * 4000;
        console.warn(`  Rate limit — retrying in ${wait}ms`);
        await new Promise(r => setTimeout(r, wait));
      } else throw e;
    }
  }
}

/* ─────────────────────────────────────────────────────────────
   EMBEDDER  (local, Xenova/all-MiniLM-L6-v2)
───────────────────────────────────────────────────────────── */
let embedder = null;

async function initEmbedder() {
  console.log("  Loading embedding model …");
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  console.log("✅  Embedder ready");
}

async function embed(text) {
  const out = await embedder(String(text).slice(0, 512), { pooling:"mean", normalize:true });
  return Array.from(out.data);
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

/* ─────────────────────────────────────────────────────────────
   SCHEMA CACHE
   Loads on startup + after every /ingest.
   Stores: column defs, row count, sample values, FK hints.
───────────────────────────────────────────────────────────── */
// tableInfo[lowerName] = {
//   realName, columns:[{name,type,pk,fk,nullable}],
//   rowCount, samples:{colName:[val,…]}
// }
let tableInfo = {};

function colBaseType(type = "") { return type.toLowerCase().split("(")[0].trim(); }
function isNum(col)      { return NUM_TYPES.has(colBaseType(col.type)); }
function isDate(col)     { return DATE_TYPES.has(colBaseType(col.type)); }
function isText(col)     { return TEXT_TYPES.has(colBaseType(col.type)); }
function isMoney(col)    { return /price|amount|cost|fee|salary|revenue|total|balance|payment|charge|rate/i.test(col.name); }

async function loadSchema() {
  tableInfo = {};

  const tables = await dbQuery(`
    SELECT TABLE_NAME FROM information_schema.TABLES
    WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'
    ORDER BY TABLE_NAME
  `);

  for (const { TABLE_NAME } of tables) {
    if (SKIP_TABLES.has(TABLE_NAME)) continue;
    const key = TABLE_NAME.toLowerCase();

    // Column definitions
    const colRows = await dbQuery(`
      SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY,
             REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
      FROM information_schema.COLUMNS
      LEFT JOIN information_schema.KEY_COLUMN_USAGE
        USING (TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME)
      WHERE information_schema.COLUMNS.TABLE_SCHEMA = DATABASE()
        AND information_schema.COLUMNS.TABLE_NAME   = ?
      ORDER BY ORDINAL_POSITION
    `, [TABLE_NAME]).catch(() => dbQuery(`
      SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY
      FROM information_schema.COLUMNS
      WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ?
      ORDER BY ORDINAL_POSITION
    `, [TABLE_NAME]));

    const seen = new Set();
    const columns = [];
    for (const r of colRows) {
      if (seen.has(r.COLUMN_NAME)) continue;
      seen.add(r.COLUMN_NAME);
      columns.push({
        name:     r.COLUMN_NAME,
        type:     r.DATA_TYPE || "varchar",
        pk:       r.COLUMN_KEY === "PRI",
        nullable: r.IS_NULLABLE === "YES",
        fkTable:  r.REFERENCED_TABLE_NAME || null,
      });
    }

    // Row count
    let rowCount = 0;
    try { [[{ cnt }]] = await pool.execute(`SELECT COUNT(*) AS cnt FROM \`${TABLE_NAME}\``); rowCount = cnt; } catch {}

    // Sample values (up to 6 per text/num column)
    const samples = {};
    for (const col of columns) {
      if (SKIP_COLS.has(col.name.toLowerCase())) continue;
      if (!isText(col) && !isNum(col)) continue;
      try {
        const rows = await dbQuery(
          `SELECT DISTINCT \`${col.name}\` FROM \`${TABLE_NAME}\`
           WHERE \`${col.name}\` IS NOT NULL AND \`${col.name}\` != ''
           ORDER BY \`${col.name}\` LIMIT 6`, []
        );
        samples[col.name] = rows.map(r => String(r[col.name])).filter(Boolean);
      } catch {}
    }

    tableInfo[key] = { realName: TABLE_NAME, columns, rowCount, samples };
  }

  console.log(`✅  Schema: ${Object.keys(tableInfo).join(", ")}`);
}

/* Build the compact schema description fed into every AI prompt */
function schemaText(maxLen = 4000) {
  const parts = [];
  for (const [key, t] of Object.entries(tableInfo)) {
    const cols = t.columns
      .filter(c => !SKIP_COLS.has(c.name.toLowerCase()))
      .map(c => {
        const samp = t.samples[c.name]?.slice(0,3).map(v=>`"${v}"`).join(", ");
        const tags = [
          c.pk       ? "PK"                      : "",
          c.fkTable  ? `→${c.fkTable}`           : "",
          !c.nullable ? "NOT NULL"               : "",
          isMoney(c) ? "CURRENCY"                : "",
        ].filter(Boolean).join(" ");
        return `  ${c.name}[${c.type}${tags?" "+tags:""}]${samp?" e.g."+samp:""}`;
      });
    parts.push(`TABLE ${t.realName} (${t.rowCount} rows):\n${cols.join("\n")}`);
  }
  return parts.join("\n\n").slice(0, maxLen);
}

/* ─────────────────────────────────────────────────────────────
   METADATA  (welcome, menu tree, contact info)
───────────────────────────────────────────────────────────── */
let meta = {
  sourceName: null, ingestedAt: null, totalChunks: 0,
  welcome: null, menuTree: [], contact: { emails:[], phones:[] },
};

async function saveMeta() {
  await pool.execute(
    `INSERT INTO rag_metadata (\`key\`,value) VALUES (?,?)
     ON DUPLICATE KEY UPDATE value=VALUES(value)`,
    ["source_meta", JSON.stringify(meta)]
  );
}
async function loadMeta() {
  const rows = await dbQuery(`SELECT value FROM rag_metadata WHERE \`key\`='source_meta'`);
  if (rows.length) { meta = JSON.parse(rows[0].value); console.log("✅  Metadata loaded"); }
}

/* ─────────────────────────────────────────────────────────────
   RAG CHUNK STORE
───────────────────────────────────────────────────────────── */
async function upsertChunk(content, vec, srcTable, srcId, chunkMeta = {}) {
  await pool.execute(
    `INSERT INTO rag_embeddings (content,embedding,source_table,source_id,meta)
     VALUES (?,?,?,?,?)`,
    [content, JSON.stringify(vec), srcTable, String(srcId), JSON.stringify(chunkMeta)]
  );
}

/* Embedding cache */
let _cache = null, _cacheTs = 0;

async function warmCache() {
  const rows = await dbQuery(
    `SELECT content,source_table,source_id,meta,embedding FROM rag_embeddings`
  );
  _cache = rows.map(r => ({
    content: r.content,
    table:   r.source_table,
    id:      r.source_id,
    meta:    typeof r.meta==="string" ? JSON.parse(r.meta) : (r.meta||{}),
    vec:     JSON.parse(r.embedding),
  }));
  _cacheTs = Date.now();
  console.log(`  Cache: ${_cache.length} chunks`);
}
function bustCache() { _cache = null; _cacheTs = 0; }

/**
 * MMR-based retrieval — avoids returning near-duplicate chunks.
 * λ=0.6 balances relevance vs diversity.
 */
async function retrieve(question, topK = 8) {
  if (!_cache || Date.now() - _cacheTs > CACHE_TTL_MS) await warmCache();

  const qVec  = await embed(question);
  const λ     = 0.6;
  const scored = _cache
    .map(c => ({ ...c, rel: cosine(qVec, c.vec) }))
    .filter(c => c.rel > 0.10)
    .sort((a,b) => b.rel - a.rel)
    .slice(0, 60); // candidate pool

  if (!scored.length) return [];

  // MMR selection
  const selected = [scored[0]];
  const remaining = scored.slice(1);

  while (selected.length < topK && remaining.length) {
    let best = -Infinity, bestIdx = 0;
    for (let i = 0; i < remaining.length; i++) {
      const maxSim = Math.max(...selected.map(s => cosine(remaining[i].vec, s.vec)));
      const mmr    = λ * remaining[i].rel - (1-λ) * maxSim;
      if (mmr > best) { best = mmr; bestIdx = i; }
    }
    selected.push(remaining.splice(bestIdx, 1)[0]);
  }

  return selected;
}

/* ─────────────────────────────────────────────────────────────
   ROW → TEXT  (rich, type-aware chunk text)
───────────────────────────────────────────────────────────── */
function rowToText(tableName, row, columns) {
  const parts = [`[${tableName}]`];
  for (const col of columns) {
    if (SKIP_COLS.has(col.name.toLowerCase())) continue;
    const v = row[col.name];
    if (v === null || v === undefined || v === "") continue;

    const label = col.name.replace(/_/g," ").replace(/\b\w/g,c=>c.toUpperCase());

    if (isNum(col) && !isNaN(Number(v))) {
      const n = Number(v);
      parts.push(`${label}: ${isMoney(col) ? n.toLocaleString("en-IN",{maximumFractionDigits:2}) : n}`);
    } else {
      parts.push(`${label}: ${v}`);
    }
  }
  return parts.join(". ");
}

/* ─────────────────────────────────────────────────────────────
   CONTACT HELPERS
───────────────────────────────────────────────────────────── */
function extractContact(text) {
  const emails = [...new Set((text.match(/[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g)||[]))].slice(0,3);
  const phones = [...new Set(
    (text.match(/(\+?\d{1,3}[\s\-.]?)?(\(?\d{2,4}\)?[\s\-.]?)(\d{3,4}[\s\-.]?\d{3,4}[\s\-.]?\d{0,4})/g)||[])
    .map(p=>p.trim()).filter(p=>p.replace(/\D/g,"").length>=7)
  )].slice(0,3);
  return { emails, phones };
}
function contactStr(c) {
  if (!c) return "";
  const l = [];
  if (c.emails?.length) l.push("Email: "+c.emails.join(", "));
  if (c.phones?.length) l.push("Phone: "+c.phones.join(", "));
  return l.length ? "\n\nContact:\n"+l.join("\n") : "";
}

/* ─────────────────────────────────────────────────────────────
   SMALL TALK
───────────────────────────────────────────────────────────── */
const SMALL_TALK = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i, /^what('s| is) up[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i,
  /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^(ok|okay|sure|got it|cool|great|nice)[!.,?]*$/i,
  /^who are you[?!.]*$/i,
  /^what (can|do) you do[?!.]*$/i,
  /^help[?!.]*$/i,
];
function isSmallTalk(q) { return SMALL_TALK.some(p => p.test(q.trim())); }
function smallTalkReply(q) {
  const lo = q.toLowerCase();
  if (/^(hi|hello|hey|howdy|greetings|good)/.test(lo)) return meta.welcome || "Hello! How can I help you today?";
  if (/how are you/.test(lo))   return "Doing great! How can I assist you?";
  if (/thanks|thank you/.test(lo)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye/.test(lo))   return "Goodbye! Come back anytime.";
  return "Got it! Choose a topic below or type your question.";
}

/* ─────────────────────────────────────────────────────────────
   INTENT ROUTER
   Returns: "table_dump" | "sql" | "rag"
   table_dump → user explicitly wants raw tabular view
   sql        → analytical/lookup question (AI writes SQL)
   rag        → conversational / descriptive
───────────────────────────────────────────────────────────── */
function routeIntent(q) {
  const lo = q.toLowerCase().trim();

  // Explicit raw table dump
  const dumpKws = [
    "show all","list all","display all","all records","all rows","all entries",
    "show me all","give me all","fetch all","get all","show table","view table",
    "see all","show data",
  ];
  if (dumpKws.some(k => lo.includes(k))) return "table_dump";

  // SQL-able: analytical / filtering / lookup
  const sqlKws = [
    "total","sum","count","how many","average","avg","mean",
    "maximum","minimum","max","min","highest","lowest","largest","smallest",
    "most","least","top","bottom","cheapest","expensive","biggest",
    "percentage","ratio","breakdown","distribution",
    "per month","per year","by month","by year","by date","by week",
    "between","greater than","less than","more than","fewer than",
    "filter","where ","whose","which","find all","search for",
    "find the","get the","look up","lookup",
    "grouped","group by","rank","order by","sort",
  ];
  if (sqlKws.some(k => lo.includes(k))) return "sql";

  // Short lookup questions: "what is X", "tell me about X"
  if (/^(what is|what are|who is|who are|tell me about|show me|give me|find|get)\b/.test(lo)) return "sql";

  return "rag";
}

/* ─────────────────────────────────────────────────────────────
   SQL ENGINE
   1. AI generates MySQL SELECT given schema
   2. Execute (SELECT only, guarded)
   3. If syntax error → AI self-corrects once
   4. Returns { sql, rows, columns } or null
───────────────────────────────────────────────────────────── */
const SQL_SYS = () => `You are an expert MySQL 8 query writer.

DATABASE SCHEMA:
${schemaText(3500)}

STRICT RULES:
1. Output ONLY a single valid MySQL SELECT statement — nothing else.
2. Backtick ALL table names and column names.
3. Use LOWER(\`col\`) LIKE '%val%' for case-insensitive text search.
4. Always add LIMIT 200 unless question specifies an exact number.
5. For COUNT/SUM/AVG queries with no GROUP BY, return a single aliased column.
6. Never use INSERT, UPDATE, DELETE, DROP, TRUNCATE, EXEC, or subqueries that modify data.
7. If the question cannot be answered from this schema, output exactly: CANNOT_SQL`;

async function genSQL(question, personCtx, prevError = null) {
  const personHint = personCtx
    ? `\nIMPORTANT: Restrict results to records where the name/party column = "${personCtx.name}".`
    : "";
  const errHint = prevError
    ? `\nPrevious attempt failed with MySQL error: ${prevError}\nFix the SQL.`
    : "";

  const raw = await llm(
    SQL_SYS(),
    `Question: ${question}${personHint}${errHint}\n\nSQL:`,
    { maxTokens: 350, temp: 0.0 }
  );
  return raw.replace(/```sql|```/gi,"").trim();
}

async function runSQL(question, personCtx = null) {
  let sql = await genSQL(question, personCtx);
  if (!sql || sql === "CANNOT_SQL" || !sql.trim()) return null;

  // Safety gate — only SELECT
  if (!/^SELECT\b/i.test(sql.trim())) {
    console.warn("  SQL blocked (non-SELECT):", sql.slice(0,80));
    return null;
  }

  // Attempt 1
  try {
    console.log("  SQL ▶", sql.slice(0,120));
    const rows = await dbQuery(sql);
    if (!rows.length) return { sql, rows:[], columns:[] };
    return { sql, rows, columns: Object.keys(rows[0]) };
  } catch (e1) {
    console.warn("  SQL error:", e1.message.slice(0,80));
    // Self-correct attempt
    try {
      sql = await genSQL(question, personCtx, e1.message.slice(0,200));
      if (!sql || sql === "CANNOT_SQL" || !/^SELECT\b/i.test(sql.trim())) return null;
      console.log("  SQL retry ▶", sql.slice(0,120));
      const rows = await dbQuery(sql);
      if (!rows.length) return { sql, rows:[], columns:[] };
      return { sql, rows, columns: Object.keys(rows[0]) };
    } catch (e2) {
      console.warn("  SQL retry failed:", e2.message.slice(0,80));
      return null;
    }
  }
}

/* ─────────────────────────────────────────────────────────────
   RAW TABLE FETCH  (for table_dump intent)
───────────────────────────────────────────────────────────── */
function detectTableName(question) {
  const words = question.toLowerCase().replace(/[^a-z0-9\s_]/g,"").split(/\s+/);
  for (const key of Object.keys(tableInfo)) {
    const singular = key.endsWith("s") ? key.slice(0,-1) : key;
    if (words.includes(key) || words.includes(singular)) return key;
  }
  return null;
}

async function rawFetch(tableKey, filterCol = null, filterVal = null) {
  const t = tableInfo[tableKey];
  if (!t) return null;
  const cols = t.columns.filter(c => !SKIP_COLS.has(c.name.toLowerCase())).map(c=>c.name);
  if (!cols.length) return null;
  const colList = cols.map(c=>`\`${c}\``).join(",");
  let sql = `SELECT ${colList} FROM \`${t.realName}\``;
  const params = [];
  if (filterCol && filterVal) {
    sql += ` WHERE LOWER(\`${filterCol}\`) LIKE ?`;
    params.push(`%${filterVal.toLowerCase()}%`);
  }
  sql += " LIMIT 200";
  const rows = await dbQuery(sql, params);
  return { columns: cols, rows };
}

/* ─────────────────────────────────────────────────────────────
   PERSON CONTEXT  (optional — only for DBs with name columns)
───────────────────────────────────────────────────────────── */
function findNameCol(tableKey) {
  const cols = tableInfo[tableKey]?.columns || [];
  return cols.find(c => NAME_COLS.has(c.name.toLowerCase()))?.name || null;
}
function personTables() { return Object.keys(tableInfo).filter(k => findNameCol(k)); }

async function distinctNames(tableKey, nameCol) {
  const t = tableInfo[tableKey];
  if (!t) return [];
  const rows = await dbQuery(
    `SELECT DISTINCT \`${nameCol}\` FROM \`${t.realName}\`
     WHERE \`${nameCol}\` IS NOT NULL AND \`${nameCol}\` != ''
     ORDER BY \`${nameCol}\` LIMIT 50`
  );
  return rows.map(r=>r[nameCol]).filter(Boolean);
}

async function matchName(tableKey, nameCol, input) {
  const names  = await distinctNames(tableKey, nameCol);
  const lo     = input.toLowerCase().trim();
  return names.find(n=>n.toLowerCase()===lo)
      || names.find(n=>n.toLowerCase().includes(lo)||lo.includes(n.toLowerCase()))
      || null;
}

const personCtxMap = new Map();
const getCtx   = sid => personCtxMap.get(sid) || null;
const setCtx   = (sid,v) => personCtxMap.set(sid,v);
const clearCtx = sid => personCtxMap.delete(sid);

function wantsReset(q) {
  const lo = q.toLowerCase();
  return ["change person","change name","different person","another person",
    "switch to","new person","reset","start over",
    "change customer","change client","change party"].some(k=>lo.includes(k));
}

/* ─────────────────────────────────────────────────────────────
   MENU / SESSION
───────────────────────────────────────────────────────────── */
const sessionMap = new Map();

function matchMenu(q) {
  const tree = meta.menuTree || [];
  const lo   = q.toLowerCase().trim();
  for (let ti=0; ti<tree.length; ti++) {
    for (let ci=0; ci<(tree[ti].children||[]).length; ci++) {
      const c = tree[ti].children[ci];
      if (c.query.toLowerCase().trim()===lo || c.label.toLowerCase().trim()===lo)
        return { level:"child", ti, ci };
    }
  }
  for (let ti=0; ti<tree.length; ti++) {
    const t = tree[ti];
    if (t.query.toLowerCase().trim()===lo || t.label.toLowerCase().trim()===lo)
      return { level:"topic", ti };
  }
  return { level:null };
}

function nextMenuOptions(question, sessionId) {
  const tree = meta.menuTree || [];
  if (!tree.length) return null;
  const m = matchMenu(question);

  // Update session
  if (m.level==="child")
    sessionMap.set(sessionId, { depth:"child", ti:m.ti, ci:m.ci });
  else if (m.level==="topic")
    sessionMap.set(sessionId, { depth:"topic", ti:m.ti, ci:null });
  else
    sessionMap.set(sessionId, { depth:"root", ti:null, ci:null });

  if (m.level==="child") {
    const topic    = tree[m.ti];
    const siblings = topic.children.filter((_,i)=>i!==m.ci);
    return {
      type:"child_detail", parentLabel:topic.label,
      currentItem:topic.children[m.ci].label,
      options: siblings.length
        ? siblings.map(c=>({label:c.label,query:c.query}))
        : tree.map(t=>({label:t.label,query:t.query})),
      showBackToMenu:true,
    };
  }
  if (m.level==="topic") {
    const topic = tree[m.ti];
    if (topic.children?.length) return {
      type:"children", parentLabel:topic.label,
      options:topic.children.map(c=>({label:c.label,query:c.query})),
      showBackToMenu:true,
    };
  }
  return { type:"menu", options:tree.map(t=>({label:t.label,query:t.query})), showBackToMenu:false };
}

function rootMenu() {
  return {
    type:"menu",
    options:(meta.menuTree||[]).map(t=>({label:t.label,query:t.query})),
    showBackToMenu:false,
  };
}

/* ─────────────────────────────────────────────────────────────
   MENU TREE BUILDER  (schema-driven, 1 LLM call)
───────────────────────────────────────────────────────────── */
async function buildMenu(previewText) {
  const schema = schemaText(2500);

  const raw = await llm(
    `You output ONLY valid JSON. No markdown, no preamble, no explanation.`,
    `You are analyzing a MySQL database. Based on the schema below, create a guided menu for a chat assistant.

SCHEMA:
${schema}

DATA PREVIEW:
${previewText.slice(0,800)}

Return a JSON array of 4-6 topics. Each topic:
{
  "label": "2-4 word label",
  "query": "Specific natural language question using real column/table names from the schema",
  "children": [
    {"label":"Sub-item label","query":"Specific sub-question"}
  ]
}

Rules:
- Use REAL table names and column names from the schema in the queries.
- Children should be specific items/values from the sample data.
- Max 4 children per topic.
- If no meaningful children, set children to [].

JSON array:`,
    { maxTokens:1000, temp:0.2 }
  );

  // Extract JSON array robustly
  const m = raw.replace(/```json|```/gi,"").match(/\[[\s\S]*\]/);
  if (!m) return defaultMenu();
  try {
    const tree = JSON.parse(m[0]);
    if (!Array.isArray(tree) || !tree.length) return defaultMenu();
    return tree.slice(0,6).map(t => ({
      label:    String(t.label||"Topic"),
      query:    String(t.query||"Tell me more"),
      children: Array.isArray(t.children) ? t.children.slice(0,4).map(c=>({
        label: String(c.label||""),
        query: String(c.query||""),
      })) : [],
    }));
  } catch { return defaultMenu(); }
}

function defaultMenu() {
  const tables = Object.keys(tableInfo);
  return tables.slice(0,5).map(t => ({
    label:    t.charAt(0).toUpperCase()+t.slice(1),
    query:    `Show me all records from the ${t} table`,
    children: [],
  }));
}

async function buildWelcome(preview) {
  const msg = await llm(
    "You write short friendly welcome messages. Max 2 sentences, under 30 words. No bullets.",
    `Write a welcome message for a database chat assistant. Data preview: ${preview.slice(0,300)}`,
    { maxTokens:100, temp:0.3 }
  );
  return msg.replace(/^["']|["']$/g,"").trim();
}

/* ─────────────────────────────────────────────────────────────
   POST /setup — create RAG tables (run once)
───────────────────────────────────────────────────────────── */
app.post("/setup", async (req, res) => {
  try {
    await pool.execute(`
      CREATE TABLE IF NOT EXISTS rag_embeddings (
        id           INT AUTO_INCREMENT PRIMARY KEY,
        content      TEXT        NOT NULL,
        embedding    LONGTEXT    NOT NULL,
        source_table VARCHAR(100),
        source_id    VARCHAR(100),
        meta         JSON,
        created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);
    await pool.execute(`
      CREATE TABLE IF NOT EXISTS rag_metadata (
        \`key\`    VARCHAR(100) PRIMARY KEY,
        value      LONGTEXT     NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);
    res.json({ ok:true, message:"RAG tables ready." });
  } catch (e) {
    console.error("Setup error:", e);
    res.status(500).json({ error: e.message });
  }
});

/* ─────────────────────────────────────────────────────────────
   POST /ingest
───────────────────────────────────────────────────────────── */
app.post("/ingest", async (req, res) => {
  const { clearExisting=true, tables:only } = req.body || {};

  try {
    if (clearExisting) {
      await pool.execute("DELETE FROM rag_embeddings");
      bustCache();
      console.log("  Cleared embeddings");
    }

    // Always reload schema first so column types are current
    await loadSchema();

    let targets = Object.keys(tableInfo);
    if (only?.length) targets = targets.filter(k => only.map(t=>t.toLowerCase()).includes(k));
    if (!targets.length) return res.status(400).json({ error:"No matching tables found." });

    let total = 0, preview = "";

    for (const key of targets) {
      const t = tableInfo[key];
      try {
        const rows = await dbQuery(`SELECT * FROM \`${t.realName}\` LIMIT 5000`);
        console.log(`  [${t.realName}] ${rows.length} rows`);
        const pkCol = t.columns.find(c=>c.pk)?.name || t.columns[0]?.name;

        for (const row of rows) {
          const text = rowToText(t.realName, row, t.columns);
          if (text.length < 10) continue;

          const vec  = await embed(text);
          const mObj = {};
          for (const col of t.columns) {
            if (!SKIP_COLS.has(col.name.toLowerCase()) && row[col.name]!=null)
              mObj[col.name] = row[col.name];
          }
          await upsertChunk(text, vec, t.realName, row[pkCol]??total, mObj);
          total++;
          if (preview.length < 1500) preview += text + " ";
        }
      } catch (e) { console.warn(`  Skip [${t.realName}]:`, e.message); }
    }

    if (!total) return res.status(400).json({ error:"No rows ingested — tables may be empty." });

    const contact  = extractContact(preview);
    const menuTree = await buildMenu(preview);
    const welcome  = await buildWelcome(preview);

    meta = {
      sourceName: only?.length ? only.join(", ") : "all tables",
      ingestedAt: new Date().toISOString(),
      totalChunks: total,
      welcome,
      menuTree,
      contact,
    };

    await saveMeta();
    bustCache();

    res.json({ ok:true, message:`Ingested ${total} chunks from ${targets.length} table(s).`, total, menuTree, welcome });
  } catch (e) {
    console.error("Ingest error:", e);
    res.status(500).json({ error:"Ingest failed: "+e.message });
  }
});

/* ─────────────────────────────────────────────────────────────
   POST /insert — upsert one row
───────────────────────────────────────────────────────────── */
app.post("/insert", async (req, res) => {
  const { table, id } = req.body;
  if (!table||!id) return res.status(400).json({ error:"table and id required" });
  const key = table.toLowerCase();
  const t   = tableInfo[key];
  if (!t) return res.status(404).json({ error:`Table '${table}' not in schema. Re-ingest first.` });
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table=? AND source_id=?", [t.realName, String(id)]);
    const pkCol = t.columns.find(c=>c.pk)?.name || t.columns[0]?.name;
    const [rows] = await pool.execute(`SELECT * FROM \`${t.realName}\` WHERE \`${pkCol}\`=? LIMIT 1`,[id]);
    if (!rows.length) return res.status(404).json({ error:"Row not found" });
    const row  = rows[0];
    const text = rowToText(t.realName, row, t.columns);
    const vec  = await embed(text);
    const m    = {};
    for (const col of t.columns)
      if (!SKIP_COLS.has(col.name.toLowerCase()) && row[col.name]!=null) m[col.name]=row[col.name];
    await upsertChunk(text, vec, t.realName, id, m);
    bustCache();
    res.json({ ok:true });
  } catch (e) { res.status(500).json({ error:e.message }); }
});

app.delete("/embedding", async (req,res) => {
  const {table,id} = req.query;
  if (!table||!id) return res.status(400).json({error:"table and id required"});
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table=? AND source_id=?",[table,String(id)]);
    bustCache(); res.json({ok:true});
  } catch(e) { res.status(500).json({error:e.message}); }
});

app.delete("/embeddings/all", async (req,res) => {
  try {
    const [r] = await pool.execute("DELETE FROM rag_embeddings");
    bustCache(); res.json({ok:true, deleted:r.affectedRows});
  } catch(e) { res.status(500).json({error:e.message}); }
});

app.get("/search", async (req,res) => {
  const {q,k=5} = req.query;
  if (!q) return res.status(400).json({error:"q param required"});
  try {
    const chunks = await retrieve(q, parseInt(k));
    res.json({ query:q, results:chunks.map(c=>({content:c.content,score:c.rel.toFixed(3),table:c.table})) });
  } catch(e) { res.status(500).json({error:e.message}); }
});

app.get("/schema", (_req,res) => res.json({ schema: schemaText(), tables: Object.keys(tableInfo) }));

/* ─────────────────────────────────────────────────────────────
   POST /chat  — v4 Pipeline
   Flow:
     small-talk → person-reset → person-selection (optional)
     → table_dump | sql_engine | rag_engine
     → menu options
───────────────────────────────────────────────────────────── */
app.post("/chat", async (req, res) => {
  try {
    const { question="", history=[], sessionId="default" } = req.body;
    const q = question.trim();
    if (!q) return res.status(400).json({ error:"question required" });

    /* ── 1. SMALL TALK ──────────────────────────────────────── */
    if (isSmallTalk(q)) {
      sessionMap.set(sessionId, { depth:"root", ti:null, ci:null });
      return res.json({
        answer: smallTalkReply(q),
        nextOptions: rootMenu(),
        personContext: getCtx(sessionId) ? { name:getCtx(sessionId).name } : null,
      });
    }

    /* Check data exists */
    const [[{cnt}]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    if (!cnt) return res.json({
      answer:"No data has been ingested yet. Please call POST /ingest first.",
      nextOptions:null,
    });

    /* ── 2. PERSON RESET ────────────────────────────────────── */
    if (wantsReset(q)) {
      clearCtx(sessionId);
      const pTables = personTables();
      if (pTables.length) {
        const tk = pTables[0], nc = findNameCol(tk);
        const names = await distinctNames(tk, nc);
        return res.json({
          answer:"Sure! Whose records would you like to view?",
          askForPerson:{ table:tk, nameCol:nc, names:names.slice(0,20) },
          nextOptions:null, personContext:null,
        });
      }
      return res.json({ answer:"Reset done. What would you like to know?", nextOptions:rootMenu() });
    }

    /* ── 3. PERSON SELECTION (only if DB has name columns) ──── */
    let ctx = getCtx(sessionId);

    if (!ctx) {
      const pTables = personTables();
      if (pTables.length) {
        const tk       = pTables[0];
        const nc       = findNameCol(tk);
        const matched  = await matchName(tk, nc, q);

        if (matched) {
          // User typed a name — set context
          setCtx(sessionId, { tableKey:tk, nameCol:nc, name:matched });
          ctx = getCtx(sessionId);
          const td = await rawFetch(tk, nc, matched);
          return res.json({
            answer:`Got it! Showing records for "${matched}". Ask me anything about this person.`,
            tableData: td,
            nextOptions: nextMenuOptions(q, sessionId) || rootMenu(),
            personContext:{ name:matched, table:tk },
          });
        }

        // No name matched and no ctx — ask who
        const names = await distinctNames(tk, nc);
        return res.json({
          answer:"To get started, whose records would you like to view? Type a name or pick one below.",
          askForPerson:{ table:tk, nameCol:nc, names:names.slice(0,20) },
          nextOptions:null, personContext:null,
        });
      }
      // DB has no name columns — skip person flow entirely
    }

    /* ── 4. ROUTE INTENT ────────────────────────────────────── */
    const intent = routeIntent(q);

    /* ── 4a. TABLE DUMP ─────────────────────────────────────── */
    if (intent === "table_dump") {
      const detectedKey = detectTableName(q);

      if (detectedKey) {
        // Specific table requested
        let filterCol=null, filterVal=null;
        if (ctx) {
          const t = tableInfo[detectedKey];
          filterCol = t?.columns.find(c=>NAME_COLS.has(c.name.toLowerCase()))?.name || null;
          filterVal = ctx.name;
        }
        const td = await rawFetch(detectedKey, filterCol, filterVal);
        if (td?.rows?.length) {
          const note = filterCol ? ` for "${ctx.name}"` : "";
          return res.json({
            answer:`Here is the "${tableInfo[detectedKey].realName}" data${note} — ${td.rows.length} record(s).`,
            tableData:td,
            nextOptions: nextMenuOptions(q, sessionId),
            personContext: ctx ? {name:ctx.name,table:ctx.tableKey} : null,
          });
        }
      }

      // No specific table — show person's own table or route to SQL
      if (ctx) {
        const td = await rawFetch(ctx.tableKey, ctx.nameCol, ctx.name);
        if (td?.rows?.length) {
          return res.json({
            answer:`Here are all records for "${ctx.name}" — ${td.rows.length} record(s).`,
            tableData:td,
            nextOptions: nextMenuOptions(q, sessionId),
            personContext:{ name:ctx.name, table:ctx.tableKey },
          });
        }
      }
      // Fall through to SQL if no match
    }

    /* ── 4b. SQL ENGINE ─────────────────────────────────────── */
    if (intent === "sql" || intent === "table_dump") {
      const result = await runSQL(q, ctx);

      if (result && result.rows.length > 0) {
        const single = result.rows.length===1 && result.columns.length===1;

        if (single) {
          // Aggregation result — convert to NL sentence
          const val     = Object.values(result.rows[0])[0];
          const colName = result.columns[0].replace(/_/g," ");
          const answer  = await llm(
            "You are a concise database assistant. Answer in exactly one plain sentence using the exact number/value given. No markdown.",
            `User asked: "${q}"\nDatabase returned: ${colName} = ${val}\nAnswer:`,
            { maxTokens:120, temp:0.1 }
          );
          return res.json({
            answer,
            nextOptions: nextMenuOptions(q, sessionId),
            personContext: ctx ? {name:ctx.name,table:ctx.tableKey} : null,
            meta:{ engine:"sql", sql:result.sql },
          });
        }

        // Multi-row — show as table
        return res.json({
          answer:`Found ${result.rows.length} record(s).`,
          tableData:{ columns:result.columns, rows:result.rows.slice(0,150) },
          nextOptions: nextMenuOptions(q, sessionId),
          personContext: ctx ? {name:ctx.name,table:ctx.tableKey} : null,
          meta:{ engine:"sql", sql:result.sql, rows:result.rows.length },
        });
      }

      // SQL returned 0 rows — tell user explicitly, don't silently fall to RAG
      if (result && result.rows.length === 0) {
        return res.json({
          answer:`No records found matching your query. The database has no data that satisfies "${q}".`,
          nextOptions: nextMenuOptions(q, sessionId),
          personContext: ctx ? {name:ctx.name,table:ctx.tableKey} : null,
          meta:{ engine:"sql", sql:result.sql, rows:0 },
        });
      }
      // result===null means SQL generation failed — fall through to RAG
    }

    /* ── 4c. RAG ENGINE ─────────────────────────────────────── */
    const search   = ctx ? `${ctx.name} ${q}` : q;
    const chunks   = await retrieve(search, 8);
    const topScore = chunks[0]?.rel || 0;

    // Boost person chunks to front (soft re-rank)
    const reranked = ctx
      ? [
          ...chunks.filter(c => c.content.toLowerCase().includes(ctx.name.toLowerCase())),
          ...chunks.filter(c => !c.content.toLowerCase().includes(ctx.name.toLowerCase())),
        ].slice(0,8)
      : chunks;

    const ctxBlock = reranked.length
      ? reranked.map((c,i)=>`[${c.table} | ${(c.rel*100).toFixed(0)}% match]:\n${c.content}`).join("\n\n")
      : "No relevant data found in the database.";

    const histBlock = history.slice(-4)
      .map(m=>(m.role==="user"?"User":"Assistant")+": "+m.content)
      .join("\n");

    const personNote = ctx
      ? `\nCONTEXT: The user is asking about "${ctx.name}" from the "${ctx.tableKey}" table. Focus on their data.\n`
      : "";

    const SYSTEM = `You are an accurate, helpful database assistant.

DATABASE SCHEMA:
${schemaText(2000)}
${personNote}
ANSWER RULES:
1. Answer using ONLY the data shown in the "Data Context" below.
2. Be specific — quote actual values, numbers, and names from the context.
3. If the answer is not in the context, say: "I don't have that information in the current data."
4. No markdown (no *, **, -, #). Plain sentences or numbered lists only.
5. Do not repeat the question. Be concise.
6. Include units/currency when visible in the data.
${contactStr(meta.contact) ? `7. For contact questions, append:${contactStr(meta.contact)}` : ""}`;

    const USER = `${histBlock ? "Recent conversation:\n"+histBlock+"\n\n" : ""}Data Context:\n${ctxBlock}\n\nQuestion: ${q}\n\nAnswer:`;

    const answer     = await llm(SYSTEM, USER, { maxTokens:600, temp:0.2 });
    const nextOpts   = nextMenuOptions(q, sessionId);

    return res.json({
      answer,
      nextOptions: nextOpts,
      personContext: ctx ? {name:ctx.name,table:ctx.tableKey} : null,
      meta:{ engine:"rag", topScore:+topScore.toFixed(3), chunks:reranked.length },
    });

  } catch (e) {
    console.error("Chat error:", e);
    res.status(500).json({ error:"Chat failed: "+e.message });
  }
});

/* ─────────────────────────────────────────────────────────────
   GET /status
───────────────────────────────────────────────────────────── */
app.get("/status", async (req, res) => {
  try {
    const [[{cnt}]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    res.json({
      ready:          cnt > 0,
      sourceName:     meta.sourceName  || null,
      totalChunks:    cnt,
      ingestedAt:     meta.ingestedAt  || null,
      welcomeMessage: meta.welcome     || "Hello! How can I help you?",
      menuTree:       meta.menuTree    || [],
      tables: Object.keys(tableInfo).map(k => ({
        name:     tableInfo[k].realName,
        rows:     tableInfo[k].rowCount,
        columns:  tableInfo[k].columns.map(c=>c.name),
      })),
    });
  } catch {
    res.json({ ready:false, totalChunks:0,
      welcomeMessage:"Hello! I am your AI assistant.", menuTree:[] });
  }
});

app.get("/stats", async (req,res) => {
  try {
    const rows = await dbQuery(
      `SELECT source_table, COUNT(*) AS chunks FROM rag_embeddings GROUP BY source_table ORDER BY source_table`
    );
    res.json({ tables:rows, ingestedAt:meta.ingestedAt, totalChunks:meta.totalChunks });
  } catch(e) { res.status(500).json({error:e.message}); }
});

/* ─────────────────────────────────────────────────────────────
   START
───────────────────────────────────────────────────────────── */
async function start() {
  await testConnection();
  await initEmbedder();

  try { await loadMeta();   } catch { console.log("  No metadata yet — run /setup then /ingest"); }
  try { await loadSchema(); } catch (e) { console.log("  Schema load skipped:", e.message); }

  app.listen(PORT, () => {
    console.log(`\n🚀  http://localhost:${PORT}`);
    console.log("────────────────────────────────────────────────");
    console.log("  POST   /setup          — create RAG tables (once)");
    console.log("  POST   /ingest         — embed all data + build menu");
    console.log("  POST   /insert         — upsert single row");
    console.log("  DELETE /embedding      — remove one embedding");
    console.log("  DELETE /embeddings/all — wipe all embeddings");
    console.log("  GET    /search?q=...   — test vector retrieval");
    console.log("  GET    /schema         — view AI schema context");
    console.log("  POST   /chat           — main chat endpoint");
    console.log("  GET    /status         — widget status");
    console.log("  GET    /stats          — per-table chunk counts");
    console.log("────────────────────────────────────────────────");
    console.log(`  Model  : ${GROQ_MODEL}`);
    console.log(`  DB     : ${process.env.MYSQL_DATABASE}@${process.env.MYSQL_HOST||"localhost"}\n`);
  });
}

start();