/**
 * ╔═══════════════════════════════════════════════════════════════════╗
 * ║  MySQL RAG Server v5.3 — Smart Query Classification        ║
 * ╠═══════════════════════════════════════════════════════════════════╣
 * ║  FIXES v5.2:                                                      ║
 * ║  • Relationship queries (students in course, etc.) → SQL JOIN    ║
 * ║  • detectTableName returns null for multi-entity questions        ║
 * ║  • SQL prompt explicitly instructs JOIN for cross-table queries   ║
 * ║  • Intent router detects enrollment/relationship patterns first   ║
 * ║  • Person context only asked when question is clearly personal    ║
 * ║  • General questions (courses, fees, etc.) answered directly      ║
 * ║  • SQL 0-rows falls through to RAG instead of hard stop          ║
 * ║  • "No data" only shown as absolute last resort                   ║
 * ╚═══════════════════════════════════════════════════════════════════╝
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
const GROQ_MODEL    = process.env.GROQ_MODEL || "llama-3.1-8b-instant";
const PORT          = parseInt(process.env.PORT || "5000");
const CACHE_TTL_MS  = 5  * 60 * 1000;
const FLOW_CACHE_MS = 10 * 60 * 1000;

const SKIP_TABLES = new Set([
  "rag_embeddings","rag_metadata","chat_flows",
  "sys_config","innodb_index_stats","innodb_table_stats",
  "slave_master_info","slave_relay_log_info","slave_worker_info",
  "slow_log","general_log","help_category","help_keyword",
  "help_relation","help_topic","time_zone","time_zone_name",
  "time_zone_transition","time_zone_transition_type",
  "user","db","tables_priv","columns_priv","procs_priv",
  "proxies_priv","plugin","servers","func","event","proc",
]);

const SKIP_COLS = new Set([
  "created_at","updated_at","deleted_at","modified_at","modified_date",
  "created_date","updated_date","timestamp",
  "password","passwd","pwd","hash","token","secret","salt",
]);

const NUM_TYPES  = new Set(["int","bigint","smallint","tinyint","mediumint","float","double","decimal","numeric","real"]);
const DATE_TYPES = new Set(["date","datetime","timestamp","year","time"]);
const TEXT_TYPES = new Set(["varchar","text","char","longtext","mediumtext","tinytext","enum","set"]);

const NAME_COLS = new Set([
  "name","full_name","customer_name","client_name","party_name",
  "person_name","employee_name","member_name","vendor_name",
  "supplier_name","contact_name","username","party","person","client",
]);

// ─── QUESTION CLASSIFICATION CONSTANTS ─────────────────────────────────────

// PERSONAL: user says "my fees", "my marks", etc — about themselves
const PERSONAL_KEYWORDS = [
  "my fees","my balance","my dues","my marks","my grades","my attendance",
  "my result","my record","my enrollment","my courses","my subject","my batch",
  "show my","tell me my","what are my","how much do i","i owe","for me","about me",
];

// GENERAL: aggregate or list-all — never need a specific name
const GENERAL_KEYWORDS = [
  "all courses","all subjects","all students","all fees","all records",
  "available courses","available subjects","list of courses","list of subjects",
  "what courses","what subjects","which courses","which subjects",
  "how many students","total students","total courses","total fees",
  "fee structure","course list","subject list","all teachers","all staff",
  "all batches","available batches","all schedules","timetable",
  "list all","show all","display all",
];

// NEEDS-INDIVIDUAL: question is clearly about ONE specific student/person
// but NO name is given → must ask "which student?"
// Rule: if a name IS already in the question, this still fires so we capture it.
const INDIVIDUAL_PATTERNS = [
  // Fee-specific individual
  /pending\s+fee/i,       /due\s+fee/i,           /fee\s+due/i,
  /unpaid\s+fee/i,        /fee\s+balance/i,        /fee\s+status/i,
  /payment\s+status/i,    /amount\s+due/i,         /remaining\s+fee/i,
  /fees?\s+of\b/i,        /fees?\s+for\b/i,        /fee\s+detail/i,
  /check\s+fee/i,         /view\s+fee/i,           /show\s+fee/i,
  // Result / marks
  /marks?\s+of\b/i,       /result\s+of\b/i,        /grade\s+of\b/i,
  /score\s+of\b/i,        /marks?\s+for\b/i,       /result\s+for\b/i,
  /performance\s+of\b/i,  /report\s+card/i,
  // Attendance
  /attendance\s+of\b/i,   /attendance\s+for\b/i,   /show\s+attendance/i,
  // Student record (singular "a student" or "the student" = individual)
  /student\s+record/i,    /student\s+detail/i,     /student\s+profile/i,
  /student\s+info/i,      /student\s+data/i,       /student\s+batch/i,
  /student\s+course/i,    /student\s+status/i,     /student\s+joining/i,
  /student\s+enrollment/i,/student\s+admission/i,
  /record\s+of\b/i,       /records?\s+for\b/i,
  /details?\s+of\b/i,     /details?\s+for\b/i,
  /info\s+of\b/i,         /info\s+about\b/i,
  /profile\s+of\b/i,
  // Joining / batch for one person
  /joining\s+date/i,      /when\s+did.*join/i,     /batch\s+of\b/i,
  /course\s+of\b/i,       /enrollment\s+of\b/i,
  // Generic show/get for individual
  /show\s+(me\s+)?(a\s+student|the\s+student)/i,
  /get\s+(me\s+)?(a\s+student|the\s+student)/i,
  /admission\s+status/i,  /enrollment\s+status/i,
  /pending\s+fee/i, /due\s+fee/i, /fee\s+due/i,
  /unpaid\s+fee/i, /fee\s+balance/i, /fee\s+status/i,
  /payment\s+status/i, /amount\s+due/i, /remaining\s+fee/i,
  /fees?\s+of\b/i, /fees?\s+for\b/i, /fee\s+detail/i,
  /check\s+fee/i, /view\s+fee/i, /show\s+fee/i,
  /marks?\s+of\b/i, /result\s+of\b/i, /grade\s+of\b/i,
  /score\s+of\b/i, /marks?\s+for\b/i, /result\s+for\b/i,
  /performance\s+of\b/i, /report\s+card/i,
  /attendance\s+of\b/i, /attendance\s+for\b/i, /show\s+attendance/i,
  /student\s+record/i, /student\s+detail/i, /student\s+profile/i,
  /student\s+info/i, /student\s+data/i, /student\s+batch/i,
  /student\s+course/i, /student\s+status/i, /student\s+joining/i,
  /student\s+enrollment/i, /student\s+admission/i,
  /record\s+of\b/i, /records?\s+for\b/i,
  /details?\s+of\b/i, /details?\s+for\b/i,
  /info\s+of\b/i, /info\s+about\b/i, /profile\s+of\b/i,
  /joining\s+date/i, /when\s+did.*join/i, /batch\s+of\b/i,
  /course\s+of\b/i, /enrollment\s+of\b/i,
  /show\s+(me\s+)?(a\s+student|the\s+student)/i,
  /get\s+(me\s+)?(a\s+student|the\s+student)/i,
  /admission\s+status/i, /enrollment\s+status/i,

  // ── ADD THESE for your specific tables ──────────────────
  /amount\s+paid/i,          // "how much has X paid"
  /amount\s+due/i,           // "what is amount due for"
  /fee\s+paid/i,             // "fee paid by"
  /fee\s+receipt/i,          // "fee receipt of"
  /payment\s+of\b/i,         // "payment of Rahul"
  /payment\s+for\b/i,        // "payment for Priya"
  /paid\s+fee/i,             // "has X paid fee"
  /due\s+amount/i,           // "due amount for"
  /balance\s+of\b/i,         // "balance of student"
  /balance\s+for\b/i,        // "balance for Rahul"
  /which\s+batch\s+is\b/i,   // "which batch is X in"
  /what\s+batch\s+is\b/i,    // "what batch is X in"
  /which\s+course\s+is\b/i,  // "which course is X enrolled in"
  /what\s+course\s+is\b/i,   // "what course is X taking"
  /when\s+did.*enroll/i,     // "when did X enroll"
  /email\s+of\b/i,           // "email of Rahul"
  /phone\s+of\b/i,           // "phone of student"
  /contact\s+of\b/i,         // "contact of Priya"
  /address\s+of\b/i,         // "address of student"
  /show\s+.*\s+fee/i,        // "show Rahul fee"
  /check\s+.*\s+balance/i,   // "check balance for"
];

// FILTERED-BULK: needs WHERE but returns MANY rows — send directly to SQL
// These are about a group/segment — DO NOT ask for a name
const BULK_PATTERNS = [
  /dropped\s+students?/i,   /inactive\s+students?/i,
  /active\s+students?/i,    /completed\s+students?/i,
  /students?\s+with\s+pending\s+fee/i, /students?\s+with\s+due\s+fee/i,
  /students?\s+who\s+haven.t\s+paid/i, /students?\s+who\s+have\s+not\s+paid/i,
  /students?\s+who\s+paid/i,
  /which\s+students?\s+(have|has|are|paid|owe|completed|dropped)/i,
  /unpaid\s+students?/i,    /defaulter/i,           /fee\s+defaulter/i,
  /students?\s+enrolled\s+in/i,
  /students?\s+in\s+(batch|course|subject|class)\b/i,
  /list\s+(of\s+)?(dropped|inactive|active|completed)/i,
  /all\s+students?\s+(who|that|with|having|in)/i,
  /pending\s+payment/i,     /overdue\s+fee/i,
  /students?\s+by\s+(course|batch|status)/i,
];
/* ─────────────────────────────────────────────────────────────
   MYSQL POOL
───────────────────────────────────────────────────────────── */
const pool = mysql.createPool({
  host:               process.env.MYSQL_HOST     || "localhost",
  port:               parseInt(process.env.MYSQL_PORT || "3306"),
  user:               process.env.MYSQL_USER     || "root",
  password:           process.env.MYSQL_PASSWORD || "94666simar",
  database:           process.env.MYSQL_DATABASE || "coaching_center",
  waitForConnections: true,
  connectionLimit:    10,
  queueLimit:         0,
  dateStrings:        true,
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
   GROQ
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
   EMBEDDER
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
───────────────────────────────────────────────────────────── */
let tableInfo = {};

function colBaseType(type = "") { return type.toLowerCase().split("(")[0].trim(); }
function isNum(col)   { return NUM_TYPES.has(colBaseType(col.type)); }
function isDate(col)  { return DATE_TYPES.has(colBaseType(col.type)); }
function isText(col)  { return TEXT_TYPES.has(colBaseType(col.type)); }
function isMoney(col) { return /price|amount|cost|fee|salary|revenue|total|balance|payment|charge|rate/i.test(col.name); }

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

    let rowCount = 0;
    try { const [[{ cnt }]] = await pool.execute(`SELECT COUNT(*) AS cnt FROM \`${TABLE_NAME}\``); rowCount = cnt; } catch {}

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

function schemaText(maxLen = 4000) {
  const parts = [];
  for (const [key, t] of Object.entries(tableInfo)) {
    const cols = t.columns
      .filter(c => !SKIP_COLS.has(c.name.toLowerCase()))
      .map(c => {
        const samp = t.samples[c.name]?.slice(0,3).map(v=>`"${v}"`).join(", ");
        const tags = [
          c.pk      ? "PK"           : "",
          c.fkTable ? `→${c.fkTable}`: "",
          !c.nullable ? "NOT NULL"   : "",
          isMoney(c)  ? "CURRENCY"   : "",
        ].filter(Boolean).join(" ");
        return `  ${c.name}[${c.type}${tags?" "+tags:""}]${samp?" e.g."+samp:""}`;
      });
    parts.push(`TABLE ${t.realName} (${t.rowCount} rows):\n${cols.join("\n")}`);
  }
  return parts.join("\n\n").slice(0, maxLen);
}

/* ─────────────────────────────────────────────────────────────
   METADATA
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
   ★ FLOW ENGINE
───────────────────────────────────────────────────────────── */
let flowsCache   = [];
let flowsCacheTs = 0;

async function loadFlows() {
  try {
    const rows = await dbQuery(
      `SELECT id, flow_name, triggers, answer_template, answer_sql,
              hardcoded_answer, fallback_answer, next_options, priority
       FROM chat_flows
       WHERE is_active = 1
       ORDER BY priority DESC`
    );

    flowsCache = rows.map(r => ({
      id:         r.id,
      name:       r.flow_name,
      triggers:   String(r.triggers || "").split(",").map(t => t.trim().toLowerCase()).filter(Boolean),
      template:   r.answer_template  || null,
      sql:        r.answer_sql       || null,
      hardcoded:  r.hardcoded_answer || null,
      fallback:   r.fallback_answer  || "I could not retrieve that information right now.",
      options:    parseJSON(r.next_options, []),
    }));

    flowsCacheTs = Date.now();
    console.log(`✅  Flows loaded: ${flowsCache.length} active flow(s)`);
  } catch (e) {
    console.log("  chat_flows not found — flow engine disabled until /setup is run");
    flowsCache   = [];
    flowsCacheTs = Date.now();
  }
}

function parseJSON(val, fallback) {
  if (!val) return fallback;
  if (typeof val === "object") return val;
  try { return JSON.parse(val); } catch { return fallback; }
}

async function ensureFlowsLoaded() {
  if (!flowsCacheTs || Date.now() - flowsCacheTs > FLOW_CACHE_MS) await loadFlows();
}

function normalizeQ(q) {
  return q.toLowerCase().replace(/[^a-z0-9\s_]/g, " ").replace(/\s+/g, " ").trim();
}

function matchFlow(question) {
  // Smart gates: filtered-bulk and individual queries must go to SQL, not flows.
  // "dropped students", "pending fees", "fee balance of student" → skip flows.
  if (isFilteredBulk(question))  return null;
  if (needsIndividual(question)) return null;

  const normalized = normalizeQ(question);
  for (const flow of flowsCache) {
    for (const trigger of flow.triggers) {
      const escaped = trigger.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const regex   = new RegExp(`(?<![a-z0-9])${escaped}(?![a-z0-9])`, "i");
      if (regex.test(normalized)) return flow;
    }
  }
  return null;
}

async function executeFlow(flow, personCtx = null) {
  pool.execute("UPDATE chat_flows SET hit_count = hit_count + 1 WHERE id = ?", [flow.id]).catch(() => {});

  const nextOptions = flow.options?.length
    ? { type:"children", parentLabel:flow.name, options:flow.options, showBackToMenu:true }
    : rootMenu();

  if (flow.sql) {
    let sql = flow.sql;
    if (personCtx?.name && personCtx?.nameCol) {
      const alreadyFiltered = sql.toLowerCase().includes(personCtx.name.toLowerCase());
      if (!alreadyFiltered) {
        const hasWhere    = /\bwhere\b/i.test(sql);
        const limitMatch  = sql.match(/\s+LIMIT\s+\d+\s*$/i);
        const limitClause = limitMatch ? limitMatch[0] : " LIMIT 200";
        const baseSQL     = limitMatch ? sql.slice(0, sql.length - limitMatch[0].length) : sql.replace(/\s*;?\s*$/, "");
        sql = `${baseSQL} ${hasWhere ? "AND" : "WHERE"} LOWER(\`${personCtx.nameCol}\`) LIKE '%${personCtx.name.toLowerCase()}%'${limitClause}`;
      }
    }
    try {
      console.log(`  FLOW[${flow.name}] SQL ▶`, sql.slice(0, 120));
      const rows = await dbQuery(sql);
      if (!rows.length) return { answer:flow.fallback, tableData:null, nextOptions };
      return { answer:flow.template || `Here is the ${flow.name} information:`, tableData:{ columns:Object.keys(rows[0]), rows }, nextOptions };
    } catch (e) {
      console.warn(`  FLOW[${flow.name}] SQL error:`, e.message.slice(0, 80));
      return { answer:flow.fallback, tableData:null, nextOptions };
    }
  }

  if (flow.hardcoded) return { answer:flow.hardcoded, tableData:null, nextOptions };
  return { answer:flow.fallback, tableData:null, nextOptions };
}

/* ─────────────────────────────────────────────────────────────
   QUESTION CLASSIFICATION HELPERS
───────────────────────────────────────────────────────────── */

/** User is asking about themselves */
function isPersonalQuestion(q) {
  const lo = q.toLowerCase();
  return PERSONAL_KEYWORDS.some(k => lo.includes(k));
}

/** Pure aggregate/listing — never need a name */
function isGeneralQuestion(q) {
  const lo = q.toLowerCase();
  return GENERAL_KEYWORDS.some(k => lo.includes(k));
}

/**
 * needsIndividual(q) → true
 * The question is about ONE specific person's data.
 * Examples: "pending fees", "student record", "marks of", "fee status",
 *           "attendance for", "student details", "joining date"
 *
 * Even if a name IS in the question, this fires — we'll detect the name
 * and use it without asking again.
 *
 * Returns false if:
 * - It's a bulk question ("dropped students", "students with pending fees")
 * - It's a general/aggregate question ("total fees", "all courses")
 */
function needsIndividual(q) {
  const lo = q.toLowerCase();
  // Bulk queries always win over individual
  if (BULK_PATTERNS.some(p => p.test(lo)))    return false;
  if (isGeneralQuestion(q))                    return false;
  if (INDIVIDUAL_PATTERNS.some(p => p.test(lo))) return true;
  // Additional catch-all: "of [name]", "for [name]", possessive patterns
  if (/\b(his|her|the\s+student'?s?|that\s+student|fee\s+of|fees\s+of|balance\s+of|record\s+of|marks\s+of|result\s+of|status\s+of|attendance\s+of|details?\s+of)\b/.test(lo)) return true;
  return false;
}

/**
 * isFilteredBulk(q) → true
 * The question needs a WHERE clause but expects MANY rows back.
 * Examples: "dropped students", "students with pending fees",
 *           "active students", "which students have not paid"
 * → Goes straight to SQL, no name prompt needed.
 */
function isFilteredBulk(q) {
  return BULK_PATTERNS.some(p => p.test(q.toLowerCase()));
}
/* ─────────────────────────────────────────────────────────────
   RAG CHUNK STORE + EMBEDDING CACHE
───────────────────────────────────────────────────────────── */
async function upsertChunk(content, vec, srcTable, srcId, chunkMeta = {}) {
  await pool.execute(
    `INSERT INTO rag_embeddings (content,embedding,source_table,source_id,meta)
     VALUES (?,?,?,?,?)`,
    [content, JSON.stringify(vec), srcTable, String(srcId), JSON.stringify(chunkMeta)]
  );
}

let _cache = null, _cacheTs = 0;

async function warmCache() {
  const rows = await dbQuery(`SELECT content,source_table,source_id,meta,embedding FROM rag_embeddings`);
  _cache = rows.map(r => ({
    content: r.content,
    table:   r.source_table,
    id:      r.source_id,
    meta:    typeof r.meta==="string" ? JSON.parse(r.meta) : (r.meta||{}),
    vec:     JSON.parse(r.embedding),
  }));
  _cacheTs = Date.now();
  console.log(`  Embedding cache: ${_cache.length} chunks`);
}
function bustCache() { _cache = null; _cacheTs = 0; }

async function retrieve(question, topK = 8) {
  if (!_cache || Date.now() - _cacheTs > CACHE_TTL_MS) await warmCache();
  const qVec   = await embed(question);
  const λ      = 0.6;
  // Lower threshold to 0.05 so we don't miss relevant chunks
  const scored = _cache
    .map(c => ({ ...c, rel: cosine(qVec, c.vec) }))
    .filter(c => c.rel > 0.05)
    .sort((a,b) => b.rel - a.rel)
    .slice(0, 60);

  if (!scored.length) return [];

  const selected  = [scored[0]];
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
   ROW → TEXT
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
  if (/how are you/.test(lo))      return "Doing great! How can I assist you?";
  if (/thanks|thank you/.test(lo)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye/.test(lo))      return "Goodbye! Come back anytime.";
  return "Got it! Choose a topic below or type your question.";
}

/* ─────────────────────────────────────────────────────────────
   INTENT ROUTER
   Priority: sql > table_dump > rag
   Key rule: ANY question involving TWO entities (students + course,
   fees + student, etc.) must go to SQL so JOINs are used.
───────────────────────────────────────────────────────────── */
function routeIntent(q) {
  const lo = q.toLowerCase().trim();

  // ── Relationship / cross-table queries → ALWAYS SQL ──────
  // These questions mention two different nouns and need JOINs.
  const relationshipPatterns = [
    /students?\s+(in|enrolled|registered|taking|for)\s+\w/,
    /students?\s+(of|from)\s+\w/,
    /enrolled\s+(in|for|students)/,
    /enrollment/,
    /who\s+(is|are)\s+(enrolled|registered|taking|in)/,
    /which\s+students?\s+(have|are|took|take)/,
    /courses?\s+(taken|enrolled|of|for|by)\s+\w/,
    /courses?\s+(of|for)\s+student/,
    /\w+\s+(and|with)\s+(their|the)\s+(course|subject|fee|batch|mark|grade|result)/,
    /student.*course|course.*student/,
    /fee.*student|student.*fee/,
    /batch.*student|student.*batch/,
    /mark.*student|student.*mark/,
    /grade.*student|student.*grade/,
    /attendance.*student|student.*attendance/,
    /result.*student|student.*result/,
    /teacher.*course|course.*teacher/,
    /schedule.*course|course.*schedule/,
  ];
  if (relationshipPatterns.some(p => p.test(lo))) return "sql";

  // ── Aggregate/analytical keywords → SQL ──────────────────
  const sqlAggregates = [
    "total","sum","count","how many","average","avg","mean",
    "maximum","minimum","highest","lowest","largest","smallest",
    "most","least","top","bottom","cheapest","most expensive",
    "percentage","ratio","breakdown","distribution",
    "per month","per year","by month","by year","by date","by week",
    "grouped","group by","rank","order by","sort by",
  ];
  if (sqlAggregates.some(k => lo.includes(k))) return "sql";

  // ── Filter/search keywords → SQL ─────────────────────────
  const sqlFilters = [
    "between","greater than","less than","more than","fewer than",
    "find all students","find all courses","all students who",
    "students with","students whose","courses with","courses that",
    "who paid","who has","who have","who enrolled","who registered",
    "which batch","which teacher","which course","which subject",
    "find student","search student","lookup student",
  ];
  if (sqlFilters.some(k => lo.includes(k))) return "sql";

  // ── Explicit "show all X" (single table) → table_dump ────
  const dumpKws = [
    "show all","list all","display all","all records","all rows","all entries",
    "show me all","give me all","fetch all","get all","show table","view table",
    "see all","show data","show everything",
  ];
  if (dumpKws.some(k => lo.includes(k))) return "table_dump";

  // ── Simple listing of a single entity → table_dump ───────
  const listKws = [
    "available courses","available subjects","available batches",
    "list of courses","list of subjects","what courses","which courses",
    "what subjects","which subjects","courses available","subjects available",
    "all teachers","all staff","all batches",
  ];
  if (listKws.some(k => lo.includes(k))) return "table_dump";

  // ── Everything else → RAG ─────────────────────────────────
  return "rag";
}

/* ─────────────────────────────────────────────────────────────
   SQL ENGINE  (AI writes SELECT, self-corrects on error)
───────────────────────────────────────────────────────────── */
const SQL_SYS = () => `You are an expert MySQL 8 query writer. You always write the most precise query for the question.

DATABASE SCHEMA:
${schemaText(3500)}

RELATIONSHIP RULES (very important):
- When a question involves TWO entities (e.g. "students in a course", "fees for a student", "courses a student is taking"), you MUST write a JOIN query — do NOT query only one table.
- Look at the FK (→tableName) annotations in the schema to find join columns.
- Example: "students enrolled in Math" → JOIN students/enrollments with courses on the course_id/name column.
- Example: "which courses does John take" → JOIN enrollments + students + courses.
- Always SELECT the human-readable columns (names, titles) not just IDs.

STRICT RULES:
1. Output ONLY a single valid MySQL SELECT statement — nothing else.
2. Backtick ALL table names and column names.
3. Use LOWER(\`col\`) LIKE '%val%' for case-insensitive text search.
4. Always add LIMIT 200 unless question specifies an exact number.
5. For COUNT/SUM/AVG queries with no GROUP BY, return a single aliased column.
6. Never use INSERT, UPDATE, DELETE, DROP, TRUNCATE, EXEC, or subqueries that modify data.
7. If the question cannot be answered from this schema, output exactly: CANNOT_SQL
8. Prefer readable column aliases: \`student_name\`, \`course_name\`, etc.`;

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
    { maxTokens:350, temp:0.0 }
  );
  return raw.replace(/```sql|```/gi,"").trim();
}

async function runSQL(question, personCtx = null) {
  let sql = await genSQL(question, personCtx);
  if (!sql || sql === "CANNOT_SQL" || !sql.trim()) return null;
  if (!/^SELECT\b/i.test(sql.trim())) {
    console.warn("  SQL blocked (non-SELECT):", sql.slice(0,80));
    return null;
  }
  try {
    console.log("  SQL ▶", sql.slice(0,120));
    const rows = await dbQuery(sql);
    if (!rows.length) return { sql, rows:[], columns:[] };
    return { sql, rows, columns: Object.keys(rows[0]) };
  } catch (e1) {
    console.warn("  SQL error:", e1.message.slice(0,80));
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
   RAW TABLE FETCH  (table_dump intent)
───────────────────────────────────────────────────────────── */

/**
 * Detect a SINGLE target table from a simple "show all X" question.
 * Returns null if the question mentions multiple table-related words
 * (those should go to SQL/JOIN, not a raw dump).
 */
function detectTableName(question) {
  const lo    = question.toLowerCase().replace(/[^a-z0-9\s_]/g,"");
  const words = lo.split(/\s+/);

  // Count how many table names appear in the question
  const matches = [];
  for (const key of Object.keys(tableInfo)) {
    const singular = key.endsWith("s") ? key.slice(0,-1) : key;
    if (words.includes(key) || words.includes(singular)) matches.push(key);
    // partial match for compound names (e.g. "enrollment" matches "enrollments")
    else if (words.some(w => w.length > 3 && (key.includes(w) || w.includes(key.replace(/s$/,""))))) matches.push(key);
  }

  // If multiple different tables are mentioned → this is a JOIN question, don't dump
  if (matches.length > 1) return null;
  if (matches.length === 1) return matches[0];

  return null;
}

async function rawFetch(tableKey, filterCol = null, filterVal = null) {
  const t = tableInfo[tableKey];
  if (!t) return null;
  const cols    = t.columns.filter(c => !SKIP_COLS.has(c.name.toLowerCase())).map(c=>c.name);
  if (!cols.length) return null;
  const colList = cols.map(c=>`\`${c}\``).join(",");
  let sql       = `SELECT ${colList} FROM \`${t.realName}\``;
  const params  = [];
  if (filterCol && filterVal) {
    sql += ` WHERE LOWER(\`${filterCol}\`) LIKE ?`;
    params.push(`%${filterVal.toLowerCase()}%`);
  }
  sql += " LIMIT 200";
  const rows = await dbQuery(sql, params);
  return { columns: cols, rows };
}

/* ─────────────────────────────────────────────────────────────
   PERSON CONTEXT  (optional — only for personal questions)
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
  const names = await distinctNames(tableKey, nameCol);
  const lo    = input.toLowerCase().trim();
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
  if (!tree.length) return rootMenu();
  const m = matchMenu(question);

  if (m.level==="child")  sessionMap.set(sessionId, { depth:"child", ti:m.ti, ci:m.ci });
  else if (m.level==="topic") sessionMap.set(sessionId, { depth:"topic", ti:m.ti, ci:null });
  else sessionMap.set(sessionId, { depth:"root", ti:null, ci:null });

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
  return rootMenu();
}

function rootMenu() {
  return {
    type:"menu",
    options:(meta.menuTree||[]).map(t=>({label:t.label,query:t.query})),
    showBackToMenu:false,
  };
}

/**
 * After identifying a student, show them relevant follow-up options.
 */
// function studentMenu(name) {
//   return {
//     type:    "children",
//     parentLabel: name,
//     options: [
//       { label:"Fee Status",    query:`show fee status for ${name}` },
//       { label:"Attendance",    query:`attendance of ${name}` },
//       { label:"Course Details",query:`which course is ${name} enrolled in` },
//       { label:"Full Record",   query:`show all records for ${name}` },
//       { label:"Main Menu",     query:"main menu" },
//     ],
//     showBackToMenu: true,
//   };
// }
function studentMenu(name) {
  return {
    type:        "children",
    parentLabel: name,
    options: [
      { label: "Fee Status",     query: `fee status of ${name}` },
      { label: "Amount Due",     query: `how much amount is due for ${name}` },
      { label: "Payment History",query: `payment history of ${name}` },
      { label: "Course & Batch", query: `which course and batch is ${name} in` },
      { label: "Contact Info",   query: `email and phone of ${name}` },
      { label: "Full Profile",   query: `show all details of ${name}` },
      { label: "Main Menu",      query: "main menu" },
    ],
    showBackToMenu: true,
  };
}

/* ─────────────────────────────────────────────────────────────
   MENU TREE BUILDER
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
  "children": [{"label":"Sub-item label","query":"Specific sub-question"}]
}
Rules:
- Use REAL table names and column names from the schema in the queries.
- Children should be specific items/values from the sample data. Max 4 children.
- If no meaningful children, set children to [].

JSON array:`,
    { maxTokens:1000, temp:0.2 }
  );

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
  return Object.keys(tableInfo).slice(0,5).map(t => ({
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
   POST /setup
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

    await pool.execute(`
      CREATE TABLE IF NOT EXISTS chat_flows (
        id               INT AUTO_INCREMENT PRIMARY KEY,
        flow_name        VARCHAR(100)  NOT NULL,
        triggers         TEXT          NOT NULL        COMMENT 'comma-separated trigger keywords',
        answer_template  VARCHAR(500)                  COMMENT 'shown above table when sql returns rows',
        answer_sql       TEXT                          COMMENT 'SELECT query for live data',
        hardcoded_answer TEXT                          COMMENT 'fixed text answer when no sql needed',
        fallback_answer  VARCHAR(300)                  COMMENT 'shown when sql returns 0 rows or fails',
        next_options     JSON                          COMMENT '[{"label":"...","query":"..."}]',
        priority         INT           DEFAULT 0       COMMENT 'higher = matched first',
        is_active        TINYINT       DEFAULT 1       COMMENT '1=active 0=disabled',
        hit_count        INT           DEFAULT 0       COMMENT 'auto-incremented on every trigger',
        created_at       TIMESTAMP     DEFAULT CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    await loadFlows();
    res.json({ ok:true, message:"All tables ready — rag_embeddings, rag_metadata, chat_flows." });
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

    await loadSchema();

    let targets = Object.keys(tableInfo);
    if (only?.length) targets = targets.filter(k => only.map(t=>t.toLowerCase()).includes(k));
    if (!targets.length) return res.status(400).json({ error:"No matching tables found." });

    let total = 0, preview = "";

    for (const key of targets) {
      const t = tableInfo[key];
      try {
        const rows  = await dbQuery(`SELECT * FROM \`${t.realName}\` LIMIT 5000`);
        console.log(`  [${t.realName}] ${rows.length} rows`);
        const pkCol = t.columns.find(c=>c.pk)?.name || t.columns[0]?.name;

        for (const row of rows) {
          const text = rowToText(t.realName, row, t.columns);
          if (text.length < 10) continue;
          const vec  = await embed(text);
          const mObj = {};
          for (const col of t.columns)
            if (!SKIP_COLS.has(col.name.toLowerCase()) && row[col.name]!=null)
              mObj[col.name] = row[col.name];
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
      sourceName:  only?.length ? only.join(", ") : "all tables",
      ingestedAt:  new Date().toISOString(),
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
    const pkCol   = t.columns.find(c=>c.pk)?.name || t.columns[0]?.name;
    const [rows]  = await pool.execute(`SELECT * FROM \`${t.realName}\` WHERE \`${pkCol}\`=? LIMIT 1`,[id]);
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
   ★ FLOW MANAGEMENT ENDPOINTS
───────────────────────────────────────────────────────────── */
app.get("/flows/reload", async (req, res) => {
  try {
    await loadFlows();
    res.json({ ok:true, count:flowsCache.length, message:`${flowsCache.length} flows loaded.` });
  } catch (e) { res.status(500).json({ error:e.message }); }
});

app.get("/flows", async (req, res) => {
  try {
    const rows = await dbQuery(
      `SELECT id, flow_name, triggers, priority, is_active, hit_count, created_at
       FROM chat_flows ORDER BY priority DESC`
    );
    res.json({ flows: rows, cached: flowsCache.length });
  } catch (e) { res.status(500).json({ error:e.message }); }
});

app.patch("/flows/:id/toggle", async (req, res) => {
  const { id } = req.params;
  try {
    await pool.execute("UPDATE chat_flows SET is_active = IF(is_active=1,0,1) WHERE id=?", [id]);
    await loadFlows();
    res.json({ ok:true, message:`Flow ${id} toggled. Cache refreshed.` });
  } catch (e) { res.status(500).json({ error:e.message }); }
});

app.post("/flows/reset-hits", async (req, res) => {
  try {
    await pool.execute("UPDATE chat_flows SET hit_count = 0");
    res.json({ ok:true, message:"All hit counts reset." });
  } catch (e) { res.status(500).json({ error:e.message }); }
});

/* ─────────────────────────────────────────────────────────────
   POST /chat  — v5.4 Pipeline
   
   Step-by-step decision every message goes through:

   1.  Small talk             → instant polite reply
   2.  Data guard             → no embeddings → tell user to ingest
   3.  Person reset           → "change person / reset" → clear ctx
   4.  Pending session        → user was asked "which student?" last turn
                                → capture their answer, re-run original Q
   5.  needsIndividual()      → question is about one person's data
       a) Name found IN question → set ctx, run query
       b) ctx already set       → run query directly
       c) No name, no ctx       → ask "Which student?" → store pending Q
   6.  isFilteredBulk()       → "dropped students", "pending payers"
                                → straight to SQL with WHERE, no name needed
   7.  Name-only input        → short text that exactly matches a student name
                                → set ctx, show their full record
   8.  Flow engine            → matches chat_flows triggers
                                (bulk/individual queries are gated out above)
   9.  Table dump             → "show all X" single table
   10. SQL engine             → analytical, relational, filtered queries
   11. RAG engine             → semantic search → LLM grounded answer
   12. Honest fallback        → nothing worked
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
        answer:        smallTalkReply(q),
        nextOptions:   rootMenu(),
        personContext: getCtx(sessionId) ? { name:getCtx(sessionId).name } : null,
      });
    }

    /* ── 2. DATA GUARD ──────────────────────────────────────── */
    const [[{cnt}]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    if (!cnt) return res.json({
      answer: "No data has been ingested yet. Please call POST /ingest first.",
      nextOptions: null,
    });

    /* ── 3. PERSON RESET ────────────────────────────────────── */
    if (wantsReset(q)) {
      clearCtx(sessionId);
      sessionMap.delete(sessionId);
      sessionMap.delete(sessionId + ":pending");
      return res.json({
        answer:        "Done! Context cleared. What would you like to know?",
        nextOptions:   rootMenu(),
        personContext: null,
      });
    }

    let ctx = getCtx(sessionId);

    /* ── 4. PENDING SESSION — user was asked "which student?" last turn ── */
    const pending = sessionMap.get(sessionId + ":pending");
    if (pending) {
      sessionMap.delete(sessionId + ":pending");
      const pTables = personTables();
      if (pTables.length) {
        const tk      = pTables[0];
        const nc      = findNameCol(tk);
        const matched = await matchName(tk, nc, q);

        if (matched) {
          setCtx(sessionId, { tableKey:tk, nameCol:nc, name:matched });
          ctx = getCtx(sessionId);
          console.log(`  ✅ Pending resolved: "${matched}" for Q="${pending.originalQ}"`);

          // Re-execute the original question with the name now known
          const result = await runSQL(pending.originalQ, ctx);

          if (result && result.rows.length > 0) {
            const single = result.rows.length === 1 && result.columns.length === 1;
            if (single) {
              const val  = Object.values(result.rows[0])[0];
              const col  = result.columns[0].replace(/_/g," ");
              const ans  = await llm(
                "Answer in one plain sentence with the exact value. No markdown.",
                `User asked: "${pending.originalQ}" for "${matched}". DB: ${col} = ${val}. Answer:`,
                { maxTokens:120, temp:0.1 }
              );
              return res.json({ answer:ans, nextOptions:studentMenu(matched), personContext:{name:matched,table:tk}, meta:{engine:"sql_pending"} });
            }
            return res.json({
              answer: `Here are the results for "${matched}":`,
              tableData:     { columns:result.columns, rows:result.rows.slice(0,150) },
              nextOptions:   studentMenu(matched),
              personContext: { name:matched, table:tk },
              meta: { engine:"sql_pending", sql:result.sql },
            });
          }

          // SQL returned nothing — try RAG focused on this person
          const chunks   = await retrieve(`${matched} ${pending.originalQ}`, 10);
          const reranked = [
            ...chunks.filter(c => c.content.toLowerCase().includes(matched.toLowerCase())),
            ...chunks.filter(c => !c.content.toLowerCase().includes(matched.toLowerCase())),
          ].slice(0,10);

          if (reranked.length) {
            const ctxBlk = reranked.map(c=>`[${c.table}]:\n${c.content}`).join("\n\n");
            const ans = await llm(
              `You are a helpful DB assistant. Focus strictly on data about "${matched}". Answer using only the Data Context below. No markdown. If the specific answer isn't there, say so clearly.`,
              `Data Context:\n${ctxBlk}\n\nQuestion: ${pending.originalQ}\n\nAnswer:`,
              { maxTokens:500, temp:0.15 }
            );
            return res.json({ answer:ans, nextOptions:studentMenu(matched), personContext:{name:matched,table:tk}, meta:{engine:"rag_pending"} });
          }
          return res.json({
            answer:        `No records found for "${matched}" for that query.`,
            nextOptions:   studentMenu(matched),
            personContext: { name:matched, table:tk },
          });
        }

        // Name not recognised — ask again, keep the pending question alive
        const names2 = await distinctNames(tk, nc);
        sessionMap.set(sessionId + ":pending", pending); // restore so next try still works
        return res.json({
          answer:      `I couldn't find a student named "${q}". Please pick from the list or type the exact name.`,
          askForPerson:{ table:tk, nameCol:nc, names:names2.slice(0,20) },
          nextOptions: null,
        });
      }
    }

    /* ── 5. NEEDS-INDIVIDUAL — question is about ONE person's data ── */
    if (needsIndividual(q)) {
      const pTables = personTables();
      if (pTables.length) {
        const tk = pTables[0];
        const nc = findNameCol(tk);

        // 5a. Name is already IN the question?
        const matchedInQ = await matchName(tk, nc, q);
        if (matchedInQ) {
          setCtx(sessionId, { tableKey:tk, nameCol:nc, name:matchedInQ });
          ctx = getCtx(sessionId);
          console.log(`  5a. Name in question: "${matchedInQ}"`);
          // fall through to SQL/RAG with ctx now set
        } else if (ctx) {
          // 5b. No name in question but we already know the person from earlier
          console.log(`  5b. Using existing ctx: "${ctx.name}"`);
          // fall through to SQL/RAG with existing ctx
        } else {
          // 5c. No name anywhere — ask who, save original question
          const names = await distinctNames(tk, nc);
          sessionMap.set(sessionId + ":pending", { originalQ: q });
          return res.json({
            answer:        `To answer that, I need to know which student you're asking about. Please select or type a name:`,
            askForPerson:  { table:tk, nameCol:nc, names:names.slice(0,20) },
            nextOptions:   null,
            personContext: null,
          });
        }
      }
    }

    /* ── 6. FILTERED-BULK — multiple rows, no name needed ───── */
    // "dropped students", "students with pending fees", "active students"
    // ctx is intentionally NOT injected for these — we want all matching rows.

    /* ── 7. NAME-ONLY INPUT — user typed just a name ────────── */
    if (!ctx && !isFilteredBulk(q) && !isGeneralQuestion(q)) {
      const pTables = personTables();
      if (pTables.length) {
        const tk      = pTables[0];
        const nc      = findNameCol(tk);
        const matched = await matchName(tk, nc, q);
        // Only treat as name selection if it's short and matches exactly
        if (matched && q.trim().split(/\s+/).length <= 4 &&
            q.toLowerCase().trim() === matched.toLowerCase().trim()) {
          setCtx(sessionId, { tableKey:tk, nameCol:nc, name:matched });
          ctx = getCtx(sessionId);
          const td = await rawFetch(tk, nc, matched);
          return res.json({
            answer:        `Got it! Here are the records for "${matched}". You can now ask about their fees, attendance, results, or anything else.`,
            tableData:     td,
            nextOptions:   studentMenu(matched),
            personContext: { name:matched, table:tk },
          });
        }
      }
    }

    /* ── 8. ★ FLOW ENGINE ───────────────────────────────────── */
    await ensureFlowsLoaded();
    const matchedFlow = matchFlow(q);   // already gated inside matchFlow()
    if (matchedFlow) {
      console.log(`  FLOW: "${matchedFlow.name}" (id=${matchedFlow.id})`);
      // Only inject person ctx for personal questions in a flow
      const flowCtx    = ctx ? ctx : null;
      const flowResult = await executeFlow(matchedFlow, flowCtx);
      return res.json({
        answer:        flowResult.answer,
        tableData:     flowResult.tableData   || null,
        nextOptions:   flowResult.nextOptions || rootMenu(),
        personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
        meta: { engine:"flow", flow:matchedFlow.name },
      });
    }

    /* ── 9. TABLE DUMP ──────────────────────────────────────── */
    const intent = routeIntent(q);

    if (intent === "table_dump") {
      const detectedKey = detectTableName(q);
      if (detectedKey) {
        // Only filter by name for individual queries where ctx is set
        let filterCol = null, filterVal = null;
        if (ctx && needsIndividual(q)) {
          const t   = tableInfo[detectedKey];
          filterCol = t?.columns.find(c => NAME_COLS.has(c.name.toLowerCase()))?.name || null;
          filterVal = ctx.name;
        }
        const td = await rawFetch(detectedKey, filterCol, filterVal);
        if (td?.rows?.length) {
          const note = filterVal ? ` for "${filterVal}"` : "";
          return res.json({
            answer:        `Here is the "${tableInfo[detectedKey].realName}" data${note} — ${td.rows.length} record(s).`,
            tableData:     td,
            nextOptions:   nextMenuOptions(q, sessionId),
            personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
          });
        }
        return res.json({
          answer:        `The "${tableInfo[detectedKey].realName}" table currently has no records.`,
          tableData:     null,
          nextOptions:   nextMenuOptions(q, sessionId),
          personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
        });
      }
    }

    /* ── 10. SQL ENGINE ─────────────────────────────────────── */
    if (intent === "sql" || intent === "table_dump") {
      // For bulk-filtered queries ("dropped students") do NOT inject person ctx
      const sqlCtx = (ctx && !isFilteredBulk(q)) ? ctx : null;
      const result = await runSQL(q, sqlCtx);

      if (result && result.rows.length > 0) {
        const single = result.rows.length === 1 && result.columns.length === 1;
        if (single) {
          const val  = Object.values(result.rows[0])[0];
          const col  = result.columns[0].replace(/_/g," ");
          const answer = await llm(
            "Answer in one plain sentence with the exact value. No markdown.",
            `User asked: "${q}". DB returned: ${col} = ${val}. Answer:`,
            { maxTokens:120, temp:0.1 }
          );
          return res.json({
            answer,
            nextOptions:   nextMenuOptions(q, sessionId),
            personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
            meta: { engine:"sql", sql:result.sql },
          });
        }
        return res.json({
          answer:        `Found ${result.rows.length} record(s).`,
          tableData:     { columns:result.columns, rows:result.rows.slice(0,150) },
          nextOptions:   nextMenuOptions(q, sessionId),
          personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
          meta: { engine:"sql", sql:result.sql, rows:result.rows.length },
        });
      }

      if (result && result.rows.length === 0) {
        const who = ctx ? ` for "${ctx.name}"` : "";
        return res.json({
          answer:        `No records found${who} matching that query.`,
          nextOptions:   nextMenuOptions(q, sessionId),
          personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
          meta: { engine:"sql_empty", sql:result.sql },
        });
      }
      // result === null → SQL generation failed → fall through to RAG
    }

    /* ── 11. RAG ENGINE ─────────────────────────────────────── */
    const searchQuery = ctx ? `${ctx.name} ${q}` : q;
    const chunks      = await retrieve(searchQuery, 10);
    const topScore    = chunks[0]?.rel || 0;

    const reranked = ctx
      ? [
          ...chunks.filter(c =>  c.content.toLowerCase().includes(ctx.name.toLowerCase())),
          ...chunks.filter(c => !c.content.toLowerCase().includes(ctx.name.toLowerCase())),
        ].slice(0,10)
      : chunks;

    /* ── 12. HONEST FALLBACK ────────────────────────────────── */
    if (!reranked.length) {
      return res.json({
        answer:        "I could not find relevant information for that question. Please try rephrasing or pick a topic from the menu.",
        nextOptions:   rootMenu(),
        personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
        meta: { engine:"fallback" },
      });
    }

    const ctxBlock = reranked
      .map(c => `[${c.table} | ${(c.rel*100).toFixed(0)}% match]:\n${c.content}`)
      .join("\n\n");

    const histBlock = history.slice(-4)
      .map(m => (m.role==="user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const personNote = ctx
      ? `\nIMPORTANT: The user is asking about "${ctx.name}". Use ONLY data that belongs to this person.\n`
      : "";

    const SYSTEM = `You are an accurate, helpful database assistant for a coaching center.

DATABASE SCHEMA:
${schemaText(2000)}
${personNote}
ANSWER RULES:
1. Answer ONLY using the Data Context provided. Never invent or assume data.
2. Quote actual values, names, numbers from the context.
3. If a filter was in the question (e.g. "pending", "dropped", "active") — only mention rows matching that filter.
4. If the answer is not in the context, say: "I don't have that specific information in the current data."
5. No markdown. Plain sentences or a simple numbered list.
6. Include currency/units where visible.
7. For listing items — list them. Don't say "see the table".
${contactStr(meta.contact) ? `8. For contact questions: ${contactStr(meta.contact)}` : ""}`;

    const USER = `${histBlock ? "Recent conversation:\n" + histBlock + "\n\n" : ""}Data Context:\n${ctxBlock}\n\nQuestion: ${q}\n\nAnswer:`;

    const answer   = await llm(SYSTEM, USER, { maxTokens:700, temp:0.15 });
    const nextOpts = nextMenuOptions(q, sessionId);

    return res.json({
      answer,
      nextOptions:   nextOpts,
      personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
      meta: { engine:"rag", topScore:+topScore.toFixed(3), chunks:reranked.length },
    });

  } catch (e) {
    console.error("Chat error:", e);
    res.status(500).json({ error: "Chat failed: " + e.message });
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
      sourceName:     meta.sourceName || null,
      totalChunks:    cnt,
      ingestedAt:     meta.ingestedAt || null,
      welcomeMessage: meta.welcome    || "Hello! How can I help you?",
      menuTree:       meta.menuTree   || [],
      activeFlows:    flowsCache.length,
      tables: Object.keys(tableInfo).map(k => ({
        name:    tableInfo[k].realName,
        rows:    tableInfo[k].rowCount,
        columns: tableInfo[k].columns.map(c=>c.name),
      })),
    });
  } catch {
    res.json({ ready:false, totalChunks:0,
      welcomeMessage:"Hello! I am your AI assistant.", menuTree:[], activeFlows:0 });
  }
});

app.get("/stats", async (req,res) => {
  try {
    const rows = await dbQuery(
      `SELECT source_table, COUNT(*) AS chunks FROM rag_embeddings GROUP BY source_table ORDER BY source_table`
    );
    res.json({ tables:rows, ingestedAt:meta.ingestedAt, totalChunks:meta.totalChunks, activeFlows:flowsCache.length });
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
  try { await loadFlows();  } catch (e) { console.log("  Flow load skipped:", e.message); }

  setInterval(() => {
    loadFlows().catch(e => console.warn("  Flow refresh failed:", e.message));
  }, FLOW_CACHE_MS);

  app.listen(PORT, () => {
    console.log(`\n🚀  http://localhost:${PORT}`);
    console.log("────────────────────────────────────────────────────");
    console.log("  POST   /setup              — create all tables (once)");
    console.log("  POST   /ingest             — embed data + build menu");
    console.log("  POST   /insert             — upsert single row");
    console.log("  DELETE /embedding          — remove one embedding");
    console.log("  DELETE /embeddings/all     — wipe all embeddings");
    console.log("  GET    /search?q=...       — test vector retrieval");
    console.log("  GET    /schema             — view AI schema context");
    console.log("  POST   /chat               — main chat endpoint");
    console.log("  GET    /status             — widget status");
    console.log("  GET    /stats              — per-table chunk counts");
    console.log("  GET    /flows              — list all flows");
    console.log("  GET    /flows/reload       — force refresh flow cache");
    console.log("  PATCH  /flows/:id/toggle   — enable/disable a flow");
    console.log("  POST   /flows/reset-hits   — reset all hit counts");
    console.log("────────────────────────────────────────────────────");
    console.log(`  Model       : ${GROQ_MODEL}`);
    console.log(`  DB          : ${process.env.MYSQL_DATABASE}@${process.env.MYSQL_HOST||"localhost"}`);
    console.log(`  Active flows: ${flowsCache.length}\n`);
  });
}

start();