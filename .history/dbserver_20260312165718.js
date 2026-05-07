/**
 * ╔══════════════════════════════════════════════════════════════════════╗
 * ║  MySQL RAG Server v7.0 — Name-First + Universal Query Engine        ║
 * ╠══════════════════════════════════════════════════════════════════════╣
 * ║  IMPROVEMENTS v7.0:                                                  ║
 * ║  • ASK NAME FIRST — any individual query immediately prompts for     ║
 * ║    student/person name before doing anything else                    ║
 * ║  • UNIVERSAL CLASSIFIER — covers 200+ query patterns across all     ║
 * ║    categories: fees, marks, attendance, courses, batches, etc.       ║
 * ║  • ONE_OR_ALL — ambiguous queries ask "specific student or all?"     ║
 * ║  • ID MASKING — IDs never shown; resolved to names automatically    ║
 * ║  • SMART ENTITY DETECTION — detects which name column to ask for    ║
 * ║    (student, teacher, staff, etc.) based on question context         ║
 * ║  • ZERO FALSE POSITIVES — bulk/general queries never trigger        ║
 * ║    the name prompt                                                    ║
 * ║  • SELF-HEALING SQL — 2-attempt retry with error feedback           ║
 * ║  • RAG FALLBACK — always tries semantic search before giving up     ║
 * ╚══════════════════════════════════════════════════════════════════════╝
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

/* ═══════════════════════════════════════════════════════════════
   CONSTANTS & SKIP LISTS
═══════════════════════════════════════════════════════════════ */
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

// ID patterns — hidden from all client responses
const ID_COL_PATTERNS = [/^id$/i, /_id$/i, /^id_/i];
function isIdCol(name) { return ID_COL_PATTERNS.some(p => p.test(name)); }

const NUM_TYPES  = new Set(["int","bigint","smallint","tinyint","mediumint","float","double","decimal","numeric","real"]);
const DATE_TYPES = new Set(["date","datetime","timestamp","year","time"]);
const TEXT_TYPES = new Set(["varchar","text","char","longtext","mediumtext","tinytext","enum","set"]);

// All possible "name" columns for person detection
const NAME_COLS = new Set([
  "name","full_name","fullname","student_name","teacher_name","staff_name",
  "customer_name","client_name","party_name","person_name","employee_name",
  "member_name","vendor_name","supplier_name","contact_name","username",
  "party","person","client","employee","applicant_name","candidate_name",
]);

/* ═══════════════════════════════════════════════════════════════
   ★★★  MASTER QUERY CLASSIFIER  ★★★
   
   Three tiers:
   1. BULK   — returns many rows, no name needed → straight SQL
   2. INDIVIDUAL — about ONE person → ask name FIRST, then SQL/RAG
   3. GENERAL — aggregate/listing → straight SQL/RAG, no name needed
   4. AMBIGUOUS — could be one or all → ask "specific or all?"
═══════════════════════════════════════════════════════════════ */

// ── BULK: group queries, filtered-aggregate, multi-student lists ──────────
const BULK_PATTERNS = [
  // Student status groups
  /\b(all|list|show|get|find|fetch)\b.*(students?|members?|pupils?)\b/i,
  /\b(dropped|inactive|active|completed|enrolled|registered|pending|defaulter)\b.*(students?|members?)\b/i,
  /\b(students?|members?)\b.*(dropped|inactive|active|completed|enrolled|pending)\b/i,
  /\bstudents?\s+(who|that|with|having|in|by)\b/i,
  /\bwhich\s+students?\s+(have|has|are|paid|owe|completed|dropped|enrolled|not)\b/i,
  /\bunpaid\s+students?\b/i,  /\bfee\s+defaulters?\b/i,  /\bdefaulters?\b/i,
  /\boverdue\s+(fee|payment)\b/i,  /\bpending\s+payment\b/i,
  /\bstudents?\s+enrolled\s+in\b/i,
  /\bstudents?\s+in\s+(batch|course|subject|class|section)\b/i,
  /\bstudents?\s+by\s+(batch|course|status|year|date)\b/i,
  /\ball\s+students?\s+(who|that|with|having|in)\b/i,
  /\blist\s+(of\s+)?(dropped|inactive|active|completed|enrolled)\b/i,
  // Fee group queries
  /\bstudents?\s+with\s+(pending|due|unpaid|overdue)\s+(fee|payment|balance)\b/i,
  /\bstudents?\s+who\s+(haven.t|have\s+not|didn.t|did\s+not)\s+paid\b/i,
  /\bstudents?\s+who\s+(have\s+)?paid\b/i,
  // Ranking / top-N
  /\btop\s+\d+\s+(students?|fee|payers?)\b/i,
  /\bhighest\s+(fee|balance|dues?|marks?|score)\b/i,
  /\blowest\s+(fee|balance|dues?|marks?|score)\b/i,
  // Aggregate
  /\b(total|sum|count|average|avg|how\s+many)\b.*(students?|courses?|fees?|records?)\b/i,
  /\bhow\s+many\s+(students?|courses?|teachers?|batches?)\b/i,
  /\btotal\s+(students?|courses?|fees?|revenue|income|collection)\b/i,
  /\bfee\s+(collection|revenue|income|summary|report)\b/i,
  /\bmonthly\s+(fee|collection|report|summary)\b/i,
  /\b(batch|course|subject)\s+wise\b/i,
];

// ── GENERAL: pure listing queries, no person context needed ──────────────
const GENERAL_KEYWORDS = [
  "all courses","all subjects","all batches","all teachers","all staff",
  "all schedules","all timetables","available courses","available subjects",
  "available batches","list of courses","list of subjects","list of batches",
  "what courses","which courses","what subjects","which subjects",
  "fee structure","course list","subject list","batch list",
  "list all courses","list all subjects","show all courses","show all subjects",
  "show all batches","display all","list all","show all","timetable",
  "schedule","syllabus","curriculum","admission process","how to enroll",
  "what is the fee","fee details","course details","course information",
  "about the course","course duration","course timing","batch timing",
  "contact details","contact information","address","location","timings",
  "working hours","office hours","holidays","important dates",
];

// ── INDIVIDUAL: clearly about ONE specific person ─────────────────────────
// Covers fees, marks, attendance, profile, batch, course, payment, contact
const INDIVIDUAL_PATTERNS = [
  // ── Fee / Payment ──
  /\bpending\s+fee/i,        /\bdue\s+fee/i,            /\bfee\s+due\b/i,
  /\bunpaid\s+fee/i,         /\bfee\s+balance\b/i,      /\bfee\s+status\b/i,
  /\bpayment\s+status\b/i,   /\bamount\s+due\b/i,       /\bremaining\s+fee\b/i,
  /\bfees?\s+of\b/i,         /\bfees?\s+for\b/i,        /\bfee\s+detail/i,
  /\bcheck\s+fee\b/i,        /\bview\s+fee\b/i,         /\bshow\s+fee\b/i,
  /\bfee\s+paid\b/i,         /\bpaid\s+fee\b/i,         /\bfee\s+receipt\b/i,
  /\bamount\s+paid\b/i,      /\bdue\s+amount\b/i,       /\bbalance\s+due\b/i,
  /\bpayment\s+of\b/i,       /\bpayment\s+for\b/i,      /\bpayment\s+history\b/i,
  /\bbalance\s+of\b/i,       /\bbalance\s+for\b/i,      /\bremaining\s+balance\b/i,
  /\bfee\s+clearance\b/i,    /\bfee\s+pending\b/i,      /\bfee\s+paid\b/i,
  /\bhow\s+much.*fee\b/i,    /\bhow\s+much.*owe\b/i,    /\bhow\s+much.*due\b/i,
  /\bhow\s+much.*paid\b/i,   /\bhow\s+much.*balance\b/i,/\bhow\s+much.*pending\b/i,
  /\bcheck\s+balance\b/i,    /\bcheck\s+payment\b/i,    /\bcheck\s+dues?\b/i,
  /\btotal\s+fees?\s+(of|for|paid|due)\b/i,
  // ── Marks / Results / Grades ──
  /\bmarks?\s+of\b/i,        /\bresult\s+of\b/i,        /\bgrade\s+of\b/i,
  /\bscore\s+of\b/i,         /\bmarks?\s+for\b/i,       /\bresult\s+for\b/i,
  /\bgrade\s+for\b/i,        /\bscore\s+for\b/i,        /\bperformance\s+of\b/i,
  /\breport\s+card\b/i,      /\btest\s+score\b/i,       /\bexam\s+result\b/i,
  /\bexam\s+marks?\b/i,      /\btest\s+marks?\b/i,      /\bsubject\s+marks?\b/i,
  /\bmarks?\s+in\b/i,        /\bgrade\s+in\b/i,         /\bscore\s+in\b/i,
  /\bhow\s+much.*scored\b/i, /\bhow\s+much.*marks?\b/i,
  /\bpass(ed)?\b.*\bfail(ed)?\b/i,
  // ── Attendance ──
  /\battendance\s+of\b/i,    /\battendance\s+for\b/i,   /\battendance\s+status\b/i,
  /\battendance\s+record\b/i,/\battendance\s+detail/i,  /\bshow\s+attendance\b/i,
  /\bcheck\s+attendance\b/i, /\bview\s+attendance\b/i,  /\bpresent\s+days?\b/i,
  /\babsent\s+days?\b/i,     /\bhow\s+many\s+days.*present\b/i,
  /\battendance\s+percentage\b/i,
  // ── Student Profile / Record ──
  /\bstudent\s+record\b/i,   /\bstudent\s+detail/i,     /\bstudent\s+profile\b/i,
  /\bstudent\s+info/i,       /\bstudent\s+data\b/i,     /\bstudent\s+status\b/i,
  /\bstudent\s+admission\b/i,/\bstudent\s+enrollment\b/i,
  /\brecord\s+of\b/i,        /\brecords?\s+for\b/i,     /\bdetails?\s+of\b/i,
  /\bdetails?\s+for\b/i,     /\binfo\s+(of|about)\b/i,  /\bprofile\s+of\b/i,
  /\bfull\s+(details?|record|profile|info)\b/i,
  /\bshow\s+(me\s+)?(a\s+student|the\s+student)\b/i,
  /\bget\s+(me\s+)?(a\s+student|the\s+student)\b/i,
  // ── Batch / Course Enrollment ──
  /\bbatch\s+of\b/i,         /\bcourse\s+of\b/i,        /\benrollment\s+of\b/i,
  /\bwhich\s+batch\s+is\b/i, /\bwhat\s+batch\s+is\b/i,
  /\bwhich\s+course\s+is\b/i,/\bwhat\s+course\s+is\b/i,
  /\bwhich\s+subject\s+is\b/i,/\bwhat\s+subject\s+is\b/i,
  /\benrolled\s+in\s+which\b/i,/\bregistered\s+in\s+which\b/i,
  /\bcourse\s+enrolled\b/i,  /\bbatch\s+enrolled\b/i,
  // ── Joining / Dates ──
  /\bjoining\s+date\b/i,     /\bwhen\s+did.*join\b/i,   /\bwhen\s+did.*enroll\b/i,
  /\bjoin\s+date\b/i,        /\badmission\s+date\b/i,   /\benrollment\s+date\b/i,
  /\bregistration\s+date\b/i,/\bstart\s+date\s+(of|for)\b/i,
  /\badmission\s+status\b/i, /\benrollment\s+status\b/i,
  // ── Contact Info ──
  /\bemail\s+of\b/i,         /\bphone\s+of\b/i,         /\bcontact\s+of\b/i,
  /\baddress\s+of\b/i,       /\bmobile\s+of\b/i,        /\bnumber\s+of\b/i,
  /\bemail\s+(id\s+)?(of|for)\b/i,
  /\bphone\s+number\s+(of|for)\b/i,
  /\bcontact\s+(details?|info|number)\s+(of|for)\b/i,
  // ── Possessives / Generic individual patterns ──
  /\b(his|her)\s+(fee|mark|result|grade|attendance|batch|course|record|profile|detail)\b/i,
  /\bthe\s+student'?s?\s+(fee|mark|result|grade|attendance)\b/i,
  /\bthat\s+student'?s?\s+\w/i,
];

// ── AMBIGUOUS: short/vague queries that could be one or all ──────────────
// These trigger the "Specific student or all students?" prompt
const AMBIGUOUS_PATTERNS = [
  /^(fee|fees|fee\s+status|fee\s+details?|pending\s+fee|due\s+fee)\s*\??$/i,
  /^(marks?|result|grade|score|performance|report\s+card)\s*\??$/i,
  /^(attendance|attendance\s+status|present|absent)\s*\??$/i,
  /^(batch|course|enrollment|joining\s+date|admission)\s*\??$/i,
  /^(profile|record|details?|info|data|status)\s*\??$/i,
  /^(payment|payment\s+history|payment\s+status|balance|dues?)\s*\??$/i,
  /^show\s+(fee|fees|marks?|result|grade|attendance|profile|record|batch|course|balance|payment)\s*\??$/i,
  /^check\s+(fee|fees|marks?|result|attendance|balance|dues?|payment)\s*\??$/i,
  /^view\s+(fee|fees|marks?|result|attendance|profile|record|batch|course)\s*\??$/i,
  /^get\s+(fee|fees|marks?|result|attendance|profile|record|batch)\s*\??$/i,
  /^(what|what'?s?)\s+(is\s+)?(the\s+)?(fee|mark|result|attendance|balance|due)\s*\??$/i,
  /^show\s+me\s+(fee|fees|marks?|result|attendance|profile|record)\s*\??$/i,
  /^list\s+(fee|fees|marks?|result|attendance|records?)\s*\??$/i,
  /^(how\s+much\s+(is\s+)?the\s+(fee|balance|due|pending))\s*\??$/i,
  /^(contact|contact\s+info|email|phone|mobile|number)\s*\??$/i,
];

/* ═══════════════════════════════════════════════════════════════
   MYSQL POOL
═══════════════════════════════════════════════════════════════ */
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
    console.log(`✅  MySQL → ${process.env.MYSQL_DATABASE}@${process.env.MYSQL_HOST || "localhost"}`);
  } catch (e) { console.error("❌  MySQL:", e.message); }
}

/* ═══════════════════════════════════════════════════════════════
   GROQ LLM
═══════════════════════════════════════════════════════════════ */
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
        await new Promise(r => setTimeout(r, (attempt + 1) * 4000));
      } else throw e;
    }
  }
}

/* ═══════════════════════════════════════════════════════════════
   EMBEDDER
═══════════════════════════════════════════════════════════════ */
let embedder = null;
async function initEmbedder() {
  console.log("  Loading embedding model…");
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

/* ═══════════════════════════════════════════════════════════════
   SCHEMA CACHE + ID→NAME MAPS
═══════════════════════════════════════════════════════════════ */
let tableInfo = {};
let idNameMap  = {};   // { tableKey: { idCol, nameCol, map:{id→name} } }

function colBaseType(t = "") { return t.toLowerCase().split("(")[0].trim(); }
function isNum(c)   { return NUM_TYPES.has(colBaseType(c.type)); }
function isDate(c)  { return DATE_TYPES.has(colBaseType(c.type)); }
function isText(c)  { return TEXT_TYPES.has(colBaseType(c.type)); }
function isMoney(c) { return /price|amount|cost|fee|salary|revenue|total|balance|payment|charge|rate/i.test(c.name); }

async function loadSchema() {
  tableInfo = {};
  idNameMap  = {};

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

    const seen = new Set(), columns = [];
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
           ORDER BY \`${col.name}\` LIMIT 6`
        );
        samples[col.name] = rows.map(r => String(r[col.name])).filter(Boolean);
      } catch {}
    }

    tableInfo[key] = { realName: TABLE_NAME, columns, rowCount, samples };
  }

  await _buildIdNameMaps();
  console.log(`✅  Schema: ${Object.keys(tableInfo).join(", ")}`);
}

async function _buildIdNameMaps() {
  for (const [key, t] of Object.entries(tableInfo)) {
    const pkCol   = t.columns.find(c => c.pk);
    const nameCol = t.columns.find(c => NAME_COLS.has(c.name.toLowerCase()));
    if (!pkCol || !nameCol) continue;
    try {
      const rows = await dbQuery(
        `SELECT \`${pkCol.name}\`, \`${nameCol.name}\` FROM \`${t.realName}\`
         WHERE \`${nameCol.name}\` IS NOT NULL AND \`${nameCol.name}\` != '' LIMIT 5000`
      );
      const map = {};
      for (const r of rows) if (r[pkCol.name] != null) map[String(r[pkCol.name])] = String(r[nameCol.name]);
      idNameMap[key] = { idCol: pkCol.name, nameCol: nameCol.name, map };
    } catch {}
  }
  console.log(`✅  ID→Name maps: ${Object.keys(idNameMap).join(", ") || "none"}`);
}

/**
 * Post-process SQL results: replace _id columns with resolved names,
 * drop raw "id" columns entirely. Never shows IDs to the client.
 */
function resolveIds({ columns, rows }) {
  if (!columns?.length || !rows?.length) return { columns, rows };

  const meta = columns.map(col => {
    const lo = col.toLowerCase();
    if (/^id$/.test(lo)) return { col, drop: true };
    if (/_id$/.test(lo)) {
      const prefix  = lo.replace(/_id$/, "");
      const mapKey  = Object.keys(idNameMap).find(k => k === prefix || k === prefix + "s" || k.startsWith(prefix));
      if (mapKey) {
        const displayCol = prefix + "_name";
        return { col, drop: false, replaceWith: displayCol, mapKey };
      }
      return { col, drop: true };
    }
    return { col, drop: false };
  });

  const newCols = [];
  const colMap  = {};
  for (let i = 0; i < meta.length; i++) {
    const m = meta[i];
    if (m.drop) { colMap[i] = null; continue; }
    if (m.replaceWith) {
      if (!newCols.includes(m.replaceWith)) { newCols.push(m.replaceWith); colMap[i] = m.replaceWith; }
      else colMap[i] = null;
    } else { newCols.push(m.col); colMap[i] = m.col; }
  }

  const newRows = rows.map(row => {
    const nr = {};
    for (let i = 0; i < meta.length; i++) {
      const m = meta[i];
      if (m.drop || !colMap[i]) continue;
      const raw = row[columns[i]];
      if (m.replaceWith && m.mapKey) {
        nr[colMap[i]] = idNameMap[m.mapKey]?.map[String(raw)] ?? raw;
      } else {
        nr[colMap[i]] = raw;
      }
    }
    return nr;
  });

  return { columns: newCols, rows: newRows };
}

function cleanTableData(td) {
  if (!td) return null;
  return resolveIds(td);
}

function schemaText(maxLen = 4000) {
  const parts = [];
  for (const [, t] of Object.entries(tableInfo)) {
    const cols = t.columns
      .filter(c => !SKIP_COLS.has(c.name.toLowerCase()))
      .map(c => {
        const samp = t.samples[c.name]?.slice(0,3).map(v=>`"${v}"`).join(", ");
        const tags = [
          c.pk      ? "PK"            : "",
          c.fkTable ? `→${c.fkTable}` : "",
          !c.nullable ? "NOT NULL"    : "",
          isMoney(c)  ? "CURRENCY"    : "",
        ].filter(Boolean).join(" ");
        return `  ${c.name}[${c.type}${tags?" "+tags:""}]${samp?" e.g."+samp:""}`;
      });
    parts.push(`TABLE ${t.realName} (${t.rowCount} rows):\n${cols.join("\n")}`);
  }
  return parts.join("\n\n").slice(0, maxLen);
}

/* ═══════════════════════════════════════════════════════════════
   METADATA
═══════════════════════════════════════════════════════════════ */
let meta = { sourceName:null, ingestedAt:null, totalChunks:0, welcome:null, menuTree:[], contact:{emails:[],phones:[]} };

async function saveMeta() {
  await pool.execute(
    `INSERT INTO rag_metadata (\`key\`,value) VALUES (?,?) ON DUPLICATE KEY UPDATE value=VALUES(value)`,
    ["source_meta", JSON.stringify(meta)]
  );
}
async function loadMeta() {
  const rows = await dbQuery(`SELECT value FROM rag_metadata WHERE \`key\`='source_meta'`);
  if (rows.length) { meta = JSON.parse(rows[0].value); console.log("✅  Metadata loaded"); }
}

/* ═══════════════════════════════════════════════════════════════
   FLOW ENGINE
═══════════════════════════════════════════════════════════════ */
let flowsCache = [], flowsCacheTs = 0;

async function loadFlows() {
  try {
    const rows = await dbQuery(
      `SELECT id, flow_name, triggers, answer_template, answer_sql,
              hardcoded_answer, fallback_answer, next_options, priority
       FROM chat_flows WHERE is_active = 1 ORDER BY priority DESC`
    );
    flowsCache = rows.map(r => ({
      id:       r.id,
      name:     r.flow_name,
      triggers: String(r.triggers||"").split(",").map(t=>t.trim().toLowerCase()).filter(Boolean),
      template: r.answer_template  || null,
      sql:      r.answer_sql       || null,
      hardcoded:r.hardcoded_answer || null,
      fallback: r.fallback_answer  || "I could not retrieve that information.",
      options:  parseJSON(r.next_options, []),
    }));
    flowsCacheTs = Date.now();
    console.log(`✅  Flows: ${flowsCache.length} active`);
  } catch {
    flowsCache = []; flowsCacheTs = Date.now();
  }
}

function parseJSON(v, fb) {
  if (!v) return fb;
  if (typeof v === "object") return v;
  try { return JSON.parse(v); } catch { return fb; }
}

async function ensureFlows() {
  if (!flowsCacheTs || Date.now() - flowsCacheTs > FLOW_CACHE_MS) await loadFlows();
}

function matchFlow(q) {
  if (isBulk(q) || isIndividual(q)) return null;   // gated
  const norm = q.toLowerCase().replace(/[^a-z0-9\s_]/g," ").replace(/\s+/g," ").trim();
  for (const flow of flowsCache) {
    for (const t of flow.triggers) {
      const re = new RegExp(`(?<![a-z0-9])${t.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")}(?![a-z0-9])`, "i");
      if (re.test(norm)) return flow;
    }
  }
  return null;
}

async function executeFlow(flow, ctx = null) {
  pool.execute("UPDATE chat_flows SET hit_count=hit_count+1 WHERE id=?",[flow.id]).catch(()=>{});
  const next = flow.options?.length
    ? { type:"children", parentLabel:flow.name, options:flow.options, showBackToMenu:true }
    : rootMenu();

  if (flow.sql) {
    let sql = flow.sql;
    if (ctx?.name && ctx?.nameCol) {
      if (!sql.toLowerCase().includes(ctx.name.toLowerCase())) {
        const hasW = /\bwhere\b/i.test(sql);
        const lim  = sql.match(/\s+LIMIT\s+\d+\s*$/i);
        const base = lim ? sql.slice(0, sql.length - lim[0].length) : sql.replace(/\s*;?\s*$/, "");
        sql = `${base} ${hasW?"AND":"WHERE"} LOWER(\`${ctx.nameCol}\`) LIKE '%${ctx.name.toLowerCase()}%'${lim?lim[0]:" LIMIT 200"}`;
      }
    }
    try {
      const rows = await dbQuery(sql);
      if (!rows.length) return { answer:flow.fallback, tableData:null, next };
      const td = cleanTableData({ columns:Object.keys(rows[0]), rows });
      return { answer:flow.template||`Here is the ${flow.name} information:`, tableData:td, next };
    } catch(e) {
      console.warn(`FLOW[${flow.name}] error:`, e.message.slice(0,80));
      return { answer:flow.fallback, tableData:null, next };
    }
  }
  if (flow.hardcoded) return { answer:flow.hardcoded, tableData:null, next };
  return { answer:flow.fallback, tableData:null, next };
}

/* ═══════════════════════════════════════════════════════════════
   ★ QUERY CLASSIFICATION FUNCTIONS
═══════════════════════════════════════════════════════════════ */

function isBulk(q) {
  return BULK_PATTERNS.some(p => p.test(q));
}

function isGeneral(q) {
  const lo = q.toLowerCase();
  return GENERAL_KEYWORDS.some(k => lo.includes(k));
}

/**
 * isIndividual(q) → true if question is about ONE specific person.
 * Checks INDIVIDUAL_PATTERNS first, then smart possessive patterns.
 * Returns false if it's bulk or general.
 */
function isIndividual(q) {
  if (isBulk(q))    return false;
  if (isGeneral(q)) return false;
  const lo = q.toLowerCase();
  if (INDIVIDUAL_PATTERNS.some(p => p.test(lo))) return true;
  // Catch additional possessive / "of X" / "for X" patterns
  if (/\b(fee|mark|result|grade|attendance|batch|course|record|profile|detail|payment|balance|contact|email|phone)\s+(of|for)\b/i.test(lo)) return true;
  if (/\b(his|her|the\s+student'?s?|that\s+student)\b/i.test(lo)) return true;
  return false;
}

/**
 * isAmbiguous(q) → true if query is short/vague and could mean one or all.
 * e.g. "show fees", "check attendance", "get marks"
 * Never fires for bulk or general queries.
 */
function isAmbiguous(q) {
  if (isBulk(q))    return false;
  if (isGeneral(q)) return false;
  if (isIndividual(q)) return false; // if already individual, it'll ask for name
  return AMBIGUOUS_PATTERNS.some(p => p.test(q.trim()));
}

/* ═══════════════════════════════════════════════════════════════
   INTENT ROUTER  (sql | table_dump | rag)
═══════════════════════════════════════════════════════════════ */
function routeIntent(q) {
  const lo = q.toLowerCase().trim();

  // Cross-table / JOIN queries → SQL
  if ([
    /students?\s+(in|enrolled|registered|taking|for)\s+\w/,
    /students?\s+(of|from)\s+\w/,
    /enrolled\s+(in|for|students)/,  /enrollment/,
    /who\s+(is|are)\s+(enrolled|registered|taking|in)/,
    /which\s+students?\s+(have|are|took|take)/,
    /courses?\s+(taken|enrolled|of|for|by)\s+\w/,
    /courses?\s+(of|for)\s+student/,
    /student.*course|course.*student/,
    /fee.*student|student.*fee/,
    /batch.*student|student.*batch/,
    /mark.*student|student.*mark/,
    /teacher.*course|course.*teacher/,
  ].some(p => p.test(lo))) return "sql";

  // Aggregates → SQL
  if (["total","sum","count","how many","average","avg","maximum","minimum",
       "highest","lowest","most","least","top ","percentage","per month",
       "per year","by month","by batch","by course","group by","rank","order by",
       "breakdown","distribution","sort by"].some(k => lo.includes(k))) return "sql";

  // Filters → SQL
  if (["between","greater than","less than","more than","fewer than",
       "find all","all students who","students with","students whose",
       "who paid","who enrolled","who registered","find student",
       "search student","lookup student"].some(k => lo.includes(k))) return "sql";

  // Explicit dump
  if (["show all","list all","display all","all records","all rows","all entries",
       "show me all","give me all","fetch all","get all","show table","view table",
       "see all","show data","show everything"].some(k => lo.includes(k))) return "table_dump";

  // Simple listing
  if (["available courses","available subjects","available batches",
       "list of courses","list of subjects","list of batches",
       "what courses","which courses","what subjects","which subjects",
       "all teachers","all staff","all batches"].some(k => lo.includes(k))) return "table_dump";

  return "rag";
}

/* ═══════════════════════════════════════════════════════════════
   SQL ENGINE — AI-generated SELECT with auto-retry
═══════════════════════════════════════════════════════════════ */
const SQL_SYS = () => `You are an expert MySQL 8 query writer.

DATABASE SCHEMA:
${schemaText(3500)}

RULES:
1. Output ONLY a single valid MySQL SELECT — nothing else.
2. Backtick ALL identifiers.
3. LOWER(\`col\`) LIKE '%val%' for case-insensitive search.
4. LIMIT 200 unless a specific number is requested.
5. For COUNT/SUM/AVG with no GROUP BY → single aliased column.
6. NO INSERT/UPDATE/DELETE/DROP/TRUNCATE.
7. If impossible → output exactly: CANNOT_SQL
8. SELECT human-readable names, not raw IDs.
9. For cross-table questions → always JOIN, never single-table.
10. Prefer aliases: student_name, course_name, batch_name, etc.`;

async function genSQL(q, ctx, prevErr = null) {
  const hint = ctx ? `\nFilter results to records where name = "${ctx.name}".` : "";
  const err  = prevErr ? `\nPrevious error: ${prevErr}\nFix the query.` : "";
  const raw  = await llm(SQL_SYS(), `Question: ${q}${hint}${err}\n\nSQL:`, { maxTokens:400, temp:0.0 });
  return raw.replace(/```sql|```/gi,"").trim();
}

async function runSQL(q, ctx = null) {
  let sql = await genSQL(q, ctx);
  if (!sql || sql === "CANNOT_SQL" || !/^SELECT\b/i.test(sql)) return null;

  const _exec = async (s) => {
    console.log("  SQL ▶", s.slice(0,120));
    const rows = await dbQuery(s);
    if (!rows.length) return { sql:s, rows:[], columns:[] };
    const cleaned = resolveIds({ columns:Object.keys(rows[0]), rows });
    return { sql:s, rows:cleaned.rows, columns:cleaned.columns };
  };

  try { return await _exec(sql); }
  catch (e1) {
    console.warn("  SQL error:", e1.message.slice(0,80));
    try {
      sql = await genSQL(q, ctx, e1.message.slice(0,200));
      if (!sql || sql === "CANNOT_SQL" || !/^SELECT\b/i.test(sql)) return null;
      return await _exec(sql);
    } catch (e2) {
      console.warn("  SQL retry failed:", e2.message.slice(0,80));
      return null;
    }
  }
}

/* ═══════════════════════════════════════════════════════════════
   RAW TABLE FETCH
═══════════════════════════════════════════════════════════════ */
function detectTableName(q) {
  const lo = q.toLowerCase().replace(/[^a-z0-9\s_]/g,"");
  const words = lo.split(/\s+/);
  const matches = [];
  for (const key of Object.keys(tableInfo)) {
    const sing = key.endsWith("s") ? key.slice(0,-1) : key;
    if (words.includes(key) || words.includes(sing)) matches.push(key);
    else if (words.some(w => w.length > 3 && (key.includes(w) || w.includes(key.replace(/s$/,""))))) matches.push(key);
  }
  return matches.length === 1 ? matches[0] : null;
}

async function rawFetch(tableKey, filterCol = null, filterVal = null) {
  const t = tableInfo[tableKey];
  if (!t) return null;
  const cols = t.columns.filter(c => !SKIP_COLS.has(c.name.toLowerCase())).map(c=>c.name);
  if (!cols.length) return null;
  let sql = `SELECT ${cols.map(c=>`\`${c}\``).join(",")} FROM \`${t.realName}\``;
  const params = [];
  if (filterCol && filterVal) { sql += ` WHERE LOWER(\`${filterCol}\`) LIKE ?`; params.push(`%${filterVal.toLowerCase()}%`); }
  sql += " LIMIT 200";
  const rows = await dbQuery(sql, params);
  return cleanTableData({ columns:cols, rows });
}

/* ═══════════════════════════════════════════════════════════════
   PERSON / NAME CONTEXT
═══════════════════════════════════════════════════════════════ */
function findNameCol(tableKey) {
  return tableInfo[tableKey]?.columns.find(c => NAME_COLS.has(c.name.toLowerCase()))?.name || null;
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
  return rows.map(r => r[nameCol]).filter(Boolean);
}

async function matchName(tableKey, nameCol, input) {
  const names = await distinctNames(tableKey, nameCol);
  const lo = input.toLowerCase().trim();
  // Exact match first, then contains
  return names.find(n => n.toLowerCase() === lo)
      || names.find(n => n.toLowerCase().includes(lo) || lo.includes(n.toLowerCase()))
      || null;
}

/**
 * ★ detectNameInQuestion(q)
 * Before asking "which student?", check if a name is already IN the question.
 * Returns { tableKey, nameCol, matched } or null.
 */
async function detectNameInQuestion(q) {
  for (const tk of personTables()) {
    const nc = findNameCol(tk);
    const m  = await matchName(tk, nc, q);
    if (m) return { tableKey:tk, nameCol:nc, name:m };
  }
  return null;
}

const ctxMap = new Map();
const getCtx   = sid => ctxMap.get(sid) || null;
const setCtx   = (sid,v) => ctxMap.set(sid,v);
const clearCtx = sid => ctxMap.delete(sid);

function wantsReset(q) {
  return ["change person","change name","different person","another person",
    "switch to","new person","reset","start over","clear","change student",
    "change customer","change client"].some(k => q.toLowerCase().includes(k));
}

/**
 * ★ buildAskNameResponse(sessionId, originalQ, mode)
 * Unified helper to build the "please tell me the name" response.
 * mode = "name_only" | "one_or_all"
 */
async function buildAskNameResponse(sessionId, originalQ, mode = "name_only") {
  const pTables = personTables();
  if (!pTables.length) return null;
  const tk    = pTables[0];
  const nc    = findNameCol(tk);
  const names = await distinctNames(tk, nc);

  sessionMap.set(sessionId + ":pending", { originalQ, type: mode });

  const label    = nc.replace(/_/g," ").replace(/\b\w/g,c=>c.toUpperCase()); // e.g. "Student Name"
  const allOption = mode === "one_or_all"
    ? `\n\nOr say **"all"** to see data for all ${tk}.`
    : "";

  return {
    answer: mode === "one_or_all"
      ? `Do you want this for a specific ${label.toLowerCase()} or for all? Type a name or say "all".${allOption}`
      : `Please tell me the ${label.toLowerCase()} to look up. Select from the list or type a name:`,
    askForPerson: {
      table:         tk,
      nameCol:       nc,
      names:         names.slice(0,20),
      mode,
      showAllOption: mode === "one_or_all",
    },
    nextOptions:   null,
    personContext: null,
  };
}

/* ═══════════════════════════════════════════════════════════════
   RAG STORE + CACHE
═══════════════════════════════════════════════════════════════ */
async function upsertChunk(content, vec, srcTable, srcId, chunkMeta = {}) {
  await pool.execute(
    `INSERT INTO rag_embeddings (content,embedding,source_table,source_id,meta) VALUES (?,?,?,?,?)`,
    [content, JSON.stringify(vec), srcTable, String(srcId), JSON.stringify(chunkMeta)]
  );
}

let _cache = null, _cacheTs = 0;

async function warmCache() {
  const rows = await dbQuery(`SELECT content,source_table,source_id,meta,embedding FROM rag_embeddings`);
  _cache = rows.map(r => ({
    content: r.content, table: r.source_table, id: r.source_id,
    meta:    typeof r.meta === "string" ? JSON.parse(r.meta) : (r.meta||{}),
    vec:     JSON.parse(r.embedding),
  }));
  _cacheTs = Date.now();
  console.log(`  Cache: ${_cache.length} chunks`);
}
function bustCache() { _cache = null; _cacheTs = 0; }

async function retrieve(q, topK = 8) {
  if (!_cache || Date.now() - _cacheTs > CACHE_TTL_MS) await warmCache();
  const qv = await embed(q);
  const scored = _cache
    .map(c => ({ ...c, rel: cosine(qv, c.vec) }))
    .filter(c => c.rel > 0.05)
    .sort((a,b) => b.rel - a.rel)
    .slice(0, 60);
  if (!scored.length) return [];
  const sel = [scored[0]], rem = scored.slice(1);
  while (sel.length < topK && rem.length) {
    let best = -Infinity, bi = 0;
    for (let i = 0; i < rem.length; i++) {
      const maxSim = Math.max(...sel.map(s => cosine(rem[i].vec, s.vec)));
      const mmr    = 0.6 * rem[i].rel - 0.4 * maxSim;
      if (mmr > best) { best = mmr; bi = i; }
    }
    sel.push(rem.splice(bi, 1)[0]);
  }
  return sel;
}

/* ═══════════════════════════════════════════════════════════════
   SMALL TALK
═══════════════════════════════════════════════════════════════ */
const SMALL_TALK = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i,  /^what('s| is) up[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i,
  /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^(ok|okay|sure|got it|cool|great|nice)[!.,?]*$/i,
  /^who are you[?!.]*$/i,  /^what (can|do) you do[?!.]*$/i,  /^help[?!.]*$/i,
];
function isSmallTalk(q) { return SMALL_TALK.some(p => p.test(q.trim())); }
function smallTalkReply(q) {
  const lo = q.toLowerCase();
  if (/^(hi|hello|hey|howdy|greetings|good)/.test(lo)) return meta.welcome || "Hello! How can I help you today?";
  if (/how are you/.test(lo))      return "Doing great, thanks! How can I assist you?";
  if (/thanks|thank you/.test(lo)) return "You're welcome! Anything else I can help with?";
  if (/bye|goodbye/.test(lo))      return "Goodbye! Come back anytime.";
  return "Got it! Choose a topic below or type your question.";
}

/* ═══════════════════════════════════════════════════════════════
   MENU / SESSION HELPERS
═══════════════════════════════════════════════════════════════ */
const sessionMap = new Map();

function rootMenu() {
  return { type:"menu", options:(meta.menuTree||[]).map(t=>({label:t.label,query:t.query})), showBackToMenu:false };
}

function studentMenu(name) {
  return {
    type:"children", parentLabel:name, showBackToMenu:true,
    options:[
      { label:"Fee Status",      query:`fee status of ${name}` },
      { label:"Amount Due",      query:`how much amount is due for ${name}` },
      { label:"Payment History", query:`payment history of ${name}` },
      { label:"Course & Batch",  query:`which course and batch is ${name} in` },
      { label:"Attendance",      query:`attendance of ${name}` },
      { label:"Marks / Result",  query:`result and marks of ${name}` },
      { label:"Contact Info",    query:`email and phone of ${name}` },
      { label:"Full Profile",    query:`show all details of ${name}` },
      { label:"Main Menu",       query:"main menu" },
    ],
  };
}

function matchMenu(q) {
  const tree = meta.menuTree || [], lo = q.toLowerCase().trim();
  for (let ti=0;ti<tree.length;ti++) {
    for (let ci=0;ci<(tree[ti].children||[]).length;ci++) {
      const c = tree[ti].children[ci];
      if (c.query.toLowerCase().trim()===lo||c.label.toLowerCase().trim()===lo) return{level:"child",ti,ci};
    }
  }
  for (let ti=0;ti<tree.length;ti++) {
    const t=tree[ti];
    if (t.query.toLowerCase().trim()===lo||t.label.toLowerCase().trim()===lo) return{level:"topic",ti};
  }
  return{level:null};
}

function nextOpts(q, sid) {
  const tree = meta.menuTree||[];
  if (!tree.length) return rootMenu();
  const m = matchMenu(q);
  if (m.level==="child") {
    const topic=tree[m.ti], sibs=topic.children.filter((_,i)=>i!==m.ci);
    return { type:"child_detail", parentLabel:topic.label, currentItem:topic.children[m.ci].label,
      options:sibs.length?sibs.map(c=>({label:c.label,query:c.query})):tree.map(t=>({label:t.label,query:t.query})),
      showBackToMenu:true };
  }
  if (m.level==="topic") {
    const topic=tree[m.ti];
    if (topic.children?.length) return{ type:"children", parentLabel:topic.label,
      options:topic.children.map(c=>({label:c.label,query:c.query})), showBackToMenu:true };
  }
  return rootMenu();
}

/* ═══════════════════════════════════════════════════════════════
   CONTACT / TEXT HELPERS
═══════════════════════════════════════════════════════════════ */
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

function rowToText(tableName, row, columns) {
  const parts = [`[${tableName}]`];
  for (const col of columns) {
    if (SKIP_COLS.has(col.name.toLowerCase())) continue;
    const v = row[col.name];
    if (v == null || v === "") continue;
    const label = col.name.replace(/_/g," ").replace(/\b\w/g,c=>c.toUpperCase());
    if (isNum(col) && !isNaN(Number(v))) {
      const n = Number(v);
      parts.push(`${label}: ${isMoney(col)?n.toLocaleString("en-IN",{maximumFractionDigits:2}):n}`);
    } else {
      parts.push(`${label}: ${v}`);
    }
  }
  return parts.join(". ");
}

/* ═══════════════════════════════════════════════════════════════
   MENU BUILDER
═══════════════════════════════════════════════════════════════ */
async function buildMenu(preview) {
  const raw = await llm(
    "You output ONLY valid JSON. No markdown, no preamble.",
    `Database schema:\n${schemaText(2500)}\n\nData preview:\n${preview.slice(0,800)}\n\n
Return a JSON array of 4-6 topics. Each:
{"label":"2-4 word label","query":"specific NL question using real column/table names","children":[{"label":"Sub-item","query":"sub-question"}]}
Children: specific items from sample data, max 4. If none, set [].
JSON array:`,
    { maxTokens:1000, temp:0.2 }
  );
  const m = raw.replace(/```json|```/gi,"").match(/\[[\s\S]*\]/);
  if (!m) return _defaultMenu();
  try {
    const tree = JSON.parse(m[0]);
    if (!Array.isArray(tree)||!tree.length) return _defaultMenu();
    return tree.slice(0,6).map(t => ({
      label:    String(t.label||"Topic"),
      query:    String(t.query||"Tell me more"),
      children: Array.isArray(t.children)?t.children.slice(0,4).map(c=>({label:String(c.label||""),query:String(c.query||"")})):[],
    }));
  } catch { return _defaultMenu(); }
}
function _defaultMenu() {
  return Object.keys(tableInfo).slice(0,5).map(t=>({
    label:t.charAt(0).toUpperCase()+t.slice(1), query:`Show all records from ${t}`, children:[],
  }));
}
async function buildWelcome(preview) {
  const msg = await llm(
    "You write short friendly welcome messages. Max 2 sentences, under 30 words.",
    `Write a welcome for a database chat assistant. Preview: ${preview.slice(0,300)}`,
    { maxTokens:100, temp:0.3 }
  );
  return msg.replace(/^["']|["']$/g,"").trim();
}

/* ═══════════════════════════════════════════════════════════════
   SHARED: run individual query (SQL → RAG fallback) for a known person
═══════════════════════════════════════════════════════════════ */
async function runIndividualQuery(originalQ, ctx, sessionId) {
  const { name, tableKey: tk } = ctx;

  // Try SQL first
  const result = await runSQL(originalQ, ctx);
  if (result && result.rows.length > 0) {
    const single = result.rows.length === 1 && result.columns.length === 1;
    if (single) {
      const val = Object.values(result.rows[0])[0];
      const col = result.columns[0].replace(/_/g," ");
      const ans = await llm(
        "Answer in one plain sentence with the exact value. No markdown.",
        `User asked: "${originalQ}" for "${name}". DB: ${col} = ${val}. Answer:`,
        { maxTokens:150, temp:0.1 }
      );
      return { answer:ans, tableData:null, nextOptions:studentMenu(name), personContext:{name,table:tk} };
    }
    return {
      answer:        `Here are the results for "${name}":`,
      tableData:     { columns:result.columns, rows:result.rows.slice(0,150) },
      nextOptions:   studentMenu(name),
      personContext: { name, table:tk },
      meta:          { engine:"sql", sql:result.sql },
    };
  }

  // RAG fallback scoped to person
  const chunks = await retrieve(`${name} ${originalQ}`, 12);
  const reranked = [
    ...chunks.filter(c =>  c.content.toLowerCase().includes(name.toLowerCase())),
    ...chunks.filter(c => !c.content.toLowerCase().includes(name.toLowerCase())),
  ].slice(0, 10);

  if (reranked.length) {
    const ctxBlk = reranked.map(c=>`[${c.table}]:\n${c.content}`).join("\n\n");
    const ans = await llm(
      `You are a helpful assistant. The user is asking about "${name}". 
Use ONLY the Data Context. No markdown. If the answer isn't there, say so clearly.`,
      `Data Context:\n${ctxBlk}\n\nQuestion: ${originalQ}\n\nAnswer:`,
      { maxTokens:500, temp:0.15 }
    );
    return { answer:ans, tableData:null, nextOptions:studentMenu(name), personContext:{name,table:tk} };
  }

  return {
    answer:        `No records found for "${name}" matching that query.`,
    tableData:     null,
    nextOptions:   studentMenu(name),
    personContext: { name, table:tk },
  };
}

/* ═══════════════════════════════════════════════════════════════
   POST /setup
═══════════════════════════════════════════════════════════════ */
app.post("/setup", async (req, res) => {
  try {
    await pool.execute(`CREATE TABLE IF NOT EXISTS rag_embeddings (
        id INT AUTO_INCREMENT PRIMARY KEY, content TEXT NOT NULL,
        embedding LONGTEXT NOT NULL, source_table VARCHAR(100),
        source_id VARCHAR(100), meta JSON,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci`);
    await pool.execute(`CREATE TABLE IF NOT EXISTS rag_metadata (
        \`key\` VARCHAR(100) PRIMARY KEY, value LONGTEXT NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci`);
    await pool.execute(`CREATE TABLE IF NOT EXISTS chat_flows (
        id INT AUTO_INCREMENT PRIMARY KEY, flow_name VARCHAR(100) NOT NULL,
        triggers TEXT NOT NULL COMMENT 'comma-separated',
        answer_template VARCHAR(500), answer_sql TEXT,
        hardcoded_answer TEXT, fallback_answer VARCHAR(300),
        next_options JSON, priority INT DEFAULT 0,
        is_active TINYINT DEFAULT 1, hit_count INT DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci`);
    await loadFlows();
    res.json({ ok:true, message:"Tables ready." });
  } catch(e) { res.status(500).json({ error:e.message }); }
});

/* ═══════════════════════════════════════════════════════════════
   POST /ingest
═══════════════════════════════════════════════════════════════ */
app.post("/ingest", async (req, res) => {
  const { clearExisting=true, tables:only } = req.body||{};
  try {
    if (clearExisting) { await pool.execute("DELETE FROM rag_embeddings"); bustCache(); }
    await loadSchema();
    let targets = Object.keys(tableInfo);
    if (only?.length) targets = targets.filter(k=>only.map(t=>t.toLowerCase()).includes(k));
    if (!targets.length) return res.status(400).json({ error:"No matching tables." });

    let total=0, preview="";
    for (const key of targets) {
      const t = tableInfo[key];
      try {
        const rows = await dbQuery(`SELECT * FROM \`${t.realName}\` LIMIT 5000`);
        console.log(`  [${t.realName}] ${rows.length} rows`);
        const pkCol = t.columns.find(c=>c.pk)?.name || t.columns[0]?.name;
        for (const row of rows) {
          const text = rowToText(t.realName, row, t.columns);
          if (text.length < 10) continue;
          const vec = await embed(text);
          const m   = {};
          for (const col of t.columns) if (!SKIP_COLS.has(col.name.toLowerCase())&&row[col.name]!=null) m[col.name]=row[col.name];
          await upsertChunk(text, vec, t.realName, row[pkCol]??total, m);
          total++;
          if (preview.length<1500) preview+=text+" ";
        }
      } catch(e) { console.warn(`  Skip [${t.realName}]:`,e.message); }
    }
    if (!total) return res.status(400).json({ error:"No rows ingested." });

    const contact  = extractContact(preview);
    const menuTree = await buildMenu(preview);
    const welcome  = await buildWelcome(preview);
    meta = { sourceName:only?.length?only.join(", "):"all tables", ingestedAt:new Date().toISOString(), totalChunks:total, welcome, menuTree, contact };
    await saveMeta(); bustCache();
    res.json({ ok:true, message:`Ingested ${total} chunks from ${targets.length} table(s).`, total, menuTree, welcome });
  } catch(e) { res.status(500).json({ error:"Ingest failed: "+e.message }); }
});

/* ═══════════════════════════════════════════════════════════════
   CRUD helpers
═══════════════════════════════════════════════════════════════ */
app.post("/insert", async (req,res) => {
  const {table,id}=req.body;
  if (!table||!id) return res.status(400).json({error:"table and id required"});
  const key=table.toLowerCase(), t=tableInfo[key];
  if (!t) return res.status(404).json({error:`Table '${table}' not found. Re-ingest first.`});
  try {
    await pool.execute("DELETE FROM rag_embeddings WHERE source_table=? AND source_id=?",[t.realName,String(id)]);
    const pkCol=t.columns.find(c=>c.pk)?.name||t.columns[0]?.name;
    const [rows]=await pool.execute(`SELECT * FROM \`${t.realName}\` WHERE \`${pkCol}\`=? LIMIT 1`,[id]);
    if (!rows.length) return res.status(404).json({error:"Row not found"});
    const row=rows[0], text=rowToText(t.realName,row,t.columns), vec=await embed(text), m={};
    for (const col of t.columns) if (!SKIP_COLS.has(col.name.toLowerCase())&&row[col.name]!=null) m[col.name]=row[col.name];
    await upsertChunk(text,vec,t.realName,id,m); bustCache();
    res.json({ok:true});
  } catch(e){res.status(500).json({error:e.message});}
});
app.delete("/embedding",async(req,res)=>{
  const{table,id}=req.query;
  if(!table||!id)return res.status(400).json({error:"table and id required"});
  try{await pool.execute("DELETE FROM rag_embeddings WHERE source_table=? AND source_id=?",[table,String(id)]);bustCache();res.json({ok:true});}
  catch(e){res.status(500).json({error:e.message});}
});
app.delete("/embeddings/all",async(req,res)=>{
  try{const[r]=await pool.execute("DELETE FROM rag_embeddings");bustCache();res.json({ok:true,deleted:r.affectedRows});}
  catch(e){res.status(500).json({error:e.message});}
});
app.get("/search",async(req,res)=>{
  const{q,k=5}=req.query;
  if(!q)return res.status(400).json({error:"q required"});
  try{const chunks=await retrieve(q,parseInt(k));res.json({query:q,results:chunks.map(c=>({content:c.content,score:c.rel.toFixed(3),table:c.table}))});}
  catch(e){res.status(500).json({error:e.message});}
});
app.get("/schema",(_req,res)=>res.json({schema:schemaText(),tables:Object.keys(tableInfo)}));

/* ═══════════════════════════════════════════════════════════════
   FLOW MANAGEMENT
═══════════════════════════════════════════════════════════════ */
app.get("/flows/reload",async(req,res)=>{try{await loadFlows();res.json({ok:true,count:flowsCache.length});}catch(e){res.status(500).json({error:e.message});}});
app.get("/flows",async(req,res)=>{try{const rows=await dbQuery("SELECT id,flow_name,triggers,priority,is_active,hit_count,created_at FROM chat_flows ORDER BY priority DESC");res.json({flows:rows,cached:flowsCache.length});}catch(e){res.status(500).json({error:e.message});}});
app.patch("/flows/:id/toggle",async(req,res)=>{try{await pool.execute("UPDATE chat_flows SET is_active=IF(is_active=1,0,1) WHERE id=?",[req.params.id]);await loadFlows();res.json({ok:true});}catch(e){res.status(500).json({error:e.message});}});
app.post("/flows/reset-hits",async(req,res)=>{try{await pool.execute("UPDATE chat_flows SET hit_count=0");res.json({ok:true});}catch(e){res.status(500).json({error:e.message});}});

/* ═══════════════════════════════════════════════════════════════
   ★★★  POST /chat  — v7.0 Pipeline  ★★★

   DECISION TREE (in priority order):

   1.  Small talk              → polite reply
   2.  Data guard              → nudge to /ingest
   3.  Reset ctx               → clear person context
   4.  PENDING — one_or_all    → user replied "all" or a name
   5.  PENDING — name_only     → user replied with a name
   6.  AMBIGUOUS query         → ask "specific or all?" immediately
   7.  INDIVIDUAL query:
       a) Name already in question → set ctx, run query immediately
       b) ctx already set          → run query immediately
       c) No name, no ctx          → ASK NAME FIRST, store pending
   8.  Filtered BULK           → SQL with WHERE, no name needed
   9.  Name-only input         → set ctx, show full record
   10. Flow engine             → chat_flows table matches
   11. Table dump              → "show all X" single table
   12. SQL engine              → analytics / joins / filters
   13. RAG engine              → semantic search fallback
   14. Honest fallback         → graceful "nothing found"

   ID MASKING: All tableData is cleaned via resolveIds() before sending.
═══════════════════════════════════════════════════════════════ */
app.post("/chat", async (req, res) => {
  try {
    const { question="", history=[], sessionId="default" } = req.body;
    const q = question.trim();
    if (!q) return res.status(400).json({ error:"question required" });

    /* ── 1. SMALL TALK ──────────────────────────────────────────── */
    if (isSmallTalk(q)) {
      return res.json({ answer:smallTalkReply(q), nextOptions:rootMenu(), personContext:getCtx(sessionId)?{name:getCtx(sessionId).name}:null });
    }

    /* ── 2. DATA GUARD ──────────────────────────────────────────── */
    const [[{cnt}]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    if (!cnt) return res.json({ answer:"No data ingested yet. Please POST /ingest first.", nextOptions:null });

    /* ── 3. RESET ───────────────────────────────────────────────── */
    if (wantsReset(q)) {
      clearCtx(sessionId);
      sessionMap.delete(sessionId);
      sessionMap.delete(sessionId+":pending");
      return res.json({ answer:"Context cleared! What would you like to know?", nextOptions:rootMenu(), personContext:null });
    }

    let ctx = getCtx(sessionId);

    /* ── 4 & 5. PENDING RESOLUTION ──────────────────────────────── */
    const pending = sessionMap.get(sessionId+":pending");
    if (pending) {
      sessionMap.delete(sessionId+":pending");

      /* ── 4. one_or_all pending ── */
      if (pending.type === "one_or_all") {
        const lo = q.toLowerCase().trim();
        const wantsAll = /^(all|all students|everyone|every student|all of them|for all|show all)$/i.test(lo)
                      || lo === "all";
        if (wantsAll) {
          // Run for all — no person filter
          const result = await runSQL(pending.originalQ, null);
          if (result?.rows.length > 0) {
            return res.json({
              answer:      `Here is the data for all students:`,
              tableData:   { columns:result.columns, rows:result.rows.slice(0,150) },
              nextOptions: rootMenu(),
              meta:        { engine:"sql_all" },
            });
          }
          // RAG fallback
          const chunks = await retrieve(pending.originalQ, 10);
          if (chunks.length) {
            const blk = chunks.map(c=>`[${c.table}]:\n${c.content}`).join("\n\n");
            const ans = await llm("Answer using only the Data Context. No markdown.", `Data Context:\n${blk}\n\nQuestion: ${pending.originalQ}\n\nAnswer:`, { maxTokens:500, temp:0.15 });
            return res.json({ answer:ans, nextOptions:rootMenu(), meta:{ engine:"rag_all" } });
          }
          return res.json({ answer:"No records found.", nextOptions:rootMenu() });
        }
        // Treat as a name
        const nm = await detectNameInQuestion(q) || await (async ()=>{
          const pTables=personTables(); if(!pTables.length) return null;
          const tk=pTables[0],nc=findNameCol(tk),m=await matchName(tk,nc,q);
          return m?{tableKey:tk,nameCol:nc,name:m}:null;
        })();
        if (nm) {
          setCtx(sessionId,nm); ctx=getCtx(sessionId);
          const r = await runIndividualQuery(pending.originalQ, ctx, sessionId);
          return res.json({ ...r, meta:{ engine:"sql_one_or_all" } });
        }
        // Name not found — ask again
        const askR = await buildAskNameResponse(sessionId, pending.originalQ, "one_or_all");
        if (askR) return res.json({ ...askR, answer:`Couldn't find "${q}". ${askR.answer}` });
      }

      /* ── 5. name_only pending ── */
      if (pending.type === "name_only") {
        const nm = await detectNameInQuestion(q) || await (async ()=>{
          const pTables=personTables(); if(!pTables.length) return null;
          const tk=pTables[0],nc=findNameCol(tk),m=await matchName(tk,nc,q);
          return m?{tableKey:tk,nameCol:nc,name:m}:null;
        })();
        if (nm) {
          setCtx(sessionId,nm); ctx=getCtx(sessionId);
          const r = await runIndividualQuery(pending.originalQ, ctx, sessionId);
          return res.json({ ...r, meta:{ engine:"sql_name_resolved" } });
        }
        const askR = await buildAskNameResponse(sessionId, pending.originalQ, "name_only");
        if (askR) return res.json({ ...askR, answer:`Couldn't find "${q}". ${askR.answer}` });
      }
    }

    /* ── 6. AMBIGUOUS — ask "specific or all?" ──────────────────── */
    if (isAmbiguous(q) && !ctx) {
      const askR = await buildAskNameResponse(sessionId, q, "one_or_all");
      if (askR) return res.json(askR);
    }

    /* ── 7. INDIVIDUAL — about one specific person ──────────────── */
    if (isIndividual(q)) {
      const pTables = personTables();
      if (pTables.length) {
        const tk = pTables[0];
        const nc = findNameCol(tk);

        // 7a. Name already IN the question
        const inQuestion = await matchName(tk, nc, q);
        if (inQuestion) {
          setCtx(sessionId, { tableKey:tk, nameCol:nc, name:inQuestion });
          ctx = getCtx(sessionId);
          console.log(`  7a. Name detected in question: "${inQuestion}"`);
          // fall-through to SQL/RAG below
        }
        // 7b. Context already set from previous turn
        else if (ctx) {
          console.log(`  7b. Using existing ctx: "${ctx.name}"`);
          // fall-through
        }
        // 7c. ★ No name, no ctx — ASK NAME FIRST, immediately
        else {
          console.log(`  7c. Individual query, no name → asking name first`);
          const askR = await buildAskNameResponse(sessionId, q, "name_only");
          if (askR) return res.json(askR);
        }
      }
    }

    /* ── 8. FILTERED BULK — e.g. "dropped students" ─────────────── */
    // Falls through — no name injected, SQL handles WHERE clause

    /* ── 9. NAME-ONLY INPUT ─────────────────────────────────────── */
    if (!ctx && !isBulk(q) && !isGeneral(q)) {
      const pTables = personTables();
      if (pTables.length) {
        const tk = pTables[0], nc = findNameCol(tk);
        const matched = await matchName(tk, nc, q);
        if (matched && q.trim().split(/\s+/).length <= 4 && q.toLowerCase().trim() === matched.toLowerCase().trim()) {
          setCtx(sessionId, { tableKey:tk, nameCol:nc, name:matched });
          ctx = getCtx(sessionId);
          const td = await rawFetch(tk, nc, matched);
          return res.json({
            answer:        `Got it! Showing records for "${matched}". Ask about their fees, attendance, results, or anything else.`,
            tableData:     td,
            nextOptions:   studentMenu(matched),
            personContext: { name:matched, table:tk },
          });
        }
      }
    }

    /* ── 10. FLOW ENGINE ────────────────────────────────────────── */
    await ensureFlows();
    const flow = matchFlow(q);
    if (flow) {
      console.log(`  FLOW: "${flow.name}" (id=${flow.id})`);
      const fr = await executeFlow(flow, ctx);
      return res.json({
        answer:        fr.answer,
        tableData:     fr.tableData   || null,
        nextOptions:   fr.next       || rootMenu(),
        personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
        meta: { engine:"flow", flow:flow.name },
      });
    }

    /* ── 11. TABLE DUMP ─────────────────────────────────────────── */
    const intent = routeIntent(q);
    if (intent === "table_dump") {
      const key = detectTableName(q);
      if (key) {
        let fc=null, fv=null;
        if (ctx && isIndividual(q)) {
          fc = tableInfo[key]?.columns.find(c=>NAME_COLS.has(c.name.toLowerCase()))?.name||null;
          fv = ctx.name;
        }
        const td = await rawFetch(key, fc, fv);
        if (td?.rows?.length) {
          return res.json({
            answer:        `Here is the "${tableInfo[key].realName}" data${fv?` for "${fv}"`:""}  —  ${td.rows.length} record(s).`,
            tableData:     td,
            nextOptions:   nextOpts(q,sessionId),
            personContext: ctx ? { name:ctx.name, table:ctx.tableKey } : null,
          });
        }
        return res.json({ answer:`The "${tableInfo[key].realName}" table has no records yet.`, tableData:null, nextOptions:nextOpts(q,sessionId), personContext:ctx?{name:ctx.name,table:ctx.tableKey}:null });
      }
    }

    /* ── 12. SQL ENGINE ─────────────────────────────────────────── */
    if (intent === "sql" || intent === "table_dump") {
      // For bulk queries, never inject person ctx
      const sqlCtx = (ctx && !isBulk(q)) ? ctx : null;
      const result = await runSQL(q, sqlCtx);

      if (result?.rows.length > 0) {
        const single = result.rows.length === 1 && result.columns.length === 1;
        if (single) {
          const val = Object.values(result.rows[0])[0];
          const col = result.columns[0].replace(/_/g," ");
          const answer = await llm(
            "Answer in one plain sentence with the exact value. No markdown.",
            `User asked: "${q}". DB: ${col} = ${val}. Answer:`,
            { maxTokens:150, temp:0.1 }
          );
          return res.json({ answer, nextOptions:nextOpts(q,sessionId), personContext:ctx?{name:ctx.name,table:ctx.tableKey}:null, meta:{engine:"sql",sql:result.sql} });
        }
        return res.json({
          answer:        `Found ${result.rows.length} record(s).`,
          tableData:     { columns:result.columns, rows:result.rows.slice(0,150) },
          nextOptions:   nextOpts(q,sessionId),
          personContext: ctx?{name:ctx.name,table:ctx.tableKey}:null,
          meta:          { engine:"sql", sql:result.sql, rows:result.rows.length },
        });
      }

      if (result && result.rows.length === 0) {
        const who = ctx ? ` for "${ctx.name}"` : "";
        return res.json({
          answer:      `No records found${who} matching that query.`,
          nextOptions: nextOpts(q,sessionId),
          personContext: ctx?{name:ctx.name,table:ctx.tableKey}:null,
          meta:{ engine:"sql_empty", sql:result.sql },
        });
      }
      // null → generation failed → fall through to RAG
    }

    /* ── 13. RAG ENGINE ─────────────────────────────────────────── */
    const sq     = ctx ? `${ctx.name} ${q}` : q;
    const chunks = await retrieve(sq, 10);

    const reranked = ctx
      ? [...chunks.filter(c=>c.content.toLowerCase().includes(ctx.name.toLowerCase())),
         ...chunks.filter(c=>!c.content.toLowerCase().includes(ctx.name.toLowerCase()))].slice(0,10)
      : chunks;

    /* ── 14. HONEST FALLBACK ────────────────────────────────────── */
    if (!reranked.length) {
      return res.json({
        answer:      "I couldn't find relevant information for that query. Try rephrasing or pick a topic from the menu.",
        nextOptions: rootMenu(),
        personContext: ctx?{name:ctx.name,table:ctx.tableKey}:null,
        meta:{ engine:"fallback" },
      });
    }

    const ctxBlock = reranked.map(c=>`[${c.table} | ${(c.rel*100).toFixed(0)}% match]:\n${c.content}`).join("\n\n");
    const histBlock = history.slice(-4).map(m=>(m.role==="user"?"User":"Assistant")+": "+m.content).join("\n");
    const personNote = ctx ? `\nIMPORTANT: The user is asking about "${ctx.name}". Use ONLY data for this person.\n` : "";

    const SYSTEM = `You are an accurate, helpful database assistant for a coaching center.

DATABASE SCHEMA:
${schemaText(2000)}
${personNote}
RULES:
1. Answer ONLY using the Data Context. Never invent data.
2. Quote actual values, names, numbers.
3. Match any filters in the question (pending/active/dropped).
4. If answer not in context: "I don't have that specific information."
5. No markdown. Plain sentences or numbered list.
6. Include currency/units where visible.
7. Never mention raw IDs. Use names only.
${contactStr(meta.contact) ? `8. For contact: ${contactStr(meta.contact)}` : ""}`;

    const USER = `${histBlock?"Recent conversation:\n"+histBlock+"\n\n":""}Data Context:\n${ctxBlock}\n\nQuestion: ${q}\n\nAnswer:`;
    const answer = await llm(SYSTEM, USER, { maxTokens:700, temp:0.15 });

    return res.json({
      answer,
      nextOptions:   nextOpts(q,sessionId),
      personContext: ctx?{name:ctx.name,table:ctx.tableKey}:null,
      meta:{ engine:"rag", topScore:+(reranked[0]?.rel||0).toFixed(3), chunks:reranked.length },
    });

  } catch(e) {
    console.error("Chat error:", e);
    res.status(500).json({ error:"Chat failed: "+e.message });
  }
});

/* ═══════════════════════════════════════════════════════════════
   STATUS / STATS
═══════════════════════════════════════════════════════════════ */
app.get("/status", async (req,res) => {
  try {
    const [[{cnt}]] = await pool.execute("SELECT COUNT(*) AS cnt FROM rag_embeddings");
    res.json({
      ready:cnt>0, sourceName:meta.sourceName||null, totalChunks:cnt,
      ingestedAt:meta.ingestedAt||null, welcomeMessage:meta.welcome||"Hello! How can I help?",
      menuTree:meta.menuTree||[], activeFlows:flowsCache.length,
      tables:Object.keys(tableInfo).map(k=>({ name:tableInfo[k].realName, rows:tableInfo[k].rowCount, columns:tableInfo[k].columns.map(c=>c.name) })),
    });
  } catch { res.json({ ready:false, totalChunks:0, welcomeMessage:"Hello!", menuTree:[], activeFlows:0 }); }
});
app.get("/stats", async (req,res) => {
  try {
    const rows = await dbQuery("SELECT source_table, COUNT(*) AS chunks FROM rag_embeddings GROUP BY source_table ORDER BY source_table");
    res.json({ tables:rows, ingestedAt:meta.ingestedAt, totalChunks:meta.totalChunks, activeFlows:flowsCache.length });
  } catch(e) { res.status(500).json({error:e.message}); }
});

/* ═══════════════════════════════════════════════════════════════
   START
═══════════════════════════════════════════════════════════════ */
async function start() {
  await testConnection();
  await initEmbedder();
  try { await loadMeta();   } catch { console.log("  No metadata yet."); }
  try { await loadSchema(); } catch(e) { console.log("  Schema load skipped:", e.message); }
  try { await loadFlows();  } catch(e) { console.log("  Flow load skipped:", e.message); }
  setInterval(()=>loadFlows().catch(e=>console.warn("  Flow refresh failed:",e.message)), FLOW_CACHE_MS);

  app.listen(PORT, () => {
    console.log(`\n🚀  http://localhost:${PORT}`);
    console.log("─────────────────────────────────────────────────────");
    console.log("  POST   /setup             — create tables (once)");
    console.log("  POST   /ingest            — embed + build menu");
    console.log("  POST   /insert            — upsert single row");
    console.log("  DELETE /embedding         — remove one embedding");
    console.log("  DELETE /embeddings/all    — wipe all embeddings");
    console.log("  GET    /search?q=...      — test vector retrieval");
    console.log("  GET    /schema            — view schema context");
    console.log("  POST   /chat              — main chat endpoint");
    console.log("  GET    /status            — widget status");
    console.log("  GET    /stats             — per-table chunk counts");
    console.log("  GET    /flows             — list flows");
    console.log("  GET    /flows/reload      — refresh flow cache");
    console.log("  PATCH  /flows/:id/toggle  — enable/disable a flow");
    console.log("  POST   /flows/reset-hits  — reset hit counts");
    console.log("─────────────────────────────────────────────────────");
    console.log(`  Model: ${GROQ_MODEL}`);
    console.log(`  DB:    ${process.env.MYSQL_DATABASE}@${process.env.MYSQL_HOST||"localhost"}`);
    console.log(`  Flows: ${flowsCache.length}\n`);
  });
}

start();