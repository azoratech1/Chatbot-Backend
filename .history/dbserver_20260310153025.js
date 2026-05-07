/**
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║   PostgreSQL + pgvector RAG Server — Guided Menu Flow           ║
 * ║                                                                  ║
 * ║  Same guided question tree as server.js (PDF version)           ║
 * ║  but data comes from Postgres tables instead of a PDF.          ║
 * ║  100% compatible with ChatWidget.jsx — no frontend changes.     ║
 * ║                                                                  ║
 * ║  SETUP:                                                          ║
 * ║    1. npm install pg groq-sdk @xenova/transformers               ║
 * ║                   dotenv express cors                            ║
 * ║    2. In your Postgres DB run once:                              ║
 * ║         CREATE EXTENSION IF NOT EXISTS vector;                   ║
 * ║    3. .env:                                                      ║
 * ║         DATABASE_URL=postgres://user:pass@host:5432/db           ║
 * ║         GROQ_API_KEY=your_key_here                               ║
 * ║    4. node server-postgres.js                                    ║
 * ║    5. POST /setup    — create tables (run once)                  ║
 * ║    6. POST /ingest   — embed DB data + build menu tree           ║
 * ╚══════════════════════════════════════════════════════════════════╝
 */

import express  from "express";
import cors     from "cors";
import dotenv   from "dotenv";
import pg       from "pg";
import { pipeline } from "@xenova/transformers";
import Groq     from "groq-sdk";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

/* ══════════════════════════════════════
   DATABASE
══════════════════════════════════════ */
const pool = new pg.Pool({
  connectionString: process.env.DATABASE_URL,
  ssl: process.env.DATABASE_SSL === "true" ? { rejectUnauthorized: false } : false,
});

pool.connect((err, client, release) => {
  if (err) console.error("DB connection failed:", err.message);
  else { release(); console.log("Database connected"); }
});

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
   EMBEDDER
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
   Tracks where each user is in the menu tree.
   Key = sessionId sent by ChatWidget.jsx
══════════════════════════════════════ */
const sessionState = new Map();

function getSessionState(sessionId) {
  return sessionState.get(sessionId) || { depth: "root", topicIndex: null, childIndex: null };
}

/* ══════════════════════════════════════
   DB HELPERS
══════════════════════════════════════ */
async function saveMetaToDB(meta) {
  await pool.query(`
    INSERT INTO rag_metadata (key, value)
    VALUES ('source_meta', $1)
    ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
  `, [JSON.stringify(meta)]);
}

async function loadMetaFromDB() {
  const result = await pool.query(`SELECT value FROM rag_metadata WHERE key = 'source_meta'`);
  if (result.rows.length > 0) {
    sourceMeta = result.rows[0].value;
    console.log("Loaded source metadata from DB.");
  }
}

async function insertChunk(content, embedding, sourceTable, sourceId, meta = {}) {
  await pool.query(`
    INSERT INTO rag_embeddings (content, embedding, source_table, source_id, meta)
    VALUES ($1, $2::vector, $3, $4, $5)
  `, [content, JSON.stringify(embedding), sourceTable, String(sourceId), JSON.stringify(meta)]);
}

async function retrieveChunks(question, topK = 8) {
  const qVec = await getEmbedding(question);
  const result = await pool.query(`
    SELECT content, source_table, source_id, meta,
           1 - (embedding <=> $1::vector) AS score
    FROM rag_embeddings
    ORDER BY embedding <=> $1::vector
    LIMIT $2
  `, [JSON.stringify(qVec), topK]);
  return result.rows;
}

/* ══════════════════════════════════════
   CONTACT HELPERS
══════════════════════════════════════ */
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

/* ══════════════════════════════════════════════════════════
   MENU TREE BUILDER
   Reads data preview, uses Groq to extract topics + sub-items.
   Produces a 2-level tree: Topic > Children
   e.g. Courses > PTE / IELTS / NAATI
══════════════════════════════════════════════════════════ */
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

/* ══════════════════════════════════════════════════════════
   MENU NAVIGATION
   Exact-matches the question to the tree, returns next options
══════════════════════════════════════════════════════════ */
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

/* ══════════════════════════════════════════════════════════
   POST /setup
   Creates pgvector extension + tables + HNSW index.
   Run once. Safe to re-run (IF NOT EXISTS).
══════════════════════════════════════════════════════════ */
app.post("/setup", async (req, res) => {
  try {
    await pool.query(`CREATE EXTENSION IF NOT EXISTS vector`);
    await pool.query(`
      CREATE TABLE IF NOT EXISTS rag_embeddings (
        id           SERIAL PRIMARY KEY,
        content      TEXT        NOT NULL,
        embedding    vector(384) NOT NULL,
        source_table TEXT,
        source_id    TEXT,
        meta         JSONB DEFAULT '{}'
      )
    `);
    await pool.query(`
      CREATE INDEX IF NOT EXISTS rag_embeddings_hnsw
      ON rag_embeddings
      USING hnsw (embedding vector_cosine_ops)
      WITH (m = 16, ef_construction = 64)
    `);
    await pool.query(`
      CREATE TABLE IF NOT EXISTS rag_metadata (
        key   TEXT PRIMARY KEY,
        value JSONB
      )
    `);
    res.json({ ok: true, message: "Tables and index created." });
  } catch (err) {
    console.error("Setup error:", err);
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════
   POST /ingest
   Reads Postgres tables, embeds all rows, builds guided menu.

   Body (optional):
   {
     "clearExisting": true,
     "tables": ["courses", "faqs"]   omit to ingest ALL tables
   }

   TO ADD A NEW TABLE: copy any block and adapt column names.
══════════════════════════════════════════════════════════ */
app.post("/ingest", async (req, res) => {
  const { clearExisting = true, tables } = req.body;

  try {
    if (clearExisting) {
      await pool.query("DELETE FROM rag_embeddings");
      console.log("Cleared existing embeddings.");
    }

    let totalChunks    = 0;
    let allPreviewText = "";

    /* ─── BLOCK 1: PRODUCTS ─────────────────────────────────────
       Columns: id, name, description, price, category, stock_qty
    ────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("products")) {
      const rows = await pool.query(`
        SELECT id, name, description, price, category, stock_qty
        FROM products WHERE active = true ORDER BY id
      `);
      console.log(`Ingesting ${rows.rows.length} products...`);
      for (const row of rows.rows) {
        const text =
          `Product: ${row.name}. Category: ${row.category}. Price: $${row.price}. ` +
          `Stock: ${row.stock_qty} units. Description: ${row.description}`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "products", row.id, {
          name: row.name, price: row.price, category: row.category,
        });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }

    /* ─── BLOCK 2: COURSES ──────────────────────────────────────
       Columns: id, title, description, duration, price, instructor
    ────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("courses")) {
      const rows = await pool.query(`
        SELECT id, title, description, duration, price, instructor
        FROM courses ORDER BY id
      `);
      console.log(`Ingesting ${rows.rows.length} courses...`);
      for (const row of rows.rows) {
        const text =
          `Course: ${row.title}. Instructor: ${row.instructor}. ` +
          `Duration: ${row.duration}. Price: $${row.price}. About: ${row.description}`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "courses", row.id, {
          title: row.title, instructor: row.instructor, price: row.price,
        });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }

    /* ─── BLOCK 3: FAQS ─────────────────────────────────────────
       Columns: id, question, answer, category
    ────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("faqs")) {
      const rows = await pool.query(`
        SELECT id, question, answer, category FROM faqs ORDER BY id
      `);
      console.log(`Ingesting ${rows.rows.length} FAQs...`);
      for (const row of rows.rows) {
        const text = `Question: ${row.question} Answer: ${row.answer} Category: ${row.category}`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "faqs", row.id, {
          question: row.question, category: row.category,
        });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }

    /* ─── BLOCK 4: STAFF ────────────────────────────────────────
       Columns: id, name, role, email, phone, department
    ────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("staff")) {
      const rows = await pool.query(`
        SELECT id, name, role, email, phone, department
        FROM staff WHERE active = true ORDER BY department, name
      `);
      console.log(`Ingesting ${rows.rows.length} staff records...`);
      for (const row of rows.rows) {
        const text =
          `Staff: ${row.name}. Role: ${row.role}. Department: ${row.department}. ` +
          `Email: ${row.email}. Phone: ${row.phone}`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "staff", row.id, {
          name: row.name, role: row.role, email: row.email, phone: row.phone,
        });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }

    /* ─── BLOCK 5: SERVICES ─────────────────────────────────────
       Columns: id, name, description, price, duration
    ────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("services")) {
      const rows = await pool.query(`
        SELECT id, name, description, price, duration FROM services ORDER BY id
      `);
      console.log(`Ingesting ${rows.rows.length} services...`);
      for (const row of rows.rows) {
        const text =
          `Service: ${row.name}. Price: $${row.price}. ` +
          `Duration: ${row.duration}. Description: ${row.description}`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "services", row.id, {
          name: row.name, price: row.price,
        });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }

    /* ─── BLOCK 6: TESTIMONIALS ─────────────────────────────────
       Columns: id, author, content, rating, course_name
    ────────────────────────────────────────────────────────── */
    if (!tables || tables.includes("testimonials")) {
      const rows = await pool.query(`
        SELECT id, author, content, rating, course_name
        FROM testimonials ORDER BY rating DESC
      `);
      console.log(`Ingesting ${rows.rows.length} testimonials...`);
      for (const row of rows.rows) {
        const text =
          `Review by ${row.author} for ${row.course_name}. ` +
          `Rating: ${row.rating}/5. "${row.content}"`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "testimonials", row.id, {
          author: row.author, rating: row.rating, course_name: row.course_name,
        });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }

    /* ─── ADD YOUR OWN TABLE — copy this block ──────────────────
    if (!tables || tables.includes("YOUR_TABLE")) {
      const rows = await pool.query(`SELECT id, col1, col2 FROM YOUR_TABLE`);
      console.log(`Ingesting ${rows.rows.length} YOUR_TABLE rows...`);
      for (const row of rows.rows) {
        const text = `col1: ${row.col1}. col2: ${row.col2}`;
        const embedding = await getEmbedding(text);
        await insertChunk(text, embedding, "YOUR_TABLE", row.id, { ...row });
        totalChunks++;
        if (allPreviewText.length < 1500) allPreviewText += text + " ";
      }
    }
    ────────────────────────────────────────────────────────── */

    if (totalChunks === 0) {
      return res.status(400).json({
        error: "No rows ingested. Check table names are correct and contain data.",
      });
    }

    const previewText = allPreviewText.slice(0, 1500);
    const contactInfo = extractContactInfo(allPreviewText);

    console.log("Building menu tree...");
    const menuTree = await buildMenuTree(previewText, allPreviewText.slice(0, 5000));

    console.log("Generating welcome message...");
    const welcomeMessage = await generateWelcomeMessage(previewText);

    sourceMeta = {
      sourceName:     tables ? tables.join(", ") : "all tables",
      ingestedAt:     new Date().toISOString(),
      totalChunks,
      welcomeMessage,
      menuTree,
      contactInfo,
      previewText,
    };

    await saveMetaToDB(sourceMeta);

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

/* ══════════════════════════════════════════════════════════
   POST /insert
   Add or update a single row without re-ingesting everything.
   Body: { "table": "products", "id": 42 }
══════════════════════════════════════════════════════════ */
app.post("/insert", async (req, res) => {
  const { table, id } = req.body;
  if (!table || !id) return res.status(400).json({ error: "table and id are required" });

  try {
    await pool.query(
      "DELETE FROM rag_embeddings WHERE source_table = $1 AND source_id = $2",
      [table, String(id)]
    );

    let text = "", meta = {};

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
    } else if (table === "services") {
      const r = await pool.query("SELECT * FROM services WHERE id = $1", [id]);
      if (!r.rows.length) return res.status(404).json({ error: "Row not found" });
      const row = r.rows[0];
      text = `Service: ${row.name}. Price: $${row.price}. Duration: ${row.duration}. Description: ${row.description}`;
      meta = { name: row.name, price: row.price };
    } else {
      return res.status(400).json({ error: `Unknown table: ${table}. Add a handler in /insert.` });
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
    await pool.query(
      "DELETE FROM rag_embeddings WHERE source_table = $1 AND source_id = $2",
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
    const result = await pool.query("DELETE FROM rag_embeddings");
    res.json({ ok: true, deleted: result.rowCount });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* GET /search?q=...&k=5 */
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

/* ══════════════════════════════════════════════════════════
   POST /chat
   Main chat endpoint. Same API as server.js (PDF version).
   ChatWidget.jsx works unchanged.

   Body: { "question": "...", "history": [...], "sessionId": "..." }
══════════════════════════════════════════════════════════ */
app.post("/chat", async (req, res) => {
  try {
    const { question, history = [], sessionId = "default" } = req.body;
    if (!question?.trim()) return res.status(400).json({ error: "question is required" });
    const trimmed = question.trim();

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

    const countResult = await pool.query("SELECT COUNT(*) FROM rag_embeddings");
    if (parseInt(countResult.rows[0].count) === 0) {
      return res.json({ answer: "No data ingested yet. Please run POST /ingest first.", nextOptions: null });
    }

    const topChunks = await retrieveChunks(trimmed, 8);
    const bestScore = topChunks[0] ? parseFloat(topChunks[0].score) : 0;

    const context = topChunks
      .map((c, i) => `[Source: ${c.source_table} | #${i+1}]: ${c.content}`)
      .join("\n\n");

    const historyText = history
      .slice(-6)
      .map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const contactString = buildContactString(sourceMeta.contactInfo);

    const prompt =
      "You are a helpful, friendly, and accurate AI assistant for a business.\n\n" +
      (sourceMeta.sourceName ? `Data source: "${sourceMeta.sourceName}"\n\n` : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the data context provided below.\n" +
      "2. Be conversational, warm, and helpful.\n" +
      "3. If the context has relevant info, answer fully and clearly.\n" +
      "4. If exact info is missing, share the closest related info.\n" +
      (contactString ? "5. For contact queries, end with:" + contactString + "\n" : "") +
      "6. No markdown symbols (*, -, #). Plain prose or numbered lists only.\n" +
      "7. Be concise. Do not repeat the question.\n\n" +
      (historyText ? "Conversation:\n" + historyText + "\n\n" : "") +
      "Data Context:\n" + context +
      "\n\nQuestion: " + trimmed + "\n\nAnswer:";

    const answer = await callGroq(prompt);
    const nextOptions = getNextOptions(trimmed, sessionId);

    res.json({
      answer,
      nextOptions,
      meta: { topScore: bestScore.toFixed(3), chunksUsed: topChunks.length, source: sourceMeta.sourceName || null },
    });
  } catch (err) {
    console.error("Chat error:", err);
    res.status(500).json({ error: "Chat failed: " + err.message });
  }
});

/* ══════════════════════════════════════════════════════════
   GET /status — ChatWidget.jsx calls this on mount
══════════════════════════════════════════════════════════ */
app.get("/status", async (req, res) => {
  try {
    const countResult = await pool.query("SELECT COUNT(*) FROM rag_embeddings");
    res.json({
      ready:          parseInt(countResult.rows[0].count) > 0,
      sourceName:     sourceMeta.sourceName || null,
      totalChunks:    parseInt(countResult.rows[0].count),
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
    const result = await pool.query(`
      SELECT source_table, COUNT(*) AS chunks
      FROM rag_embeddings GROUP BY source_table ORDER BY source_table
    `);
    res.json({ tables: result.rows, meta: sourceMeta });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

/* ══════════════════════════════════════════════════════════
   START SERVER
══════════════════════════════════════════════════════════ */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await initEmbedder();
  try { await loadMetaFromDB(); }
  catch (err) { console.log("No metadata yet — run /setup then /ingest."); }

  app.listen(PORT, () => {
    console.log(`\nServer running on http://localhost:${PORT}\n`);
    console.log("Endpoints:");
    console.log("  POST   /setup           — create tables + index (run once)");
    console.log("  POST   /ingest          — embed DB data + build guided menu");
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