import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer";
import { pipeline } from "@xenova/transformers";
import * as pdfjsLib from "pdfjs-dist/legacy/build/pdf.mjs";
import fs from "fs";
import Groq from "groq-sdk";

dotenv.config();

pdfjsLib.GlobalWorkerOptions.disableWorker = true;

const app = express();
app.use(cors());
app.use(express.json());

const VECTOR_FILE = "./vectorStore.json";
const UPLOADS_DIR = "./uploads";
if (!fs.existsSync(UPLOADS_DIR)) fs.mkdirSync(UPLOADS_DIR);

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

async function callGroq(prompt, maxTokens = 1000) {
  const result = await groq.chat.completions.create({
    model: "llama-3.3-70b-versatile",
    messages: [{ role: "user", content: prompt }],
    max_tokens: maxTokens,
  });
  return result.choices[0].message.content.trim();
}

let embedder;
async function initEmbedder() {
  console.log("Loading embedding model...");
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  console.log("Embedding model loaded.");
}
async function getEmbedding(text) {
  const output = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(output.data);
}

let vectors = [];
let pdfMetadata = {
  fileName: null, uploadedAt: null, totalChunks: 0, totalPages: 0,
  welcomeMessage: null, menuTree: [],
  contactInfo: { emails: [], phones: [] }, previewText: "",
};

function saveVectors() {
  fs.writeFileSync(VECTOR_FILE, JSON.stringify({ vectors, pdfMetadata }));
  console.log("Saved " + vectors.length + " vectors.");
}
function loadVectors() {
  if (fs.existsSync(VECTOR_FILE)) {
    const data = JSON.parse(fs.readFileSync(VECTOR_FILE));
    vectors = data.vectors || [];
    pdfMetadata = data.pdfMetadata || {};
    console.log("Loaded " + vectors.length + " vectors.");
  }
}

function extractContactInfo(fullText) {
  const emailRegex = /[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g;
  const phoneRegex = /(\+?\d{1,3}[\s\-.]?)?(\(?\d{2,4}\)?[\s\-.]?)(\d{3,4}[\s\-.]?\d{3,4}[\s\-.]?\d{0,4})/g;
  const emails = [...new Set(fullText.match(emailRegex) || [])].slice(0, 3);
  const rawPhones = fullText.match(phoneRegex) || [];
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

// Builds a 2-level menu tree from document content
async function buildMenuTree(previewText, fullText) {
  const topicsPrompt =
    "You are analyzing a business document. Identify the 4-6 most important MAIN TOPICS a user would want to ask about.\n\n" +
    "Return ONLY a JSON array of objects. Each object must have:\n" +
    "  - label: short display name (2-4 words, e.g. 'Courses Offered', 'Fees & Pricing')\n" +
    "  - query: the full question to ask the AI about this topic\n\n" +
    "No markdown, no explanation, just the raw JSON array.\n" +
    "Example: [{\"label\":\"Courses Offered\",\"query\":\"What courses are offered?\"},{\"label\":\"Course Fees\",\"query\":\"What are the fees for each course?\"}]\n\n" +
    "Document content:\n" + previewText.slice(0, 2000) + "\n\nJSON array:";

  let topicsRaw = await callGroq(topicsPrompt, 600);
  topicsRaw = topicsRaw.replace(/```json|```/gi, "").trim();

  let topics = [];
  try {
    topics = JSON.parse(topicsRaw);
    if (!Array.isArray(topics)) topics = [];
  } catch (e) {
    console.error("Topics parse error:", e.message);
    topics = [
      { label: "Courses", query: "What courses are offered?" },
      { label: "Fees", query: "What are the fees?" },
      { label: "Enrollment", query: "How do I enroll?" },
      { label: "Contact", query: "What are the contact details?" },
    ];
  }

  const menuTree = [];
  for (const topic of topics.slice(0, 6)) {
    const childPrompt =
      "For the topic '" + topic.label + "' in this document, identify 2-5 specific sub-items.\n\n" +
      "Return ONLY a JSON array of objects with:\n" +
      "  - label: short name (e.g. 'PTE Academic', 'IELTS')\n" +
      "  - query: full question about this specific item\n\n" +
      "If no clear sub-items exist, return []. No markdown, just JSON.\n\n" +
      "Document:\n" + fullText.slice(0, 3000) +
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

  console.log("Menu tree:", JSON.stringify(menuTree, null, 2));
  return menuTree;
}

async function generateWelcomeMessage(previewText) {
  const prompt =
    "Write a SHORT warm welcome for a chat assistant. Max 2 sentences. " +
    "First: greet and say what it can help with. Second: invite them to choose a topic. " +
    "No bullets or symbols. Under 30 words.\n\nDocument preview:\n" + previewText + "\n\nWelcome:";
  let msg = await callGroq(prompt, 200);
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  msg = sentences.slice(0, 2).join(" ").trim();
  const words = msg.split(/\s+/);
  if (words.length > 35) msg = words.slice(0, 35).join(" ").trimEnd().replace(/[,;]$/, "") + ".";
  return msg;
}

async function extractTextFromPDF(filePath) {
  const data = new Uint8Array(fs.readFileSync(filePath));
  const pdf = await pdfjsLib.getDocument({ data }).promise;
  const pages = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const text = content.items.map(item => item.str).join(" ").trim();
    if (text.length > 0) pages.push({ pageNum: i, text });
  }
  return pages;
}

function chunkTextWithOverlap(pages, chunkSize = 400, overlapSize = 80) {
  const chunks = [];
  for (const { pageNum, text } of pages) {
    const words = text.split(/\s+/);
    if (words.length < 20) continue;
    let start = 0;
    while (start < words.length) {
      const end = Math.min(start + chunkSize, words.length);
      const chunk = words.slice(start, end).join(" ").trim();
      if (chunk.length > 60) chunks.push({ text: chunk, page: pageNum });
      if (end === words.length) break;
      start += chunkSize - overlapSize;
    }
  }
  return chunks;
}

function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; normA += a[i]*a[i]; normB += b[i]*b[i]; }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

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
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q)) return pdfMetadata.welcomeMessage || "Hello! How can I help you today?";
  if (/how are you/.test(q)) return "Doing great, thanks! How can I help you today?";
  if (/thanks|thank you|thx|ty/.test(q)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye|see you|cya/.test(q)) return "Goodbye! Come back anytime.";
  return "Got it! Choose a topic from the menu or ask me anything.";
}

async function retrieveChunks(question, topK = 8) {
  const qVec = await getEmbedding(question);
  const scored = vectors.map(v => ({ score: cosineSimilarity(qVec, v.embedding), text: v.text, page: v.page }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

// Track per-session conversation state (keyed by a session id from client)
// state: { depth: "root"|"topic"|"child", topicIndex, childIndex }
const sessionState = new Map();

function getSessionState(sessionId) {
  return sessionState.get(sessionId) || { depth: "root", topicIndex: null, childIndex: null };
}

function findMatchInTree(question) {
  const tree = pdfMetadata.menuTree;
  if (!tree?.length) return { level: null };

  const q = question.toLowerCase();

  // Exact match against child queries first (most specific)
  for (let ti = 0; ti < tree.length; ti++) {
    const topic = tree[ti];
    for (let ci = 0; ci < (topic.children || []).length; ci++) {
      const child = topic.children[ci];
      // Compare the query that was sent — if it matches a child query exactly, we know the level
      if (child.query.toLowerCase() === q || child.label.toLowerCase() === q) {
        return { level: "child", topicIndex: ti, childIndex: ci };
      }
    }
  }

  // Match against topic queries
  for (let ti = 0; ti < tree.length; ti++) {
    const topic = tree[ti];
    if (topic.query.toLowerCase() === q || topic.label.toLowerCase() === q) {
      return { level: "topic", topicIndex: ti };
    }
  }

  return { level: null };
}

function getNextOptions(question, sessionId) {
  const tree = pdfMetadata.menuTree;
  if (!tree?.length) return null;

  const match = findMatchInTree(question);
  const state = getSessionState(sessionId);

  // User clicked a child item → they've drilled all the way in
  // Show: other children of same topic (so they can explore siblings)
  if (match.level === "child") {
    const topic = tree[match.topicIndex];
    sessionState.set(sessionId, { depth: "child", topicIndex: match.topicIndex, childIndex: match.childIndex });

    // Build contextual follow-up options for THIS specific child
    // These are NOT siblings — they are logical next questions about this item
    const child = topic.children[match.childIndex];
    const otherChildren = topic.children.filter((_, i) => i !== match.childIndex);

    return {
      type: "child_detail",
      parentLabel: topic.label,
      currentItem: child.label,
      // Show other items in this topic so user can compare
      options: otherChildren.length
        ? otherChildren.map(c => ({ label: c.label, query: c.query }))
        : tree.map(t => ({ label: t.label, query: t.query })),
      showBackToMenu: true,
    };
  }

  // User clicked a top-level topic → show its children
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

  // User typed a freeform question — use previous state as context
  if (state.depth === "child" && state.topicIndex !== null) {
    // They were looking at a specific item — show other items in same topic
    const topic = tree[state.topicIndex];
    const otherChildren = (topic.children || []).filter((_, i) => i !== state.childIndex);
    if (otherChildren.length) {
      return {
        type: "child_detail",
        parentLabel: topic.label,
        options: otherChildren.map(c => ({ label: c.label, query: c.query })),
        showBackToMenu: true,
      };
    }
  }

  if (state.depth === "topic" && state.topicIndex !== null) {
    // They were in a topic — show its children still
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

  // Default — main menu
  sessionState.set(sessionId, { depth: "root", topicIndex: null, childIndex: null });
  return {
    type: "menu",
    options: tree.map(t => ({ label: t.label, query: t.query })),
    showBackToMenu: false,
  };
}

const storage = multer.diskStorage({
  destination: UPLOADS_DIR,
  filename: (req, file, cb) => cb(null, Date.now() + "-" + file.originalname),
});
const upload = multer({ storage });

app.post("/upload", upload.single("pdf"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });
    console.log("Processing: " + req.file.originalname);
    vectors = [];
    const pages = await extractTextFromPDF(req.file.path);
    const chunks = chunkTextWithOverlap(pages);
    const limited = chunks.slice(0, 200);
    console.log("Embedding " + limited.length + " chunks...");
    for (const chunk of limited) {
      const embedding = await getEmbedding(chunk.text);
      vectors.push({ embedding, text: chunk.text, page: chunk.page });
    }
    const fullText = pages.map(p => p.text).join(" ");
    const previewText = limited.slice(0, 4).map(c => c.text).join(" ").slice(0, 1500);
    const contactInfo = extractContactInfo(fullText);
    console.log("Building menu tree...");
    const menuTree = await buildMenuTree(previewText, fullText.slice(0, 5000));
    console.log("Generating welcome message...");
    const welcomeMessage = await generateWelcomeMessage(previewText);
    pdfMetadata = {
      fileName: req.file.originalname, uploadedAt: new Date().toISOString(),
      totalChunks: vectors.length, totalPages: pages.length,
      welcomeMessage, menuTree, contactInfo, previewText,
    };
    saveVectors();
    res.json({
      message: "PDF ingested! " + vectors.length + " chunks across " + pages.length + " pages.",
      chunks: vectors.length, pages: pages.length,
      fileName: req.file.originalname, welcomeMessage, menuTree,
    });
  } catch (error) {
    console.error("Upload error:", error);
    res.status(500).json({ error: "Upload failed: " + error.message });
  }
});

app.post("/chat", async (req, res) => {
  try {
    const { question, history = [], sessionId = "default" } = req.body;
    if (!question?.trim()) return res.status(400).json({ error: "Question is required" });
    const trimmed = question.trim();

    if (isSmallTalk(trimmed)) {
      // Reset session state on greeting
      sessionState.set(sessionId, { depth: "root", topicIndex: null, childIndex: null });
      return res.json({
        answer: smallTalkReply(trimmed),
        nextOptions: { type: "menu", options: (pdfMetadata.menuTree || []).map(t => ({ label: t.label, query: t.query })), showBackToMenu: false },
      });
    }

    if (vectors.length === 0) {
      return res.json({ answer: "No PDF uploaded yet. Please upload a document first.", nextOptions: null });
    }

    const topChunks = await retrieveChunks(trimmed);
    const bestScore = topChunks[0]?.score || 0;
    const context = topChunks.map(c => "[Page " + c.page + "]: " + c.text).join("\n\n");
    const historyText = history.slice(-6).map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content).join("\n");
    const contactString = buildContactString(pdfMetadata.contactInfo);

    const prompt =
      "You are a helpful, friendly document assistant.\n\n" +
      (pdfMetadata.fileName ? 'Document: "' + pdfMetadata.fileName + '"\n\n' : "") +
      "RULES:\n1. Answer based on the context below.\n2. Be conversational and warm.\n" +
      "3. If info is missing, share closest related info.\n" +
      (contactString ? "4. For contact queries end with:" + contactString + "\n" : "") +
      "5. No markdown (*, -, #). Plain prose or numbered lists only.\n6. Be concise.\n\n" +
      (historyText ? "Conversation:\n" + historyText + "\n\n" : "") +
      "Context:\n" + context +
      "\n\nQuestion: " + trimmed + "\n\nAnswer:";

    const answer = await callGroq(prompt);
    const nextOptions = getNextOptions(trimmed, sessionId);

    res.json({ answer, nextOptions, meta: { topScore: parseFloat(bestScore.toFixed(3)), chunksUsed: topChunks.length, document: pdfMetadata.fileName || null } });
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).json({ error: "Chat failed: " + error.message });
  }
});

app.get("/status", (req, res) => {
  res.json({
    ready: vectors.length > 0,
    fileName: pdfMetadata.fileName || null,
    totalChunks: pdfMetadata.totalChunks || 0,
    totalPages: pdfMetadata.totalPages || 0,
    uploadedAt: pdfMetadata.uploadedAt || null,
    welcomeMessage: pdfMetadata.welcomeMessage || null,
    menuTree: pdfMetadata.menuTree || [],
  });
});

const PORT = process.env.PORT || 5000;
async function startServer() {
  await initEmbedder();
  loadVectors();
  app.listen(PORT, () => console.log("Server running on http://localhost:" + PORT));
}
startServer();