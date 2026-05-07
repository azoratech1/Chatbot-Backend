import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer";
import { pipeline } from "@xenova/transformers";
import { GoogleGenerativeAI } from "@google/generative-ai";
import * as pdfjsLib from "pdfjs-dist/legacy/build/pdf.mjs";
import fs from "fs";

pdfjsLib.GlobalWorkerOptions.disableWorker = true;

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

const VECTOR_FILE = "./vectorStore.json";
const UPLOADS_DIR = "./uploads";
if (!fs.existsSync(UPLOADS_DIR)) fs.mkdirSync(UPLOADS_DIR);

/* ================= GEMINI SETUP ================= */
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const chatModel = genAI.getGenerativeModel({ model: "models/gemini-2.5-flash" });

/* ================= EMBEDDER ================= */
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

/* ================= VECTOR STORE ================= */
let vectors = [];
let pdfMetadata = { fileName: null, uploadedAt: null, totalChunks: 0 };

function saveVectors() {
  fs.writeFileSync(VECTOR_FILE, JSON.stringify({ vectors, pdfMetadata }));
  console.log(`Saved ${vectors.length} vectors to disk.`);
}

function loadVectors() {
  if (fs.existsSync(VECTOR_FILE)) {
    const data = JSON.parse(fs.readFileSync(VECTOR_FILE));
    vectors = data.vectors || [];
    pdfMetadata = data.pdfMetadata || {};
    console.log(`Loaded ${vectors.length} vectors from disk.`);
  } else {
    console.log("No vector store found. Upload a PDF first.");
  }
}

/* ================= PDF TEXT EXTRACTION ================= */
async function extractTextFromPDF(filePath) {
  const data = new Uint8Array(fs.readFileSync(filePath));
  const pdf = await pdfjsLib.getDocument({ data }).promise;
  let pages = [];

  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const text = content.items.map((item) => item.str).join(" ").trim();
    if (text.length > 0) pages.push({ pageNum: i, text });
  }

  return pages;
}

/* ================= TEXT CHUNKING ================= */
// Overlapping sliding window chunker — better context than simple paragraph split
function chunkTextWithOverlap(pages, chunkSize = 400, overlapSize = 80) {
  const chunks = [];

  for (const { pageNum, text } of pages) {
    const words = text.split(/\s+/);

    if (words.length < 20) continue; // skip near-empty pages

    let start = 0;
    while (start < words.length) {
      const end = Math.min(start + chunkSize, words.length);
      const chunk = words.slice(start, end).join(" ").trim();
      if (chunk.length > 60) {
        chunks.push({ text: chunk, page: pageNum });
      }
      if (end === words.length) break;
      start += chunkSize - overlapSize;
    }
  }

  return chunks;
}

/* ================= COSINE SIMILARITY ================= */
function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/* ================= DETECT GREETINGS / SMALL TALK ================= */
const SMALL_TALK_PATTERNS = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i,
  /^what('s| is) up[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i,
  /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^(ok|okay|sure|got it|cool|great|nice)[!.,?]*$/i,
  /^who are you[?!.]*$/i,
  /^what (can|do) you do[?!.]*$/i,
  /^help[?!.]*$/i,
];

function isSmallTalk(question) {
  const q = question.trim();
  return SMALL_TALK_PATTERNS.some((p) => p.test(q));
}

function smallTalkReply(question) {
  const q = question.trim().toLowerCase();
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q)) {
    return pdfMetadata.fileName
      ? `Hello! I've loaded "${pdfMetadata.fileName}" and I'm ready to answer your questions about it. What would you like to know?`
      : "Hello! I'm your PDF assistant. Please upload a PDF first and then ask me anything about it.";
  }
  if (/how are you/.test(q)) return "I'm doing great, thanks for asking! Ready to help you with your document. What would you like to know?";
  if (/thanks|thank you|thx|ty/.test(q)) return "You're welcome! Feel free to ask anything else about the document.";
  if (/bye|goodbye|see you/.test(q)) return "Goodbye! Come back anytime you need help with a document.";
  if (/who are you|what.*you do|what can you do/.test(q) || /^help/.test(q)) {
    return "I'm an AI PDF assistant. Upload any PDF — a manual, book, report, contract, or anything else — and I'll answer your questions about its content accurately.";
  }
  return "Got it! Feel free to ask me anything about the uploaded document.";
}

/* ================= RETRIEVE RELEVANT CHUNKS ================= */
async function retrieveChunks(question, topK = 8) {
  const qVec = await getEmbedding(question);

  const scored = vectors.map((v) => ({
    score: cosineSimilarity(qVec, v.embedding),
    text: v.text,
    page: v.page,
  }));

  scored.sort((a, b) => b.score - a.score);

  // Log top results for debugging
  console.log("Top 3 chunks:");
  scored.slice(0, 3).forEach((s, i) =>
    console.log(`  [${i + 1}] score=${s.score.toFixed(3)} page=${s.page} preview="${s.text.slice(0, 80)}..."`)
  );

  return scored.slice(0, topK);
}

/* ================= UPLOAD ENDPOINT ================= */
const storage = multer.diskStorage({
  destination: UPLOADS_DIR,
  filename: (req, file, cb) => cb(null, Date.now() + "-" + file.originalname),
});
const upload = multer({ storage });

app.post("/upload", upload.single("pdf"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    console.log(`Processing: ${req.file.originalname}`);
    vectors = [];

    const pages = await extractTextFromPDF(req.file.path);
    const chunks = chunkTextWithOverlap(pages);
    const limited = chunks.slice(0, 200); // up from 100 for better coverage

    console.log(`Embedding ${limited.length} chunks...`);

    for (const chunk of limited) {
      const embedding = await getEmbedding(chunk.text);
      vectors.push({ embedding, text: chunk.text, page: chunk.page });
    }

    pdfMetadata = {
      fileName: req.file.originalname,
      uploadedAt: new Date().toISOString(),
      totalChunks: vectors.length,
      totalPages: pages.length,
    };

    saveVectors();

    res.json({
      message: `PDF ingested successfully! ${vectors.length} chunks indexed across ${pages.length} pages.`,
      chunks: vectors.length,
      pages: pages.length,
      fileName: req.file.originalname,
    });
  } catch (error) {
    console.error("Upload error:", error);
    res.status(500).json({ error: "Upload failed: " + error.message });
  }
});

/* ================= CHAT ENDPOINT ================= */
app.post("/chat", async (req, res) => {
  try {
    const { question, history = [] } = req.body;

    if (!question || !question.trim()) {
      return res.status(400).json({ error: "Question is required" });
    }

    const trimmed = question.trim();

    // Handle greetings and small talk without touching PDF context
    if (isSmallTalk(trimmed)) {
      return res.json({ answer: smallTalkReply(trimmed) });
    }

    // No PDF loaded yet
    if (vectors.length === 0) {
      return res.json({
        answer: "No PDF has been uploaded yet. Please upload a PDF document first, and then I can answer your questions about it.",
      });
    }

    // Retrieve relevant chunks
    const topChunks = await retrieveChunks(trimmed, 8);
    const bestScore = topChunks[0]?.score ?? 0;

    // Build context string with page references
    const context = topChunks
      .map((c) => `[Page ${c.page}]: ${c.text}`)
      .join("\n\n");

    // Build conversation history string for multi-turn awareness
    const historyText = history
      .slice(-6) // last 3 turns (user + bot each)
      .map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.content}`)
      .join("\n");

    const prompt = `You are a helpful, friendly, and accurate document assistant. You answer questions based on the content of a PDF document that has been provided to you.

${pdfMetadata.fileName ? `Document: "${pdfMetadata.fileName}"` : ""}

STRICT RULES:
1. Answer based ONLY on the provided document context below.
2. Be conversational and helpful — never robotic or dismissive.
3. If the context contains relevant information, answer fully and clearly.
4. If asked a general question (like asking to summarize, explain, or list things), do your best using the context.
5. Only if the information is truly not present in the context at all, say: "That specific information doesn't appear to be covered in this document. You could try rephrasing your question or asking about a different section."
6. NEVER say "I cannot find this" or "not in the document" for general knowledge questions or greetings — those are handled separately.
7. Do NOT use markdown bullet symbols like *, -, or # in your response. Write in clean readable prose or numbered lists only.
8. Always be direct and concise. Don't repeat the question back.
9. If pages are referenced, you may mention the page number naturally.

${historyText ? `Recent conversation:\n${historyText}\n` : ""}

Document Context:
${context}

User Question: ${trimmed}

Answer:`;

    const result = await chatModel.generateContent(prompt);
    const answer = result.response.text().trim();

    res.json({
      answer,
      meta: {
        topScore: parseFloat(bestScore.toFixed(3)),
        chunksUsed: topChunks.length,
        document: pdfMetadata.fileName || null,
      },
    });
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).json({ error: "Chat failed: " + error.message });
  }
});

/* ================= STATUS ENDPOINT ================= */
app.get("/status", (req, res) => {
  res.json({
    ready: vectors.length > 0,
    ...pdfMetadata,
  });
});

/* ================= SERVER START ================= */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await initEmbedder();
  loadVectors();
  app.listen(PORT, () => console.log(`Server running on http://localhost:${PORT}`));
}

startServer();