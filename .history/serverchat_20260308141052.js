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
let pdfMetadata = {
  fileName: null,
  uploadedAt: null,
  totalChunks: 0,
  totalPages: 0,
  welcomeMessage: null,
};

function saveVectors() {
  fs.writeFileSync(VECTOR_FILE, JSON.stringify({ vectors, pdfMetadata }));
  console.log("Saved " + vectors.length + " vectors to disk.");
}

function loadVectors() {
  if (fs.existsSync(VECTOR_FILE)) {
    const data = JSON.parse(fs.readFileSync(VECTOR_FILE));
    vectors = data.vectors || [];
    pdfMetadata = data.pdfMetadata || {};
    console.log("Loaded " + vectors.length + " vectors from disk.");
  } else {
    console.log("No vector store found. Upload a PDF first.");
  }
}

/* ================= AI WELCOME MESSAGE GENERATOR ================= */
async function generateWelcomeMessage(previewText) {
  const prompt =
    "You are an AI assistant. A user uploaded a PDF. Write a SHORT welcome message based on the content below.\n\n" +
    "STRICT RULES — follow exactly:\n" +
    "- Maximum 2 sentences. Absolutely no more.\n" +
    "- First sentence: greet and identify what the document is about (e.g. Welcome to A-Plus Academy! or Hello! This is a guide on...).\n" +
    "- Second sentence: ask what they want to know (e.g. What would you like to know? or How can I help you today?).\n" +
    "- Do NOT list topics. Do NOT add extra details. Do NOT use bullet points, *, -, or #.\n" +
    "- Keep it under 30 words total.\n" +
    "- Sound warm and natural.\n\n" +
    "Document preview:\n" +
    previewText +
    "\n\nWelcome message (2 sentences, under 30 words):";

  const result = await chatModel.generateContent(prompt);
  let msg = result.response.text().trim();

  // Hard trim safety: if Gemini still returns something long, cut after 2nd sentence
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  msg = sentences.slice(0, 2).join(" ").trim();

  // Final word count safety — cap at 35 words
  const words = msg.split(/\s+/);
  if (words.length > 35) {
    msg = words.slice(0, 35).join(" ").trimEnd().replace(/[,;]$/, "") + ".";
  }

  return msg;
}

/* ================= PDF TEXT EXTRACTION ================= */
async function extractTextFromPDF(filePath) {
  const data = new Uint8Array(fs.readFileSync(filePath));
  const pdf = await pdfjsLib.getDocument({ data }).promise;
  const pages = [];

  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const text = content.items.map((item) => item.str).join(" ").trim();
    if (text.length > 0) {
      pages.push({ pageNum: i, text });
    }
  }

  return pages;
}

/* ================= TEXT CHUNKING (sliding window with overlap) ================= */
function chunkTextWithOverlap(pages, chunkSize, overlapSize) {
  chunkSize = chunkSize || 400;
  overlapSize = overlapSize || 80;
  const chunks = [];

  for (let p = 0; p < pages.length; p++) {
    const pageNum = pages[p].pageNum;
    const words = pages[p].text.split(/\s+/);

    if (words.length < 20) continue;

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
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/* ================= SMALL TALK DETECTION ================= */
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
  return SMALL_TALK_PATTERNS.some((p) => p.test(question.trim()));
}

function smallTalkReply(question) {
  const q = question.trim().toLowerCase();

  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q)) {
    if (pdfMetadata.welcomeMessage) {
      return pdfMetadata.welcomeMessage;
    }
    return "Hello! I am your PDF assistant. Please upload a PDF first and then ask me anything about it.";
  }

  if (/how are you/.test(q)) {
    if (pdfMetadata.welcomeMessage) {
      return "I am great, thanks for asking! " + pdfMetadata.welcomeMessage;
    }
    return "I am doing great! Upload a PDF and I will be ready to help you with it.";
  }

  if (/thanks|thank you|thx|ty/.test(q)) {
    return "You are welcome! Feel free to ask anything else about the document.";
  }

  if (/bye|goodbye|see you|cya/.test(q)) {
    return "Goodbye! Come back anytime you need help with a document.";
  }

  if (/who are you|what.*you do|what can you do/.test(q) || /^help/.test(q)) {
    if (pdfMetadata.welcomeMessage) {
      return "I am an AI assistant for your document. " + pdfMetadata.welcomeMessage;
    }
    return "I am an AI PDF assistant. Upload any PDF such as a manual, book, report, or contract and I will answer your questions about it accurately.";
  }

  return "Got it! Feel free to ask me anything about the document.";
}

/* ================= RETRIEVE TOP CHUNKS ================= */
async function retrieveChunks(question, topK) {
  topK = topK || 8;
  const qVec = await getEmbedding(question);

  const scored = vectors.map((v) => ({
    score: cosineSimilarity(qVec, v.embedding),
    text: v.text,
    page: v.page,
  }));

  scored.sort((a, b) => b.score - a.score);

  console.log("Top 3 retrieved chunks:");
  scored.slice(0, 3).forEach((s, i) => {
    console.log(
      "  [" + (i + 1) + "] score=" + s.score.toFixed(3) +
      " page=" + s.page +
      ' preview="' + s.text.slice(0, 80) + '..."'
    );
  });

  return scored.slice(0, topK);
}

/* ================= MULTER SETUP ================= */
const storage = multer.diskStorage({
  destination: UPLOADS_DIR,
  filename: function (req, file, cb) {
    cb(null, Date.now() + "-" + file.originalname);
  },
});
const upload = multer({ storage: storage });

/* ================= UPLOAD ENDPOINT ================= */
app.post("/upload", upload.single("pdf"), async function (req, res) {
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    console.log("Processing: " + req.file.originalname);
    vectors = [];

    const pages = await extractTextFromPDF(req.file.path);
    const chunks = chunkTextWithOverlap(pages);
    const limited = chunks.slice(0, 200);

    console.log("Embedding " + limited.length + " chunks...");

    for (let i = 0; i < limited.length; i++) {
      const embedding = await getEmbedding(limited[i].text);
      vectors.push({
        embedding: embedding,
        text: limited[i].text,
        page: limited[i].page,
      });
    }

    console.log("Generating welcome message from document content...");
    const previewText = limited
      .slice(0, 4)
      .map((c) => c.text)
      .join(" ")
      .slice(0, 1500);
    const welcomeMessage = await generateWelcomeMessage(previewText);
    console.log("Welcome: " + welcomeMessage);

    pdfMetadata = {
      fileName: req.file.originalname,
      uploadedAt: new Date().toISOString(),
      totalChunks: vectors.length,
      totalPages: pages.length,
      welcomeMessage: welcomeMessage,
    };

    saveVectors();

    res.json({
      message:
        "PDF ingested successfully! " +
        vectors.length +
        " chunks indexed across " +
        pages.length +
        " pages.",
      chunks: vectors.length,
      pages: pages.length,
      fileName: req.file.originalname,
      welcomeMessage: welcomeMessage,
    });
  } catch (error) {
    console.error("Upload error:", error);
    res.status(500).json({ error: "Upload failed: " + error.message });
  }
});

/* ================= CHAT ENDPOINT ================= */
app.post("/chat", async function (req, res) {
  try {
    const question = req.body.question;
    const history = req.body.history || [];

    if (!question || !question.trim()) {
      return res.status(400).json({ error: "Question is required" });
    }

    const trimmed = question.trim();

    // Handle small talk without vector search
    if (isSmallTalk(trimmed)) {
      return res.json({ answer: smallTalkReply(trimmed) });
    }

    // No PDF uploaded yet
    if (vectors.length === 0) {
      return res.json({
        answer:
          "No PDF has been uploaded yet. Please upload a PDF document first and then ask me questions about it.",
      });
    }

    // Retrieve top relevant chunks
    const topChunks = await retrieveChunks(trimmed, 8);
    const bestScore = topChunks[0] ? topChunks[0].score : 0;

    // Build context string with page numbers
    const context = topChunks
      .map((c) => "[Page " + c.page + "]: " + c.text)
      .join("\n\n");

    // Build recent conversation history string
    const historyText = history
      .slice(-6)
      .map((m) => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    const prompt =
      "You are a helpful, friendly, and accurate document assistant. " +
      "You answer questions based on the content of a PDF document provided to you.\n\n" +
      (pdfMetadata.fileName ? 'Document: "' + pdfMetadata.fileName + '"\n\n' : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the document context provided below.\n" +
      "2. Be conversational, warm, and helpful. Never be robotic or dismissive.\n" +
      "3. If the context has relevant information, answer fully and clearly.\n" +
      "4. For general questions like summarize or list topics, do your best using the context.\n" +
      "5. Only if the information is truly absent from the context, say: That specific detail does not appear to be covered in this document. Try rephrasing or asking about a different section.\n" +
      "6. Do NOT use any markdown symbols like *, -, or # in your response.\n" +
      "7. Write in clean plain prose or simple numbered lists only.\n" +
      "8. Be direct and concise. Do not repeat the question back.\n" +
      "9. You may naturally mention page numbers when relevant.\n\n" +
      (historyText ? "Recent conversation:\n" + historyText + "\n\n" : "") +
      "Document Context:\n" +
      context +
      "\n\nUser Question: " +
      trimmed +
      "\n\nAnswer:";

    const result = await chatModel.generateContent(prompt);
    const answer = result.response.text().trim();

    res.json({
      answer: answer,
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
app.get("/status", function (req, res) {
  res.json({
    ready: vectors.length > 0,
    fileName: pdfMetadata.fileName || null,
    totalChunks: pdfMetadata.totalChunks || 0,
    totalPages: pdfMetadata.totalPages || 0,
    uploadedAt: pdfMetadata.uploadedAt || null,
    welcomeMessage: pdfMetadata.welcomeMessage || null,
  });
});

/* ================= START SERVER ================= */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await initEmbedder();
  loadVectors();
  app.listen(PORT, function () {
    console.log("Server running on http://localhost:" + PORT);
  });
}

startServer();