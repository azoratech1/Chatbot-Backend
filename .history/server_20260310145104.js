import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer";
import { pipeline } from "@xenova/transformers";
import { GoogleGenerativeAI } from "@google/generative-ai";
import * as pdfjsLib from "pdfjs-dist/legacy/build/pdf.mjs";
import fs from "fs";
import Groq from "groq-sdk";
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });


pdfjsLib.GlobalWorkerOptions.disableWorker = true;
dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

const VECTOR_FILE = "./vectorStore.json";
const UPLOADS_DIR = "./uploads";
if (!fs.existsSync(UPLOADS_DIR)) fs.mkdirSync(UPLOADS_DIR);

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const chatModel = genAI.getGenerativeModel({ model: "models/gemini-2.5-flash" });

/* ── Embedder ── */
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
async function callGroq(prompt) {
  const result = await groq.chat.completions.create({
    model: "llama-3.3-70b-versatile",
    messages: [{ role: "user", content: prompt }],
    max_tokens: 1000,
  });
  return result.choices[0].message.content.trim();
}
/* ── Vector store ── */
let vectors = [];
let pdfMetadata = {
  fileName: null, uploadedAt: null, totalChunks: 0, totalPages: 0,
  welcomeMessage: null, suggestedQuestions: [],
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

/* ── Contact extractor ── */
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

/* ── Welcome message ── */
async function generateWelcomeMessage(previewText) {
  const prompt =
    "A user uploaded a PDF. Write a SHORT warm welcome message based on the content below.\n\n" +
    "RULES: Max 2 sentences. First: greet and say what the document is about. " +
    "Second: invite them to ask (e.g. What would you like to know?). " +
    "No bullets, *, -, #. Under 30 words. Natural and warm.\n\n" +
    "Document preview:\n" + previewText + "\n\nWelcome message:";
  const result = await chatModel.generateContent(prompt);
  let msg = result.response.text().trim();
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  msg = sentences.slice(0, 2).join(" ").trim();
  const words = msg.split(/\s+/);
  if (words.length > 35) msg = words.slice(0, 35).join(" ").trimEnd().replace(/[,;]$/, "") + ".";
  return msg;
}

/* ── Suggested questions ── */
async function generateSuggestedQuestions(previewText) {
  const prompt =
    "Based on the PDF content below, generate exactly 4 short suggested questions a user might ask.\n\n" +
    "Return ONLY a JSON array of 4 strings. No markdown, no explanation, no code fences.\n" +
    "Each question max 8 words. Cover different key topics. Sound natural.\n" +
    "Example: [\"What courses are offered?\", \"What are the fees?\", \"How do I enroll?\", \"What are the timings?\"]\n\n" +
    "Document preview:\n" + previewText + "\n\nJSON array:";
  const result = await chatModel.generateContent(prompt);
  let raw = result.response.text().trim().replace(/```json|```/gi, "").trim();
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed))
      return parsed.slice(0, 4).map(q => String(q).trim().split(/\s+/).slice(0, 10).join(" "));
  } catch (e) { console.error("Suggested Q parse error:", e.message); }
  return ["What is this document about?", "What are the main topics?", "Can you summarize this?", "What are the key details?"];
}

/* ── Follow-up questions ── */
async function generateFollowUpQuestions(question, answer, previewText) {
  const prompt =
    "A user asked a question and received an answer from a PDF. " +
    "Generate exactly 3 short follow-up questions they might ask next.\n\n" +
    "Return ONLY a JSON array of 3 strings. No markdown. Each max 8 words. Relevant to the answer.\n" +
    "Example: [\"What are the fees?\", \"How long is the course?\", \"Is there a discount?\"]\n\n" +
    "Question: " + question + "\nAnswer: " + answer.slice(0, 500) + "\nContext: " + previewText.slice(0, 500) +
    "\n\nJSON array:";
  const result = await chatModel.generateContent(prompt);
  let raw = result.response.text().trim().replace(/```json|```/gi, "").trim();
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed))
      return parsed.slice(0, 3).map(q => String(q).trim().split(/\s+/).slice(0, 10).join(" "));
  } catch (e) { console.error("Follow-up Q parse error:", e.message); }
  return ["Tell me more.", "What else should I know?", "Any other details?"];
}

/* ── PDF extraction ── */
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

/* ── Chunking ── */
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

/* ── Cosine similarity ── */
function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; normA += a[i]*a[i]; normB += b[i]*b[i]; }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/* ── Small talk ── */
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
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q))
    return pdfMetadata.welcomeMessage || "Hello! I am your PDF assistant. How can I help you today?";
  if (/how are you/.test(q)) return "Doing great, thanks for asking! How can I help you today?";
  if (/thanks|thank you|thx|ty/.test(q)) return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye|see you|cya/.test(q)) return "Goodbye! Come back anytime.";
  if (/who are you|what.*you do|what can you do/.test(q) || /^help/.test(q))
    return pdfMetadata.welcomeMessage || "I am an AI PDF assistant. Ask me anything about the document.";
  return "Got it! Feel free to ask me anything about the document.";
}

/* ── Retrieve chunks ── */
async function retrieveChunks(question, topK = 8) {
  const qVec = await getEmbedding(question);
  const scored = vectors.map(v => ({ score: cosineSimilarity(qVec, v.embedding), text: v.text, page: v.page }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

/* ── Multer ── */
const storage = multer.diskStorage({
  destination: UPLOADS_DIR,
  filename: (req, file, cb) => cb(null, Date.now() + "-" + file.originalname),
});
const upload = multer({ storage });

/* ══════════════ UPLOAD ══════════════ */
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
    console.log("Contact info:", JSON.stringify(contactInfo));

    const welcomeMessage = await generateWelcomeMessage(previewText);
    console.log("Welcome: " + welcomeMessage);

    const suggestedQuestions = await generateSuggestedQuestions(previewText);
    console.log("Questions: " + JSON.stringify(suggestedQuestions));

    pdfMetadata = {
      fileName: req.file.originalname, uploadedAt: new Date().toISOString(),
      totalChunks: vectors.length, totalPages: pages.length,
      welcomeMessage, suggestedQuestions, contactInfo, previewText,
    };
    saveVectors();

    res.json({
      message: "PDF ingested! " + vectors.length + " chunks across " + pages.length + " pages.",
      chunks: vectors.length, pages: pages.length,
      fileName: req.file.originalname, welcomeMessage, suggestedQuestions,
    });
  } catch (error) {
    console.error("Upload error:", error);
    res.status(500).json({ error: "Upload failed: " + error.message });
  }
});

/* ══════════════ CHAT ══════════════ */
app.post("/chat", async (req, res) => {
  try {
    const question = req.body.question;
    const history = req.body.history || [];
    if (!question?.trim()) return res.status(400).json({ error: "Question is required" });

    const trimmed = question.trim();

    if (isSmallTalk(trimmed)) {
      return res.json({
        answer: smallTalkReply(trimmed),
        followUpQuestions: pdfMetadata.suggestedQuestions || [],
      });
    }

    if (vectors.length === 0) {
      return res.json({
        answer: "No PDF has been uploaded yet. Please upload a PDF document first.",
        followUpQuestions: [],
      });
    }

    const topChunks = await retrieveChunks(trimmed);
    const bestScore = topChunks[0]?.score || 0;
    const context = topChunks.map(c => "[Page " + c.page + "]: " + c.text).join("\n\n");
    const historyText = history.slice(-6).map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content).join("\n");
    const contactString = buildContactString(pdfMetadata.contactInfo);
    const suggestedQuestionsText = (pdfMetadata.suggestedQuestions || []).join(", ");

    const prompt =
      "You are a helpful, friendly, and accurate document assistant.\n\n" +
      (pdfMetadata.fileName ? 'Document: "' + pdfMetadata.fileName + '"\n\n' : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the document context provided below.\n" +
      "2. Be conversational, warm, and helpful.\n" +
      "3. If the context has relevant info, answer fully and clearly.\n" +
      "4. IMPORTANT — If the exact info is not in the context:\n" +
      "   - Do NOT say 'not covered' or 'I cannot find this'.\n" +
      "   - Share the closest related info you can find.\n" +
      "   - Suggest 1 or 2 related questions the user might try, from: " + suggestedQuestionsText + "\n" +
      (contactString ? "   - End with: " + contactString + "\n" : "") +
      "5. No markdown symbols (*, -, #). Plain prose or numbered lists only.\n" +
      "6. Be concise. Do not repeat the question.\n\n" +
      (historyText ? "Recent conversation:\n" + historyText + "\n\n" : "") +
      "Context:\n" + context +
      "\n\nQuestion: " + trimmed + "\n\nAnswer:";

    const result = await chatModel.generateContent(prompt);
    const answer = result.response.text().trim();
    const followUpQuestions = await generateFollowUpQuestions(trimmed, answer, pdfMetadata.previewText || "");

    res.json({ answer, followUpQuestions, meta: { topScore: parseFloat(bestScore.toFixed(3)), chunksUsed: topChunks.length, document: pdfMetadata.fileName || null } });
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).json({ error: "Chat failed: " + error.message });
  }
});

/* ══════════════ STATUS ══════════════ */
app.get("/status", (req, res) => {
  res.json({
    ready: vectors.length > 0,
    fileName: pdfMetadata.fileName || null,
    totalChunks: pdfMetadata.totalChunks || 0,
    totalPages: pdfMetadata.totalPages || 0,
    uploadedAt: pdfMetadata.uploadedAt || null,
    welcomeMessage: pdfMetadata.welcomeMessage || null,
    suggestedQuestions: pdfMetadata.suggestedQuestions || [],
  });
});

/* ══════════════ START ══════════════ */
const PORT = process.env.PORT || 5000;
async function startServer() {
  await initEmbedder();
  loadVectors();
  app.listen(PORT, () => console.log("Server running on http://localhost:" + PORT));
}
startServer();