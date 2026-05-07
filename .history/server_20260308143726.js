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
  suggestedQuestions: [],
  contactInfo: { emails: [], phones: [] },
  previewText: "",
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

/* ================= CONTACT INFO EXTRACTOR ================= */
function extractContactInfo(fullText) {
  // Email regex — matches standard emails
  const emailRegex = /[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g;

  // Phone regex — matches common formats:
  // +91-9876543210, (022) 1234-5678, 1800-123-4567, 9876543210, +1 (800) 555-0199
  const phoneRegex = /(\+?\d{1,3}[\s\-.]?)?(\(?\d{2,4}\)?[\s\-.]?)(\d{3,4}[\s\-.]?\d{3,4}[\s\-.]?\d{0,4})/g;

  const emails = [...new Set((fullText.match(emailRegex) || []))].slice(0, 3);

  const rawPhones = fullText.match(phoneRegex) || [];
  // Filter out numbers that are too short (likely page numbers, years, etc.)
  const phones = [...new Set(
    rawPhones
      .map((p) => p.trim())
      .filter((p) => p.replace(/\D/g, "").length >= 7)
  )].slice(0, 3);

  return { emails, phones };
}

/* ================= BUILD CONTACT STRING ================= */
function buildContactString(contactInfo) {
  if (!contactInfo) return "";
  const lines = [];
  if (contactInfo.emails && contactInfo.emails.length > 0) {
    lines.push("Email: " + contactInfo.emails.join(", "));
  }
  if (contactInfo.phones && contactInfo.phones.length > 0) {
    lines.push("Phone: " + contactInfo.phones.join(", "));
  }
  if (lines.length === 0) return "";
  return "\n\nFor further queries, you can reach out directly:\n" + lines.join("\n");
}

/* ================= AI WELCOME MESSAGE GENERATOR ================= */
async function generateWelcomeMessage(previewText) {
  const prompt =
    "You are an AI assistant. A user uploaded a PDF. Write a SHORT welcome message based on the content below.\n\n" +
    "STRICT RULES:\n" +
    "- Maximum 2 sentences. Absolutely no more.\n" +
    "- First sentence: greet and identify what the document is about.\n" +
    "- Second sentence: invite them to ask (e.g. What would you like to know?).\n" +
    "- No bullet points, *, -, or #. Under 30 words total. Sound warm and natural.\n\n" +
    "Document preview:\n" + previewText +
    "\n\nWelcome message (2 sentences, under 30 words):";

  const result = await chatModel.generateContent(prompt);
  let msg = result.response.text().trim();
  const sentences = msg.match(/[^.!?]+[.!?]+/g) || [msg];
  msg = sentences.slice(0, 2).join(" ").trim();
  const words = msg.split(/\s+/);
  if (words.length > 35) msg = words.slice(0, 35).join(" ").trimEnd().replace(/[,;]$/, "") + ".";
  return msg;
}

/* ================= AI SUGGESTED QUESTIONS GENERATOR ================= */
async function generateSuggestedQuestions(previewText) {
  const prompt =
    "Based on the PDF content below, generate exactly 4 short suggested questions a user might ask.\n\n" +
    "STRICT RULES:\n" +
    "- Return ONLY a JSON array of exactly 4 strings. No explanation, no markdown, no code fences.\n" +
    "- Each question must be short — maximum 8 words.\n" +
    "- Cover different key topics from the document.\n" +
    "- Sound natural, like something a real user would click.\n" +
    "- Example: [\"What courses are offered?\", \"What are the fees?\", \"How do I enroll?\", \"What are the timings?\"]\n\n" +
    "Document preview:\n" + previewText +
    "\n\nJSON array of 4 questions:";

  const result = await chatModel.generateContent(prompt);
  let raw = result.response.text().trim().replace(/```json|```/gi, "").trim();

  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.slice(0, 4).map((q) => String(q).trim().split(/\s+/).slice(0, 10).join(" "));
    }
  } catch (e) {
    console.error("Failed to parse suggested questions:", e.message);
  }

  return [
    "What is this document about?",
    "What are the main topics covered?",
    "Can you summarize this document?",
    "What are the key details?",
  ];
}

/* ================= AI FOLLOW-UP QUESTIONS GENERATOR ================= */
async function generateFollowUpQuestions(question, answer, previewText) {
  const prompt =
    "A user asked a question and got an answer from a PDF document. " +
    "Generate exactly 3 short follow-up questions they might want to ask next.\n\n" +
    "STRICT RULES:\n" +
    "- Return ONLY a JSON array of exactly 3 strings. Nothing else.\n" +
    "- Each question must be short — maximum 8 words.\n" +
    "- Make them relevant to the answer just given.\n" +
    "- Do NOT repeat the original question.\n" +
    "- Example: [\"What are the fees?\", \"How long is the course?\", \"Is there a discount?\"]\n\n" +
    "Original question: " + question + "\n" +
    "Answer given: " + answer.slice(0, 500) + "\n" +
    "Document context: " + previewText.slice(0, 500) + "\n\n" +
    "JSON array of 3 follow-up questions:";

  const result = await chatModel.generateContent(prompt);
  let raw = result.response.text().trim().replace(/```json|```/gi, "").trim();

  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.slice(0, 3).map((q) => String(q).trim().split(/\s+/).slice(0, 10).join(" "));
    }
  } catch (e) {
    console.error("Failed to parse follow-up questions:", e.message);
  }

  return ["Tell me more.", "What else should I know?", "Any other details?"];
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
    if (text.length > 0) pages.push({ pageNum: i, text });
  }
  return pages;
}

/* ================= TEXT CHUNKING ================= */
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
      if (chunk.length > 60) chunks.push({ text: chunk, page: pageNum });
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

/* ================= SMALL TALK ================= */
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
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q))
    return pdfMetadata.welcomeMessage || "Hello! I am your PDF assistant. Please upload a PDF first.";
  if (/how are you/.test(q))
    return "I am great, thanks! " + (pdfMetadata.welcomeMessage || "How can I help?");
  if (/thanks|thank you|thx|ty/.test(q))
    return "You are welcome! Feel free to ask anything else.";
  if (/bye|goodbye|see you|cya/.test(q))
    return "Goodbye! Come back anytime.";
  if (/who are you|what.*you do|what can you do/.test(q) || /^help/.test(q))
    return pdfMetadata.welcomeMessage || "I am an AI PDF assistant. Upload a PDF and ask me anything about it.";
  return "Got it! Feel free to ask me anything about the document.";
}

/* ================= RETRIEVE CHUNKS ================= */
async function retrieveChunks(question, topK) {
  topK = topK || 8;
  const qVec = await getEmbedding(question);
  const scored = vectors.map((v) => ({
    score: cosineSimilarity(qVec, v.embedding),
    text: v.text,
    page: v.page,
  }));
  scored.sort((a, b) => b.score - a.score);
  console.log("Top 3 chunks:");
  scored.slice(0, 3).forEach((s, i) => {
    console.log("  [" + (i + 1) + "] score=" + s.score.toFixed(3) + ' preview="' + s.text.slice(0, 80) + '..."');
  });
  return scored.slice(0, topK);
}

/* ================= MULTER ================= */
const storage = multer.diskStorage({
  destination: UPLOADS_DIR,
  filename: function (req, file, cb) { cb(null, Date.now() + "-" + file.originalname); },
});
const upload = multer({ storage: storage });

/* ================= UPLOAD ENDPOINT ================= */
app.post("/upload", upload.single("pdf"), async function (req, res) {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    console.log("Processing: " + req.file.originalname);
    vectors = [];

    const pages = await extractTextFromPDF(req.file.path);
    const chunks = chunkTextWithOverlap(pages);
    const limited = chunks.slice(0, 200);

    console.log("Embedding " + limited.length + " chunks...");
    for (let i = 0; i < limited.length; i++) {
      const embedding = await getEmbedding(limited[i].text);
      vectors.push({ embedding, text: limited[i].text, page: limited[i].page });
    }

    // Full text for contact extraction
    const fullText = pages.map((p) => p.text).join(" ");
    const previewText = limited.slice(0, 4).map((c) => c.text).join(" ").slice(0, 1500);

    console.log("Extracting contact info...");
    const contactInfo = extractContactInfo(fullText);
    console.log("Contact info:", JSON.stringify(contactInfo));

    console.log("Generating welcome message...");
    const welcomeMessage = await generateWelcomeMessage(previewText);
    console.log("Welcome: " + welcomeMessage);

    console.log("Generating suggested questions...");
    const suggestedQuestions = await generateSuggestedQuestions(previewText);
    console.log("Questions: " + JSON.stringify(suggestedQuestions));

    pdfMetadata = {
      fileName: req.file.originalname,
      uploadedAt: new Date().toISOString(),
      totalChunks: vectors.length,
      totalPages: pages.length,
      welcomeMessage,
      suggestedQuestions,
      contactInfo,
      previewText,
    };

    saveVectors();

    res.json({
      message: "PDF ingested successfully! " + vectors.length + " chunks indexed across " + pages.length + " pages.",
      chunks: vectors.length,
      pages: pages.length,
      fileName: req.file.originalname,
      welcomeMessage,
      suggestedQuestions,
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

    if (!question || !question.trim()) return res.status(400).json({ error: "Question is required" });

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

    const topChunks = await retrieveChunks(trimmed, 8);
    const bestScore = topChunks[0] ? topChunks[0].score : 0;
    const context = topChunks.map((c) => "[Page " + c.page + "]: " + c.text).join("\n\n");

    const historyText = history
      .slice(-6)
      .map((m) => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
      .join("\n");

    // Build the contact info string to inject into fallback instructions
    const contactString = buildContactString(pdfMetadata.contactInfo);
    const suggestedQuestionsText = (pdfMetadata.suggestedQuestions || []).join(", ");

    const prompt =
      "You are a helpful, friendly, and accurate document assistant. " +
      "You answer questions based on the content of a PDF document.\n\n" +
      (pdfMetadata.fileName ? 'Document: "' + pdfMetadata.fileName + '"\n\n' : "") +
      "RULES:\n" +
      "1. Answer ONLY based on the document context provided below.\n" +
      "2. Be conversational, warm, and helpful. Never be robotic or dismissive.\n" +
      "3. If the context has relevant information, answer fully and clearly.\n" +
      "4. For general questions like summarize or list topics, do your best using the context.\n" +
      "5. IMPORTANT — If the exact information is not present in the context:\n" +
      "   - Do NOT say 'this is not covered' or 'I cannot find this'.\n" +
      "   - Instead, share the closest related information you can find in the context.\n" +
      "   - Then naturally suggest 1 or 2 related questions the user might try, chosen from: " + suggestedQuestionsText + "\n" +
      (contactString
        ? "   - End with this contact info so they can reach out for more details: " + contactString + "\n"
        : "") +
      "6. Do NOT use any markdown symbols like *, -, or # in your response.\n" +
      "7. Write in clean plain prose or simple numbered lists only.\n" +
      "8. Be direct and concise. Do not repeat the question back.\n\n" +
      (historyText ? "Recent conversation:\n" + historyText + "\n\n" : "") +
      "Document Context:\n" + context +
      "\n\nUser Question: " + trimmed + "\n\nAnswer:";

    const result = await chatModel.generateContent(prompt);
    const answer = result.response.text().trim();

    // Generate follow-up questions
    const followUpQuestions = await generateFollowUpQuestions(
      trimmed,
      answer,
      pdfMetadata.previewText || ""
    );

    res.json({
      answer,
      followUpQuestions,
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
    suggestedQuestions: pdfMetadata.suggestedQuestions || [],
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