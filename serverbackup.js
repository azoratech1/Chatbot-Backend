import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer";
import { pipeline } from "@xenova/transformers";
import { GoogleGenerativeAI } from "@google/generative-ai";
import * as pdfjsLib from "pdfjs-dist/legacy/build/pdf.mjs";
import fs from "fs";

// Disable worker for Node environment
pdfjsLib.GlobalWorkerOptions.disableWorker = true;
const VECTOR_FILE = "./vectorStore.json";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

/* ================= PDF WORKER FIX ================= */
// pdfjsLib.GlobalWorkerOptions.workerSrc =
//   "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";

/* ================= GEMINI CHAT ================= */
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const chatModel = genAI.getGenerativeModel({
 model: "models/gemini-2.5-flash"

});



/* ================= LOCAL EMBEDDINGS ================= */
let embedder;
function saveVectors() {
  fs.writeFileSync(VECTOR_FILE, JSON.stringify(vectors));
  console.log(`Saved ${vectors.length} vectors to disk`);
}
function loadVectors() {
  if (fs.existsSync(VECTOR_FILE)) {
    const data = fs.readFileSync(VECTOR_FILE);
    vectors = JSON.parse(data);
    console.log(`Loaded ${vectors.length} vectors from disk`);
  } else {
    console.log("No vector store found. Upload PDF first.");
  }
}
async function initEmbedder() {
  console.log("Loading embedding model...");
  embedder = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2"
  );
  console.log("Embedding model loaded");
}

async function getEmbedding(text) {
  const output = await embedder(text, {
    pooling: "mean",
    normalize: true,
  });

  return Array.from(output.data);
}

/* ================= SIMPLE VECTOR STORE ================= */
let vectors = [];

/* ================= FILE UPLOAD ================= */
const storage = multer.diskStorage({
  destination: "./uploads",
  filename: (req, file, cb) =>
    cb(null, Date.now() + "-" + file.originalname),
});
const upload = multer({ storage });

/* ================= PDF TEXT EXTRACTION ================= */
async function extractTextFromPDF(filePath) {
  const data = new Uint8Array(fs.readFileSync(filePath));

  const pdf = await pdfjsLib.getDocument({ data }).promise;
  let text = "";

  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();

    const strings = content.items.map((item) => item.str).join(" ");
    text += strings + "\n";
  }

  return text;
}

/* ================= COSINE SIMILARITY ================= */
function cosineSimilarity(a, b) {
  let dot = 0.0;
  let normA = 0.0;
  let normB = 0.0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/* ================= TEXT CHUNKING ================= */
function chunkText(text) {
  return text
    .split(/\n\s*\n/)   // split by empty lines (section-wise)
    .map(section => section.trim())
    .filter(section => section.length > 50);
}

/* ================= PDF INGEST ================= */
app.post("/upload", upload.single("pdf"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    vectors = []; // reset old vectors if new PDF

    const text = await extractTextFromPDF(req.file.path);
    const chunks = chunkText(text).slice(0, 100); // limit for performance

    for (let chunk of chunks) {
      const vector = await getEmbedding(chunk);

      vectors.push({
        embedding: vector,
        text: chunk,
      });
    }
saveVectors();
    res.json({
      message: "PDF ingested successfully",
      chunks: chunks.length,
      totalStoredChunks: vectors.length,
    });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: "Upload failed" });
  }
});

/* ================= CHAT ================= */
app.post("/chat", async (req, res) => {
  try {
    const { question } = req.body;

    if (!question) {
      return res.status(400).json({ error: "Question is required" });
    }

    if (vectors.length === 0) {
      return res.json({ answer: "No PDF uploaded yet." });
    }

    let expandedQuestion = question;

if (question.toLowerCase().includes("order")) {
  expandedQuestion += `
How can customers get food?
What services are available?
Is delivery available?
Is takeaway available?
`;
}

const qVec = await getEmbedding(expandedQuestion);

  const scored = vectors.map((v) => {
  let score = cosineSimilarity(qVec, v.embedding);

  const lowerText = v.text.toLowerCase();
  const lowerQuestion = question.toLowerCase();

  // Exact keyword match boost
  const questionWords = lowerQuestion.split(/\W+/);

  questionWords.forEach(word => {
    if (word.length > 3 && lowerText.includes(word)) {
      score += 0.05;
    }
  });

  // Strong boost for service/order context
  if (
    lowerQuestion.includes("order") &&
    (lowerText.includes("service") ||
      lowerText.includes("delivery") ||
      lowerText.includes("takeaway"))
  ) {
    score += 0.2; // strong boost
  }

  return { score, text: v.text };
});

    scored.sort((a, b) => b.score - a.score);
console.log("Top 3 retrieved chunks:");
console.log(scored.slice(0, 3));
    const context = scored
      .slice(0, 8)
      .map((s) => s.text)
      .join("\n\n");

  const prompt = `
You are a strict document assistant.

Rules:
- Answer ONLY using the provided context.
- Do NOT use markdown symbols like *, -, or bullet points.
- Respond in clean plain text.
- If the answer is not found, say:
  I could not find this in the document.

Context:
${context}

Question:
${question}

Provide a clear and properly formatted answer.
`;

    const result = await chatModel.generateContent(prompt);
    const answer = result.response.text();

    res.json({ answer });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: "Chat failed" });
  }
});

/* ================= SERVER START ================= */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await initEmbedder();
loadVectors();
  app.listen(PORT, () => {
    console.log(`Server running on port ${PORT}`);
  });
}

startServer();
