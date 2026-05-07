/**
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║     WhatsApp Cloud API Bot — Meta Direct (No BSP)               ║
 * ║                                                                  ║
 * ║  Receives WhatsApp messages via webhook → runs through your      ║
 * ║  Gemini + RAG pipeline → replies on WhatsApp.                    ║
 * ║                                                                  ║
 * ║  SETUP:                                                          ║
 * ║    1. npm install express cors dotenv axios @google/generative-ai║
 * ║                   @xenova/transformers pg                        ║
 * ║    2. Fill in .env (see bottom of this file for template)        ║
 * ║    3. node server-whatsapp.js                                    ║
 * ║    4. Expose publicly: ngrok http 5000  (dev)                    ║
 * ║                        or deploy to Railway/Render (prod)        ║
 * ║    5. In Meta dashboard: set webhook URL + verify token          ║
 * ║       Subscribe to: messages                                     ║
 * ╚══════════════════════════════════════════════════════════════════╝
 *
 * .env template:
 *   WHATSAPP_TOKEN=your_permanent_system_user_token
 *   WHATSAPP_PHONE_NUMBER_ID=your_phone_number_id
 *   WEBHOOK_VERIFY_TOKEN=any_string_you_choose
 *   GEMINI_API_KEY=your_gemini_api_key
 *   DATABASE_URL=postgres://user:pass@host:5432/dbname   (optional — if using postgres RAG)
 *   PORT=5000
 */

import express from "express";
import cors    from "cors";
import dotenv  from "dotenv";
import axios   from "axios";
import { pipeline } from "@xenova/transformers";
import { GoogleGenerativeAI } from "@google/generative-ai";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

/* ================================================================
   CONSTANTS
   ================================================================ */
const WHATSAPP_API_URL =
  `https://graph.facebook.com/v21.0/${process.env.WHATSAPP_PHONE_NUMBER_ID}/messages`;

const HEADERS = {
  "Authorization": `Bearer ${process.env.WHATSAPP_TOKEN}`,
  "Content-Type":  "application/json",
};

/* ================================================================
   GEMINI SETUP
   ================================================================ */
const genAI     = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const chatModel = genAI.getGenerativeModel({ model: "models/gemini-2.5-flash" });

/* ================================================================
   EMBEDDING MODEL
   ================================================================ */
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

/* ================================================================
   VECTOR STORE
   Choose ONE: JSON file (simple) or PostgreSQL with pgvector (prod)
   Comment/uncomment the block you want to use.
   ================================================================ */

// ── OPTION A: JSON file (no DB needed, works out of the box) ─────
import fs from "fs";
const VECTOR_STORE_PATH = "./vectorStore.json";

let vectorStore = { chunks: [] };

function loadVectorStore() {
  if (fs.existsSync(VECTOR_STORE_PATH)) {
    vectorStore = JSON.parse(fs.readFileSync(VECTOR_STORE_PATH, "utf8"));
    console.log(`Loaded ${vectorStore.chunks.length} chunks from vectorStore.json`);
  } else {
    console.log("No vector store found. Upload a PDF or run /ingest first.");
  }
}

function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot   += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function retrieveChunks(question, topK = 6) {
  if (!vectorStore.chunks.length) return [];
  const qVec = await getEmbedding(question);
  return vectorStore.chunks
    .map(c => ({ ...c, score: cosineSimilarity(qVec, c.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

// ── OPTION B: PostgreSQL + pgvector ─────────────────────────────
// Uncomment this block and comment out OPTION A if using Postgres:
//
// import pg from "pg";
// const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL });
//
// async function retrieveChunks(question, topK = 6) {
//   const qVec = await getEmbedding(question);
//   const result = await pool.query(`
//     SELECT content, 1 - (embedding <=> $1::vector) AS score
//     FROM rag_embeddings
//     ORDER BY embedding <=> $1::vector
//     LIMIT $2
//   `, [JSON.stringify(qVec), topK]);
//   return result.rows;
// }

/* ================================================================
   CONVERSATION HISTORY (in-memory, keyed by WhatsApp phone number)
   Keeps last 6 exchanges per user so the bot has context.
   ================================================================ */
const conversationHistory = new Map(); // phone → [{ role, content }]

function getHistory(phone) {
  return conversationHistory.get(phone) || [];
}

function addToHistory(phone, role, content) {
  const history = getHistory(phone);
  history.push({ role, content });
  // Keep last 12 messages (6 exchanges)
  if (history.length > 12) history.splice(0, history.length - 12);
  conversationHistory.set(phone, history);
}

/* ================================================================
   SMALL TALK
   ================================================================ */
const SMALL_TALK_PATTERNS = [
  /^(hi|hello|hey|howdy|greetings|good\s(morning|afternoon|evening|day))[!.,?]*$/i,
  /^how are you[?!.]*$/i,
  /^(thanks|thank you|thx|ty)[!.,?]*$/i,
  /^(bye|goodbye|see you|cya)[!.,?]*$/i,
  /^who are you[?!.]*$/i,
  /^what (can|do) you do[?!.]*$/i,
  /^help[?!.]*$/i,
];

function isSmallTalk(q) {
  return SMALL_TALK_PATTERNS.some(p => p.test(q.trim()));
}

function smallTalkReply(question) {
  const q = question.toLowerCase().trim();
  if (/^(hi|hello|hey|howdy|greetings|good\s)/.test(q))
    return "Hello! 👋 I am your AI assistant. Ask me anything and I will help you out.";
  if (/how are you/.test(q))
    return "Doing great, thanks for asking! 😊 How can I help you today?";
  if (/thanks|thank you|thx|ty/.test(q))
    return "You are welcome! Feel free to ask anything else. 🙏";
  if (/bye|goodbye|see you|cya/.test(q))
    return "Goodbye! Come back anytime. 👋";
  if (/who are you|what.*you do|what can you do|^help/.test(q))
    return "I am an AI assistant. You can ask me questions and I will find the best answers for you. What would you like to know?";
  return "Got it! Feel free to ask me anything. 😊";
}

/* ================================================================
   CORE AI FUNCTION
   Takes a user message → retrieves context → calls Gemini → returns reply
   ================================================================ */
async function getAIReply(userMessage, phone) {
  // 1. Small talk shortcut
  if (isSmallTalk(userMessage)) {
    return smallTalkReply(userMessage);
  }

  // 2. Retrieve relevant context chunks
  const topChunks = await retrieveChunks(userMessage, 6);

  if (!topChunks.length) {
    return "I don't have enough information to answer that right now. Please try asking something else, or contact us directly for assistance.";
  }

  const context = topChunks
    .map((c, i) => `[Result ${i + 1}]: ${c.content}`)
    .join("\n\n");

  // 3. Build conversation history string
  const history = getHistory(phone);
  const historyText = history
    .slice(-6)
    .map(m => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
    .join("\n");

  // 4. Build prompt
  const prompt =
    "You are a helpful, friendly AI assistant replying via WhatsApp. " +
    "Keep responses concise and conversational — WhatsApp is not a website, so avoid long walls of text. " +
    "Use short paragraphs. Emojis are fine occasionally but don't overdo it.\n\n" +
    "RULES:\n" +
    "1. Answer based on the context provided.\n" +
    "2. If exact info is missing, share the closest related info you have.\n" +
    "3. Keep replies under 200 words unless the question genuinely needs more detail.\n" +
    "4. Do not use markdown like ** or # — plain text only on WhatsApp.\n" +
    "5. Never say 'based on the context' or 'according to the data' — just answer naturally.\n\n" +
    (historyText ? "Recent conversation:\n" + historyText + "\n\n" : "") +
    "Context:\n" + context +
    "\n\nUser's question: " + userMessage +
    "\n\nReply:";

  const result = await chatModel.generateContent(prompt);
  return result.response.text().trim();
}

/* ================================================================
   SEND WHATSAPP MESSAGE
   Calls Meta's Graph API to send a reply.
   ================================================================ */
async function sendWhatsAppMessage(to, text) {
  // WhatsApp requires the number in international format without +
  // e.g. 919876543210 for India
  const cleanNumber = to.replace(/\D/g, "");

  const payload = {
    messaging_product: "whatsapp",
    recipient_type:    "individual",
    to:                cleanNumber,
    type:              "text",
    text: {
      preview_url: false,
      body:        text,
    },
  };

  try {
    const response = await axios.post(WHATSAPP_API_URL, payload, { headers: HEADERS });
    console.log(`✅ Message sent to ${cleanNumber} | msg_id: ${response.data.messages?.[0]?.id}`);
    return response.data;
  } catch (err) {
    const errData = err.response?.data;
    console.error("❌ Send failed:", JSON.stringify(errData || err.message));
    throw err;
  }
}

/* ================================================================
   SEND TYPING INDICATOR
   Shows "typing..." bubble while your bot is thinking.
   Makes the experience feel alive.
   ================================================================ */
async function sendTypingIndicator(messageId) {
  try {
    await axios.post(
      `https://graph.facebook.com/v21.0/${process.env.WHATSAPP_PHONE_NUMBER_ID}/messages`,
      {
        messaging_product: "whatsapp",
        status:            "read",           // marks message as read
        message_id:        messageId,
      },
      { headers: HEADERS }
    );
  } catch (err) {
    // Non-critical — ignore if it fails
    console.warn("Typing indicator failed (non-critical):", err.message);
  }
}

/* ================================================================
   WEBHOOK — VERIFICATION
   GET /webhook
   Meta calls this once when you add your webhook URL in the dashboard.
   Must echo back hub.challenge or Meta won't save the webhook.
   ================================================================ */
app.get("/webhook", (req, res) => {
  const mode      = req.query["hub.mode"];
  const token     = req.query["hub.verify_token"];
  const challenge = req.query["hub.challenge"];

  if (mode === "subscribe" && token === process.env.WEBHOOK_VERIFY_TOKEN) {
    console.log("✅ Webhook verified by Meta.");
    res.status(200).send(challenge);
  } else {
    console.error("❌ Webhook verification failed. Check WEBHOOK_VERIFY_TOKEN in .env");
    res.sendStatus(403);
  }
});

/* ================================================================
   WEBHOOK — INCOMING MESSAGES
   POST /webhook
   Meta sends every user message here as a JSON payload.
   ================================================================ */
app.post("/webhook", async (req, res) => {
  // Always respond 200 immediately — Meta will retry if you don't
  res.sendStatus(200);

  try {
    const body = req.body;

    // Validate it's a WhatsApp message event
    if (
      body.object !== "whatsapp_business_account" ||
      !body.entry?.[0]?.changes?.[0]?.value?.messages
    ) {
      return; // Status update or other event — ignore
    }

    const value   = body.entry[0].changes[0].value;
    const message = value.messages[0];
    const from    = message.from;          // sender's phone number
    const msgId   = message.id;
    const msgType = message.type;

    console.log(`\n📨 Message from ${from} | type: ${msgType}`);

    // Only handle text messages for now
    // (extend with message.image, message.audio etc. as needed)
    if (msgType !== "text") {
      await sendWhatsAppMessage(from,
        "Sorry, I can only process text messages right now. Please type your question."
      );
      return;
    }

    const userText = message.text.body.trim();
    console.log(`   Content: "${userText}"`);

    // Mark as read + show typing indicator
    await sendTypingIndicator(msgId);

    // Save user message to history
    addToHistory(from, "user", userText);

    // Get AI reply
    const reply = await getAIReply(userText, from);
    console.log(`   Reply: "${reply.slice(0, 100)}..."`);

    // Save bot reply to history
    addToHistory(from, "assistant", reply);

    // Send reply back on WhatsApp
    await sendWhatsAppMessage(from, reply);

  } catch (err) {
    console.error("Webhook processing error:", err.message);
    // Don't crash — just log. The 200 is already sent.
  }
});

/* ================================================================
   OPTIONAL: SEND A PROACTIVE MESSAGE
   Use this endpoint to initiate a conversation with a user.
   NOTE: Requires a pre-approved MESSAGE TEMPLATE from Meta.
   You create templates in Meta dashboard → WhatsApp → Message Templates
   They take 1-24 hours to get approved.

   POST /send-template
   Body: {
     "to": "919876543210",
     "templateName": "hello_world",    ← name of your approved template
     "languageCode": "en_US",
     "components": []                  ← template variables if any
   }
   ================================================================ */
app.post("/send-template", async (req, res) => {
  const { to, templateName, languageCode = "en_US", components = [] } = req.body;

  if (!to || !templateName) {
    return res.status(400).json({ error: "to and templateName are required" });
  }

  const payload = {
    messaging_product: "whatsapp",
    to: to.replace(/\D/g, ""),
    type: "template",
    template: {
      name:     templateName,
      language: { code: languageCode },
      ...(components.length ? { components } : {}),
    },
  };

  try {
    const response = await axios.post(WHATSAPP_API_URL, payload, { headers: HEADERS });
    res.json({ ok: true, data: response.data });
  } catch (err) {
    console.error("Template send error:", err.response?.data);
    res.status(500).json({ error: err.response?.data || err.message });
  }
});

/* ================================================================
   OPTIONAL: SEND A PLAIN TEXT MESSAGE TO ANY NUMBER
   Only works if there's an open customer service window
   (i.e. the user messaged you in the last 24 hours).
   Use templates for outbound otherwise.

   POST /send-message
   Body: { "to": "919876543210", "text": "Hello!" }
   ================================================================ */
app.post("/send-message", async (req, res) => {
  const { to, text } = req.body;
  if (!to || !text) return res.status(400).json({ error: "to and text are required" });

  try {
    const result = await sendWhatsAppMessage(to, text);
    res.json({ ok: true, data: result });
  } catch (err) {
    res.status(500).json({ error: err.response?.data || err.message });
  }
});

/* ================================================================
   STATUS ENDPOINT
   ================================================================ */
app.get("/status", (req, res) => {
  res.json({
    ok:            true,
    chunks:        vectorStore.chunks.length,
    activeChats:   conversationHistory.size,
    phoneNumberId: process.env.WHATSAPP_PHONE_NUMBER_ID,
  });
});

/* ================================================================
   START
   ================================================================ */
const PORT = process.env.PORT || 5000;

async function startServer() {
  await initEmbedder();
  loadVectorStore();

  app.listen(PORT, () => {
    console.log(`\n🚀 WhatsApp Bot running on port ${PORT}`);
    console.log(`\nEndpoints:`);
    console.log(`  GET  /webhook          ← Meta webhook verification`);
    console.log(`  POST /webhook          ← Incoming WhatsApp messages`);
    console.log(`  POST /send-template    ← Send approved template to a user`);
    console.log(`  POST /send-message     ← Send plain text (within 24h window)`);
    console.log(`  GET  /status           ← Health check\n`);
    console.log(`Webhook URL to register in Meta:`);
    console.log(`  https://YOUR_DOMAIN/webhook\n`);
  });
}

startServer();