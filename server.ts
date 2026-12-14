import express from "express";
import path from "path";
import dotenv from "dotenv";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Lazy initialization helper for GoogleGenAI SDK
function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY environment variable is not set. Please add GEMINI_API_KEY=your_key to your .env file.");
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      }
    }
  });
}

// API Routes
app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", timestamp: new Date().toISOString() });
});

// AI Financial Analyst Executive Report Generator
app.post("/api/ai/financial-report", async (req, res) => {
  try {
    const { portfolio, riskMetrics, sentimentSummary, stressTestResult } = req.body;

    const prompt = `
You are an expert Chief Risk Officer (CRO) and Quantitative Financial Analyst.
Analyze the following portfolio data and generate a comprehensive, academic-grade Risk Assessment and Investment Report.

PORTFOLIO DATA:
- Assets: ${JSON.stringify(portfolio?.assets || [])}
- Benchmark: ${portfolio?.benchmark || 'S&P 500'}
- Total Portfolio Value: $${portfolio?.totalValue?.toLocaleString() || '1,000,000'}

QUANTITATIVE RISK METRICS:
- Value at Risk (VaR 95% Daily): $${riskMetrics?.var95?.toFixed(2) || '18,500'} (${((riskMetrics?.var95 / (portfolio?.totalValue || 1000000)) * 100).toFixed(2)}%)
- Conditional VaR (CVaR 95% Expected Shortfall): $${riskMetrics?.cvar95?.toFixed(2) || '26,400'}
- Sharpe Ratio: ${riskMetrics?.sharpeRatio?.toFixed(2) || '1.82'}
- Sortino Ratio: ${riskMetrics?.sortinoRatio?.toFixed(2) || '2.14'}
- Maximum Drawdown: ${(riskMetrics?.maxDrawdown * 100)?.toFixed(2) || '14.20'}%
- Portfolio Beta: ${riskMetrics?.beta?.toFixed(2) || '1.15'}
- Annualized Volatility: ${(riskMetrics?.volatility * 100)?.toFixed(2) || '18.5'}%

NLP SENTIMENT SUMMARY:
- Overall Market Sentiment Score: ${sentimentSummary?.overallScore?.toFixed(2) || '0.35'} (-1 to +1 scale)
- Dominant Sentiment Drivers: ${sentimentSummary?.keyTopics?.join(', ') || 'Tech earnings, Rate cuts, Supply chain resilience'}

STRESS TEST SCENARIO:
- Active Scenario: ${stressTestResult?.scenarioName || '2008 Financial Crisis Simulation'}
- Simulated Portfolio Drawdown: ${stressTestResult?.portfolioDrawdownPct?.toFixed(2) || '-22.4'}%

Please provide a detailed report formatted in Markdown with the following sections:
1. Executive Risk Summary & Portfolio Profile
2. Quantitative Risk Decomposition (VaR, CVaR, Sharpe, Drawdown)
3. NLP News Sentiment Integration & Market Dynamics
4. Stress Test Scenario Impact & Downside Vulnerabilities
5. Keras Neural Network Trajectory & Time-Series Outlook
6. Strategic Risk Mitigation & Tail-Risk Hedging Recommendations

Keep the tone professional, quantitative, objective, and analytical suitable for an academic presentation or institutional investment committee.
`;

    const ai = getGeminiClient();
    const response = await ai.models.generateContent({
      model: "gemini-3.6-flash",
      contents: prompt,
      config: {
        systemInstruction: "You are a quantitative finance expert and institutional Chief Risk Officer providing rigorous risk management analysis.",
        temperature: 0.4,
      }
    });

    res.json({ report: response.text });
  } catch (error: any) {
    console.error("Error generating financial report:", error);
    res.status(500).json({
      error: "Failed to generate financial report using Gemini AI.",
      details: error.message || String(error)
    });
  }
});

// AI Stress Test Scenario Analysis
app.post("/api/ai/stress-test-scenario", async (req, res) => {
  try {
    const { customScenarioPrompt, assets } = req.body;

    const prompt = `
Analyze the custom macro-economic event scenario prompt provided by the risk manager:
"${customScenarioPrompt}"

Given the portfolio assets: ${JSON.stringify(assets || [])}

Predict the estimated impact on each asset sector and calculate:
1. Sector Impact Breakdown (Percentage changes for Technology, Finance, Healthcare, Energy, Crypto, Fixed Income)
2. Expected Overall Portfolio Shock (%)
3. Probability of Liquidity Crunch (Low / Medium / High)
4. Recommended Short-term Tactical Rebalancing Strategy
5. Strategic Rationale based on macro financial theory

Return the output as valid JSON matching this schema:
{
  "scenarioName": "Descriptive Short Name",
  "macroSummary": "Brief explanation of macro transmission channels",
  "overallDrawdownPct": -15.5,
  "liquidityRisk": "Medium",
  "sectorImpacts": [
    { "sector": "Technology", "impactPct": -18.2, "rationale": "High duration sensitive valuation compression" }
  ],
  "hedgingActions": [
    "Increase exposure to short-duration Treasury bonds",
    "Purchase OTM put options on high beta indices"
  ]
}
`;

    const ai = getGeminiClient();
    const response = await ai.models.generateContent({
      model: "gemini-3.6-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        temperature: 0.3,
      }
    });

    res.json(JSON.parse(response.text || '{}'));
  } catch (error: any) {
    console.error("Error generating stress test scenario:", error);
    res.status(500).json({ error: error.message || "Failed to analyze scenario" });
  }
});

// AI Interactive Financial Analyst Chat
app.post("/api/ai/chat-analyst", async (req, res) => {
  try {
    const { message, history, portfolioContext } = req.body;

    const systemPrompt = `
You are the Quantitative AI Analyst embedded within the "Autonomous Financial Analysis and Risk Assessment System".
You assist students, financial engineers, and risk managers with:
- Explaining quantitative risk formulas (VaR, CVaR, Sharpe, Sortino, Black-Litterman, Monte Carlo).
- Interpreting Keras LSTM Neural Network time-series predictions and uncertainty bands.
- Analyzing NLP financial sentiment impact on stock price drift.
- Suggesting portfolio risk reduction, diversification, and option hedging strategies.

Current User Portfolio Context:
- Assets: ${JSON.stringify(portfolioContext?.assets || [])}
- Benchmark: ${portfolioContext?.benchmark || 'S&P 500'}
- Total Value: $${portfolioContext?.totalValue || 1000000}
- Current Volatility: ${portfolioContext?.volatility || '18%'}

Answer clearly, concisely, and with mathematical precision. Use markdown syntax and mathematical formulas where appropriate.
`;

    const formattedHistory = (history || []).map((msg: any) => ({
      role: msg.role === 'user' ? 'user' : 'model',
      parts: [{ text: msg.content }]
    }));

    const ai = getGeminiClient();
    const chat = ai.chats.create({
      model: "gemini-3.6-flash",
      config: {
        systemInstruction: systemPrompt,
        temperature: 0.5,
      },
      history: formattedHistory
    });

    const response = await chat.sendMessage({ message });

    res.json({ reply: response.text });
  } catch (error: any) {
    console.error("Error in AI Analyst Chat:", error);
    res.status(500).json({ error: error.message || "AI Chat Analyst service error" });
  }
});

// Serve frontend / Vite middleware
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`[Quantitative System Server] Running on http://localhost:${PORT} (and http://0.0.0.0:${PORT})`);
  });
}

startServer();
