import 'dotenv/config';
import express, { Request, Response } from 'express';
import net from 'net';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const FALLBACK_GEMINI_MODEL = 'gemini-3.5-flash-lite';
const OPENROUTER_ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions';
const SPADE3_UPSTREAM_MODEL = 'nvidia/nemotron-3-ultra-550b-a55b:free';
const SPADE3_BUSY_MESSAGE =
  'Larpus Spade 3 is temporarily busy or reached its free limit. Try again in a moment, or switch to your own Gemini / FreeLLMAPI key in Settings.';

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function mapUpstreamStatusMessage(status: number, rawDetail: string, providerLabel: string): string {
  if (status === 401) {
    return `Invalid API key (401) for ${providerLabel}. Please check your key in Settings.`;
  }
  if (status === 402) {
    return `Empty prepaid balance or billing required (402) on your ${providerLabel} account.`;
  }
  if (status === 403) {
    return `API key blocked or lacking permission (403) for ${providerLabel}. Check key restrictions or model access.${rawDetail ? ` (${rawDetail})` : ''}`;
  }
  if (status === 429) {
    return `Rate limit or quota exceeded (429) on ${providerLabel}. Please wait a moment and try again.`;
  }
  if (status === 503) {
    return `${providerLabel} model is currently busy (503). Please try again in a moment.`;
  }
  return rawDetail ? `${providerLabel} error (${status}): ${rawDetail}` : `${providerLabel} returned HTTP ${status}.`;
}

function isPrivateOrLoopbackHost(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  if (
    lower === 'localhost' ||
    lower === '127.0.0.1' ||
    lower === '0.0.0.0' ||
    lower === '::1' ||
    lower === '[::1]' ||
    lower.endsWith('.local') ||
    lower.endsWith('.internal')
  ) {
    return true;
  }

  const ipVersion = net.isIP(lower);
  if (ipVersion === 4) {
    const parts = lower.split('.').map(Number);
    if (parts[0] === 10) return true;
    if (parts[0] === 127) return true;
    if (parts[0] === 0) return true;
    if (parts[0] === 169 && parts[1] === 254) return true;
    if (parts[0] === 172 && parts[1] >= 16 && parts[1] <= 31) return true;
    if (parts[0] === 192 && parts[1] === 168) return true;
  } else if (ipVersion === 6) {
    if (lower === '::1' || lower.startsWith('fc') || lower.startsWith('fd') || lower.startsWith('fe80')) {
      return true;
    }
  }
  return false;
}

function validateExternalBaseUrl(rawUrl: string): string {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    throw new Error('Invalid Base URL format.');
  }

  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new Error('Base URL must use https:// or http://.');
  }

  if (isPrivateOrLoopbackHost(parsed.hostname)) {
    throw new Error('Local or private Base URLs should be called directly from the browser.');
  }

  return parsed.toString().replace(/\/+$/, '');
}

async function callGeminiOnce(params: {
  apiKey: string;
  model: string;
  systemPrompt?: string;
  userPrompt: string;
  expectJson?: boolean;
  maxOutputTokens?: number;
}) {
  const { apiKey, model, systemPrompt, userPrompt, expectJson, maxOutputTokens } = params;
  const safeModel = model.replace(/[^a-zA-Z0-9._-]/g, '') || FALLBACK_GEMINI_MODEL;
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(safeModel)}:generateContent`;

  const body: Record<string, unknown> = {
    contents: [
      {
        role: 'user',
        parts: [{ text: userPrompt }],
      },
    ],
    generationConfig: {
      ...(typeof maxOutputTokens === 'number' ? { maxOutputTokens } : { temperature: 0.7 }),
      ...(expectJson ? { responseMimeType: 'application/json' } : {}),
    },
  };

  if (systemPrompt && systemPrompt.trim()) {
    body.systemInstruction = {
      parts: [{ text: systemPrompt }],
    };
  }

  const upstream = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-goog-api-key': apiKey,
    },
    body: JSON.stringify(body),
  });

  if (!upstream.ok) {
    let rawDetail = '';
    try {
      const errJson = (await upstream.json()) as { error?: { message?: string } };
      rawDetail = errJson?.error?.message || '';
    } catch {
      // ignore
    }
    const mappedStatus =
      upstream.status === 400 && rawDetail.toLowerCase().includes('api key') ? 401 : upstream.status;
    return {
      ok: false as const,
      status: mappedStatus,
      error: mapUpstreamStatusMessage(mappedStatus, rawDetail, 'Gemini'),
    };
  }

  const data = (await upstream.json()) as {
    candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
  };

  const text =
    data?.candidates?.[0]?.content?.parts
      ?.map((p) => p.text || '')
      .join('')
      .trim() || '';

  return { ok: true as const, text };
}

async function callGeminiWithRetryAndFallback(params: {
  apiKey: string;
  model: string;
  systemPrompt?: string;
  userPrompt: string;
  expectJson?: boolean;
  onStatus?: (message: string) => void;
}) {
  const { apiKey, model, systemPrompt, userPrompt, expectJson, onStatus } = params;
  const primaryModel = model.trim() || FALLBACK_GEMINI_MODEL;

  const maxRetries = 2;
  const baseDelays = [1500, 3000];
  let lastFailure: { status: number; error: string } = {
    status: 500,
    error: 'Gemini request failed.',
  };

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const res = await callGeminiOnce({
      apiKey,
      model: primaryModel,
      systemPrompt,
      userPrompt,
      expectJson,
    });

    if (res.ok) {
      return { ok: true as const, text: res.text, usedFallback: false, modelUsed: primaryModel };
    }

    lastFailure = { status: res.status, error: res.error };

    const isRetryable = res.status === 503 || res.status === 429;
    if (!isRetryable || attempt === maxRetries) {
      break;
    }

    const retryNum = attempt + 1;
    onStatus?.(`Model busy — retrying (${retryNum}/${maxRetries})...`);
    const jitter = Math.floor(Math.random() * 400);
    await sleep(baseDelays[attempt] + jitter);
  }

  // Automatic single fallback to gemini-3.5-flash-lite if a different model still returned 503
  if (lastFailure.status === 503 && primaryModel !== FALLBACK_GEMINI_MODEL) {
    onStatus?.(`Primary model busy — trying ${FALLBACK_GEMINI_MODEL} fallback...`);
    const fallbackRes = await callGeminiOnce({
      apiKey,
      model: FALLBACK_GEMINI_MODEL,
      systemPrompt,
      userPrompt,
      expectJson,
    });

    if (fallbackRes.ok) {
      return {
        ok: true as const,
        text: fallbackRes.text,
        usedFallback: true,
        modelUsed: FALLBACK_GEMINI_MODEL,
      };
    }

    lastFailure = { status: fallbackRes.status, error: fallbackRes.error };
  }

  return { ok: false as const, status: lastFailure.status, error: lastFailure.error };
}

async function callOpenAiCompatibleRest(params: {
  apiKey: string;
  baseUrl: string;
  model: string;
  systemPrompt?: string;
  userPrompt: string;
  maxTokens?: number;
}) {
  const { apiKey, baseUrl, model, systemPrompt, userPrompt, maxTokens } = params;
  const cleanBase = validateExternalBaseUrl(baseUrl);
  const endpoint = `${cleanBase}/chat/completions`;

  const messages: Array<{ role: 'system' | 'user'; content: string }> = [];
  if (systemPrompt && systemPrompt.trim()) {
    messages.push({ role: 'system', content: systemPrompt });
  }
  messages.push({ role: 'user', content: userPrompt });

  const upstream = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model,
      messages,
      ...(typeof maxTokens === 'number' ? { max_tokens: maxTokens } : { temperature: 0.7 }),
    }),
  });

  if (!upstream.ok) {
    let rawDetail = '';
    try {
      const errJson = (await upstream.json()) as { error?: { message?: string }; message?: string };
      rawDetail = errJson?.error?.message || errJson?.message || '';
    } catch {
      // ignore
    }
    return {
      ok: false as const,
      status: upstream.status,
      error: mapUpstreamStatusMessage(upstream.status, rawDetail, 'FreeLLMAPI'),
    };
  }

  const data = (await upstream.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  const text = typeof data?.choices?.[0]?.message?.content === 'string' ? data.choices[0].message.content.trim() : '';

  return { ok: true as const, text };
}

function resolveAppOrigin(req: Request): string {
  const originHeader = typeof req.headers.origin === 'string' ? req.headers.origin.trim() : '';
  if (originHeader) {
    try {
      const parsed = new URL(originHeader);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.origin;
      }
    } catch {
      // ignore invalid origin header
    }
  }

  const envUrl = (process.env.APP_URL || '').trim();
  if (envUrl && envUrl !== 'MY_APP_URL') {
    try {
      const parsed = new URL(envUrl);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.origin;
      }
    } catch {
      // ignore invalid APP_URL
    }
  }

  const host = req.get('host') || `localhost:${PORT}`;
  return `${req.protocol || 'http'}://${host}`;
}

async function callSpade3BuiltIn(params: {
  systemPrompt?: string;
  userPrompt: string;
  appOrigin: string;
  maxTokens?: number;
}) {
  const openRouterKey = (process.env.OPENROUTER_API_KEY || '').trim();
  if (!openRouterKey) {
    return {
      ok: false as const,
      status: 503,
      error: SPADE3_BUSY_MESSAGE,
    };
  }

  const messages: Array<{ role: 'system' | 'user'; content: string }> = [];
  if (params.systemPrompt && params.systemPrompt.trim()) {
    messages.push({ role: 'system', content: params.systemPrompt });
  }
  messages.push({ role: 'user', content: params.userPrompt });

  const upstream = await fetch(OPENROUTER_ENDPOINT, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${openRouterKey}`,
      'HTTP-Referer': params.appOrigin,
      'X-Title': 'Larpus AI',
    },
    body: JSON.stringify({
      model: SPADE3_UPSTREAM_MODEL,
      messages,
      ...(typeof params.maxTokens === 'number' ? { max_tokens: params.maxTokens } : { temperature: 0.7 }),
    }),
  });

  if (!upstream.ok) {
    if (upstream.status === 429 || upstream.status === 503) {
      return {
        ok: false as const,
        status: upstream.status,
        error: SPADE3_BUSY_MESSAGE,
      };
    }
    return {
      ok: false as const,
      status: upstream.status,
      error: `Larpus Spade 3 is temporarily unavailable (HTTP ${upstream.status}). Try again in a moment, or switch to your own Gemini / FreeLLMAPI key in Settings.`,
    };
  }

  const data = (await upstream.json()) as {
    choices?: Array<{
      message?: {
        content?: string | Array<{ type?: string; text?: string }>;
      };
    }>;
  };

  const rawContent = data?.choices?.[0]?.message?.content;
  let text = '';
  if (typeof rawContent === 'string') {
    text = rawContent.trim();
  } else if (Array.isArray(rawContent)) {
    text = rawContent
      .map((part) => (part && typeof part.text === 'string' ? part.text : ''))
      .join('')
      .trim();
  }

  return { ok: true as const, text };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true, mode: 'strict-byok' });
  });

  // Strict 100% BYOK for Gemini/FreeLLMAPI; keyless built-in route only for Larpus Spade 3
  app.post('/api/generate', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const provider =
        body.provider === 'spade3'
          ? 'spade3'
          : body.provider === 'freellmapi'
            ? 'freellmapi'
            : 'gemini';
      const apiKey = typeof body.apiKey === 'string' ? body.apiKey.trim() : '';
      const baseUrl = typeof body.baseUrl === 'string' ? body.baseUrl.trim() : '';
      const model = typeof body.model === 'string' ? body.model.trim() : '';
      const systemPrompt = typeof body.systemPrompt === 'string' ? body.systemPrompt : '';
      const userPrompt = typeof body.userPrompt === 'string' ? body.userPrompt.trim() : '';
      const streamStatus = body.streamStatus === true;

      if (!userPrompt) {
        res.status(400).json({ error: 'Prompt is required.' });
        return;
      }

      if (provider === 'spade3') {
        const result = await callSpade3BuiltIn({
          systemPrompt,
          userPrompt,
          appOrigin: resolveAppOrigin(req),
        });

        if (streamStatus) {
          res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
          res.setHeader('Cache-Control', 'no-cache');
          res.flushHeaders?.();

          const writeLine = (obj: Record<string, unknown>) => {
            if (!res.writableEnded) {
              res.write(`${JSON.stringify(obj)}\n`);
            }
          };

          if (!result.ok) {
            writeLine({ type: 'error', status: result.status, error: result.error });
            res.end();
            return;
          }

          if (!result.text) {
            writeLine({ type: 'error', status: 502, error: SPADE3_BUSY_MESSAGE });
            res.end();
            return;
          }

          writeLine({ type: 'result', text: result.text });
          res.end();
          return;
        }

        if (!result.ok) {
          res.status(result.status).json({ error: result.error });
          return;
        }

        if (!result.text) {
          res.status(502).json({ error: SPADE3_BUSY_MESSAGE });
          return;
        }

        res.json({ text: result.text });
        return;
      }

      if (!apiKey) {
        res.status(401).json({
          error: 'Missing API key. Please add your own Gemini API key or FreeLLMAPI key in Settings.',
        });
        return;
      }

      if (provider === 'gemini') {
        if (streamStatus) {
          res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
          res.setHeader('Cache-Control', 'no-cache');
          res.flushHeaders?.();

          const writeLine = (obj: Record<string, unknown>) => {
            if (!res.writableEnded) {
              res.write(`${JSON.stringify(obj)}\n`);
            }
          };

          const result = await callGeminiWithRetryAndFallback({
            apiKey,
            model: model || FALLBACK_GEMINI_MODEL,
            systemPrompt,
            userPrompt,
            expectJson: true,
            onStatus: (message) => writeLine({ type: 'status', message }),
          });

          if (!result.ok) {
            writeLine({ type: 'error', status: result.status, error: result.error });
            res.end();
            return;
          }

          if (!result.text) {
            writeLine({ type: 'error', status: 502, error: 'Gemini returned an empty response.' });
            res.end();
            return;
          }

          writeLine({
            type: 'result',
            text: result.text,
            usedFallback: result.usedFallback,
            fallbackModel: result.usedFallback ? result.modelUsed : undefined,
          });
          res.end();
          return;
        }

        const result = await callGeminiWithRetryAndFallback({
          apiKey,
          model: model || FALLBACK_GEMINI_MODEL,
          systemPrompt,
          userPrompt,
          expectJson: true,
        });

        if (!result.ok) {
          res.status(result.status).json({ error: result.error });
          return;
        }

        if (!result.text) {
          res.status(502).json({ error: 'Gemini returned an empty response.' });
          return;
        }

        res.json({
          text: result.text,
          usedFallback: result.usedFallback,
          fallbackModel: result.usedFallback ? result.modelUsed : undefined,
        });
        return;
      }

      if (!baseUrl) {
        res.status(400).json({ error: 'Base URL is required.' });
        return;
      }
      if (!model) {
        res.status(400).json({ error: 'Model ID is required.' });
        return;
      }

      const result = await callOpenAiCompatibleRest({
        apiKey,
        baseUrl,
        model,
        systemPrompt,
        userPrompt,
      });

      if (!result.ok) {
        res.status(result.status).json({ error: result.error });
        return;
      }

      if (!result.text) {
        res.status(502).json({ error: 'Upstream provider returned an empty completion.' });
        return;
      }

      res.json({ text: result.text });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Upstream request failed.';
      if (res.headersSent) {
        res.write(`${JSON.stringify({ type: 'error', status: 500, error: msg })}\n`);
        res.end();
      } else {
        res.status(500).json({ error: msg });
      }
    }
  });

  // Strict 100% BYOK connection check route (with built-in Larpus Spade 3 check)
  app.post('/api/test-connection', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const provider =
        body.provider === 'spade3'
          ? 'spade3'
          : body.provider === 'freellmapi'
            ? 'freellmapi'
            : 'gemini';
      const apiKey = typeof body.apiKey === 'string' ? body.apiKey.trim() : '';
      const baseUrl = typeof body.baseUrl === 'string' ? body.baseUrl.trim() : '';
      const model = typeof body.model === 'string' ? body.model.trim() : '';

      if (provider === 'spade3') {
        const result = await callSpade3BuiltIn({
          userPrompt: 'Reply with the single word: Ready',
          appOrigin: resolveAppOrigin(req),
          maxTokens: 16,
        });

        if (!result.ok) {
          res.status(result.status).json({ ok: false, message: result.error });
          return;
        }

        res.json({
          ok: true,
          message: 'Connected to built-in Larpus Spade 3 (Free · No Key Needed).',
        });
        return;
      }

      if (!apiKey) {
        res.status(401).json({
          ok: false,
          message: 'Missing API key. Please add your own Gemini API key or FreeLLMAPI key in Settings.',
        });
        return;
      }

      if (provider === 'gemini') {
        const selectedModel = model || FALLBACK_GEMINI_MODEL;
        const result = await callGeminiOnce({
          apiKey,
          model: selectedModel,
          userPrompt: 'Reply with the single word: Ready',
          maxOutputTokens: 16,
        });

        if (!result.ok) {
          res.status(result.status).json({ ok: false, message: result.error });
          return;
        }

        res.json({ ok: true, message: `Connected to Gemini (${selectedModel}) with your key.` });
        return;
      }

      if (!baseUrl || !model) {
        res.status(400).json({ ok: false, message: 'Fill in Base URL, API Key, and Model ID.' });
        return;
      }

      const result = await callOpenAiCompatibleRest({
        apiKey,
        baseUrl,
        model,
        userPrompt: 'Reply with the single word: Ready',
        maxTokens: 16,
      });

      if (!result.ok) {
        res.status(result.status).json({ ok: false, message: result.error });
        return;
      }

      res.json({ ok: true, message: `Connected to ${model} via ${baseUrl}.` });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Connection test failed.';
      res.status(500).json({ ok: false, message: msg });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Larpus AI studio server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Larpus AI server:', err);
  process.exit(1);
});
