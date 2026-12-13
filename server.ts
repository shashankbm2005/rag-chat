import {spawn, ChildProcess} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import {createServer as createViteServer} from 'vite';

const PORT = 3000;
const BRIDGE_URL = 'http://127.0.0.1:8505';

let pythonProc: ChildProcess | null = null;

function startPythonBridge() {
  const pythonBin = path.resolve(process.cwd(), 'rag-dataset-chatbot/.venv/bin/python');
  const scriptPath = path.resolve(process.cwd(), 'rag_http_bridge.py');

  if (!fs.existsSync(pythonBin) || !fs.existsSync(scriptPath)) {
    console.error('Python bridge binary or script not found:', pythonBin, scriptPath);
    return;
  }

  pythonProc = spawn(pythonBin, [scriptPath], {
    cwd: process.cwd(),
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  pythonProc.stdout?.on('data', (chunk) => {
    process.stdout.write(`[rag-bridge] ${chunk}`);
  });
  pythonProc.stderr?.on('data', (chunk) => {
    process.stderr.write(`[rag-bridge] ${chunk}`);
  });
  pythonProc.on('exit', (code) => {
    console.log(`[rag-bridge] exited with code ${code}`);
    pythonProc = null;
  });
}

async function forwardToBridge(
  bridgePath: string,
  method: 'GET' | 'POST',
  body?: unknown,
): Promise<{status: number; data: unknown}> {
  const response = await fetch(`${BRIDGE_URL}${bridgePath}`, {
    method,
    headers: body !== undefined ? {'Content-Type': 'application/json'} : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await response.text();
  try {
    return {status: response.status, data: JSON.parse(text)};
  } catch {
    return {status: response.status, data: {error: text || 'Bridge error'}};
  }
}

async function startServer() {
  startPythonBridge();

  const app = express();
  app.use(express.json({limit: '15mb'}));

  app.get('/api/status', async (_req, res) => {
    try {
      const {status, data} = await forwardToBridge('/status', 'GET');
      res.status(status).json(data);
    } catch {
      res.status(503).json({
        ok: false,
        loading: true,
        error: 'RAG embedding engine is still initializing. Please wait a moment.',
      });
    }
  });

  app.post('/api/ask', async (req, res) => {
    try {
      const {status, data} = await forwardToBridge('/ask', 'POST', req.body);
      res.status(status).json(data);
    } catch {
      res.status(503).json({
        error: 'RAG engine is warming up. Please try again in a few seconds.',
      });
    }
  });

  app.post('/api/evaluate', async (req, res) => {
    try {
      const {status, data} = await forwardToBridge('/evaluate', 'POST', req.body);
      res.status(status).json(data);
    } catch {
      res.status(503).json({
        error: 'RAG engine is unavailable while running evaluation.',
      });
    }
  });

  app.post('/api/upload', async (req, res) => {
    try {
      const {status, data} = await forwardToBridge('/upload', 'POST', req.body);
      res.status(status).json(data);
    } catch {
      res.status(503).json({
        error: 'RAG engine is unavailable while uploading dataset.',
      });
    }
  });

  app.post('/api/reset-dataset', async (_req, res) => {
    try {
      const {status, data} = await forwardToBridge('/reset-dataset', 'POST', {});
      res.status(status).json(data);
    } catch {
      res.status(503).json({
        error: 'RAG engine is unavailable while resetting dataset.',
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });

  const shutdown = () => {
    if (pythonProc) {
      pythonProc.kill();
    }
    server.close(() => process.exit(0));
  };

  process.on('SIGTERM', shutdown);
  process.on('SIGINT', shutdown);
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
