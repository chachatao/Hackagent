/**
 * HealthIntel API Relay — Cloudflare Worker
 *
 * Browser → Worker (adds CORS) → api.anthropic.com
 *
 * The official Anthropic API blocks browser fetch() with CORS.
 * This Worker relays the request server-side and adds CORS headers.
 */

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
  'Access-Control-Allow-Headers': '*',
  'Access-Control-Max-Age': '86400',
};

export default {
  async fetch(request) {
    // CORS preflight
    if (request.method === 'OPTIONS') {
      return new Response(null, { headers: CORS_HEADERS });
    }

    if (request.method !== 'POST') {
      return new Response('HealthIntel API Relay is running.', {
        headers: { 'Content-Type': 'text/plain', ...CORS_HEADERS },
      });
    }

    const body = await request.text();
    const apiKey = request.headers.get('x-api-key') || '';

    let upstream;
    try {
      upstream = await fetch('https://api.anthropic.com/v1/messages', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': apiKey,
          'anthropic-version': '2023-06-01',
        },
        body,
      });
    } catch (err) {
      return new Response(
        JSON.stringify({ error: { message: 'Worker failed to reach Anthropic API: ' + err.message } }),
        { status: 502, headers: { 'Content-Type': 'application/json', ...CORS_HEADERS } }
      );
    }

    const responseText = await upstream.text();
    return new Response(responseText, {
      status: upstream.status,
      headers: { 'Content-Type': 'application/json', ...CORS_HEADERS },
    });
  },
};
