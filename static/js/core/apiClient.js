/**
 * Lightweight HTTP client with response caching and in-flight request deduplication.
 */
class ApiClient {
  constructor() {
    this._cache = new Map();
    this._pending = new Map();
  }

  async get(url) {
    if (this._cache.has(url)) {
      return this._cache.get(url);
    }
    if (this._pending.has(url)) {
      return this._pending.get(url);
    }

    const requestPromise = (async () => {
      const response = await fetch(url);
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.error || `${url} failed (${response.status})`);
      }
      const payload = await response.json();
      this._cache.set(url, payload);
      return payload;
    })();

    this._pending.set(url, requestPromise);
    try {
      return await requestPromise;
    } finally {
      this._pending.delete(url);
    }
  }

  async post(url, body) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.error || `Request failed (${response.status})`);
    }
    return payload;
  }
}

export const apiClient = new ApiClient();
