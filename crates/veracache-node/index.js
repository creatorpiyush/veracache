"use strict";

const { NativeCache } = require("./native.js");

class SemanticCache {
  #native;

  /** Use `SemanticCache.create`. */
  constructor(native) {
    if (!(native instanceof NativeCache)) {
      throw new TypeError("create a cache with SemanticCache.create()");
    }
    this.#native = native;
  }

  static async create(options = {}) {
    return new SemanticCache(await NativeCache.create(JSON.stringify(options)));
  }

  async get(request) {
    const hit = await this.#native.get(JSON.stringify(request));
    return hit === null ? null : JSON.parse(hit);
  }

  async set(request, response, options = {}) {
    if (typeof response !== "string") {
      throw new TypeError("response must be a string; use JSON.stringify for an object");
    }
    await this.#native.set(JSON.stringify(request), response, JSON.stringify(options));
  }

  async feedback(report) {
    return this.#native.feedback(JSON.stringify(report));
  }

  async delete(filter) {
    return this.#native.delete(JSON.stringify(filter));
  }

  async purgeExpired() {
    return this.#native.purgeExpired();
  }

  get errorCount() {
    return this.#native.errorCount;
  }
}

module.exports.SemanticCache = SemanticCache;
