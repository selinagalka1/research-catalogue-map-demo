#!/usr/bin/env node
const fs = require("node:fs");
const path = require("node:path");

const SITE = "https://www.researchcatalogue.net";
const CACHE = "data/cover-url-cache.json";
const OUTPUT = "app/map/cover-data.js";
const DAY = 24 * 60 * 60 * 1000;
const REFRESH_BEFORE = 2 * DAY;
const MISSING_RETRY = 7 * DAY;

class CoverUnavailableError extends Error {}

function mediaSection(html) {
  const opening = /<div\b[^>]*class=["'][^"']*\bsimple-media-copyright\b[^"']*["'][^>]*>/i.exec(html);
  if (!opening) return "";
  const start = opening.index + opening[0].length;
  const tags = /<\/?div\b[^>]*>/gi;
  tags.lastIndex = start;
  let depth = 1, tag;
  while ((tag = tags.exec(html))) {
    depth += /^<\//.test(tag[0]) ? -1 : 1;
    if (depth === 0) return html.slice(start, tag.index);
  }
  throw new Error("Copyright media section is incomplete");
}

function parseCover(html) {
  if (!/class=["'][^"']*\bmeta-headline\b/.test(html)) {
    throw new Error("Response is not an exposition metadata page");
  }
  const preview = html.match(/<div\b[^>]*class=["'][^"']*\bmeta-media-preview\b[^"']*["'][^>]*>([\s\S]*?)<\/div>/i);
  let image;
  let kind;
  if (preview && preview[1].trim()) {
    image = preview[1].match(/<img\b[^>]*\ssrc=["']([^"']+)["']/i)
      || preview[1].match(/\bdata-media--jwplayer-image-value=["']([^"']+)["']/i);
    if (!image) throw new Error("Cover preview has no image URL");
  } else {
    image = mediaSection(html).match(/<img\b[^>]*\ssrc=["']([^"']+)["']/i);
    if (!image) return null;
    kind = "media";
  }
  const url = new URL(image[1].replace(/&amp;/gi, "&"), SITE);
  if (url.protocol !== "https:" || !["www.researchcatalogue.net", "media.researchcatalogue.net"].includes(url.hostname)) {
    throw new Error("Unexpected cover image host");
  }
  const expiration = url.searchParams.get("_expiration");
  // Unsigned images are static placeholders (e.g. the audio player icon), not covers.
  if (!expiration) return null;
  if (!/^\d+$/.test(expiration)) throw new Error("Cover URL has no valid expiry");
  const expiresAt = Number(expiration) * 1000;
  if (!Number.isSafeInteger(expiresAt) || expiresAt <= Date.now() + REFRESH_BEFORE) {
    throw new Error("Cover URL expires too soon");
  }
  return kind ? { url: url.href, expiresAt, kind } : { url: url.href, expiresAt };
}

function shouldRefresh(entry, now) {
  return !entry || (entry.url ? entry.expiresAt <= now + REFRESH_BEFORE : entry.retryAt <= now);
}

async function fetchCover(id) {
  const response = await fetch(`${SITE}/researches/${id}`, {
    headers: { "User-Agent": "research-catalogue-map-demo/1.0" },
    signal: AbortSignal.timeout(30000),
  });
  if (response.status === 404 || response.status === 410) return null;
  // Unpublished or private expositions redirect to the login page.
  if (response.url && new URL(response.url).pathname.startsWith("/auth/login")) return null;
  if (response.status === 403) throw new CoverUnavailableError(`Metadata request for ${id} returned HTTP 403`);
  if (!response.ok) throw new Error(`Metadata request for ${id} returned HTTP ${response.status}`);
  try {
    return parseCover(await response.text());
  } catch (error) {
    throw new CoverUnavailableError(`Could not resolve cover for exposition ${id}`, { cause: error });
  }
}

function loadData(filename, variable) {
  const source = fs.readFileSync(filename, "utf8");
  const prefix = `window.${variable} = `;
  if (!source.startsWith(prefix)) throw new Error(`Unexpected format in ${filename}`);
  return JSON.parse(source.slice(prefix.length).replace(/;\s*$/, ""));
}

async function main() {
  const map = loadData("app/map/map-data.js", "MAP_DATA");
  const idIndex = map.fields.indexOf("id");
  if (idIndex < 0 || !Array.isArray(map.points)) throw new Error("Missing exposition IDs");
  const ids = map.points.map((point, i) => {
    const id = point[idIndex];
    if (!Number.isSafeInteger(id) || id <= 0) throw new Error(`Invalid exposition ID at index ${i}`);
    return id;
  });
  const cache = fs.existsSync(CACHE) ? JSON.parse(fs.readFileSync(CACHE, "utf8")) : {};
  fs.mkdirSync(path.dirname(CACHE), { recursive: true });
  const save = () => fs.writeFileSync(CACHE, JSON.stringify(cache));
  let fetched = 0, missing = 0, consecutiveErrors = 0;
  try {
    for (const id of ids) {
      if (!shouldRefresh(cache[id], Date.now())) continue;
      const start = Date.now();
      fetched++;
      try {
        const cover = await fetchCover(id);
        consecutiveErrors = 0;
        cache[id] = cover || { retryAt: Date.now() + MISSING_RETRY };
        if (!cover) missing++;
      } catch (error) {
        if (!(error instanceof CoverUnavailableError)) throw error;
        delete cache[id];
        missing++;
        consecutiveErrors++;
        console.warn(error);
        if (consecutiveErrors >= 5) throw new Error("Too many consecutive cover resolution errors; stopping refresh");
      }
      if (fetched % 25 === 0) {
        save();
        console.log(`Refreshed ${fetched} cover URLs (${missing} unavailable)`);
      }
      await new Promise(resolve => setTimeout(resolve, Math.max(0, 1000 - (Date.now() - start))));
    }
  } finally {
    save();
  }
  const covers = {};
  for (const id of ids) {
    const entry = cache[id];
    if (entry?.url && entry.expiresAt > Date.now()) covers[id] = entry;
  }
  fs.writeFileSync(OUTPUT, `window.COVER_DATA = ${JSON.stringify(covers)};\n`);
  console.log(`Published ${Object.keys(covers).length} covers; refreshed ${fetched}, unavailable ${missing}.`);
}

if (require.main === module) {
  main().catch(error => {
    console.error("Cover refresh failed:", error);
    process.exitCode = 1;
  });
}

module.exports = { parseCover, shouldRefresh, fetchCover, main };
