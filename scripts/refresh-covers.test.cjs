const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { parseCover, shouldRefresh, fetchCover, main } = require("./refresh-covers.cjs");

const day = 24 * 60 * 60 * 1000;
const page = body => `<h2 class="meta-headline">Title</h2>${body}`;
const preview = src => `<div class="meta-media-preview"><img src="${src}"></div>`;

test("extracts a signed cover from the metadata preview", () => {
  const expiry = Math.floor((Date.now() + 7 * day) / 1000);
  const result = parseCover(page(preview(`/resources/generate/image?_expiration=${expiry}&amp;_hash=abc`)));
  assert.equal(result.url, `https://www.researchcatalogue.net/resources/generate/image?_expiration=${expiry}&_hash=abc`);
  assert.equal(result.expiresAt, expiry * 1000);
});

test("extracts the poster of a video cover", () => {
  const expiry = Math.floor((Date.now() + 7 * day) / 1000);
  const url = `https://media.researchcatalogue.net/poster.png?_expiration=${expiry}&amp;_hash=abc`;
  const result = parseCover(page(`<div class="meta-media-preview"><div class="tool-video" data-media--jwplayer-image-value="${url}"></div></div>`));
  assert.equal(result.url, url.replace("&amp;", "&"));
  assert.equal(result.expiresAt, expiry * 1000);
});

test("uses the first image in the copyright section only when there is no cover", () => {
  const expiry = Math.floor((Date.now() + 7 * day) / 1000);
  const section = `<div class="simple-media-copyright"><div><div class="thumb"></div></div><div><div class="thumb"><img src="/first?_expiration=${expiry}&amp;_hash=abc"></div></div><div><img src="/second?_expiration=${expiry}"></div></div><img src="/outside?_expiration=${expiry}">`;
  const result = parseCover(page(section));
  assert.equal(result.url, `https://www.researchcatalogue.net/first?_expiration=${expiry}&_hash=abc`);
  assert.equal(result.kind, "media");
  assert.equal(parseCover(page(preview(`/cover?_expiration=${expiry}`) + section)).kind, undefined);
  assert.equal(parseCover(page('<div class="simple-media-copyright"><div></div></div><img src="/outside">')), null);
  assert.throws(() => parseCover(page('<div class="simple-media-copyright"><div></div>')), /incomplete/);
});

test("handles missing covers but rejects unexpected pages and unsafe or expired URLs", () => {
  assert.equal(parseCover(page("<p>No cover</p>")), null);
  assert.throws(() => parseCover("<h1>Login</h1>"), /not an exposition/);
  assert.equal(parseCover(page('<div class="meta-media-preview"> </div>')), null);
  assert.throws(() => parseCover(page('<div class="meta-media-preview"><p>x</p></div>')), /no image/);
  assert.throws(() => parseCover(page(preview("https://example.com/image?_expiration=9999999999"))), /host/);
  assert.equal(parseCover(page(preview("/placeholder.jpg"))), null);
  assert.throws(() => parseCover(page(preview("/image?_expiration=abc"))), /expiry/);
  assert.throws(() => parseCover(page(preview("/image?_expiration=1"))), /expires too soon/);
});

test("treats expositions redirected to the login page as having no cover", async t => {
  t.mock.method(globalThis, "fetch", async () => Object.defineProperty(new Response("<h1>Login</h1>"), "url", { value: "https://www.researchcatalogue.net/auth/login" }));
  assert.equal(await fetchCover(1), null);
});

test("refreshes positive and negative cache entries at their deadlines", () => {
  const now = 10 * day;
  assert.equal(shouldRefresh(null, now), true);
  assert.equal(shouldRefresh({ url: "cover", expiresAt: now + 3 * day }, now), false);
  assert.equal(shouldRefresh({ url: "cover", expiresAt: now + 2 * day }, now), true);
  assert.equal(shouldRefresh({ retryAt: now + day }, now), false);
  assert.equal(shouldRefresh({ retryAt: now }, now), true);
});

test("publishes cached URLs and preserves completed lookups on failure", async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rc-covers-"));
  const cwd = process.cwd();
  fs.mkdirSync(path.join(dir, "app/map"), { recursive: true });
  process.chdir(dir);
  t.after(() => {
    process.chdir(cwd);
    for (const file of ["app/map/map-data.js", "app/map/rec-data.js", "app/map/cover-data.js", "data/cover-url-cache.json"]) {
      if (fs.existsSync(path.join(dir, file))) fs.unlinkSync(path.join(dir, file));
    }
    for (const folder of ["app/map", "app", "data", ""]) {
      if (fs.existsSync(path.join(dir, folder))) fs.rmdirSync(path.join(dir, folder));
    }
  });
  fs.writeFileSync("app/map/map-data.js", 'window.MAP_DATA = {"fields":["id"],"points":[[123],[456],[789],[246]]};\n');
  fs.writeFileSync("app/map/rec-data.js", 'window.REC_DATA = {"thumb":{"0":"old","1":"old","2":"old"}};\n');
  const expiry = Math.floor((Date.now() + 7 * day) / 1000);
  let requests = 0;
  t.mock.method(globalThis, "fetch", async () => {
    requests++;
    if (requests === 2) throw new Error("network unavailable");
    return new Response(page(preview(`/cover?_expiration=${expiry}&amp;_hash=abc`)));
  });
  await assert.rejects(main(), /network unavailable/);
  assert.ok(JSON.parse(fs.readFileSync("data/cover-url-cache.json", "utf8"))["123"].url);
  assert.equal(fs.existsSync("app/map/cover-data.js"), false);
  const retried = [];
  globalThis.fetch.mock.mockImplementation(async url => {
    retried.push(url);
    if (url.endsWith("/456")) return new Response("<h1>Login</h1>");
    if (url.endsWith("/246")) return new Response(page(`<div class="simple-media-copyright"><div><img src="/media?_expiration=${expiry}&amp;_hash=abc"></div></div>`));
    return new Response(page("<p>No cover</p>"));
  });
  await main();
  const output = fs.readFileSync("app/map/cover-data.js", "utf8");
  assert.match(output, /"123":/);
  assert.doesNotMatch(output, /"456":/);
  assert.doesNotMatch(output, /"789":/);
  assert.match(output, /"246":/);
  const cache = JSON.parse(fs.readFileSync("data/cover-url-cache.json", "utf8"));
  assert.equal(cache["456"], undefined);
  assert.equal(cache["246"].kind, "media");
  assert.ok(cache["789"].retryAt >= Date.now() + 6 * day);
  assert.equal(retried.some(url => url.endsWith("/123")), false);
  assert.equal(retried.some(url => url.endsWith("/246")), true);
  assert.equal(requests, 2);
});
