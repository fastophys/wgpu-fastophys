// Bundles zarrita with @zarrita/storage and numcodecs into one ES module, browser/vendor/zarrita.js, with their
// licenses beside it. The workers of zarr_worker.js import it by its path, because the import map of index.html does
// not reach a worker, and zarrita imports these packages by their names. Run it after an update of these packages:
//
//     npm run vendor
import { copyFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const vendor = new URL("./browser/vendor/", import.meta.url);
mkdirSync(vendor, { recursive: true });
await build({
    entryPoints: ["zarrita"],
    bundle: true,
    format: "esm",
    platform: "browser",
    legalComments: "eof",
    outfile: fileURLToPath(new URL("zarrita.js", vendor)),
});
// the license of each package, as build_site.py copies them for the packages that the page loads
for (const [name, file] of [
    ["zarrita", "zarrita"],
    ["@zarrita/storage", "zarrita-storage"],
    ["numcodecs", "numcodecs"],
]) {
    copyFileSync(new URL(`./node_modules/${name}/LICENSE`, import.meta.url), new URL(`${file}.LICENSE`, vendor));
}
