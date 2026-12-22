// The site of build_site.py: it holds no documentation, no tests, no npm files and no Rust crate, it holds the files
// that the workers load, every folder holds an index.html, LICENSE.txt at the top holds the NOTICE and the LICENSE of
// the repository, the .htaccess at the top gives every file the header Cache-Control: no-store, and the page loads the
// script of Umami only in a site built with the ID of a website. On
// Python's http.server, which
// lists the files of a folder without an index.html, every folder opens the page of js/. Usage, from the root of the
// repository:
//
//     node js/tests/site_test.mjs
//
// On Linux without a display, run it with xvfb-run. To test the UI on the site, serve the site and run ui_test.mjs
// with URL.

import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createChecks, launchFirefox, newPage, REPOSITORY, serve } from "./helpers.mjs";

/** the folders, "" for folder itself, and the files under folder, as paths relative to it */
function walk(folder, prefix = "") {
    const folders = [prefix];
    const files = [];
    for (const entry of readdirSync(join(folder, prefix), { withFileTypes: true })) {
        const path = prefix === "" ? entry.name : `${prefix}/${entry.name}`;
        if (entry.isDirectory()) {
            const inner = walk(folder, path);
            folders.push(...inner.folders);
            files.push(...inner.files);
        } else {
            files.push(path);
        }
    }
    return { folders, files };
}

const { check, report } = createChecks();
const temporary = mkdtempSync(join(tmpdir(), "site-"));
const site = join(temporary, "site");
// the site of a test, without the website of the usage counts, and a site with a website, as the deploy of main gives
const buildSite = (destination, websiteId) =>
    spawnSync("python3", [join(REPOSITORY, "js", "build_site.py"), destination], {
        encoding: "utf8",
        env: { ...process.env, UMAMI_WEBSITE_ID: websiteId },
    });
const build = buildSite(site, "");
check("build_site.py runs", build.status === 0, `${build.stdout}${build.stderr}`.trim());
const WEBSITE_ID = "00000000-0000-4000-8000-000000000000";
const counted = join(temporary, "counted");
const countedBuild = buildSite(counted, WEBSITE_ID);
const umamiScript = `<script defer src="https://cloud.umami.is/script.js" data-website-id="${WEBSITE_ID}"></script>`;
check(
    "the page loads the script of Umami only in a site built with the ID of a website",
    !readFileSync(join(site, "js", "index.html"), "utf8").includes("cloud.umami.is") &&
        countedBuild.status === 0 &&
        readFileSync(join(counted, "js", "index.html"), "utf8").includes(umamiScript),
    countedBuild.stderr.trim()
);

const { folders, files } = walk(site);
const NPM_FILES = [
    "js/package.json",
    "js/package-lock.json",
    "js/build_vendor.mjs",
    "js/build_oasis.mjs",
    "js/build_site.py",
    "js/serve.mjs",
];
const unwanted = files.filter(
    (file) => file.endsWith(".md") || /^js\/(docs|tests|oasis)\//.test(file) || NPM_FILES.includes(file)
);
check(
    "the site holds no documentation, no tests, no npm files and no Rust crate",
    unwanted.length === 0,
    unwanted.slice(0, 3).join(", ")
);
const withoutIndex = folders.filter((folder) => !existsSync(join(site, folder, "index.html")));
check("every folder holds an index.html", withoutIndex.length === 0, withoutIndex.join(", "));
// the license at the top, to which the footer of the page links: the NOTICE, then the LICENSE of the repository
const license = existsSync(join(site, "LICENSE.txt")) ? readFileSync(join(site, "LICENSE.txt"), "utf8") : "";
const repositoryLicense = `${readFileSync(join(REPOSITORY, "NOTICE"), "utf8")}\n\n${readFileSync(
    join(REPOSITORY, "LICENSE"),
    "utf8"
)}`;
check(
    "LICENSE.txt at the top holds the NOTICE of the licenses and the LICENSE of the repository",
    license === repositoryLicense && license.includes("GPL-3.0") && license.includes("PolyForm Noncommercial"),
    license.slice(0, 80)
);
// the header of every file on an Apache web server, so that each visit loads the current files
const htaccess = existsSync(join(site, ".htaccess")) ? readFileSync(join(site, ".htaccess"), "utf8") : "";
check(
    "the .htaccess at the top gives every file the header Cache-Control: no-store",
    htaccess.includes('Header set Cache-Control "no-store"'),
    htaccess
);
// the files of the readers of HDF5 files and zarr folders and of the AR(2) deconvolution, which the page loads only in
// its workers
const readers = [
    "js/src/io/hdf5_worker.js",
    "js/src/io/zarr_worker.js",
    "js/vendor/zarrita.js",
    "js/vendor/zarrita.LICENSE",
    "js/vendor/zarrita-storage.LICENSE",
    "js/vendor/numcodecs.LICENSE",
    "js/node_modules/h5wasm/dist/esm/hdf5_hl.js",
    "js/src/demix/oasis_worker.js",
    "js/vendor/oasis.wasm",
    "js/vendor/oasis.LICENSE",
];
const missing = readers.filter((file) => !files.includes(file));
check(
    "the site holds the readers of HDF5 files and zarr folders and the module of the AR(2) deconvolution",
    missing.length === 0,
    missing.join(", ")
);
// the kernels of kernels/ and of kernels/out_of_core/, which src/core/gpu.js loads, and the service worker of the
// downloads of the out-of-core compression
const kernels = ["kernels", "kernels/out_of_core"].flatMap((folder) =>
    readdirSync(join(REPOSITORY, folder))
        .filter((name) => name.endsWith(".wgsl"))
        .map((name) => `${folder}/${name}`)
);
const missingKernels = [...kernels, "js/src/out_of_core/v_download_worker.js"].filter((file) => !files.includes(file));
check(
    "the site holds the kernels, those of the out-of-core compression too, and the service worker of its downloads",
    missingKernels.length === 0,
    `${kernels.length} kernels; missing: ${missingKernels.slice(0, 5).join(", ")}`
);

const server = await serve(site);
const browser = await launchFirefox();
const page = await newPage(browser);
for (const folder of folders) {
    await page.goto(`${server.url}${folder === "" ? "" : `${folder}/`}`);
    await page.waitForURL("**/js/", { timeout: 10000 }).catch(() => null);
    const shown = await page.evaluate(() => document.getElementById("status") !== null);
    check(`/${folder} opens the page`, shown && new URL(page.url()).pathname === "/js/", page.url());
}
await browser.close();
server.close();
rmSync(temporary, { recursive: true });
report();
