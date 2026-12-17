// Serves the root of the repository for the page of js/ with live-server, as `npx live-server .. --no-browser
// --ignore=node_modules,../data` in js/ does, with its reload of the page at each change of a file, and with the header
// "Cache-Control: no-store" on every response. So the browser keeps no copy of the files, and each visit loads the
// current files, also the CSS and JavaScript files, without a hard refresh. What the page stores in localStorage stays.
// /LICENSE.txt, to which the footer of the page links, is the NOTICE and the LICENSE of the repository, as build_site.py
// writes it at the top of the site.
//
// Usage, in js/: npm run serve [-- --port=8888 --host=0.0.0.0]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import liveServer from "live-server";

const PAGE = dirname(fileURLToPath(import.meta.url));
const REPOSITORY = dirname(PAGE);
const { values } = parseArgs({
    options: { port: { type: "string", default: "8888" }, host: { type: "string", default: "0.0.0.0" } },
});

liveServer.start({
    root: REPOSITORY,
    port: Number(values.port),
    host: values.host,
    open: false,
    ignore: [join(PAGE, "node_modules"), join(REPOSITORY, "data")],
    middleware: [
        (request, response, next) => {
            response.setHeader("Cache-Control", "no-store");
            if (request.url.split("?")[0] === "/LICENSE.txt") {
                const notice = readFileSync(join(REPOSITORY, "NOTICE"), "utf8");
                response.setHeader("Content-Type", "text/plain; charset=utf-8");
                response.end(`${notice}\n\n${readFileSync(join(REPOSITORY, "LICENSE"), "utf8")}`);
                return;
            }
            next();
        },
    ],
});
